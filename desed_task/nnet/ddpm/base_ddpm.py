"""
Shared LitDDPM skeleton for DDPM-based feature extraction.

子類只需覆寫兩個 hook：
    _build_diffusion(config)               -> 一個 (Gaussian/Masked)Diffusion 模組
    extract_features(x, t, block_layers)   -> {block_idx: tensor [bs, C, freq, frames]}

其餘（chunk 切割、overlap 融合、freeze/unfreeze、staged training、optimizer、
checkpoint 載入、forward）對所有變體都相同，集中放在這裡。
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from denoising_diffusion_pytorch import Unet

from .staged_manager import StagedManager


# 相對 ckpt 路徑以此為基準解析（recipe root）
_RECIPE_ROOT = Path(__file__).resolve().parents[3]


def _resolve_t(num_timesteps, training, feature_t, feature_t_eval):
    """
    決定抽特徵要用的 diffusion timestep：回傳 'random' 或一個合法的固定 int。

    - training 且 feature_t='random' → 'random'（每次隨機，等於原行為，當 augmentation）
    - training 且 feature_t=<int>    → 固定該 t
    - eval：feature_t_eval 指定(非 None) → 固定該 t（確定性、可掃描）；否則沿用上面 train 規則
    純函式，方便單獨測試（見檔案底部 __main__ 自我檢查）。
    """
    if not training and feature_t_eval is not None:
        t_val = int(feature_t_eval)
    elif feature_t == 'random':
        return 'random'
    else:
        t_val = int(feature_t)
    if not 0 <= t_val < num_timesteps:
        raise ValueError(
            f"feature_t / feature_t_eval = {t_val} 超出範圍 [0, {num_timesteps})"
        )
    return t_val


def _sigma_to_t(sqrt_one_minus_alphas_cumprod, sigma):
    """把噪聲量 σ 換算成該 schedule 下最接近的 t。

    σ = sqrt(1-ᾱ_t) 是物理量（實際加了多少噪聲），t 只是各自 schedule 下的索引：
    DiT 用 linear、DDPM 用 cosine，linear 的 t=50（σ=0.173）等於 cosine 的 t=103。
    要跨 backbone 比較就得對齊 σ，對齊 t 的數字是錯的。

    純函式，吃一維的 sqrt(1-ᾱ) 表（tensor 或 ndarray），回傳 int。
    """
    s = torch.as_tensor(sqrt_one_minus_alphas_cumprod, dtype=torch.float64).flatten()
    sigma = float(sigma)
    lo, hi = float(s.min()), float(s.max())
    if not lo - 1e-9 <= sigma <= hi + 1e-9:
        raise ValueError(f"feature_sigma = {sigma} 超出此 schedule 的範圍 [{lo:.4f}, {hi:.4f}]")
    return int(torch.argmin((s - sigma).abs()))


def _eval_noise(x, seed):
    """eval 專用的固定噪聲：同一個 batch 永遠拿到同一份 ε，讓 test 分數可重現。

    train 不要用 —— 隨機噪聲是有用的 augmentation，而且 student/teacher 各抽各的，
    等於 mean-teacher 的兩個 view。

    ponytail: 噪聲只由 (shape, seed) 決定，所以同一個 clip 換到 batch 的別的位置會拿到
    不同的 ε。test loader 不 shuffle，同一份 checkpoint 重跑仍然 bit-identical；
    要「跟 batch 組成完全無關」得改成 per-clip seed，目前不需要。
    """
    g = torch.Generator(device=x.device).manual_seed(int(seed))
    return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)


def render_summary_box(title, items, width=62):
    """
    把設定摘要排成對齊好的框線文字，供開訓練時一次性 print。
    items 用 tuple 長度分辨：(key, value) 一般行；(section_title,) 小節分隔。
    key 欄寬依實際內容動態計算，不必手動數空格對齊。
    """
    key_w = max((len(item[0]) for item in items if len(item) == 2), default=0)
    lines = ["═" * width, f"  {title}", "═" * width]
    for item in items:
        if len(item) == 1:
            lines.append(f"  ── {item[0]} ──")
        else:
            key, value = item
            lines.append(f"  {key:<{key_w}} : {value}")
    lines.append("═" * width)
    return "\n" + "\n".join(lines) + "\n"


class BaseLitDDPM(pl.LightningModule):
    def __init__(self, config):
        super().__init__()

        # 1. 建立 UNet
        self.model = Unet(
            dim=config['params']['dim'],
            channels=config['params']['channels'],
            dim_mults=config['params']['dim_mults'],
            attn_dim_head=config["params"].get("attn_dim_head", 32),
            attn_heads=config["params"].get('attn_heads', 4),
            # flash_attn=True 改走 F.scaled_dot_product_attention，不會實體化
            # [B, heads, n, n] 的注意力矩陣（n = 32x64 = 2048）。微調時省下的正是這塊。
            flash_attn=config["params"].get('flash_attn', False),
        )

        if config["params"].get('flash_attn', False):
            # denoising_diffusion_pytorch 在 compute capability > 8.0 的卡上把 backend
            # 寫死成只有 FLASH_ATTENTION，而該 kernel 不支援 fp32 → 直接噴
            # "RuntimeError: No available kernel"。改指定 mem-efficient：同樣不實體化
            # [B, heads, n, n] 注意力矩陣，且支援 fp32。
            # ponytail: 只改這個 config 物件，不動 site-packages，升級套件也不會被蓋掉。
            from torch.nn.attention import SDPBackend
            from denoising_diffusion_pytorch.attend import Attend, AttentionConfig
            n_patched = 0
            for mod in self.model.modules():
                if isinstance(mod, Attend) and mod.flash:
                    mod.cuda_config = AttentionConfig([SDPBackend.EFFICIENT_ATTENTION])
                    n_patched += 1
            print(f"✅ flash_attn: {n_patched} 個 Attend 改用 mem-efficient backend (支援 fp32)")

        # 2. chunk / block 設定（先讀，讓 _build_diffusion 的 image_size 可引用）
        self.chunk_size = config['params'].get('chunk_size', 256)
        self.overlap = config['params'].get('overlap', 128)

        # ---- 整段 vs 切片 ----
        # whole_clip=True 時整段一次過 UNet，不切也不拼接。
        # UNet 的時間長度必須能被 2^(len(dim_mults)-1) 整除（dim_mults=[1,2,4] → 4），
        # 而 626 不是 4 的倍數，所以先 pad 到 pad_frames，抽完特徵再裁回真實長度。
        self.whole_clip = config['params'].get('whole_clip', False)
        self.clip_frames = config['params'].get('clip_frames', 626)
        self.ds_factor = 2 ** (len(config['params']['dim_mults']) - 1)
        self.pad_frames = -(-self.clip_frames // self.ds_factor) * self.ds_factor
        self.block_layers = config['params'].get('block_layers', [3])
        self.interpolate_to_original = config['params'].get('interpolate_to_original', False)
        # 一次堆進 batch 維送 UNet 的 chunk 數（控 VRAM）；<=0 = 全部 chunk 一次跑
        self.chunk_batch = config['params'].get('chunk_batch', 0)

        # 抽特徵的 diffusion timestep 選擇（只作用於 standard 變體；masked 內部固定 t=0）
        #   feature_t     : 'random'(預設，隨機 t) | int(固定 t) —— train 時使用
        #   feature_t_eval: None(沿用 feature_t) | int(eval 固定 t，確定性/可掃描)
        self.feature_t = config['params'].get('feature_t', 'random')
        self.feature_t_eval = config['params'].get('feature_t_eval', None)
        # feature_sigma: 直接指定噪聲量 σ，蓋過 feature_t/feature_t_eval（跨 backbone 比較用）
        self.feature_sigma = config['params'].get('feature_sigma', None)
        # eval 時用這個 seed 產固定噪聲，讓 test 分數可重現（train 仍隨機）
        self.eval_noise_seed = config['params'].get('eval_noise_seed', 1234)
        # 推論時對 K 組不同噪聲各跑一次 UNet 再平均特徵（1 = 原行為）。
        # ponytail: 只在 eval 生效——train 的隨機噪聲是有用的 augmentation，平均掉會少一個正則化來源。
        self.feature_noise_avg = int(config['params'].get('feature_noise_avg', 1))

        # 3. 建立 Diffusion（變體特定，由子類實作）
        self.diffusion = self._build_diffusion(config)

        # 4. 載入預訓練權重
        if 'ckpt_path' in config and config['ckpt_path']:
            self._load_checkpoint(config['ckpt_path'])

        # 5. Finetune / staged 模式
        self.use_staged_training = config.get('use_staged_training', False)
        if self.use_staged_training:
            stages_config = config.get('stages', [])
            if not stages_config:
                raise ValueError("use_staged_training=True 但未提供 stages 配置")
            self.staged_manager = StagedManager(stages_config)
            self._apply_initial_stage(self.staged_manager.get_current_stage(0))
        else:
            # 非 staged training 模式：全部凍結（保持原有行為）
            self.staged_manager = None
            for param in self.parameters():
                param.requires_grad = False
            print("✅ DDPM: Fully frozen")

        # 6. 優化器配置
        self.learning_rate = config.get('lr', 1e-4)
        self.weight_decay = config.get('weight_decay', 0.01)
        self.optimizer_type = config.get('optimizer', 'AdamW')
        # 註：此模組是 CRNN 的凍結子模組（非頂層 LightningModule），
        #     故不呼叫 save_hyperparameters，避免污染外層 checkpoint 的 hparams。

        # 7. 組設定摘要項目（不自己印；由上層 CRNN 合併成單一框統一列印，見 render_summary_box）
        self.ddpm_summary_items = self._build_summary_items(config)

    def _build_summary_items(self, config):
        """回傳 DDPM 設定摘要項目（(key, value) / (section_title,)）；sed_head/branch 由 CRNN 補。"""
        p = config['params']
        ckpt = config.get('ckpt_path', None)
        return [
            ("variant", config.get('ddpm_variant', 'standard')),
            ("ckpt_path", ckpt if ckpt else '(none → random init)'),
            ("UNet",),
            ("dim / dim_mults", f"{p['dim']} / {p['dim_mults']}"),
            ("channels", p['channels']),
            ("attn_dim_head/heads", f"{p.get('attn_dim_head', 32)} / {p.get('attn_heads', 4)}"),
            ("Diffusion",),
            ("timesteps", p.get('timesteps')),
            ("beta_schedule", p.get('beta_schedule', 'cosine')),
            ("objective", p.get('objective', 'pred_noise')),
            ("feature_t (train)", self.feature_t),
            ("feature_t_eval", self.feature_t_eval if self.feature_t_eval is not None else '(follow train)'),
            ("feature_sigma", self._sigma_summary()),
            ("eval noise", f"固定 seed={self.eval_noise_seed}（train 隨機）"),
            ("Chunk / Feature",),
            ("切割模式", f"整段 {self.clip_frames}→pad {self.pad_frames} 幀一次過（不切、不拼接）"
                       if self.whole_clip else
                       f"切 chunk：size {self.chunk_size} / overlap {self.overlap} "
                       f"/ batch {self.chunk_batch}"),
            ("block_layers", self.block_layers),
            ("interpolate_to_orig", self.interpolate_to_original),
            ("Training",),
            ("staged_training", self.use_staged_training),
        ]

    # ==================================================================
    # Hooks — 子類必須覆寫
    # ==================================================================
    def _build_diffusion(self, config):
        """回傳一個 diffusion 模組（會引用 self.model 與 self.chunk_size）。"""
        raise NotImplementedError

    def extract_features(self, x, t, block_layers=None):
        """
        從 UNet 抽出中間層特徵。

        Args:
            x: [bs, chan, freq, time] 單一 chunk
            t: [bs] timesteps（standard 用隨機 t；masked 可忽略改用 0）
            block_layers: list of block indices, e.g. [0, 1, 2, 3]

        Returns:
            dict: {block_idx: tensor [bs, channels, freq, frames]}
        """
        raise NotImplementedError

    # ==================================================================
    # 凍結策略
    # ==================================================================
    def _apply_initial_stage(self, stage):
        """應用初始階段配置"""
        ddpm_freeze = stage.get('ddpm_freeze', True)

        if ddpm_freeze:
            self._freeze_all()
        elif stage.get('ddpm_unfreeze') == 'encoder_mid':
            self._unfreeze_encoder_mid()
        elif 'ddpm_finetune_layers' in stage:
            self._unfreeze_last_n_layers(stage['ddpm_finetune_layers'])
        else:
            self._unfreeze_all()

        if 'ddpm_dropout' in stage:
            self._set_dropout(stage['ddpm_dropout'])

        print(f"✅ 已應用初始階段: {stage['name']}")

    def _freeze_all(self):
        """凍結所有參數"""
        for param in self.parameters():
            param.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"🔒 凍結所有參數 (trainable: {trainable:,})")

    def _unfreeze_all(self):
        """解凍所有參數"""
        for param in self.parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"🔓 解凍所有參數 (trainable: {trainable:,} / {total:,})")

    def _unfreeze_encoder_mid(self):
        """解凍 init_conv / time_mlp / downs.* / mid_*，即所有能影響 block[3] 的參數。

        ponytail: ups.* 與 final_* 在抽取點之後，設成可訓練也收不到梯度（實測：全解凍
        2,607,681 個參數，實際有 .grad 的只有 1,189,472），所以刻意不開，避免誤導。
        """
        for n, p in self.model.named_parameters():
            p.requires_grad = not (n.startswith("ups") or n.startswith("final"))
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"🔓 解凍 encoder + mid_block: {trainable:,} / {total:,} "
              f"({100*trainable/total:.2f}%)；ups/final 維持凍結")

    def _unfreeze_last_n_layers(self, n_layers):
        """
        解凍 decoder 的最後 N 層

        Args:
            n_layers: int, 要解凍的層數（從最後往前數）
                     例如 n_layers=2 表示解凍 ups[-2:]
        """
        # 先全部凍結
        for param in self.parameters():
            param.requires_grad = False

        # 獲取 decoder 的總層數
        decoder_layer_indices = set()
        for name, _ in self.model.named_parameters():
            if 'ups.' in name:
                # 提取層索引，例如 'ups.0.xxx' -> 0
                try:
                    layer_idx = int(name.split('ups.')[1].split('.')[0])
                    decoder_layer_indices.add(layer_idx)
                except (ValueError, IndexError):
                    continue

        if not decoder_layer_indices:
            print("⚠️ 警告：未找到 decoder 層 (ups)")
            return

        total_layers = max(decoder_layer_indices) + 1  # 因為索引從 0 開始

        # 計算要解凍的層索引
        # 例如：total_layers=4, n_layers=2 -> 解凍 [2, 3]
        start_idx = max(0, total_layers - n_layers)
        layers_to_unfreeze = list(range(start_idx, total_layers))

        print(f"📊 Decoder 總層數: {total_layers}")
        print(f"🔓 解凍最後 {n_layers} 層: {layers_to_unfreeze}")

        # 解凍指定層
        for name, param in self.model.named_parameters():
            if 'ups.' in name:
                try:
                    layer_idx = int(name.split('ups.')[1].split('.')[0])
                    if layer_idx in layers_to_unfreeze:
                        param.requires_grad = True
                except (ValueError, IndexError):
                    continue

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"🔓 解凍參數: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    def _set_dropout(self, dropout_rate):
        """動態設置模型的 dropout rate"""
        count = 0
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout_rate
                count += 1

        if count > 0:
            print(f"✅ 設置 {count} 個 Dropout 模組為 {dropout_rate}")
        else:
            print(f"⚠️ 模型中未找到 Dropout 模組")

    # ==================================================================
    # 優化器
    # ==================================================================
    def configure_optimizers(self):
        """配置優化器（會被 callback 調用來重新配置）。"""
        if not self.use_staged_training:
            # 非 staged training 模式：不需要優化器（全凍結）
            return None

        current_stage = self.staged_manager.get_current_stage()

        # 從 stage 配置中獲取學習率（fallback 用 __init__ 的 learning_rate）
        if 'optimizer' in current_stage:
            lr = current_stage['optimizer'].get('lr', self.learning_rate)
        else:
            lr = self.learning_rate

        # 收集可訓練參數
        trainable_params = [p for p in self.parameters() if p.requires_grad]

        if len(trainable_params) == 0:
            print("⚠️ 沒有可訓練參數，返回 None")
            return None

        # 創建優化器（只優化解凍的 DDPM 參數）
        if self.optimizer_type == 'AdamW':
            optimizer = torch.optim.AdamW(
                trainable_params, lr=lr, weight_decay=self.weight_decay
            )
        elif self.optimizer_type == 'Adam':
            optimizer = torch.optim.Adam(
                trainable_params, lr=lr, weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"不支援的優化器類型: {self.optimizer_type}")

        print(f"✅ 配置 DDPM 優化器: {self.optimizer_type}")
        print(f"   lr: {lr}")
        print(f"   可訓練參數: {sum(p.numel() for p in trainable_params):,}")

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=current_stage['end_epoch'] - current_stage['start_epoch'] + 1,
                    eta_min=lr * 0.01
                ),
                'interval': 'epoch',
                'frequency': 1
            }
        }

    # ==================================================================
    # Checkpoint
    # ==================================================================
    def _load_checkpoint(self, ckpt_path: str):
        """載入預訓練權重（相對路徑以 recipe root 為基準解析）"""
        if not os.path.isabs(ckpt_path):
            ckpt_path = str(_RECIPE_ROOT / ckpt_path)
        print(f"Loading checkpoint from {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location="cpu")

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # 清理參數名稱
        cleaned_state_dict = {}
        for key, value in state_dict.items():
            clean_key = key
            for prefix in ["model.", "module.", "backbone.", "diffusion.model."]:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    break
            cleaned_state_dict[clean_key] = value

        # 載入權重
        missing_keys, unexpected_keys = self.model.load_state_dict(
            cleaned_state_dict, strict=False
        )

        # 命中率檢查：ckpt 是整個方法的前提，「幾乎沒載到」要爆炸而非靜默用隨機初始化。
        # （strict=False 對「名字對不上」只記進 missing_keys 不報錯 → 前綴剝除清單失效時會 0 命中）
        n_model = len(self.model.state_dict())
        loaded = n_model - len(missing_keys)
        frac = loaded / max(1, n_model)
        print(f"✅ 權重命中率 {frac:.0%} ({loaded}/{n_model})")
        if missing_keys:
            print(f"⚠️ Missing {len(missing_keys)} keys - using random initialization")
        if unexpected_keys:
            print(f"⚠️ Unexpected {len(unexpected_keys)} keys - ignored")
        assert frac > 0.5, (
            f"❌ 只載入 {frac:.0%} 權重 ({loaded}/{n_model}) — ckpt 格式/前綴可能不對，"
            f"拒絕靜默用隨機初始化。檢查 {ckpt_path} 的 key 命名與上面前綴剝除清單。"
        )

    # ==================================================================
    # Chunked feature extraction
    # ==================================================================
    def smart_concatenate_chunks_4d(self, chunks, positions, overlap, original_frames):
        """
        Chunks are concatenated in the downsampling space, and overlaps are handled using linear weighting.
        Downsample factor is auto-detected from the chunk's actual frame count vs original position span.

        ponytail: 這 ~100 行可換成標準 overlap-add（out += chunk*window; wsum += window; out/=wsum，約 15 行）。
                  但會改變特徵數值、影響下游 SED，需 A/B 數值驗證後才換 —— 暫留現版。

        Args:
            chunks: list of [bs, channels, freq, frames]
            positions: (start_pos, end_pos) for each chunk
            overlap: Overlap size
            original_frames: Original total length

        Returns:
            result: [bs, channels, freq, downsampled_frames]
        """
        # Auto-detect downsample factor from first chunk
        pos_span = positions[0][1] - positions[0][0]        # e.g. 256 original frames
        actual_frames = chunks[0].size(3)                   # e.g. 64 → factor=4, 32 → factor=8
        ds = max(1, round(pos_span / actual_frames))        # downsample factor

        # ==== 特殊情況處理 - 只有一個 chunk ====
        if len(chunks) == 1:
            downsampled_frames = (original_frames + ds - 1) // ds
            return chunks[0][:, :, :, :downsampled_frames]

        # ==== 初始化 - 創建輸出緩衝區 ====
        downsampled_frames = (original_frames + ds - 1) // ds

        batch_size, channels, freq, _ = chunks[0].shape

        # 創建全零張量作為輸出緩衝區
        result = torch.zeros(
            batch_size, channels, freq, downsampled_frames,
            device=chunks[0].device,
            dtype=chunks[0].dtype,
        )

        # 記錄上一個chunk在降採樣空間的結束位置
        # 下一個chunk會用這個值來判斷是否有重疊
        prev_down_end = 0

        # ==== Main - 處理每個 chunk ====
        for idx, (chunk, (original_start, original_end)) in enumerate(zip(chunks, positions)):
            # Step 1: 將原始空間位置轉換為降採樣空間位置
            down_start = original_start // ds
            down_end = min((original_end + ds - 1) // ds, downsampled_frames)
            chunk_frames = chunk.size(3)

            # Step 2: 分支處理 - 第一個 chunk vs 後續 chunks
            if idx == 0:
                # 分支 A: 處理第一個 chunk（沒有前面的chunk，無需融合）
                copy_length = min(chunk_frames, down_end - down_start)
                result[:, :, :, down_start:down_start + copy_length] = chunk[:, :, :, :copy_length]
                prev_down_end = down_start + copy_length
            else:
                # 分支 B: 處理後續 chunks（可能與前面的chunk重疊）
                if prev_down_end > down_start:
                    # 情況 B1: overlap
                    overlap_start = down_start
                    overlap_end = min(prev_down_end, down_end)
                    overlap_size = overlap_end - overlap_start

                    if overlap_size > 0:
                        # 線性權重
                        ## 公式: weight = overlap_size/(overlap_size+1)
                        weights_new = torch.linspace(
                            1.0 / (overlap_size + 1),          # start
                            overlap_size / (overlap_size + 1), # end
                            overlap_size,                      # step
                            device=chunk.device,
                            dtype=chunk.dtype
                        ).view(1, 1, 1, -1)

                        weights_old = 1.0 - weights_new

                        # overlap 加權融合
                        old_content = result[:, :, :, overlap_start:overlap_end]
                        new_content = chunk[:, :, :, :overlap_size]

                        result[:, :, :, overlap_start:overlap_end] = (
                            old_content * weights_old + new_content * weights_new
                        )

                        # 非 overlap 部分
                        non_overlap_start = overlap_end
                        non_overlap_chunk_start = overlap_size

                        if non_overlap_start < down_end and non_overlap_chunk_start < chunk_frames:
                            copy_length = min(
                                down_end - non_overlap_start,
                                chunk_frames - non_overlap_chunk_start
                            )
                            result[:, :, :, non_overlap_start:non_overlap_start + copy_length] = \
                                chunk[:, :, :, non_overlap_chunk_start:non_overlap_chunk_start + copy_length]
                            prev_down_end = non_overlap_start + copy_length
                        else:
                            prev_down_end = overlap_end
                    else:
                        copy_length = min(chunk_frames, down_end - down_start)
                        result[:, :, :, down_start:down_start + copy_length] = chunk[:, :, :, :copy_length]
                        prev_down_end = down_start + copy_length
                else:
                    # 情況 B2: 無重疊 - 直接複製
                    copy_length = min(chunk_frames, down_end - down_start)
                    result[:, :, :, down_start:down_start + copy_length] = chunk[:, :, :, :copy_length]
                    prev_down_end = down_start + copy_length

        # 檢查異常值
        if torch.isnan(result).any() or torch.isinf(result).any():
            print("⚠️ WARNING: NaN/Inf in result!")
            result = torch.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)

        return result

    def _sigma_summary(self):
        """摘要框用：feature_sigma 有設時一併顯示它換算出來的 t。"""
        if self.feature_sigma is None:
            return '(none → 用 feature_t)'
        t = _sigma_to_t(self.diffusion.sqrt_one_minus_alphas_cumprod, self.feature_sigma)
        return f"{self.feature_sigma}  → t={t}（蓋過 feature_t）"

    def _sample_timesteps(self, bs, device):
        """
        產生餵給 diffusion 的 timesteps [bs]。

        feature_sigma 有設就優先（把噪聲量換算成本 schedule 的 t，見 _sigma_to_t），
        否則依 train/eval 狀態走 feature_t / feature_t_eval（見 _resolve_t）。

        eval 的噪聲由 _eval_noise 固定（見 extract_features），所以固定 t 時 eval 是
        完全確定性的；train 仍然每次重抽，當 augmentation。
        """
        if self.feature_sigma is not None:
            t = _sigma_to_t(self.diffusion.sqrt_one_minus_alphas_cumprod, self.feature_sigma)
        else:
            t = _resolve_t(self.diffusion.num_timesteps, self.training,
                           self.feature_t, self.feature_t_eval)
        if t == 'random':
            return torch.randint(0, self.diffusion.num_timesteps, (bs,), device=device)
        return torch.full((bs,), t, dtype=torch.long, device=device)

    def overlapped_unet_processing(self, x, chunk_size=256, overlap=128, block_layers=None):
        if block_layers is None:
            block_layers = self.block_layers

        if x is None:
            raise ValueError("Input x cannot be None")

        bs, ch, freq, frames = x.shape

        # ==== whole_clip：整段一次過，不切也不拼 ====
        if self.whole_clip:
            if frames != self.clip_frames:
                raise RuntimeError(
                    f"whole_clip 模式設定的是 {self.clip_frames} 幀，但收到 {frames} 幀。"
                    f"改 audio_max_len / hop_length 時要同步改 confs/ddpm.yaml 的 clip_frames。"
                )
            # UNet 要求時間長度可被 ds_factor 整除；右側補零，抽完再裁掉
            pad = self.pad_frames - frames
            xp = F.pad(x, (0, pad)) if pad else x
            t = self._sample_timesteps(bs, x.device)
            feats = self.extract_features(xp, t, block_layers=block_layers)
            out = {}
            for bl, f in feats.items():
                # 每個 block 的降採樣倍率可能不同，用實際輸出長度反推該保留幾格
                keep = -(-frames * f.shape[3] // self.pad_frames)
                f = f[:, :, :, :keep]
                if self.interpolate_to_original and f.shape[3] != frames:
                    f = F.interpolate(f, size=(f.shape[2], frames),
                                      mode='bilinear', align_corners=False)
                out[bl] = f
            if not getattr(self, '_printed_chunk_info', False):
                shp = list(out[block_layers[0]].shape)
                print(f"[DDPM] whole_clip: {frames}→pad {self.pad_frames} 幀一次過 "
                      f"blocks={block_layers} feat={shp}")
                self._printed_chunk_info = True
            return out

        stride = chunk_size - overlap

        # ==== 1. 切 chunk（只切片，不跑 UNet）====
        chunks, chunk_positions = [], []
        for i in range(0, frames, stride):
            if i >= frames:
                break
            if i + chunk_size > frames:  # TAIL：靠右對齊取最後一段後結束
                start_idx = max(0, frames - chunk_size)
                chunks.append(x[:, :, :, start_idx:frames])
                chunk_positions.append((start_idx, frames))
                break
            chunks.append(x[:, :, :, i:i + chunk_size])
            chunk_positions.append((i, min(i + chunk_size, frames)))

        n_chunks = len(chunks)

        # ==== 2. 批次抽特徵：把 chunk 堆進 batch 維，一次（或分組）過 UNet ====
        # 同一 sample 的所有 chunk 共用同一個 timestep（與逐 chunk 版語意一致）
        # train：feature_t 規則（預設隨機）；eval：feature_t_eval 指定則用固定 t（確定性/可掃描）
        t = self._sample_timesteps(bs, x.device)
        group = self.chunk_batch if self.chunk_batch and self.chunk_batch > 0 else n_chunks

        chunk_features_dict = {bl: [] for bl in block_layers}
        for g0 in range(0, n_chunks, group):
            g_chunks = chunks[g0:g0 + group]
            gb = len(g_chunks)
            x_stack = torch.cat(g_chunks, dim=0)   # [gb*bs, ch, freq, chunk_size]，chunk-major
            t_stack = t.repeat(gb)                  # 對齊 cat(dim=0) 的順序
            feats = self.extract_features(x_stack, t_stack, block_layers=block_layers)
            for bl in block_layers:
                # 還原成「每個 chunk 一份 [bs, C, freq', T']」，順序與 chunk_positions 一致
                chunk_features_dict[bl].extend(feats[bl].split(bs, dim=0))

        if not getattr(self, '_printed_chunk_info', False):  # 只在第一次 forward 印一次概要
            feat0 = list(chunk_features_dict[block_layers[0]][0].shape)
            print(f"[DDPM] {n_chunks} chunks (size={chunk_size} overlap={overlap} "
                  f"batch={group}) blocks={block_layers} feat={feat0}")
            self._printed_chunk_info = True

        # ==== Concatenate chunks separately for each block ====
        # Each block may have a different downsample factor; smart_concatenate auto-detects it.
        result = {}
        for bl in block_layers:
            feat = self.smart_concatenate_chunks_4d(
                chunk_features_dict[bl], chunk_positions, overlap, frames
            )
            if self.interpolate_to_original and feat.size(3) != frames:
                feat = F.interpolate(feat, size=(feat.size(2), frames), mode='bilinear', align_corners=False)
            result[bl] = feat

        return result

    def forward(self, x, chunk_size=None, overlap=None, block_layers=None):
        """
        Args:
            x: [bs, ch, freq, time] = [bs, 1, 128, 626]
            chunk_size / overlap / block_layers: None 時使用 __init__ 讀進來的值

        Returns:
            dict: {block_idx: tensor [bs, channels, freq, downsampled_frames]}
        """
        if block_layers is None:
            block_layers = self.block_layers
        chunk_size = chunk_size if chunk_size is not None else self.chunk_size
        overlap = overlap if overlap is not None else self.overlap
        return self.overlapped_unet_processing(
            x, chunk_size=chunk_size, overlap=overlap, block_layers=block_layers
        )


if __name__ == "__main__":
    # 最小自我檢查：_resolve_t 的 train/eval × random/fixed 分支（純函式，不需建 UNet）
    assert _resolve_t(1000, True,  'random', None) == 'random'   # train 隨機（原行為）
    assert _resolve_t(1000, True,  100,      None) == 100        # train 固定
    assert _resolve_t(1000, False, 100,      None) == 100        # eval 沿用 train 固定
    assert _resolve_t(1000, False, 'random', None) == 'random'   # eval 無覆蓋 → 沿用隨機
    assert _resolve_t(1000, False, 'random', 50)   == 50         # eval 覆蓋成固定（train 仍隨機）
    assert _resolve_t(1000, False, 'random', 0)    == 0          # t=0 合法
    for bad in (1000, -1, 5000):                                 # 越界要爆
        try:
            _resolve_t(1000, False, 'random', bad); assert False, f"{bad} 應該報錯"
        except ValueError:
            pass
    print("✅ _resolve_t self-check passed")

    # render_summary_box：對齊寬度依最長 key 動態算、section 分隔行不能被誤判成 kv 行
    box = render_summary_box("Test", [("a", 1), ("longer_key", 2), ("Section",), ("b", 3)])
    box_lines = box.strip("\n").split("\n")
    assert box_lines[0] == box_lines[-1] == "═" * 62          # 上下框線對齊
    assert "  ── Section ──" in box_lines                       # section 行有印出來
    kv_lines = [l for l in box_lines if l.strip().startswith(("a ", "longer_key"))]
    colon_cols = {l.index(":") for l in kv_lines}
    assert len(colon_cols) == 1                                 # 對齊：冒號都在同一欄
    print("✅ render_summary_box self-check passed")
