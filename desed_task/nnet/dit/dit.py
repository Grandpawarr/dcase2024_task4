"""以預訓練 DiT 為 SED 模型抽取整段或切片的聲音特徵。"""

import sys

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

# DiT 骨幹和 diffusion schedule 來自獨立的預訓練專案。
sys.path.append("/home/mit/Documents/tony/mit/diffusion/DiT")
from models import DiT, get_2d_sincos_pos_embed_from_grid
from diffusion import create_diffusion

from ..ddpm.base_ddpm import _eval_noise, _resolve_t, _sigma_to_t


# confs/dit.yaml 的 params 同時包含骨幹和特徵抽取設定。
_DIT_ARCH_KEYS = {
    "input_size", "patch_size", "in_channels", "hidden_size", "depth",
    "num_heads", "mlp_ratio", "class_dropout_prob", "num_classes", "learn_sigma",
}


class LitDiT(pl.LightningModule):
    """對 log-mel 加噪後抽取 transformer block 的輸出，供 CRNN 使用。"""

    def __init__(
        self,
        config=None,
        freeze_params=False,
        finetune_layers=None,
        ckpt_path="/home/mit/Documents/tony/mit/dcase/DESED2024_task4/recipes/dcase2024_task4_baseline_tony/desed_task/nnet/dit/dit.ckpt",
        timesteps=1000,
        lr=1e-3,
    ):
        """freeze_params=True 時凍結全部骨幹參數。

        freeze_params=False 時由 finetune_layers 決定範圍。
        None 表示訓練全部，0 表示凍結全部，正整數表示訓練最後幾個 block。
        """
        super().__init__()
        self.save_hyperparameters()

        p = config["params"]

        # input_size 記錄預訓練尺寸，整段模式另建較寬的推論網格。
        self.whole_clip = p.get("whole_clip", False)
        self.clip_frames = p.get("clip_frames", 626)
        self.chunk_size = p.get("chunk_size", 256)
        self.overlap = p.get("overlap", 128)
        ph, pw = p["patch_size"]
        n_mels = p["input_size"][0]
        self.w_train = p["input_size"][1] // pw

        arch = dict(p)
        if self.whole_clip:
            # Patch embedding 會把輸入補齊到時間 patch 寬度的倍數。
            self.w_infer = (self.clip_frames + pw - 1) // pw
            arch["input_size"] = [n_mels, self.w_infer * pw]
        else:
            self.w_infer = self.w_train

        self.model = DiT(**{k: v for k, v in arch.items() if k in _DIT_ARCH_KEYS})
        self.diffusion = create_diffusion(str(timesteps))
        self.lr = lr

        # DiT 和 DDPM 的 schedule 不同，比較同一噪聲強度時以 sigma 對齊。
        self.feature_sigma = p.get("feature_sigma")
        self.feature_t = p.get("feature_t", "random")
        self.feature_t_eval = p.get("feature_t_eval")
        self.eval_noise_seed = p.get("eval_noise_seed", 1234)

        self.token_layout = p.get("token_layout", "raw")
        if self.token_layout not in ("raw", "time_major", "freq_mean"):
            raise ValueError(
                f"token_layout 必須是 raw / time_major / freq_mean，收到 {self.token_layout!r}"
            )

        n_blocks = len(self.model.blocks)
        self.feature_block = p.get("feature_block", -1) % n_blocks
        # hook 寫入當前 block，讓 deepcopy 後的 teacher 和 student 各自保存特徵。
        self.model.blocks[self.feature_block].register_forward_hook(
            lambda block, _inputs, output: setattr(block, "_captured_feat", output)
        )

        self.freeze_params = freeze_params
        self.finetune_layers = finetune_layers

        if ckpt_path is not None:
            self._load_checkpoint(ckpt_path)

        # 整段模式在載入權重後，為新的時間網格重建位置編碼。
        if self.w_infer != self.w_train:
            n_freq = n_mels // ph
            self.model.pos_embed.data.copy_(
                self._scaled_pos_embed(n_freq, self.w_infer, p["hidden_size"])
            )

        self._setup_training_strategy()
        self.dit_summary_items = self._build_summary_items(config)

    # ---- 特徵抽取與切片拼接 ----

    def overlapped_dit_processing(self, x, chunk_size=256, overlap=64):
        """從 [batch, channel, mel bins, frames] 抽取整段或切片的 DiT 特徵。

        forward 先處理每片的 token 排列。切片模式隨後才做重疊加權，
        raw 和 time_major 共用拼接規則。整段模式直接回傳 forward 的結果。
        """
        if x is None:
            raise ValueError("Input x cannot be None")

        batch_size, _, mel_bins, frames = x.shape
        timesteps = self._sample_timesteps(batch_size, x.device)

        if self.whole_clip:
            if frames != self.clip_frames:
                raise RuntimeError(
                    f"whole_clip 模式的 pos_embed 是為 {self.clip_frames} 幀生成的，"
                    f"但收到 {frames} 幀。改 audio_max_len / hop_length 時要同步改 "
                    f"confs/dit.yaml 的 clip_frames。"
                )
            noise = None if self.training else _eval_noise(x, self.eval_noise_seed)
            return self(x, timesteps, noise=noise)

        stride = chunk_size - overlap
        if self.token_layout == "time_major":
            # 每個時間 patch 的 token 數須等於它涵蓋的 mel 幀數，才能沿用 mel 索引拼接。
            patch_freq, patch_time = self.model.patch_size
            freq_patches = (mel_bins + patch_freq - 1) // patch_freq
            if (
                freq_patches != patch_time
                or chunk_size % patch_time
                or stride % patch_time
                or not 0 <= overlap < chunk_size
            ):
                raise ValueError(
                    "time_major 切片拼接要求頻率 patch 數等於時間 patch 寬度，"
                    "且 chunk_size 和 stride 為時間 patch 寬度的倍數，0 <= overlap < chunk_size"
                )

        chunks = []
        positions = []
        for index, offset in enumerate(range(0, frames, stride)):
            # 尾片靠右擷取，讓 DiT 盡可能收到完整的 chunk_size 幀。
            end = min(offset + chunk_size, frames)
            start = max(0, end - chunk_size)
            chunk = x[:, :, :, start:end]

            # 訓練使用隨機噪聲，評估對每片使用可重現的 seed。
            noise = None if self.training else _eval_noise(chunk, self.eval_noise_seed + index)
            features = self(chunk, timesteps, noise=noise)
            if torch.isnan(features).any() or torch.isinf(features).any():
                print(f"WARNING: NaN in chunk {index}, fixing...")
                features = torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
                features = torch.clamp(features, min=-10.0, max=10.0)

            chunks.append(features)
            positions.append((start, end))
            if offset + chunk_size > frames:
                break

        # shortcut: time_major 的靠右尾片可能偏離 patch 網格，需要精準對齊時改用 patch 網格拼接。
        return self.smart_concatenate_chunks(chunks, positions, overlap, frames)

    def forward(self, batch, t, noise=None):
        """對整段輸入或單一 chunk 加噪，抽取指定 block 的特徵。"""
        noisy_input = self.diffusion.q_sample(batch, t, noise=noise)
        if not any(param.requires_grad for param in self.model.parameters()):
            with torch.no_grad():
                self.model(noisy_input, t)
        else:
            self.model(noisy_input, t)

        tokens = self.model.blocks[self.feature_block]._captured_feat
        if self.token_layout == "raw":
            return tokens
        return self._tokens_to_time(tokens, noisy_input.shape)

    def _tokens_to_time(self, emb, chunk_shape):
        """將頻率優先的 DiT token 轉為下游使用的時間排列。

        原始索引是 freq_idx * time_patches + time_idx。
        time_major 把同一時間位置的頻帶排在一起，維持原本的 token 數量。
        freq_mean 每個時間 patch 取一個頻帶平均向量，再線性插值到 mel 幀數。
        """
        batch_size, token_count, hidden = emb.shape
        _, _, mel_bins, frames = chunk_shape
        patch_freq, patch_time = self.model.patch_size
        freq_patches = (mel_bins + patch_freq - 1) // patch_freq
        time_patches = (frames + patch_time - 1) // patch_time

        if freq_patches * time_patches != token_count:
            raise RuntimeError(
                f"patch 網格 {freq_patches}x{time_patches} 對不上 token 數 {token_count}"
                f"（輸入 {mel_bins}x{frames}, patch {patch_freq}x{patch_time}）"
            )

        grid = emb.view(batch_size, freq_patches, time_patches, hidden)
        if self.token_layout == "time_major":
            return grid.permute(0, 2, 1, 3).flatten(1, 2)  # [batch, time * freq, hidden]

        # 片內時間插值沿著 patch 時間軸，片間融合則由 smart_concatenate_chunks 處理。
        time_features = grid.mean(dim=1).transpose(1, 2)
        return F.interpolate(
            time_features, size=frames, mode="linear", align_corners=False
        ).transpose(1, 2)

    def smart_concatenate_chunks(self, chunks, positions, overlap, original_frames):
        """依各片在原始 mel 軸上的位置拼接特徵，重疊處做線性加權。

        chunks 的形狀是 [batch, 序列位置, hidden]，positions 的 (start, end)
        使用原始 mel 幀索引，end 不含在內。保留 overlap 參數供既有呼叫端使用。
        實際重疊長度由 positions 計算。例如 626 幀以 256/128 切片時，
        最後一片從 370 開始，和前一片重疊 142 幀。
        """
        if len(chunks) == 1:
            return chunks[0][:, :original_frames, :]

        batch_size, _, hidden = chunks[0].shape
        result = chunks[0].new_zeros((batch_size, original_frames, hidden))
        prev_end = 0

        for chunk, (start, end) in zip(chunks, positions):
            end = min(end, original_frames)
            available = min(chunk.size(1), end - start)
            if available <= 0:
                continue

            overlap_size = max(0, min(prev_end, end) - start)
            if overlap_size:
                # 重疊 N 個位置時，後一片的權重從 1/(N+1) 升到 N/(N+1)。
                weights_new = torch.linspace(
                    1.0 / (overlap_size + 1),
                    overlap_size / (overlap_size + 1),
                    overlap_size,
                    device=chunk.device,
                    dtype=chunk.dtype,
                ).view(1, -1, 1)
                overlap_end = start + overlap_size
                previous = result[:, start:overlap_end, :]
                incoming = chunk[:, :overlap_size, :]
                result[:, start:overlap_end, :] = (
                    previous * (1.0 - weights_new) + incoming * weights_new
                )

            # 複製後一片剩餘的資料，再記下終點供下一片計算重疊。
            if available > overlap_size:
                copy_start = start + overlap_size
                result[:, copy_start : start + available, :] = chunk[:, overlap_size:available, :]
            prev_end = start + max(overlap_size, available)

        if torch.isnan(result).any() or torch.isinf(result).any():
            print("⚠️ WARNING: NaN/Inf detected in result!")
            result = torch.nan_to_num(result, nan=0.0, posinf=1.0, neginf=0.0)

        return result

    def _sample_timesteps(self, bs, device):
        """優先把 feature_sigma 轉成 timestep，再由各模式的設定決定固定或隨機值。"""
        if self.feature_sigma is not None:
            t = _sigma_to_t(self.diffusion.sqrt_one_minus_alphas_cumprod, self.feature_sigma)
        else:
            t = _resolve_t(
                self.diffusion.num_timesteps, self.training,
                self.feature_t, self.feature_t_eval,
            )
        if t == "random":
            return torch.randint(0, self.diffusion.num_timesteps, (bs,), device=device)
        return torch.full((bs,), t, dtype=torch.long, device=device)

    # ---- 權重載入與分階段訓練 ----

    def _load_checkpoint(self, ckpt_path: str):
        """去掉外層模型的鍵名前綴，再載入形狀相符的權重。"""
        print(f"Loading checkpoint from {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)

        # 尺寸相符的 final_layer 也載入，方便檢查骨幹的去噪誤差。
        own = self.model.state_dict()
        cleaned_state_dict, skipped = {}, []
        for key, value in state_dict.items():
            clean_key = key
            for prefix in ("model.", "module.", "backbone."):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
                    break
            if clean_key in own and own[clean_key].shape != value.shape:
                skipped.append((clean_key, tuple(value.shape), tuple(own[clean_key].shape)))
                continue
            cleaned_state_dict[clean_key] = value

        missing_keys, unexpected_keys = self.model.load_state_dict(
            cleaned_state_dict, strict=False
        )

        print(f"✅ Loaded {len(cleaned_state_dict) - len(unexpected_keys)}/{len(state_dict)} parameters")
        for k, ck, mine in skipped:
            why = ("whole_clip 會重新生成，見 _scaled_pos_embed" if k == "pos_embed"
                   else "config 跟 ckpt 不一致")
            print(f"⚠️ Skipped {k}: ckpt {ck} vs model {mine}（{why}）")
        if missing_keys:
            print(f"⚠️ Checkpoint missing {len(missing_keys)} model keys")

    def _scaled_pos_embed(self, h, w, hidden):
        """為較寬的網格產生 2D sincos 位置編碼。

        把時間座標縮放到預訓練的 0..w_train-1 範圍，頻率座標沿用原網格。
        """
        scale = (self.w_train - 1) / (w - 1) if w > 1 else 1.0
        gh = np.arange(h, dtype=np.float32)
        gw = np.arange(w, dtype=np.float32) * scale
        grid = np.stack(np.meshgrid(gw, gh, indexing="xy")).reshape([2, 1, h, w])
        pe = get_2d_sincos_pos_embed_from_grid(hidden, grid)
        return torch.from_numpy(pe).float().unsqueeze(0)

    def _setup_training_strategy(self):
        """依設定凍結骨幹、訓練全部或解凍最後幾個 block。"""
        if self.freeze_params is True:
            self.model.requires_grad_(False)
            self.model.eval()
            print("✅ DiT: Fully frozen")
        elif self.freeze_params is False:
            if self.finetune_layers is None:
                self.model.requires_grad_(True)
                print("✅ DiT: Fully trainable")
            elif self.finetune_layers == 0:
                self.model.requires_grad_(False)
                print("✅ DiT: Fully frozen (finetune_layers=0)")
            else:
                self._finetune_last_n_blocks(self.finetune_layers)

    def _finetune_last_n_blocks(self, n_blocks: int):
        """只解凍最後 n_blocks 個 transformer block。"""
        self.model.requires_grad_(False)
        if not hasattr(self.model, "blocks"):
            print("⚠️ Warning: DiT model doesn't have 'blocks' attribute")
            print("   Finetuning all parameters instead")
            self.model.requires_grad_(True)
            return

        total_blocks = len(self.model.blocks)
        freeze_until = max(0, total_blocks - n_blocks)
        trainable_params = 0
        for index, block in enumerate(self.model.blocks):
            if index >= freeze_until:
                block.requires_grad_(True)
                trainable_params += sum(param.numel() for param in block.parameters())

        print(f"DiT: Finetuning last {n_blocks} blocks (blocks {freeze_until}-{total_blocks - 1})")
        print(f"Trainable parameters: {trainable_params:,}")

    def unfreeze_layers(self, n_layers=None):
        """供分階段訓練切換凍結範圍。None 或 'all' 表示全部解凍。"""
        if n_layers == "all":
            n_layers = None
        self.finetune_layers = n_layers
        self.freeze_params = bool(n_layers == 0)
        self._setup_training_strategy()

    def get_trainable_params(self):
        """回傳可訓練的骨幹參數。"""
        return [p for p in self.model.parameters() if p.requires_grad]

    def get_num_trainable_params(self):
        return sum(param.numel() for param in self.get_trainable_params())

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    # ---- 啟動摘要 ----

    def _build_summary_items(self, config):
        """組出 CRNN 啟動時印出的 DiT 設定摘要。"""
        p = config["params"]
        ckpt = config.get("ckpt_path", None)
        ph, pw = p["patch_size"]
        n_mels = p["input_size"][0]
        freq_patches = (n_mels + ph - 1) // ph
        hop_ms = 16  # hop 256 / 16 kHz
        token_layout_desc = {
            "raw": "依頻帶優先順序輸出全部 token",
            "time_major": "依時間優先順序輸出全部 token",
            "freq_mean": "沿頻率平均後沿時間插值",
        }
        return [
            ("ckpt_path", ckpt if ckpt else "(none → random init)"),
            ("DiT 骨幹",),
            ("hidden / depth / heads", f"{p['hidden_size']} / {p['depth']} / {p['num_heads']}"),
            ("patch_size (freq,time)", f"{[ph, pw]}  → 每 token ≈ {pw * hop_ms} ms"),
            ("patch 網格", f"{freq_patches} 頻率 × {self.w_infer} 時間 = {freq_patches * self.w_infer} tokens"),
            ("learn_sigma", p.get("learn_sigma", True)),
            ("Diffusion",),
            ("beta_schedule", "linear (create_diffusion 預設；dit.ckpt 就是 linear 訓練的)"),
            ("feature_t (train)", self.feature_t),
            ("feature_t_eval", self.feature_t_eval if self.feature_t_eval is not None else "(follow train)"),
            ("feature_sigma", self._sigma_summary()),
            ("eval noise", f"固定 seed={self.eval_noise_seed}（train 隨機）"),
            ("Chunk / Feature",),
            ("切割模式", f"整段 {self.clip_frames} 幀一次過（不切、不拼接）"
                       if self.whole_clip else
                       f"切 chunk：size {self.chunk_size} / overlap {self.overlap}"),
            ("patch 時間網格", f"預訓練 {self.w_train} → 推論 {self.w_infer}"
                            + (f"（pos_embed 座標 ×{(self.w_train-1)/(self.w_infer-1):.4f}）"
                               if self.w_infer != self.w_train else "（相同，pos_embed 原樣）")),
            ("feature_block", f"{self.feature_block}  (共 {len(self.model.blocks)} 層, -1=最後一層)"),
            ("token 取法", f"{self.token_layout}  — {token_layout_desc[self.token_layout]}"),
            ("Training",),
            ("freeze_params", self.freeze_params),
            ("finetune_layers", self.finetune_layers if self.finetune_layers is not None else "(follow freeze_params)"),
            ("trainable params", f"{self.get_num_trainable_params():,}"),
        ]

    def _sigma_summary(self):
        """摘要框用：feature_sigma 有設時一併顯示它換算出來的 t。"""
        if self.feature_sigma is None:
            return "(none → 用 feature_t)"
        t = _sigma_to_t(self.diffusion.sqrt_one_minus_alphas_cumprod, self.feature_sigma)
        return f"{self.feature_sigma}  → t={t}（蓋過 feature_t）"
