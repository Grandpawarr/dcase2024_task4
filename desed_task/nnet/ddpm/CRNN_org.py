import os
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from ..RNN import BidirectionalGRU
from .factory import build_ddpm_feature, build_sed_head
from .base_ddpm import render_summary_box
from .multi_branch_mel import build_multi_branch_mel
from .branch_fusion import BranchFusion


# Paths derived from this file's location (recipe_root/confs/ddpm.yaml)
_RECIPE_ROOT = Path(__file__).resolve().parents[3]
ddpm_config_path = str(_RECIPE_ROOT / "confs" / "ddpm.yaml")

# Feature-width constants — 必須跨 SEDHead / BranchFusion / RNN 輸入維度保持一致
SED_FEAT_DIM = 128      # SEDHead out_feats == BranchFusion channels == RNN 輸入寬度
TARGET_FRAMES = 156     # 下游 SED 的時間幀數

def load_config(file_name):
    """Load configuration from a YAML file."""
    if not os.path.exists(file_name):
        raise FileNotFoundError(
            f"Config file {file_name} not found. Please provide a valid YAML config."
        )
    with open(file_name, "r") as file:
        return yaml.safe_load(file)


class CRNN(nn.Module):
    def __init__(
        self,
        n_in_channel=1,
        nclass=10,
        attention=True,
        activation="glu",
        dropout=0.5,
        train_cnn=True,
        rnn_type="BGRU",
        n_RNN_cell=128,
        n_layers_RNN=2,
        dropout_recurrent=0,
        cnn_integration=False,
        freeze_bn=False,
        use_embeddings=False,
        embedding_size=527,
        embedding_type="global",
        frame_emb_enc_dim=512,
        aggregation_type="global",
        specaugm_t_p=0.2,
        specaugm_t_l=5,
        specaugm_f_p=0.2,
        specaugm_f_l=10,
        dropstep_recurrent=0.0,
        dropstep_recurrent_len=5,
        feats_sample_rate=16000,
        feats_f_min=0,
        feats_f_max=8000,
        **kwargs,
    ):
        super(CRNN, self).__init__()

        self.n_in_channel = n_in_channel
        self.attention = attention
        self.cnn_integration = cnn_integration
        self.freeze_bn = freeze_bn
        self.use_embeddings = use_embeddings
        self.embedding_type = embedding_type
        self.aggregation_type = aggregation_type
        self.nclass = nclass
        self.dropstep_recurrent = dropstep_recurrent
        self.dropstep_recurrent_len = dropstep_recurrent_len
        self.specaugm_t_p = specaugm_t_p
        self.specaugm_t_l = specaugm_t_l
        self.specaugm_f_p = specaugm_f_p
        self.specaugm_f_l = specaugm_f_l

        # === CNN ===
        # 本架構的前端是凍結 DDPM + SEDHead，forward() 從不呼叫 CNN。
        # 舊版仍建了一顆完整 CNN（612,688 參數 ≈ 總量 12.4%）只為了讀 nb_filters[-1]，
        # 那些參數拿不到梯度、永遠停在初始值，還白佔 optimizer 狀態 → 移除。
        # ponytail: 直接從 config 讀寬度即可；真要用回 CNN 前端再把它建回來。
        self.train_cnn = train_cnn
        nb_filters = kwargs.get("nb_filters", [16, 32, 64, 128, 128, 128, 128])

        # === RNN ===
        if rnn_type == "BGRU":
            nb_in = nb_filters[-1]
            if self.cnn_integration:
                nb_in = nb_in * n_in_channel
            self.rnn = BidirectionalGRU(
                n_in=nb_in,
                n_hidden=n_RNN_cell,
                dropout=dropout_recurrent,
                num_layers=n_layers_RNN,
            )
        else:
            raise NotImplementedError("Only BGRU supported for CRNN for now")

        self.dropout = nn.Dropout(dropout)

        # === Dense layers ===
        if isinstance(self.nclass, (tuple, list)) and len(self.nclass) > 1:
            self.dense = torch.nn.ModuleList([])
            self.sigmoid = nn.Sigmoid()
            self.softmax = nn.Softmax(dim=-1)
            self.dense_softmax = torch.nn.ModuleList([])
            for current_classes in self.nclass:
                self.dense.append(nn.Linear(n_RNN_cell * 2, current_classes))
                if self.attention:
                    self.dense_softmax.append(nn.Linear(n_RNN_cell * 2, current_classes))
        else:
            if isinstance(self.nclass, (tuple, list)):
                self.nclass = self.nclass[0]
            self.dense = nn.Linear(n_RNN_cell * 2, self.nclass)
            self.sigmoid = nn.Sigmoid()
            if self.attention:
                self.dense_softmax = nn.Linear(n_RNN_cell * 2, self.nclass)
                self.softmax = nn.Softmax(dim=-1)

        # === Embeddings (BEATS) ===
        if self.use_embeddings:
            if self.aggregation_type == "frame":
                self.frame_embs_encoder = nn.GRU(
                    batch_first=True,
                    input_size=embedding_size,
                    hidden_size=512,
                    bidirectional=True,
                )
                self.shrink_emb = torch.nn.Sequential(
                    torch.nn.Linear(2 * frame_emb_enc_dim, nb_in),
                    torch.nn.LayerNorm(nb_in),
                )
                self.cat_tf = torch.nn.Linear(2 * nb_in, nb_in)
            elif self.aggregation_type == "global":
                self.shrink_emb = torch.nn.Sequential(
                    torch.nn.Linear(embedding_size, nb_in), 
                    torch.nn.LayerNorm(nb_in)
                )
                self.cat_tf = torch.nn.Linear(2 * nb_in, nb_in)
            elif self.aggregation_type == "interpolate":
                self.cat_tf = torch.nn.Linear(nb_in + embedding_size, nb_in)
            elif self.aggregation_type == "pool1d":
                self.cat_tf = torch.nn.Linear(nb_in + embedding_size, nb_in)
            else:
                self.cat_tf = torch.nn.Linear(2 * nb_in, nb_in)

        # === DDPM (Frozen) ===
        ddpm_config = load_config(ddpm_config_path)
        self.feature = build_ddpm_feature(ddpm_config)
        self.block_layers = self.feature.block_layers  # e.g. [0, 1, 2, 3]

        # 非 staged 模式：CRNN 把 DDPM 當凍結特徵抽取器，防禦性再凍結一次。
        # staged 模式下絕不能無條件凍結——那會蓋掉 stages 設定，讓微調變成 no-op。
        if not getattr(self.feature, "use_staged_training", False):
            for param in self.feature.parameters():
                param.requires_grad = False

        # === SED head：單分支建 self.SEDHead；多分支建 branch_heads + fusion（二擇一）===
        sed_head_name = ddpm_config.get("sed_head", "projection")
        # patchify head 的旋鈕（freq_patches / time_patch）；其他 head 收下但忽略
        head_kwargs = ddpm_config.get("patchify", None) or {}
        branch_configs = ddpm_config.get("branch_configs", None)
        self.branch_configs = branch_configs

        # UNet 頻率軸總降採樣倍率：2^(len(dim_mults)-1)，dim_mults=[1,2,4] → 4
        freq_ds = 2 ** (len(ddpm_config["params"]["dim_mults"]) - 1)

        if branch_configs is None:
            # 單分支：一顆 head 吃 DDPM 抽出的 block features
            self.SEDHead = build_sed_head(
                sed_head_name,
                n_blocks=len(self.block_layers),
                **head_kwargs,
            )
        else:
            # 多分支：每個 branch 一顆 head，最後 weighted_sum 融合
            self.mb_mel = build_multi_branch_mel(
                branch_configs,
                sample_rate=feats_sample_rate,
                f_min=feats_f_min,
                f_max=feats_f_max,
            )
            n_branches = self.mb_mel.n_branches
            self.branch_heads = nn.ModuleList([
                build_sed_head(
                    sed_head_name,
                    in_channels=SED_FEAT_DIM,
                    freq_bins=cfg["n_mels"] // freq_ds,
                    out_feats=SED_FEAT_DIM,
                    target_frames=TARGET_FRAMES,
                    n_blocks=len(self.block_layers),
                    **head_kwargs,
                )
                for cfg in self.mb_mel.configs
            ])
            self.branch_fusion = BranchFusion(
                n_branches=n_branches,
                channels=SED_FEAT_DIM,
                mode="weighted_sum",
            )

        # 統一印一次完整設定摘要：DDPM(來自 self.feature) + SED head/前端
        # student/teacher 各建一次 CRNN（config 相同），故只印一次
        if not getattr(CRNN, "_summary_printed", False):
            CRNN._summary_printed = True
            items = list(getattr(self.feature, "ddpm_summary_items", []))
            items.append(("SED Head & Front-End",))
            items.append(("sed_head", sed_head_name
                          + (f"  (freq_patches={head_kwargs.get('freq_patches', 4)}, "
                             f"time_patch={head_kwargs.get('time_patch', 1)})"
                             if sed_head_name == "patchify" else "")))
            if branch_configs is None:
                items.append(("mode", "single-branch (log-mel input)"))
                items.append(("block_layers", self.block_layers))
            else:
                items.append(("mode", f"multi-branch ({self.mb_mel.n_branches} branches), fusion=weighted_sum"))
                items.append(("Multi-branch Mel",))
                for i, cfg in enumerate(self.mb_mel.configs):
                    items.append((f"branch {i}", f"n_fft={cfg['n_fft']:>5}  hop={cfg['hop_length']:>4}  n_mels={cfg['n_mels']}"))
            print(render_summary_box("DDPM Feature Extractor — Config Summary", items))

    def _get_logits_one_head(self, x, pad_mask, dense, dense_softmax, classes_mask=None):
        strong = dense(x)  # logits；sigmoid 移到 loss(BCEWithLogitsLoss)/decode 端做（autocast-safe）
        if classes_mask is not None:
            classes_mask = ~classes_mask[:, None].expand_as(strong)
        if self.attention in [True, "legacy"]:
            sof = dense_softmax(x)
            if not pad_mask is None:
                sof = sof.masked_fill(pad_mask.transpose(1, 2), -1e30)
            if classes_mask is not None:
                sof = sof.masked_fill(classes_mask, -1e30)
            sof = self.softmax(sof)
            sof = torch.clamp(sof, min=1e-7, max=1)
            weak = (strong * sof).sum(1) / sof.sum(1) # which frame is more import
        else:
            weak = strong.mean(1)

        if classes_mask is not None:
            # logits 空間：填大負值，decode 端 sigmoid 後 → ~0（等同原本機率填 0.0 的語意）
            strong = strong.masked_fill(classes_mask, -1e30)
            weak = weak.masked_fill(classes_mask[:, 0], -1e30)

        return strong.transpose(1, 2), weak

    def _get_logits(self, x, pad_mask, classes_mask=None):
        out_strong = []
        out_weak = []
        if isinstance(self.nclass, (tuple, list)):
            for indx, c_classes in enumerate(self.nclass):
                dense_softmax = (
                    self.dense_softmax[indx] if hasattr(self, "dense_softmax") else None
                )
                c_strong, c_weak = self._get_logits_one_head(
                    x, pad_mask, self.dense[indx], dense_softmax, classes_mask
                )
                out_strong.append(c_strong)
                out_weak.append(c_weak)
            return torch.cat(out_strong, 1), torch.cat(out_weak, 1)
        else:
            dense_softmax = (
                self.dense_softmax if hasattr(self, "dense_softmax") else None
            )
            return self._get_logits_one_head(
                x, pad_mask, self.dense, dense_softmax, classes_mask
            )

    def forward(self, x=None, pad_mask=None, embeddings=None, classes_mask=None, audio=None):
        # === Multi-branch path ===
        if audio is not None and self.branch_configs is not None:
            # mb_mel: audio → list of [bs, 1, n_mels_i, T_i]  (log + InstanceNorm done)
            branch_mels = self.mb_mel(audio)

            branch_outs = []
            for x_b, head in zip(branch_mels, self.branch_heads):
                feats = self.feature(x_b)                            # dict {block_idx: tensor}
                x_b = head([feats[k] for k in self.block_layers])   # SEDHead → [bs, 128, 156]
                branch_outs.append(x_b)

            # weighted_sum fusion → [bs, 128, 156]
            x = self.branch_fusion(branch_outs)
            x = x.permute(0, 2, 1)  # [bs, 156, 128]

        else:
            # === Single-branch path (original, unchanged) ===
            # input x: [bs, freqs, frames] = [bs, 128, 626]
            x = x.unsqueeze(1)  # [bs, 1, 128, 626]

            # === DDPM feature extraction ===
            features = self.feature(x)

            # === SED head ===
            x = self.SEDHead([features[k] for k in self.block_layers])  # [bs, 128, 156]
            x = x.permute(0, 2, 1)  # [bs, 128, 156] -> [bs, 156, 128]

        # === Fusion with BEATs ===
        if self.use_embeddings:
            if self.aggregation_type == "global":
                x = self.cat_tf(
                    torch.cat(
                        (
                            x,
                            self.shrink_emb(embeddings).unsqueeze(1).repeat(1, x.shape[1], 1),
                        ),
                        -1,
                    )
                )
            elif self.aggregation_type == "frame":
                last, _ = self.frame_embs_encoder(embeddings.transpose(1, 2))
                embeddings = last[:, -1]
                reshape_emb = self.shrink_emb(embeddings).unsqueeze(1).repeat(1, x.shape[1], 1)
            elif self.aggregation_type == "interpolate":
                output_shape = (embeddings.shape[1], x.shape[1])
                reshape_emb = (
                    torch.nn.functional.interpolate(
                        embeddings.unsqueeze(1), size=output_shape, mode="nearest-exact"
                    )
                    .squeeze(1)
                    .transpose(1, 2)
                )
            elif self.aggregation_type == "pool1d":
                reshape_emb = torch.nn.functional.adaptive_avg_pool1d(
                    embeddings, x.shape[1]
                ).transpose(1, 2)
            else:
                raise NotImplementedError

            if self.dropstep_recurrent and self.training:
                dropstep = torchaudio.transforms.TimeMasking(
                    self.dropstep_recurrent_len, True, self.dropstep_recurrent
                )
                x = dropstep(x.transpose(1, -1)).transpose(1, -1)
                reshape_emb = dropstep(reshape_emb.transpose(1, -1)).transpose(1, -1)
            
            x = self.cat_tf(self.dropout(torch.cat((x, reshape_emb), -1)))
        else:
            if self.dropstep_recurrent and self.training:
                dropstep = torchaudio.transforms.TimeMasking(
                    self.dropstep_recurrent_len, True, self.dropstep_recurrent
                )
                x = dropstep(x.transpose(1, 2)).transpose(1, 2)
                x = self.dropout(x)

        # === RNN ===
        x = self.rnn(x)  # [bs, 156, 256]
        x = self.dropout(x)
        
        
        return self._get_logits(x, pad_mask, classes_mask)

    def train(self, mode=True):
        """
        Override default train() to freeze BatchNorm when freeze_bn=True.
        回傳 self 以符合 nn.Module 慣用法（避免 `x = model.eval()` 變成 None）。
        """
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    m.weight.requires_grad_(False)
                    m.bias.requires_grad_(False)
        return self