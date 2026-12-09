import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import yaml

from ..CNN import CNN
from ..RNN import BidirectionalGRU
from .base_ddpm import render_summary_box
from .branch_fusion import BranchFusion
from .factory import build_ddpm_feature, build_sed_head
from .multi_branch_mel import build_multi_branch_mel


_RECIPE_ROOT = Path(__file__).resolve().parents[3]
ddpm_config_path = str(_RECIPE_ROOT / "confs" / "ddpm.yaml")

SED_FEAT_DIM = 128
TARGET_FRAMES = 156


def load_config(file_name):
    """Load configuration from a YAML file."""
    if not os.path.exists(file_name):
        raise FileNotFoundError(
            f"Config file {file_name} not found. Please provide a valid YAML config."
        )
    with open(file_name, encoding="utf-8") as file:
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
        super().__init__()

        self.n_in_channel = n_in_channel
        self.attention = attention
        self.cnn_integration = cnn_integration
        self.freeze_bn = freeze_bn
        self.train_cnn = train_cnn
        self.use_embeddings = use_embeddings
        self.embedding_size = embedding_size
        self.embedding_type = embedding_type
        self.aggregation_type = aggregation_type
        self.nclass = nclass
        self.dropstep_recurrent = dropstep_recurrent
        self.dropstep_recurrent_len = dropstep_recurrent_len
        self.specaugm_t_p = specaugm_t_p
        self.specaugm_t_l = specaugm_t_l
        self.specaugm_f_p = specaugm_f_p
        self.specaugm_f_l = specaugm_f_l

        ddpm_config = load_config(ddpm_config_path)
        self.use_cnn = ddpm_config.get("use_cnn", False)
        fusion_width = SED_FEAT_DIM

        # CNN 分支由 ddpm.yaml 開關，輸出寬度取 CNN 最後一層的通道數。
        self.cnn = None
        if self.use_cnn:
            cnn_channels = 1 if cnn_integration else n_in_channel
            if cnn_channels != 1:
                raise ValueError("The DDPM CNN branch expects a single mel channel.")
            self.cnn = CNN(
                n_in_channel=cnn_channels,
                activation=activation,
                conv_dropout=dropout,
                **kwargs,
            )
            if not train_cnn:
                self.cnn.requires_grad_(False)
            fusion_width += self.cnn.nb_filters[-1]

        # BEATs 分支的寬度取決於聚合方式。
        if self.use_embeddings:
            if self.aggregation_type == "frame":
                self.frame_embs_encoder = nn.GRU(
                    batch_first=True,
                    input_size=embedding_size,
                    hidden_size=frame_emb_enc_dim,
                    bidirectional=True,
                )
                self.shrink_emb = nn.Sequential(
                    nn.Linear(2 * frame_emb_enc_dim, SED_FEAT_DIM),
                    nn.LayerNorm(SED_FEAT_DIM),
                )
                fusion_width += SED_FEAT_DIM
            elif self.aggregation_type == "global":
                self.shrink_emb = nn.Sequential(
                    nn.Linear(embedding_size, SED_FEAT_DIM),
                    nn.LayerNorm(SED_FEAT_DIM),
                )
                fusion_width += SED_FEAT_DIM
            elif self.aggregation_type in ("interpolate", "pool1d"):
                fusion_width += embedding_size
            else:
                raise ValueError(f"Unsupported BEATs aggregation: {aggregation_type!r}")

        self.cat_tf = (
            nn.Linear(fusion_width, SED_FEAT_DIM)
            if self.use_cnn or self.use_embeddings
            else None
        )

        if rnn_type != "BGRU":
            raise NotImplementedError("Only BGRU supported for CRNN for now")
        self.rnn = BidirectionalGRU(
            n_in=SED_FEAT_DIM,
            n_hidden=n_RNN_cell,
            dropout=dropout_recurrent,
            num_layers=n_layers_RNN,
        )
        self.dropout = nn.Dropout(dropout)

        # === Dense layers ===
        if isinstance(self.nclass, (tuple, list)) and len(self.nclass) > 1:
            self.dense = nn.ModuleList([])
            self.sigmoid = nn.Sigmoid()
            self.softmax = nn.Softmax(dim=-1)
            self.dense_softmax = nn.ModuleList([])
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

        # 非 staged 模式下將 DDPM 當作凍結的特徵抽取器。
        self.feature = build_ddpm_feature(ddpm_config)
        self.block_layers = self.feature.block_layers
        if not getattr(self.feature, "use_staged_training", False):
            self.feature.requires_grad_(False)

        # 單分支使用 SEDHead。多分支先各自過 SEDHead，再做 weighted sum。
        sed_head_name = ddpm_config.get("sed_head", "projection")
        head_kwargs = ddpm_config.get("patchify") or {}
        branch_configs = ddpm_config.get("branch_configs")
        self.branch_configs = branch_configs
        freq_ds = 2 ** (len(ddpm_config["params"]["dim_mults"]) - 1)

        if branch_configs is None:
            self.SEDHead = build_sed_head(
                sed_head_name,
                n_blocks=len(self.block_layers),
                **head_kwargs,
            )
        else:
            self.mb_mel = build_multi_branch_mel(
                branch_configs,
                sample_rate=feats_sample_rate,
                f_min=feats_f_min,
                f_max=feats_f_max,
            )
            self.branch_heads = nn.ModuleList(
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
            )
            self.branch_fusion = BranchFusion(
                n_branches=self.mb_mel.n_branches,
                channels=SED_FEAT_DIM,
                mode="weighted_sum",
            )
            if self.use_cnn:
                self.cnn_mel = build_multi_branch_mel(
                    [{"n_fft": 2048, "hop_length": 256, "n_mels": 128}],
                    sample_rate=feats_sample_rate,
                    f_min=feats_f_min,
                    f_max=feats_f_max,
                )

        if not getattr(CRNN, "_summary_printed", False):
            CRNN._summary_printed = True
            items = list(getattr(self.feature, "ddpm_summary_items", []))
            items.append(("SED Head & Front-End",))
            if sed_head_name == "patchify":
                head_summary = (
                    f"{sed_head_name}  (freq_patches={head_kwargs.get('freq_patches', 4)}, "
                    f"time_patch={head_kwargs.get('time_patch', 1)})"
                )
            else:
                head_summary = sed_head_name
            items.append(("sed_head", head_summary))
            items.append(("use_cnn", str(self.use_cnn)))
            items.append(("use_embeddings", str(self.use_embeddings)))
            items.append(("aggregation_type", self.aggregation_type))
            if self.cat_tf is not None:
                items.append(("cat_tf", f"{fusion_width} → {SED_FEAT_DIM}"))
            if branch_configs is None:
                items.append(("mode", "single-branch (log-mel input)"))
                items.append(("block_layers", self.block_layers))
            else:
                items.append(
                    ("mode", f"multi-branch ({self.mb_mel.n_branches} branches), fusion=weighted_sum")
                )
                items.append(("Multi-branch Mel",))
                for i, cfg in enumerate(self.mb_mel.configs):
                    items.append(
                        (
                            f"branch {i}",
                            f"n_fft={cfg['n_fft']:>5}  hop={cfg['hop_length']:>4}  "
                            f"n_mels={cfg['n_mels']}",
                        )
                    )
            print(render_summary_box("DDPM Feature Extractor — Config Summary", items))

    def _get_logits_one_head(self, x, pad_mask, dense, dense_softmax, classes_mask=None):
        strong = dense(x)
        if classes_mask is not None:
            classes_mask = ~classes_mask[:, None].expand_as(strong)
        if self.attention in (True, "legacy"):
            sof = dense_softmax(x)
            if pad_mask is not None:
                sof = sof.masked_fill(pad_mask.transpose(1, 2), -1e30)
            if classes_mask is not None:
                sof = sof.masked_fill(classes_mask, -1e30)
            sof = self.softmax(sof)
            sof = torch.clamp(sof, min=1e-7, max=1)
            weak = (strong * sof).sum(1) / sof.sum(1)
        else:
            weak = strong.mean(1)

        if classes_mask is not None:
            strong = strong.masked_fill(classes_mask, -1e30)
            weak = weak.masked_fill(classes_mask[:, 0], -1e30)

        return strong.transpose(1, 2), weak

    def _get_logits(self, x, pad_mask, classes_mask=None):
        out_strong = []
        out_weak = []
        if isinstance(self.nclass, (tuple, list)):
            for index, dense in enumerate(self.dense):
                dense_softmax = self.dense_softmax[index] if self.attention else None
                strong, weak = self._get_logits_one_head(
                    x, pad_mask, dense, dense_softmax, classes_mask
                )
                out_strong.append(strong)
                out_weak.append(weak)
            return torch.cat(out_strong, dim=1), torch.cat(out_weak, dim=1)

        return self._get_logits_one_head(
            x, pad_mask, self.dense, getattr(self, "dense_softmax", None), classes_mask
        )

    def _align_beats(self, embeddings, batch_size, frames):
        expected_ndim = 2 if self.aggregation_type == "global" else 3
        if (
            embeddings is None
            or embeddings.ndim != expected_ndim
            or embeddings.shape[:2] != (batch_size, self.embedding_size)
        ):
            shape = f"[B, {self.embedding_size}"
            shape += "]" if expected_ndim == 2 else ", T]"
            raise ValueError(
                f"BEATs {self.aggregation_type} expects embeddings of shape {shape}."
            )

        if self.aggregation_type == "interpolate":
            return F.interpolate(
                embeddings, size=frames, mode="nearest-exact"
            ).transpose(1, 2)
        if self.aggregation_type == "pool1d":
            return F.adaptive_avg_pool1d(embeddings, frames).transpose(1, 2)
        if self.aggregation_type == "frame":
            encoded, _ = self.frame_embs_encoder(embeddings.transpose(1, 2))
            embeddings = encoded[:, -1]
        return self.shrink_emb(embeddings).unsqueeze(1).expand(-1, frames, -1)

    def forward(self, x=None, pad_mask=None, embeddings=None, classes_mask=None, audio=None):
        # DDPM 分支：單分支吃 mel，多分支從 audio 建立各自的 mel。
        if self.branch_configs is None:
            if x is None:
                raise ValueError("DDPM single-branch mode requires a mel tensor x.")
            ddpm_blocks = self.feature(x.unsqueeze(1))
            ddpm_feature = self.SEDHead([ddpm_blocks[k] for k in self.block_layers])
        else:
            if audio is None:
                raise ValueError("DDPM multi-branch mode requires audio.")
            branch_outs = []
            for branch_mel, head in zip(self.mb_mel(audio), self.branch_heads):
                ddpm_blocks = self.feature(branch_mel)
                branch_outs.append(head([ddpm_blocks[k] for k in self.block_layers]))
            # DDPM 內部的多 mel 分支先做 weighted sum。
            ddpm_feature = self.branch_fusion(branch_outs)

        # SEDHead 輸出 [B, 128, 156]，轉成 [B, 156, 128] 供三路融合。
        ddpm_feature = ddpm_feature.transpose(1, 2)
        batch_size, frames, _ = ddpm_feature.shape
        features = [ddpm_feature]

        # BEATs 分支：pool1d 將 [B, 768, T] 對齊成 [B, 156, 768]。
        if self.use_embeddings:
            features.append(self._align_beats(embeddings, batch_size, frames))

        # CNN 分支：使用傳入的 mel，或在只有 audio 時產生 128-bin mel。
        if self.cnn is not None:
            mel = x if x is not None else self.cnn_mel(audio)[0].squeeze(1)
            cnn_feature = self.cnn(mel.transpose(1, 2).unsqueeze(1)).mean(dim=-1)
            if cnn_feature.size(-1) != frames:
                cnn_feature = F.adaptive_avg_pool1d(cnn_feature, frames)
            features.append(cnn_feature.transpose(1, 2))  # [B, 156, 128]

        # 訓練時若啟用 dropstep，在融合前對各分支做時間遮罩。
        if self.dropstep_recurrent and self.training:
            dropstep = torchaudio.transforms.TimeMasking(
                self.dropstep_recurrent_len, True, self.dropstep_recurrent
            )
            features = [
                dropstep(feature.transpose(1, 2)).transpose(1, 2)
                for feature in features
            ]

        # 特徵融合：串接 DDPM、BEATs、CNN，cat_tf 將 1024 維投影回 128 維。
        # 三路全開時，[B, 156, 1024] → [B, 156, 128]。
        if self.cat_tf is not None:
            x = self.cat_tf(self.dropout(torch.cat(features, dim=-1)))
        else:
            x = features[0]
            if self.dropstep_recurrent and self.training:
                x = self.dropout(x)

        # RNN（雙向 GRU）：讀取融合後的序列，再送進 SED 分類層。
        x = self.dropout(self.rnn(x))
        return self._get_logits(x, pad_mask, classes_mask)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    m.weight.requires_grad_(False)
                    m.bias.requires_grad_(False)
        return self
