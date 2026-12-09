from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import yaml

from ..CNN import CNN
from ..RNN import BidirectionalGRU
from ..ddpm.base_ddpm import render_summary_box
from .dit import LitDiT
from .downsample import FeatureDownsampler

_RECIPE_ROOT = Path(__file__).resolve().parents[3]
dit_config_path = _RECIPE_ROOT / "confs" / "dit.yaml"


def load_config(file_name):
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
        use_staged_training=True,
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

        self.use_staged_training = use_staged_training
        self.staged_manager = None
        if use_staged_training:
            from .staged_training_manager import StagedTrainingManager

            self.staged_manager = StagedTrainingManager(
                config_path=str(_RECIPE_ROOT / "confs" / "train_config.yaml")
            )

        dit_config = load_config(dit_config_path)
        self.use_cnn = dit_config.get("use_cnn", False)
        ds = dit_config.get("downsample", {})
        dit_params = dit_config["params"]
        patch_freq, patch_time = dit_params["patch_size"]
        input_time = dit_params.get("clip_frames", 626)
        if dit_params.get("whole_clip", False) and dit_params.get(
            "token_layout", "raw"
        ) in ("raw", "time_major"):
            mel_bins = dit_params["input_size"][0]
            freq_tokens = (mel_bins + patch_freq - 1) // patch_freq
            time_tokens = (input_time + patch_time - 1) // patch_time
            input_time = freq_tokens * time_tokens

        output_time = ds.get("output_time", 156)
        output_feature = ds.get("output_feature", 128)
        self.featuredownsample = FeatureDownsampler(
            method=ds.get("method", "cnn_v2"),
            input_time=input_time,
            input_feature=dit_params["hidden_size"],
            output_time=output_time,
            output_feature=output_feature,
            handle_nan=True,
        )
        dit_width = self.featuredownsample.out_feature
        rnn_width = output_feature if self.use_cnn else dit_width
        self.fusion_time = output_time
        fusion_width = dit_width

        self.cnn = None
        if self.use_cnn:
            cnn_channels = 1 if cnn_integration else n_in_channel
            if cnn_channels != 1:
                raise ValueError("The DiT CNN branch expects a single mel channel.")
            self.cnn = CNN(
                n_in_channel=cnn_channels,
                activation=activation,
                conv_dropout=dropout,
                **kwargs,
            )
            if not train_cnn:
                self.cnn.requires_grad_(False)
            fusion_width += self.cnn.nb_filters[-1]

        if use_embeddings:
            if aggregation_type == "frame":
                self.frame_embs_encoder = nn.GRU(
                    batch_first=True,
                    input_size=embedding_size,
                    hidden_size=frame_emb_enc_dim,
                    bidirectional=True,
                )
                self.shrink_emb = nn.Sequential(
                    nn.Linear(2 * frame_emb_enc_dim, rnn_width),
                    nn.LayerNorm(rnn_width),
                )
                fusion_width += rnn_width
            elif aggregation_type == "global":
                self.shrink_emb = nn.Sequential(
                    nn.Linear(embedding_size, rnn_width),
                    nn.LayerNorm(rnn_width),
                )
                fusion_width += rnn_width
            elif aggregation_type in ("interpolate", "pool1d"):
                fusion_width += embedding_size
            else:
                raise ValueError(f"Unsupported BEATs aggregation: {aggregation_type!r}")

        self.cat_tf = (
            nn.Linear(fusion_width, rnn_width)
            if use_embeddings or self.use_cnn
            else None
        )
        if rnn_type != "BGRU":
            raise NotImplementedError("Only BGRU is supported for CRNN.")
        self.rnn = BidirectionalGRU(
            n_in=rnn_width,
            n_hidden=n_RNN_cell,
            dropout=dropout_recurrent,
            num_layers=n_layers_RNN,
        )
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()

        if isinstance(self.nclass, (tuple, list)) and len(self.nclass) == 1:
            self.nclass = self.nclass[0]
        if isinstance(self.nclass, (tuple, list)):
            self.dense = nn.ModuleList(
                nn.Linear(n_RNN_cell * 2, num_classes) for num_classes in self.nclass
            )
            if self.attention:
                self.dense_softmax = nn.ModuleList(
                    nn.Linear(n_RNN_cell * 2, num_classes)
                    for num_classes in self.nclass
                )
        else:
            self.dense = nn.Linear(n_RNN_cell * 2, self.nclass)
            if self.attention:
                self.dense_softmax = nn.Linear(n_RNN_cell * 2, self.nclass)
        if self.attention:
            self.softmax = nn.Softmax(dim=-1)

        ckpt = dit_config.get("ckpt_path")
        if ckpt:
            ckpt = str(_RECIPE_ROOT / ckpt)
        self.dit = LitDiT(
            config=dit_config,
            freeze_params=dit_config.get("freeze_params", True),
            finetune_layers=dit_config.get("finetune_layers"),
            ckpt_path=ckpt,
        )
        self.dit_chunk_size = self.dit.chunk_size
        self.dit_overlap = self.dit.overlap
        self.dit_dropout = nn.Dropout(0.0)

        if not getattr(CRNN, "_summary_printed", False):
            CRNN._summary_printed = True
            items = list(getattr(self.dit, "dit_summary_items", []))
            items.append(("SED 前端",))
            items.append(
                (
                    "downsample",
                    f"{self.featuredownsample.method} → "
                    f"{self.featuredownsample.out_time} 幀 × {dit_width} 維",
                )
            )
            items.append(("use_cnn", str(self.use_cnn)))
            items.append(("use_embeddings", str(use_embeddings)))
            items.append(("aggregation_type", aggregation_type))
            if self.cat_tf is not None:
                items.append(("cat_tf", f"{fusion_width} → {rnn_width}"))
            print(render_summary_box("DiT Feature Extractor — Config Summary", items))

        if self.staged_manager is not None:
            self.staged_manager.apply_stage_to_model(self, current_epoch=0)

    def get_dit_params(self):
        return [p for p in self.dit.parameters() if p.requires_grad]

    def get_other_params(self):
        dit_param_ids = {id(p) for p in self.dit.parameters()}
        return [
            p
            for p in self.parameters()
            if p.requires_grad and id(p) not in dit_param_ids
        ]

    def _get_logits_one_head(
        self, x, pad_mask, dense, dense_softmax, classes_mask=None
    ):
        strong = dense(x)
        if classes_mask is not None:
            classes_mask = ~classes_mask[:, None].expand_as(strong)

        if self.attention in (True, "legacy"):
            sof = dense_softmax(x)
            if pad_mask is not None:
                sof = sof.masked_fill(pad_mask.transpose(1, 2), -1e30)
            if classes_mask is not None:
                sof = sof.masked_fill(classes_mask, -1e30)
            sof = self.softmax(sof).clamp(min=1e-7, max=1)
            weak = (strong * sof).sum(1) / sof.sum(1)
        else:
            weak = strong.mean(1)

        if classes_mask is not None:
            strong = strong.masked_fill(classes_mask, -1e30)
            weak = weak.masked_fill(classes_mask[:, 0], -1e30)

        return strong.transpose(1, 2), weak

    def _get_logits(self, x, pad_mask, classes_mask=None):
        dense_softmax = getattr(self, "dense_softmax", None)
        if not isinstance(self.nclass, (tuple, list)):
            return self._get_logits_one_head(
                x, pad_mask, self.dense, dense_softmax, classes_mask
            )

        out_strong = []
        out_weak = []
        for index, dense in enumerate(self.dense):
            attention_layer = (
                dense_softmax[index] if dense_softmax is not None else None
            )
            strong, weak = self._get_logits_one_head(
                x, pad_mask, dense, attention_layer, classes_mask
            )
            out_strong.append(strong)
            out_weak.append(weak)
        return torch.cat(out_strong, dim=1), torch.cat(out_weak, dim=1)

    def apply_specaugment(self, x):
        if self.training:
            timemask = torchaudio.transforms.TimeMasking(
                self.specaugm_t_l, True, self.specaugm_t_p
            )
            freqmask = torchaudio.transforms.TimeMasking(
                self.specaugm_f_l, True, self.specaugm_f_p
            )
            x = timemask(freqmask(x.transpose(1, -1)).transpose(1, -1))
        return x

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

    def forward(self, x, pad_mask=None, embeddings=None, classes_mask=None, audio=None):
            # 輸入 mel [B, F, T]，訓練時對兩個 mel 分支共用同一次 SpecAugment。
            mel = self.apply_specaugment(x)

            # === DiT branch ===
            ## 從 mel 抽特徵，再降採樣。依目前設定輸出 [B, 156, 128]。
            dit_feature = self.dit.overlapped_dit_processing(
                mel.unsqueeze(1), chunk_size=self.dit_chunk_size, overlap=self.dit_overlap
            )
            dit_feature = self.featuredownsample(self.dit_dropout(dit_feature))
            if self.use_cnn and dit_feature.size(1) != self.fusion_time:
                dit_feature = F.adaptive_avg_pool1d(
                    dit_feature.transpose(1, 2), self.fusion_time
                ).transpose(1, 2)

            batch_size, frames, _ = dit_feature.shape
            features = [dit_feature]

            # === BEATs branch ===
            ## 對齊 DiT 的時間軸。pool1d 將 [B, 768, T] 轉成 [B, 156, 768]。
            if self.use_embeddings:
                features.append(self._align_beats(embeddings, batch_size, frames))

            # === CNN branch ===
            # 從同一份 mel 抽特徵，沿頻率取平均後對齊成 [B, 156, 128]。
            if self.cnn is not None:
                cnn_feature = self.cnn(mel.transpose(1, 2).unsqueeze(1)).mean(dim=-1)
                if cnn_feature.size(-1) != frames:
                    cnn_feature = F.adaptive_avg_pool1d(cnn_feature, frames)
                features.append(cnn_feature.transpose(1, 2))

            # 訓練時若啟用 dropstep，在融合前對各分支做時間遮罩。
            if self.dropstep_recurrent and self.training:
                dropstep = torchaudio.transforms.TimeMasking(
                    self.dropstep_recurrent_len, True, self.dropstep_recurrent
                )
                features = [
                    dropstep(feature.transpose(1, 2)).transpose(1, 2)
                    for feature in features
                ]

            # === Feature fusion ===
            ## 沿最後一維串接 DiT、BEATs、CNN，再用 cat_tf 投影。
            #### 三路全開時，[B, 156, 1024] → [B, 156, 128]。
            if self.cat_tf is not None:
                x = self.cat_tf(self.dropout(torch.cat(features, dim=-1)))
            else:
                x = features[0]
                if self.dropstep_recurrent and self.training:
                    x = self.dropout(x)

            # ===RNN（雙向 GRU）===
            ## 讀取融合後的序列，送往 SED 分類層。
            x = self.dropout(self.rnn(x))
            return self._get_logits(x, pad_mask, classes_mask)


    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            print("Freezing Mean/Var of BatchNorm2D.")
            print("Freezing Weight/Bias of BatchNorm2D.")
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
                    module.requires_grad_(False)
        return self
