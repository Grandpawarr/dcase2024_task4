import os
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from ..CNN import CNN
from ..RNN import BidirectionalGRU
from .dit import LitDiT
from ..ddpm.base_ddpm import render_summary_box

# Downsampling
from .downsample import FeatureDownsampler

# 註：fusion / Conformer / TwoStageMLP_Downsampler 的 import 已移除，
# 它們對應的模組建構與呼叫都已是死碼（見 __init__ 內說明）。要用回來時一併復原。

# 由本檔位置推得（recipe_root/confs/dit.yaml），不再寫死絕對路徑
_RECIPE_ROOT = Path(__file__).resolve().parents[3]
dit_config_path = str(_RECIPE_ROOT / "confs" / "dit.yaml")


def load_config(file_name):
    """Load configuration from a YAML file.

    Args:
        path (str): Path to the YAML configuration file.

    Returns:
        dict: Configuration dictionary.
    """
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
        # === 分階段訓練配置 ===
        use_staged_training=True,    # 是否使用分階段訓練
        **kwargs,
    ):
        """
            Initialization of CRNN model

        Args:
            n_in_channel: int, number of input channel
            n_class: int, number of classes
            attention: bool, adding attention layer or not
            activation: str, activation function
            dropout: float, dropout
            train_cnn: bool, training cnn layers
            rnn_type: str, rnn type
            n_RNN_cell: int, RNN nodes
            n_layer_RNN: int, number of RNN layers
            dropout_recurrent: float, recurrent layers dropout
            cnn_integration: bool, integration of cnn
            freeze_bn:
            train_dit: bool, whether to finetune DiT backbone
            use_staged_training: 是否啟用分階段訓練
            **kwargs: keywords arguments for CNN.
        """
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

        # === 分階段訓練管理器 ===
        self.use_staged_training = use_staged_training
        if use_staged_training:
            from .staged_training_manager import StagedTrainingManager
            self.staged_manager = StagedTrainingManager(
                config_path="/home/mit/Documents/tony/mit/dcase/DESED2024_task4/recipes/dcase2024_task4_baseline_tony/confs/train_config.yaml"
            )
        else:
            self.staged_manager = None

        self.specaugm_t_p = specaugm_t_p
        self.specaugm_t_l = specaugm_t_l
        self.specaugm_f_p = specaugm_f_p
        self.specaugm_f_l = specaugm_f_l

        # === CNN config ===
        n_in_cnn = n_in_channel

        if cnn_integration:
            n_in_cnn = 1

        self.train_cnn = train_cnn
        self.use_cnn = dit_config.get("use_cnn", False)
                self.cnn = None

        if self.use_cnn:
            self.cnn = CNN(
                n_in_channel=n_in_cnn, activation=activation, conv_dropout=dropout, **kwargs
            )
            
            if not train_cnn:
                self.cnn.requires_grad_(False)
            fusion_width += self.cnn.nb_filters[-1]

        # === DiT config + 特徵降採樣（要先建，RNN/cat_tf 的輸入寬度由它決定）===
        # 選哪個模組、或不用（method: none），全在 confs/dit.yaml 的 downsample 區塊。
        dit_config = load_config(dit_config_path)
        ds = dit_config.get("downsample", {})

        # 整段 token 輸出用 patch 數推算 pure_cnn / cnn2d 的 kernel 大小。
        _p = dit_config["params"]
        _ph, _pw = _p["patch_size"]
        _frames = _p.get("clip_frames", 626)
        _whole = _p.get("whole_clip", False)
        _layout = _p.get("token_layout", "raw")
        _in_time = _frames
        if _whole and _layout in ("raw", "time_major"):
            _in_time = ((_p["input_size"][0] + _ph - 1) // _ph) * ((_frames + _pw - 1) // _pw)

        self.featuredownsample = FeatureDownsampler(
            method=ds.get("method", "cnn_v2"),
            input_time=_in_time,
            input_feature=dit_config["params"]["hidden_size"],
            output_time=ds.get("output_time", 156),
            output_feature=ds.get("output_feature", 128),
            handle_nan=True,
        )

        if rnn_type == "BGRU":
            nb_in = self.featuredownsample.out_feature
            if self.cnn_integration:
                # self.fc = nn.Linear(nb_in * n_in_channel, nb_in)
                nb_in = nb_in * n_in_channel
            self.rnn = BidirectionalGRU(
                n_in=nb_in,
                n_hidden=n_RNN_cell,
                dropout=dropout_recurrent,
                num_layers=n_layers_RNN,
            )
        else:
            NotImplementedError("Only BGRU supported for CRNN for now")

        self.dropout = nn.Dropout(dropout)

        # Dense layers
        if isinstance(self.nclass, (tuple, list)) and len(self.nclass) > 1:
            # multiple heads
            self.dense = torch.nn.ModuleList([])
            self.sigmoid = nn.Sigmoid()
            self.softmax = nn.Softmax(dim=-1)
            for current_classes in self.nclass:
                self.dense.append(nn.Linear(n_RNN_cell * 2, current_classes))
                if self.attention:
                    self.dense_softmax.append(
                        nn.Linear(n_RNN_cell * 2, current_classes)
                    )

        else:
            if isinstance(self.nclass, (tuple, list)):
                self.nclass = self.nclass[0]
            self.dense = nn.Linear(n_RNN_cell * 2, self.nclass)
            self.sigmoid = nn.Sigmoid()

            if self.attention:
                self.dense_softmax = nn.Linear(n_RNN_cell * 2, self.nclass)
                self.softmax = nn.Softmax(dim=-1)

        # Embeddings (BEATS)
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
                    torch.nn.Linear(embedding_size, nb_in), torch.nn.LayerNorm(nb_in)
                )
                self.cat_tf = torch.nn.Linear(2 * nb_in, nb_in)
            elif self.aggregation_type == "interpolate":
                self.cat_tf = torch.nn.Linear(nb_in + embedding_size, nb_in)
            elif self.aggregation_type == "pool1d":
                self.cat_tf = torch.nn.Linear(nb_in + embedding_size, nb_in)
                # self.cat_tf = nn.Sequential(
                #     nn.Linear(896, 384),
                #     nn.GELU(),
                #     nn.Dropout(0.2),
                #     nn.Linear(384, 128)
                # )
            else:
                self.cat_tf = torch.nn.Linear(2 * nb_in, nb_in)

        # === DiT 初始化（所有旋鈕來自 confs/dit.yaml，config 已在上面載入）===
        ckpt = dit_config.get("ckpt_path", None)
        if ckpt:  # 相對 recipe root，也接受絕對路徑
            ckpt = ckpt if os.path.isabs(ckpt) else str(_RECIPE_ROOT / ckpt)
        self.dit = LitDiT(
            config=dit_config,
            freeze_params=dit_config.get("freeze_params", True),
            finetune_layers=dit_config.get("finetune_layers", None),
            ckpt_path=ckpt,
        )
        # 切片參數改由 config 決定（forward 用）
        self.dit_chunk_size = self.dit.chunk_size
        self.dit_overlap = self.dit.overlap

        # DiT feature dropout
        self.dit_dropout = nn.Dropout(0.0)  # 預設不用，由 staged_manager 控制

        # 統一印一次完整設定摘要：DiT（來自 self.dit）+ 下游前端
        # student/teacher 各建一次 CRNN（config 相同），故只印一次
        if not getattr(CRNN, "_summary_printed", False):
            CRNN._summary_printed = True
            items = list(getattr(self.dit, "dit_summary_items", []))
            items.append(("SED 前端",))
            items.append(("downsample", f"{self.featuredownsample.method} → "
                                        f"{self.featuredownsample.out_time} 幀 × "
                                        f"{self.featuredownsample.out_feature} 維"
                                        f"{'  (旁路)' if self.featuredownsample.method == 'none' else ''}"))
            items.append(("use_embeddings", f"{use_embeddings}  (BEATs 融合)"))
            items.append(("aggregation_type", aggregation_type))
            print(render_summary_box("DiT Feature Extractor — Config Summary", items))

        # 已移除：self.fusion(DownFusion/Fusion, 524,928) 與 self.conformer(4,360,704)。
        # 兩者的呼叫都被註解掉（forward 的 fusion 分支、conformer 那行），
        # 參數拿不到梯度、永遠停在初始值，卻讓模型帳面多出 4,885,632 參數。
        # 要用回來時把建構與 forward 的呼叫一起復原。

        # === 如果使用分階段訓練，初始化第一階段 ===
        if self.use_staged_training:
            self.staged_manager.apply_stage_to_model(self, current_epoch=0)


    def get_dit_params(self):
        """獲取 DiT 的可訓練參數"""
        return [p for p in self.dit.parameters() if p.requires_grad]

    def get_other_params(self):
        """獲取除了 DiT 之外的可訓練參數"""
        dit_param_ids = {id(p) for p in self.dit.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in dit_param_ids]
        
    """
        Calculating the strong (frame-by-frame output) and weak (overall output) logits of the model.
    """
    def _get_logits_one_head(
        self, x, pad_mask, dense, dense_softmax, classes_mask=None
    ):
        strong = dense(x)  # logits；sigmoid 移到 loss(BCEWithLogitsLoss)/decode 端做（autocast-safe）
        if classes_mask is not None:
            classes_mask = ~classes_mask[:, None].expand_as(strong)
        if self.attention in [True, "legacy"]:
            sof = dense_softmax(x)  # [bs, frames, nclass]
            if not pad_mask is None:
                sof = sof.masked_fill(pad_mask.transpose(1, 2), -1e30)  # mask attention

            if classes_mask is not None:
                # mask the invalid classes, cannot attend to these
                sof = sof.masked_fill(classes_mask, -1e30)
            sof = self.softmax(sof)
            sof = torch.clamp(sof, min=1e-7, max=1)
            weak = (strong * sof).sum(1) / sof.sum(1)  # [bs, nclass]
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
            # instead of masking the softmax we can have multiple heads for each dataset:
            # maestro_synth, maestro_real and desed.
            # not sure which approach is better. We must try.
            for indx, c_classes in enumerate(self.nclass):
                dense_softmax = (
                    self.dense_softmax[indx] if hasattr(self, "dense_softmax") else None
                )
                c_strong, c_weak = self._get_logits_one_head(
                    x, pad_mask, self.dense[indx], dense_softmax, classes_mask
                )

                out_strong.append(c_strong)
                out_weak.append(c_weak)

            # concatenate over class dimension
            return torch.cat(out_strong, 1), torch.cat(out_weak, 1)
        else:
            dense_softmax = (
                self.dense_softmax if hasattr(self, "dense_softmax") else None
            )

            return self._get_logits_one_head(
                x, pad_mask, self.dense, dense_softmax, classes_mask
            )

    # Spectral Augmentation
    def apply_specaugment(self, x):

        if self.training:

            timemask = torchaudio.transforms.TimeMasking(
                self.specaugm_t_l, True, self.specaugm_t_p
            )
            freqmask = torchaudio.transforms.TimeMasking(
                self.specaugm_f_l, True, self.specaugm_f_p
            )  # use time masking also here
            x = timemask(freqmask(x.transpose(1, -1)).transpose(1, -1))

        return x

    def forward(self, x, pad_mask=None, embeddings=None, classes_mask=None, audio=None):
        # audio: trainer 的 detect() 一律會傳（多分支 mel 用），DiT 路徑不支援多分支 → 忽略。
        # 簽名必須留著，否則 detect() 呼叫時會 TypeError（與 ddpm/CRNN.py:264 對齊）。
        # input x size:[bs, freqs, frames] = [batch, 128, 626]
        x = self.apply_specaugment(x)

        # === CNN features ===
        cnn_input = x.transpose(1, 2).unsqueeze(1)

        if self.cnn_integration:
            bs_in, nc_in = x.size(0), x.size(1)
            cnn_input = cnn_input.view(bs_in * nc_in, 1, *cnn_input.shape[2:])

        cnn_feature = self.cnn(cnn_input)

        bs, chan, frames, freq = cnn_feature.size()
        if self.cnn_integration:
            cnn_feature = cnn_feature.reshape(bs_in, chan * nc_in, frames, freq)
        
        if self.cnn_integration:
            cnn_feature = cnn_feature.reshape(bs_in, chan * nc_in, frames, freq)

        if freq != 1:
            warnings.warn(
                f"Output shape is: {(bs, frames, chan * freq)}, from {freq} staying freq"
            )
            cnn_feature = cnn_feature.permute(0, 2, 1, 3)
            cnn_feature = cnn_feature.contiguous().view(bs, frames, chan * freq)
        else:
            cnn_feature = cnn_feature.squeeze(-1)
            cnn_feature = cnn_feature.permute(0, 2, 1)  # [bs, frames, feature]
        
        # === data_preprocess ===
        # print("mel_spec:", x.shape)
        # [bs, freqs, frames] -> [bs, ch, freqs, frames]
        x = x.unsqueeze(1)

        # === DiT block with overlapped processing ===
        # [bs, frames, feats] = [bs, 626, 768]
        # print("===== DiT ======")
        class_emb = self.dit.overlapped_dit_processing(
            x, chunk_size=self.dit_chunk_size, overlap=self.dit_overlap
        )
        class_emb =  self.dit_dropout(class_emb)
        # print("================")
        # print("class_emb:", class_emb.shape)
        

        # === Feature Downsample ===
        # [bs, 626, 768] -> [bs, 156, 128]（method: none 時為 Identity，維持 [bs, 626, 768]）
        x = self.featuredownsample(class_emb)
        # print("x after Feature Downsample: ", x.shape)

        # === Fusion (DiT + Beats + CNN)===
        if self.use_embeddings:
            if self.aggregation_type == "global":
                x = self.cat_tf(
                    torch.cat(
                        (
                            x,
                            self.shrink_emb(embeddings)
                            .unsqueeze(1)
                            .repeat(1, x.shape[1], 1),
                        ),
                        -1,
                    )
                )
            elif self.aggregation_type == "frame":
                # there can be some mismatch between seq length of cnn of crnn and the pretrained embeddings, we use an rnn
                # as an encoder and we use the last state
                last, _ = self.frame_embs_encoder(embeddings.transpose(1, 2))
                embeddings = last[:, -1]
                reshape_emb = (
                    self.shrink_emb(embeddings).unsqueeze(1).repeat(1, x.shape[1], 1)
                )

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

        if self.use_embeddings:
            if self.dropstep_recurrent and self.training:
                dropstep = torchaudio.transforms.TimeMasking(
                    self.dropstep_recurrent_len, True, self.dropstep_recurrent
                )
                x = dropstep(x.transpose(1, -1)).transpose(1, -1)
                reshape_emb = dropstep(reshape_emb.transpose(1, -1)).transpose(1, -1)
            # print("DiT_feature + BEATS:", x.shape, reshape_emb.shape)
            # x, _, _= self.fusion(reshape_emb, x)
            # x = self.fusion_downsample(x)
            # print(x.shape)
            # fusion
            x = self.cat_tf(self.dropout(torch.cat((x, reshape_emb, cnn)_feature, -1)))
            # print("Embedd:", x.shape)
        else:
            if self.dropstep_recurrent and self.training:
                dropstep = torchaudio.transforms.TimeMasking(
                    self.dropstep_recurrent_len, True, self.dropstep_recurrent
                )
                x = dropstep(x.transpose(1, 2)).transpose(1, 2)
                x = self.dropout(x)

        # === RNN block ===
        # rnn_in: [bs, frame, features] = [batch, 156, 128]
        x = self.rnn(x)
        # rnn_out: [bs, frame, features] = [batch, 156, 384]

        # === Conformer block ===
        # x = self.conformer(x)

        # === Dropout ===
        x = self.dropout(x)
        
        # _get_logits is used to classification
        return self._get_logits(x, pad_mask, classes_mask)

    def train(self, mode=True):
        """
        Override the default train() to freeze the BN parameters

        回傳 self 以符合 nn.Module 慣用法（避免 `x = model.eval()` 變成 None）。
        """
        super(CRNN, self).train(mode)
        if self.freeze_bn:
            print("Freezing Mean/Var of BatchNorm2D.")
            if self.freeze_bn:
                print("Freezing Weight/Bias of BatchNorm2D.")
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    if self.freeze_bn:
                        m.weight.requires_grad = False
                        m.bias.requires_grad = False
        return self
