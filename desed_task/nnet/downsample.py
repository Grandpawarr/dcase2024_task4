import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================#
#   Adaptive Pooling    #
# ======================#
class AdaptivePooling(nn.Module):
    """使用 Adaptive Pooling 進行降採樣"""

    def __init__(self, output_time=156, output_feature=128):
        super().__init__()
        self.output_time = output_time
        self.output_feature = output_feature

    def forward(self, x):
        """
        Args:
            x: [B, Time, Feature] or [B, 1, Time, Feature]
        Returns:
            [B, output_time, output_feature]
        """
        # 處理不同維度的輸入
        if x.dim() == 3:
            x = x.unsqueeze(1)  # [B, 1, Time, Feature]
            x = F.adaptive_avg_pool2d(x, (self.output_time, self.output_feature))
            x = x.squeeze(1)
        elif x.dim() == 4:
            x = F.adaptive_avg_pool2d(x, (self.output_time, self.output_feature))
            if x.size(1) == 1:  # 如果 channel 維度是 1，壓縮掉
                x = x.squeeze(1)
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got {x.dim()}D")

        return x


# ===========================#
#   Multi-Stage Strided Conv #
# ===========================#
class CNNDownsample(nn.Module):
    """使用多階段 CNN 進行降採樣"""

    def __init__(self, input_feature=768, output_time=156, output_feature=128):
        super().__init__()
        self.output_time = output_time
        self.output_feature = output_feature

        # Stage 1: Time/2, Feature -> 512
        self.stage1 = nn.Sequential(
            nn.Conv1d(input_feature, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(512),
            nn.GELU(),
        )

        # Stage 2: Time/2, 512 -> 256
        self.stage2 = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )

        # Stage 3: Time, 256 -> output_feature
        self.stage3 = nn.Sequential(
            nn.Conv1d(256, output_feature, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(output_feature),
            nn.GELU(),
        )

        # 精確調整到目標 time 維度
        self.adaptive = nn.AdaptiveAvgPool1d(output_time)

    def forward(self, x):
        """
        Args:
            x: [B, Time, Feature]
        Returns:
            [B, output_time, output_feature]
        """
        # 轉換為 [B, Feature, Time] 以便使用 Conv1d
        x = x.transpose(1, 2)  # [B, Feature, Time]

        x = self.stage1(x)  # [B, 512, Time/2]
        x = self.stage2(x)  # [B, 256, Time/4]
        x = self.stage3(x)  # [B, output_feature, Time/4]

        # 精確調整時間維度
        x = self.adaptive(x)  # [B, output_feature, output_time]

        return x.transpose(1, 2)  # [B, output_time, output_feature]

# =====================================#
#   Multi-Stage Strided Conv Version 2 #
# =====================================#
class CNNDownsample_v2(nn.Module):
    """使用多階段 1D CNN 進行降採樣"""

    def __init__(
        self,
        input_feature=768,
        output_time=156,
        output_feature=128,
        activation="relu",
        conv_dropout=0,
        kernel_size=[3, 3, 3],
        padding=[1, 1, 1],
        stride=[2, 2, 1],
        nb_filters=[512, 256, 128],
        normalization="batch",
    ):
        """
        初始化 1D CNN 降採樣網絡

        Args:
            input_feature: int, 輸入特徵維度
            output_time: int, 輸出時間維度
            output_feature: int, 輸出特徵維度 (應該等於 nb_filters[-1])
            activation: str, 激活函數 ('relu', 'gelu', 'leakyrelu')
            conv_dropout: float, dropout 比率
            kernel_size: list, 每層的 kernel size
            padding: list, 每層的 padding
            stride: list, 每層的 stride
            nb_filters: list, 每層的 filter 數量
            normalization: str, 歸一化方式 ('batch' 或 'layer')
        """
        super().__init__()
        
        self.output_time = output_time
        self.output_feature = output_feature
        self.nb_filters = nb_filters

        cnn = nn.Sequential()

        def conv(i, normalization="batch", dropout=None, activ="gelu"):
            """動態添加 1D 卷積層"""
            nIn = input_feature if i == 0 else nb_filters[i - 1]
            nOut = nb_filters[i]
            
            # 1D 卷積層
            cnn.add_module(
                "conv{0}".format(i),
                nn.Conv1d(nIn, nOut, kernel_size[i], stride[i], padding[i]),
            )
            
            # 歸一化層
            if normalization == "batch":
                cnn.add_module(
                    "batchnorm{0}".format(i),
                    nn.BatchNorm1d(nOut, eps=0.001, momentum=0.99),
                )
            elif normalization == "layer":
                cnn.add_module(
                    "layernorm{0}".format(i), 
                    nn.GroupNorm(1, nOut)
                )

            # 激活函數
            if activ.lower() == "leakyrelu":
                cnn.add_module("relu{0}".format(i), nn.LeakyReLU(0.2))
            elif activ.lower() == "relu":
                cnn.add_module("relu{0}".format(i), nn.ReLU())
            elif activ.lower() == "gelu":
                cnn.add_module("gelu{0}".format(i), nn.GELU())

            # Dropout
            if dropout is not None and dropout > 0:
                cnn.add_module("dropout{0}".format(i), nn.Dropout(dropout))

        # 動態構建所有卷積層
        for i in range(len(nb_filters)):
            conv(
                i,
                normalization=normalization,
                dropout=conv_dropout,
                activ=activation,
            )

        self.cnn = cnn
        
        # 精確調整到目標 time 維度
        self.adaptive = nn.AdaptiveAvgPool1d(output_time)

    def forward(self, x):
        """
        前向傳播

        Args:
            x: [B, Time, Feature]

        Returns:
            [B, output_time, output_feature]
        """
        # 轉換為 [B, Feature, Time] 以便使用 Conv1d
        x = x.transpose(1, 2)  # [B, Feature, Time]

        # 通過 CNN 層
        x = self.cnn(x)  # [B, nb_filters[-1], Time']

        # 精確調整時間維度
        x = self.adaptive(x)  # [B, output_feature, output_time]

        return x.transpose(1, 2)  # [B, output_time, output_feature]
    
    
# ================================#
#   Pure CNN (No Adaptive Pool)   #
# ================================#
class PureCNNDownsample(nn.Module):
    """完全使用 CNN 進行降採樣，避免 Adaptive Pooling"""

    def __init__(
        self, input_time=640, input_feature=768, output_time=156, output_feature=128
    ):
        super().__init__()
        self.output_time = output_time
        self.output_feature = output_feature

        # Stage 1: stride=2, Time/2, Feature -> 512
        self.stage1 = nn.Sequential(
            nn.Conv1d(input_feature, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(512),
            nn.GELU(),
        )

        # Stage 2: stride=2, Time/4, 512 -> 256
        self.stage2 = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )

        # Stage 3: kernel 精確匹配 output_time
        # 兩次 Conv1d(k=3, s=2, p=1) 之後的實際長度是 ceil(ceil(T/2)/2)，不是 T//4：
        # 626 → 313 → 157（用 626//4=156 會少算 1 幀，輸出變成 157）
        t_after_stride = ((input_time + 1) // 2 + 1) // 2
        kernel_size = max(1, t_after_stride - output_time + 1)

        self.stage3 = nn.Sequential(
            nn.Conv1d(
                256, output_feature, kernel_size=kernel_size, stride=1, padding=0
            ),
            nn.BatchNorm1d(output_feature),
            nn.GELU(),
        )

    def forward(self, x):
        """
        Args:
            x: [B, Time, Feature]
        Returns:
            [B, output_time, output_feature]
        """
        x = x.transpose(1, 2)  # [B, Feature, Time]

        x = self.stage1(x)  # [B, 512, Time/2]
        x = self.stage2(x)  # [B, 256, Time/4]
        x = self.stage3(x)  # [B, output_feature, output_time]

        return x.transpose(1, 2)  # [B, output_time, output_feature]


# ===============================#
#   2D CNN Downsample            #
# ===============================#
class CNN2DDownsample(nn.Module):
    """使用 2D CNN 同時降採樣時間和頻率維度"""

    def __init__(
        self, input_time=640, input_feature=768, output_time=156, output_feature=128
    ):
        super().__init__()
        self.output_time = output_time
        self.output_feature = output_feature

        # Stage 1: (Time, Feature) -> (Time/2, Feature/3)
        self.stage1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(3, 5), stride=(2, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        # Time: /2, Feature: /3 (768/3=256)

        # Stage 2: (Time/2, Feature/3) -> (Time/4, Feature/6)
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        # Time: /4 (640/4=160), Feature: /6 (768/6=128) ✓

        # Stage 3: 時間軸切到 output_time（kernel 由實際長度算，別寫死）
        # 兩個 stage 之後的時間長度是 ceil(ceil(T/2)/2)：640→160（原本寫死 kernel=5 的來源）、
        # 626→157，寫死 5 的話會變成 153。
        t_after_stride = ((input_time + 1) // 2 + 1) // 2
        k_time = max(1, t_after_stride - output_time + 1)
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=(k_time, 1), stride=1, padding=0),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        # 頻率軸是 stage1(k=5,s=3,p=1) + stage2(k=3,s=2,p=1) 寫死的，只有 768→256→128 對得上
        f_out = ((input_feature - 3) // 3 + 1 - 1) // 2 + 1
        assert f_out == output_feature, (
            f"cnn2d 的頻率降採樣寫死為 /3 再 /2：{input_feature} → {f_out}，"
            f"對不上 output_feature={output_feature}"
        )

        # Final projection
        self.proj = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: [B, Time, Feature]
        Returns:
            [B, output_time, output_feature]
        """
        # 添加 channel 維度
        x = x.unsqueeze(1)  # [B, 1, Time, Feature]

        x = self.stage1(x)  # [B, 64, Time/2, Feature/3]
        x = self.stage2(x)  # [B, 128, Time/4, Feature/6]
        x = self.stage3(x)  # [B, 64, output_time, output_feature]
        x = self.proj(x)  # [B, 1, output_time, output_feature]

        x = x.squeeze(1)  # [B, output_time, output_feature]

        return x


# ================================#
#   Unified Downsampler Factory   #
# ================================#
# confs/dit.yaml 的 downsample.method 可選值 → 一句話說明
DOWNSAMPLE_METHODS = {
    "none": "不降採樣（Identity），特徵原封不動進 RNN",
    "adaptive": "Adaptive Pooling",
    "cnn": "CNN1D * 3 + adaptive pool",
    "cnn_v2": "CNN1D + BN + 時間池化",
    "pure_cnn": "純 CNN，不使用 adaptive pool",
    "cnn2d": "2D CNN",
}


class FeatureDownsampler(nn.Module):
    """
    統一的特徵降採樣介面，選哪個模組（或不用）由 confs/dit.yaml 的 downsample.method 決定。
    對齊 ddpm 的 factory.build_sed_head 做法：切換實作靠 config，不靠註解 import。

    Args:
        method: 降採樣方法，見 DOWNSAMPLE_METHODS；'none'/None = 不降採樣（Identity）
        input_time: 輸入時間維度大小
        input_feature: 輸入特徵維度大小
        output_time: 輸出時間維度大小
        output_feature: 輸出特徵維度大小
        handle_nan: 是否處理 NaN 值

    降採樣後的實際寬度讀 self.out_feature（method='none' 時 = input_feature），
    下游 RNN / cat_tf 的輸入寬度要跟著它走（見 dit/CRNN.py）。
    """

    def __init__(
        self,
        method="adaptive",
        input_time=640,
        input_feature=768,
        output_time=156,
        output_feature=128,
        handle_nan=True,
    ):
        super().__init__()

        self.method = "none" if method is None else method
        self.handle_nan = handle_nan
        self.output_time = output_time
        self.output_feature = output_feature

        # 根據方法選擇對應的模塊
        if self.method == "none":
            # ponytail: 純旁路。時間軸不會被壓到 output_time（維持 626 幀），
            # 只有在下游 SED 幀數也跟著改時才可用；預設 156 幀的設定下會對不上標籤。
            self.downsample = nn.Identity()
        elif self.method == "adaptive":
            self.downsample = AdaptivePooling(output_time, output_feature)

        elif self.method == "cnn":
            self.downsample = CNNDownsample(input_feature, output_time, output_feature)
        elif self.method == "cnn_v2":
            self.downsample = CNNDownsample_v2(
                input_feature=input_feature,
                output_time= output_time,
                output_feature=output_feature,
                conv_dropout=0
                )
        elif self.method == "pure_cnn":
            self.downsample = PureCNNDownsample(
                input_time, input_feature, output_time, output_feature
            )

        elif self.method == "cnn2d":
            self.downsample = CNN2DDownsample(
                input_time, input_feature, output_time, output_feature
            )

        else:
            raise ValueError(
                f"Unknown downsample method: {self.method}. "
                f"Choose from {list(DOWNSAMPLE_METHODS)}"
            )

        # 下游要用的實際輸出寬度 / 幀數（'none' 代表原封不動）
        self.out_feature = input_feature if self.method == "none" else output_feature
        self.out_time = input_time if self.method == "none" else output_time

    def forward(self, x):
        """
        Args:
            x: [B, Time, Feature] or [B, 1, Time, Feature]
        Returns:
            [B, output_time, output_feature]
        """
        # 處理維度
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1)  # [B, Time, Feature]

        # NaN 處理
        if self.handle_nan and torch.isnan(x).any():
            print(f"WARNING: NaN detected in input, replacing with 0.0")
            x = torch.nan_to_num(x, nan=0.0)

        # 降採樣
        x = self.downsample(x)

        # 後處理 NaN
        if self.handle_nan and torch.isnan(x).any():
            print(f"WARNING: NaN detected after downsampling, replacing with 0.0")
            x = torch.nan_to_num(x, nan=0.0)

        return x

# ===============================#
#   Two-stage downsampling       #
# ===============================#
class TwoStageMLP_Downsampler(nn.Module):
    """
    两阶段降采样：
    Stage 1: 降特征维度 768 → 128
    Stage 2: 降序列长度 626 → 156
    """
    def __init__(self, 
                 in_seq_len=626, 
                 out_seq_len=156,
                 in_dim=768, 
                 out_dim=128,
                 hidden_dim=256,
                 dropout=0.5):
        super(TwoStageMLP_Downsampler, self).__init__()
        
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        
        # Stage 1: 特征维度降采样 768 → 128
        self.dim_reduction = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        
        # Stage 2: 序列长度降采样 626 → 156
        # 使用线性投影：将每个位置的输出作为 626 个输入的加权和
        self.seq_reduction = nn.Linear(in_seq_len, out_seq_len)
        
    def forward(self, x):
        """
        Args:
            x: [batch, 626, 768]
        Returns:
            out: [batch, 156, 128]
        """
        batch_size = x.size(0)
        
        # Stage 1: 降特征维度
        x = self.dim_reduction(x)  # [batch, 626, 128]
        
        # Stage 2: 降序列长度
        # 转置以便在序列维度做线性变换
        x = x.transpose(1, 2)  # [batch, 128, 626]
        x = self.seq_reduction(x)  # [batch, 128, 156]
        x = x.transpose(1, 2)  # [batch, 156, 128]
        
        return x
