import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple

# ============================================
# 核心模組：MultiScale CNN with Downsampling
# ============================================
class MultiScaleCNN(nn.Module):
    """
    多尺度 CNN: 捕捉不同時間尺度的音頻事件
    同時進行時間下採樣 (640 -> 156) 和特徵降維 (768 -> 128)
    """
    def __init__(
        self,
        input_dim: int = 768,
        output_dim: int = 128,
        input_seq_len: int = 640,
        output_seq_len: int = 156,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        # 計算下採樣率 (約 4.1)
        self.downsample_rate = input_seq_len / output_seq_len
        
        # 分配輸出維度給不同尺度
        dim_short = output_dim // 4     # 32
        dim_medium = output_dim // 4    # 32
        dim_long = output_dim // 4      # 32
        dim_global = output_dim // 4    # 32
        
        # 短時特徵 (檢測瞬間事件，如槍聲、爆炸)
        # 使用 stride 進行下採樣
        self.conv_short = nn.Sequential(
            nn.Conv1d(input_dim, dim_short * 2, kernel_size=3, stride=2, padding=1),  # 640->320
            nn.BatchNorm1d(dim_short * 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(dim_short * 2, dim_short, kernel_size=3, stride=2, padding=1),  # 320->160
            nn.BatchNorm1d(dim_short),
            nn.ReLU()
        )
        
        # 中時特徵 (檢測短事件，如玻璃破碎、狗叫)
        self.conv_medium = nn.Sequential(
            nn.Conv1d(input_dim, dim_medium * 2, kernel_size=7, stride=2, padding=3),  # 640->320
            nn.BatchNorm1d(dim_medium * 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(dim_medium * 2, dim_medium, kernel_size=5, stride=2, padding=2),  # 320->160
            nn.BatchNorm1d(dim_medium),
            nn.ReLU()
        )
        
        # 長時特徵 (檢測持續事件，如警報、引擎聲)
        self.conv_long = nn.Sequential(
            nn.Conv1d(input_dim, dim_long * 2, kernel_size=15, stride=2, padding=7),  # 640->320
            nn.BatchNorm1d(dim_long * 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(dim_long * 2, dim_long, kernel_size=7, stride=2, padding=3),  # 320->160
            nn.BatchNorm1d(dim_long),
            nn.ReLU()
        )
        
        # 全局上下文 (場景理解)
        self.conv_global = nn.Sequential(
            nn.AdaptiveAvgPool1d(160),  # 先池化到中間尺寸
            nn.Conv1d(input_dim, dim_global, kernel_size=1),
            nn.BatchNorm1d(dim_global),
            nn.ReLU()
        )
        
        # 自適應池化到精確的輸出長度
        self.adaptive_pool = nn.AdaptiveAvgPool1d(output_seq_len)
        
        # 特徵融合層
        self.fusion = nn.Sequential(
            nn.Conv1d(output_dim, output_dim, kernel_size=1),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(output_dim, output_dim, kernel_size=1),
            nn.BatchNorm1d(output_dim)
        )
        
        # 可學習的尺度權重
        self.scale_weights = nn.Parameter(torch.ones(4) / 4)
        
    def forward(self, x):
        # x: [batch, time, features] = [batch, 640, 768]
        x = x.transpose(1, 2)  # -> [batch, 768, 640]
        
        # 提取多尺度特徵 (都下採樣到約 160)
        feat_short = self.conv_short(x)    # [batch, 32, ~160]
        feat_medium = self.conv_medium(x)  # [batch, 32, ~160]
        feat_long = self.conv_long(x)      # [batch, 32, ~160]
        feat_global = self.conv_global(x)  # [batch, 32, 160]
        
        # 確保所有特徵有相同的時間維度
        target_len = feat_short.size(2)
        if feat_global.size(2) != target_len:
            feat_global = F.interpolate(feat_global, size=target_len, mode='linear', align_corners=False)
        
        # 加權組合
        weights = F.softmax(self.scale_weights, dim=0)
        multi_scale = torch.cat([
            feat_short * weights[0],
            feat_medium * weights[1],
            feat_long * weights[2],
            feat_global * weights[3]
        ], dim=1)  # [batch, 128, ~160]
        
        # 精確調整到 156
        multi_scale = self.adaptive_pool(multi_scale)  # [batch, 128, 156]
        
        # 融合
        output = self.fusion(multi_scale)
        output = output + multi_scale  # 殘差連接
        
        return output.transpose(1, 2)  # -> [batch, 156, 128]

# ============================================
# 輕量版：深度可分離 CNN (備選方案)
# ============================================
class DepthwiseSeparableCNN(nn.Module):
    """
    輕量級 CNN with downsampling
    用於計算資源受限的場景
    """
    def __init__(
        self,
        input_dim: int = 768,
        output_dim: int = 128,
        input_seq_len: int = 640,
        output_seq_len: int = 156
    ):
        super().__init__()
        
        hidden_dim = 256
        
        self.layers = nn.Sequential(
            # Depthwise with stride
            nn.Conv1d(input_dim, input_dim, kernel_size=5, stride=2, 
                     groups=input_dim, padding=2),  # 640->320
            nn.BatchNorm1d(input_dim),
            nn.ReLU(),
            # Pointwise
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Second block with stride
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=2,
                     groups=hidden_dim, padding=2),  # 320->160
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )
        
        # 精確調整到目標長度
        self.adaptive_pool = nn.AdaptiveAvgPool1d(output_seq_len)
        
    def forward(self, x):
        x = x.transpose(1, 2)  # [batch, 640, 768] -> [batch, 768, 640]
        x = self.layers(x)      # -> [batch, 128, ~160]
        x = self.adaptive_pool(x)  # -> [batch, 128, 156]
        return x.transpose(1, 2)   # -> [batch, 156, 128]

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

# ============================================
# 主模組：CrossAttention + CNN
# ============================================
class CrossAttentionCNN(nn.Module):
    """
    完整的 CrossAttention + CNN 降維模組
    輸入: [BS, 640, 768]
    輸出: [BS, 156, 128]
    """
    def __init__(
        self,
        dit_dim: int = 768,
        beats_dim: int = 768,
        output_dim: int = 128,
        input_seq_len: int = 640,
        output_seq_len: int = 156,
        num_heads: int = 12,
        dropout: float = 0.1,
        use_multi_scale: bool = True,
        temperature_init: float = 1.0
    ):
        super().__init__()
        
        # 確保維度可以被 heads 整除
        assert dit_dim % num_heads == 0, f"dit_dim {dit_dim} must be divisible by num_heads {num_heads}"
        
        # ========== CrossAttention 模組 ==========
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=dit_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer Norm for attention
        self.attn_norm = nn.LayerNorm(dit_dim)
        
        # 可學習的溫度參數（控制 attention 分布）
        self.temperature = nn.Parameter(torch.tensor(temperature_init))
        
        # ========== CNN 降維模組 ==========
        if use_multi_scale:
            self.cnn_projection = MultiScaleCNN(
                input_dim=dit_dim,
                output_dim=output_dim,
                input_seq_len=input_seq_len,
                output_seq_len=output_seq_len,
                dropout_rate=dropout
            )
            # 為 BEATs 創建獨立的 CNN（可選）
            self.beats_cnn = MultiScaleCNN(
                input_dim=beats_dim,
                output_dim=output_dim,
                input_seq_len=input_seq_len,
                output_seq_len=output_seq_len,
                dropout_rate=dropout
            )
        else:
            self.cnn_projection = DepthwiseSeparableCNN(
                input_dim=dit_dim,
                output_dim=output_dim,
                input_seq_len=input_seq_len,
                output_seq_len=output_seq_len
            )
            self.beats_cnn = self.cnn_projection  # 共享權重
        
        # ========== 時序增強模組 ==========
        self.temporal_enhancement = nn.Sequential(
            nn.Conv1d(output_dim, output_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(output_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(output_dim * 2, output_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(output_dim)
        )
        
        # ========== 門控融合機制 ==========
        self.gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid()
        )
        
        # ========== 輸出投影 ==========
        self.output_proj = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 可學習的融合權重
        self.fusion_alpha = nn.Parameter(torch.tensor(0.6))
        
    def forward(
        self,
        dit_features: torch.Tensor,    # [batch, 640, 768]
        beats_features: torch.Tensor,  # [batch, 640, 768]
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        batch_size, seq_len, feat_dim = dit_features.shape
        assert seq_len == 640 and feat_dim == 768, \
            f"Expected input shape [BS, 640, 768], got [{batch_size}, {seq_len}, {feat_dim}]"
        
        # ========== Step 1: CrossAttention ==========
        # 溫度縮放（使 attention 更 sharp 或 smooth）
        scaled_dit = dit_features / self.temperature
        
        # CrossAttention: DiT queries BEATs
        attn_output, attn_weights = self.cross_attention(
            query=scaled_dit,
            key=beats_features,
            value=beats_features,
            need_weights=return_attention
        )
        
        # 殘差連接 + LayerNorm
        attn_output = self.attn_norm(attn_output + dit_features * 0.5)
        
        # ========== Step 2: CNN 降維 + 下採樣 ==========
        # 對 attention 輸出做 CNN 降維和下採樣
        cnn_output = self.cnn_projection(attn_output)  # [batch, 156, 128]
        
        # 對原始 BEATs 也做 CNN 降維和下採樣
        beats_reduced = self.beats_cnn(beats_features)  # [batch, 156, 128]
        
        # ========== Step 3: 時序增強 ==========
        # 增強時序關係
        cnn_output_t = cnn_output.transpose(1, 2)  # [batch, 128, 156]
        temporal_enhanced = self.temporal_enhancement(cnn_output_t)
        temporal_enhanced = temporal_enhanced.transpose(1, 2)  # [batch, 156, 128]
        
        # 殘差
        temporal_enhanced = temporal_enhanced + cnn_output
        
        # ========== Step 4: 門控融合 ==========
        # 計算門控權重
        concat_features = torch.cat([temporal_enhanced, beats_reduced], dim=-1)
        gate = self.gate(concat_features)  # [batch, 156, 128]
        
        # 自適應融合
        alpha = torch.sigmoid(self.fusion_alpha)
        fused_output = gate * temporal_enhanced + (1 - gate) * beats_reduced
        
        # 加權組合
        fused_output = alpha * fused_output + (1 - alpha) * cnn_output
        
        # ========== Step 5: 最終輸出 ==========
        output = self.output_proj(fused_output)  # [batch, 156, 128]
        
        if return_attention:
            return output, attn_weights
        return output, None

class MLPDownsample(nn.Module):
    """
    MLP-based downsample module to replace CNN
    
    Args:
        input_feature: Input feature dimension (e.g., 896)
        output_feature: Output feature dimension (e.g., 128)
    """
    def __init__(self, input_feature: int = 896, output_feature: int = 128):
        super().__init__()
        
        # 計算中間層維度 (input 和 output 的幾何平均)
        # hidden_dim = int((input_feature * output_feature) ** 0.5)
        # 或者可以固定使用某個值，例如 384, 512 等
        hidden_dim = 512
        
        self.mlp = nn.Sequential(
            nn.Linear(input_feature, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_feature)
        )
        
        # self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor, shape (B, T, C_in)
        
        Returns:
            output: Output tensor, shape (B, T, C_out)
        """
        return self.mlp(x)

# ============================================
# 主模組:CrossAttention + CNN
# CrossAttention: Based crossattention
# DownSample: CNNDownsample
# ============================================
class Fusion(nn.Module):
    """
    完整的 CrossAttention + CNN 降維模組
    輸入: [BS, 640, 768]
    輸出: [BS, 156, 128]
    """
    def __init__(
        self,
        dit_dim: int = 768,
        beats_dim: int = 768,
        output_dim: int = 128,
        input_seq_len: int = 640,
        output_seq_len: int = 156,
        num_heads: int = 12,
        dropout: float = 0.1,
        temperature_init: float = 1.0
    ):
        super().__init__()
        
        # 確保維度可以被 heads 整除
        assert dit_dim % num_heads == 0, f"dit_dim {dit_dim} must be divisible by num_heads {num_heads}"
        
        # ========== CrossAttention 模組 ==========
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=dit_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer Norm for attention
        self.attn_norm = nn.LayerNorm(dit_dim)

        # ========== CNN 降維模組 ==========
        self.cnn_projection = CNNDownsample(output_time=output_seq_len, output_feature=output_dim)

    def forward(
        self,
        dit_features: torch.Tensor,    # [batch, 640, 768]
        beats_features: torch.Tensor,  # [batch, 640, 768]
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        batch_size, seq_len, feat_dim = dit_features.shape
        assert seq_len == 640 and feat_dim == 768, \
            f"Expected input shape [BS, 640, 768], got [{batch_size}, {seq_len}, {feat_dim}]"
        
        # ========== Step 1: CrossAttention ==========
        # CrossAttention: DiT queries BEATs
        attn_output, attn_weights = self.cross_attention(
            query=dit_features,
            key=beats_features,
            value=beats_features
        )

        # LayerNorm
        attn_output = self.attn_norm(attn_output)
        
        # ========== Step 2: 下採樣 ==========
        # 對 attention 輸出做 CNN 降維和下採樣
        output = self.cnn_projection(attn_output)  # [batch, 156, 128]
        

        return output




# ============================================
# 主模組：concate + Downsample
# ============================================
class DownFusion(nn.Module):
    """
    融合 DiT 和 Beats 特征

    Inputs:
        Beats: [BS, 156, 768]
        DiT: [BS, 156, 128]
    Output:
        - Fused: [BS, 156, 128]
    """
    def __init__(
        self,
        input_feature: int = 896,
        output_dim: int = 128,
        output_seq_len: int = 156,
        dropout_rate: float = 0.2,
        downsample = "mlp"
    ):
        super().__init__()
        self.output_dim = output_dim
        self.output_seq_len = output_seq_len
        self.downsample = downsample
        
        # ========== Concate 模組 ==========
        # ========== Dropout Layer ==========
        self.dropout = nn.Dropout(dropout_rate)

        # ========== 降維模組 ==========
        # CNN
        if self.downsample == "cnn":
            self.projection = CNNDownsample(
                input_feature=input_feature, 
                output_time=output_seq_len, 
                output_feature=output_dim
            )
        # MLP 
        elif self.downsample == "mlp":
            self.projection = MLPDownsample(
                input_feature=input_feature,  # 128 + 768
                output_feature=output_dim
            )
        else:
            self.projection = nn.Linear(input_feature, output_dim)

    def forward(
        self,
        dit_features: torch.Tensor,   
        beats_features: torch.Tensor,  
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        # ========== Step 1: Concatenate ==========
        # Concatenate on the feature dimension: [BS, 156, 128] + [BS, 156, 768] -> [BS, 156, 896]
        x = torch.cat((dit_features, beats_features), dim=-1)

        #========== Step 2: Dropout ==========
        x = self.dropout(x)
        
        # ========== Step 2: DownSample ==========
        # MLP
        output = self.projection(x)

        return output
    


# ============================================
# 主模組： First gating selection, then attention fusion 
# ============================================
class AdaptiveFusionModule(nn.Module):
    """
    方案 B:先門控選擇，後注意力融合
    輸入：兩個特徵 [batch_size, seq_len, dim]
    """
    def __init__(self, 
                 dim=768, 
                 seq_len=626,
                 gate_hidden_ratio=0.5,
                 num_heads=8,
                 dropout=0.5,
                 use_gate_regularization=True):
        super(AdaptiveFusionModule, self).__init__()
        
        self.dim = dim
        self.seq_len = seq_len
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_gate_regularization = use_gate_regularization
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        # ===== 階段 1：動態門控網絡 =====
        gate_hidden_dim = int(dim * gate_hidden_ratio)
        self.gate_network = nn.Sequential(
            nn.Linear(dim * 2, dim),           # 輸入：拼接後的全局特徵
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(dim, gate_hidden_dim),
            nn.LayerNorm(gate_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(gate_hidden_dim, 1),
            nn.Sigmoid()                        # 輸出 α ∈ (0, 1)
        )
        
        # ===== 階段 3：Cross-Attention 模塊 =====
        # Query 來自初步融合特徵
        self.query_proj = nn.Linear(dim, dim)
        
        # Key 和 Value 來自原始特徵拼接
        self.key_proj = nn.Linear(dim * 2, dim)
        self.value_proj = nn.Linear(dim * 2, dim)
        
        # 輸出投影
        self.out_proj = nn.Linear(dim, dim)
        
        # LayerNorm 和 Dropout
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        
        # FFN (Feed-Forward Network) - 可選，用於進一步特徵變換
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化權重"""
        # 門控網絡最後一層偏置設為 0，使初始 α 接近 0.5
        nn.init.constant_(self.gate_network[-2].bias, 0.0)
        
        # Attention 投影層使用 Xavier 初始化
        for module in [self.query_proj, self.key_proj, self.value_proj, self.out_proj]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, beats_feat, dit_feat):
        """
        Args:
            beats_feat: [batch_size, seq_len, dim] - Beats 特徵
            dit_feat: [batch_size, seq_len, dim] - DiT 特徵
        
        Returns:
            fused_feat: [batch_size, seq_len, dim] - 融合後的特徵
            alpha: [batch_size, 1] - 學習到的權重
            attn_weights: [batch_size, num_heads, seq_len, seq_len] - 注意力權重（用於可視化）
        """
        batch_size, seq_len, dim = beats_feat.shape
        
        # ========== 階段 1：動態門控 ==========
        # 全局平均池化：[B, seq_len, dim] → [B, dim]
        beats_global = beats_feat.mean(dim=1)  # [B, dim]
        dit_global = dit_feat.mean(dim=1)      # [B, dim]
        
        # 拼接全局特徵
        concat_global = torch.cat([beats_global, dit_global], dim=1)  # [B, 2*dim]
        
        # 通過門控網絡得到 α
        alpha = self.gate_network(concat_global)  # [B, 1]
        
        # ========== 階段 2：初步加權融合 ==========
        # alpha: [B, 1] → [B, 1, 1] for broadcasting
        alpha_expanded = alpha.unsqueeze(1)  # [B, 1, 1]
        
        f_init = alpha_expanded * beats_feat + (1 - alpha_expanded) * dit_feat  # [B, seq_len, dim]
        
        # ========== 階段 3：Cross-Attention 精煉 ==========
        # 3.1 生成 Q, K, V
        Q = self.query_proj(f_init)  # [B, seq_len, dim]
        
        # 拼接原始特徵作為 K, V 的來源
        concat_feat = torch.cat([beats_feat, dit_feat], dim=-1)  # [B, seq_len, 2*dim]
        K = self.key_proj(concat_feat)  # [B, seq_len, dim]
        V = self.value_proj(concat_feat)  # [B, seq_len, dim]
        
        # 3.2 多頭注意力計算
        attn_output, attn_weights = self._multi_head_attention(Q, K, V)
        
        # 3.3 輸出投影 + Dropout
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)
        
        # 3.4 殘差連接 + LayerNorm
        f_refined = self.norm1(f_init + attn_output)
        
        # ========== 階段 4：FFN（可選） ==========
        ffn_output = self.ffn(f_refined)
        f_final = self.norm2(f_refined + ffn_output)
        
        return f_final, alpha, attn_weights
    
    def _multi_head_attention(self, Q, K, V):
        """
        多頭注意力機制
        Args:
            Q, K, V: [batch_size, seq_len, dim]
        Returns:
            output: [batch_size, seq_len, dim]
            attn_weights: [batch_size, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, dim = Q.shape
        
        # Reshape 成多頭形式：[B, seq_len, dim] → [B, num_heads, seq_len, head_dim]
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 計算注意力分數：[B, num_heads, seq_len, seq_len]
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Softmax 歸一化
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 加權求和：[B, num_heads, seq_len, head_dim]
        attn_output = torch.matmul(attn_weights, V)
        
        # 合併多頭：[B, num_heads, seq_len, head_dim] → [B, seq_len, dim]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        
        return attn_output, attn_weights
    
    def get_gate_regularization_loss(self, alpha):
        """
        門控正則化損失：防止 α 過於極端
        鼓勵 α 接近 0.5（兩者平衡）
        """
        if not self.use_gate_regularization:
            return 0.0
        
        # L_gate = |α - 0.5|
        return torch.abs(alpha - 0.5).mean()

    def sample():
        # 設定參數
        batch_size = 4
        seq_len = 626
        dim = 768
        
        # 建立模型
        fusion_model = AdaptiveFusionModule(
            dim=dim,
            seq_len=seq_len,
            gate_hidden_ratio=0.5,
            num_heads=8,
            dropout=0.1,
            use_gate_regularization=True
        )
        
        # 移動到 GPU（如果有）
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        fusion_model = fusion_model.to(device)
        
        # 生成假資料
        beats_feat = torch.randn(batch_size, seq_len, dim).to(device)
        dit_feat = torch.randn(batch_size, seq_len, dim).to(device)
        
        # 前向傳播
        fused_feat, alpha, attn_weights = fusion_model(beats_feat, dit_feat)
        
        print("=" * 50)
        print("輸入形狀:")
        print(f"  Beats 特徵: {beats_feat.shape}")
        print(f"  DiT 特徵: {dit_feat.shape}")
        print("\n輸出形狀:")
        print(f"  融合特徵: {fused_feat.shape}")
        print(f"  門控權重 α: {alpha.shape}")
        print(f"  注意力權重: {attn_weights.shape}")
        print("\n學習到的權重值:")
        print(f"  α 值: {alpha.squeeze().detach().cpu().numpy()}")
        print(f"  (1-α) 值: {(1-alpha).squeeze().detach().cpu().numpy()}")
        print("=" * 50)
        
        # 計算參數量
        total_params = sum(p.numel() for p in fusion_model.parameters())
        trainable_params = sum(p.numel() for p in fusion_model.parameters() if p.requires_grad)
        print(f"\n總參數量: {total_params:,}")
        print(f"可訓練參數量: {trainable_params:,}")
        
        # 測試門控正則化損失
        gate_loss = fusion_model.get_gate_regularization_loss(alpha)
        print(f"\n門控正則化損失: {gate_loss.item():.4f}")

