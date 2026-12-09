import torch
import torch.nn as nn
import torch.nn.functional as F

from ..fdy.FDY import Dynamic_conv2d


class WeightedLayerFusion01(nn.Module):
    """
    多個 UNet block 的可學習加權融合 → [bs, out_feats, target_frames]。

    每層用 Conv2d(in_ch, out_feats, kernel=(freq_bins, 1)) 做 freq×channel 聯合投影
    （每個 freq bin 對每個 output channel 有獨立權重，不做平均），時間軸對齊到
    unified_frames，再以 softmax 權重相加。

    layer_configs: 每層 (in_channels, freq_bins)，順序需與 forward 的 feats 一致。
    """

    def __init__(self, layer_configs=((128, 32),), out_feats=128,
                 unified_frames=157, target_frames=156):
        super().__init__()
        self.unified_frames = unified_frames
        self.target_frames = target_frames
        self.freq_channel_projs = nn.ModuleList([
            nn.Conv2d(in_ch, out_feats, kernel_size=(freq_bins, 1))
            for in_ch, freq_bins in layer_configs
        ])
        # 融合權重 logits，forward 中 softmax 保證 Σw=1
        self.layer_weights = nn.Parameter(torch.ones(len(layer_configs)))

    def _project_layer(self, x, idx):
        # [bs, in_ch, freq_bins, T] → [bs, out_feats, unified_frames]
        x = self.freq_channel_projs[idx](x).squeeze(2)  # [bs, out_feats, T]
        if x.size(2) != self.unified_frames:
            x = F.interpolate(x, size=self.unified_frames, mode='linear', align_corners=False)
        return x

    def forward(self, feats):
        # feats: list of block tensors [bs, in_ch, freq_bins, T]，順序對應 layer_configs
        assert len(feats) == len(self.freq_channel_projs), (
            f"收到 {len(feats)} 個 block，但 layer_configs 定義了 {len(self.freq_channel_projs)} 個"
        )
        weights = torch.softmax(self.layer_weights, dim=0)
        fused = sum(weights[i] * self._project_layer(x, i) for i, x in enumerate(feats))
        if fused.size(2) != self.target_frames:
            fused = F.interpolate(fused, size=self.target_frames, mode='linear', align_corners=False)
        return fused  # [bs, out_feats, target_frames]


class UNetToSEDProjection(nn.Module):
    """
    單一 UNet block 的 2D 特徵 → SED 的 1D 時序特徵 [bs, out_feats, target_frames]。

    流程：channel-time attention → freq 池化(壓成 1) → channel 投影 → 時間插值對齊。
    """

    def __init__(self, in_channels=128, freq_bins=32, out_feats=128, target_frames=156):
        super().__init__()
        self.target_frames = target_frames
        # 每個 channel 在每個 time frame 的重要性權重
        self.channel_temporal_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(freq_bins, 1)),
            nn.Sigmoid(),
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.channel_proj = nn.Conv1d(in_channels, out_feats, kernel_size=1)

    def forward(self, feats):
        # 統一契約：吃 list of block features，單 block head 取最後一個（也容忍單一 tensor）
        x = feats[-1] if isinstance(feats, (list, tuple)) else feats  # [bs, C, freq, T]
        x = x * self.channel_temporal_attention(x)  # 加權 [bs, C, freq, T]
        x = self.freq_pool(x).squeeze(2)             # [bs, C, T]
        x = self.channel_proj(x)                     # [bs, out_feats, T]
        if x.shape[2] != self.target_frames:
            x = F.interpolate(x, size=self.target_frames, mode='linear', align_corners=False)
        return x  # [bs, out_feats, target_frames]


class UNetToSEDProjectionFDY(nn.Module):
    """
    UNetToSEDProjection 的動態（frequency-adaptive）版本。

    差別只在 freq 池化「之前」多插一個 Dynamic_conv2d（FDY.py），讓 conv kernel
    依 frequency 動態組合，藉此在池化前先讓 head 感知/利用 freq 軸的結構，
    而不是像原版一路把 freq 軸平均掉。池化之後的 tail（freq_pool → channel_proj →
    時間插值）與 UNetToSEDProjection 完全相同。
    """

    def __init__(self, in_channels=128, freq_bins=32, out_feats=128, target_frames=156):
        super().__init__()
        self.target_frames = target_frames
        # FDY.py 的張量慣例是 [bs, C, frames, freqs]（frame=dim2, freq=dim3），
        # 跟這個 repo 頭部用的 [bs, C, freq, T] 剛好軸互換，forward 裡會先 transpose 再轉回來。
        # pool_dim="time" → attention2d 對 dim2(=frame，轉置後) 做 mean，attention 留在 freq 軸上，
        # 這樣才是「frequency-dynamic」：kernel 權重隨 frequency 變化。
        self.fdy = Dynamic_conv2d(
            in_channels, in_channels, kernel_size=3, stride=1, padding=1, pool_dim="time",
        )
        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU()
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.channel_proj = nn.Conv1d(in_channels, out_feats, kernel_size=1)

    def forward(self, feats):
        # 統一契約：吃 list of block features，單 block head 取最後一個（也容忍單一 tensor）
        x = feats[-1] if isinstance(feats, (list, tuple)) else feats  # [bs, C, freq, T]
        # ponytail: 這個 transpose 是刻意的——橋接 FDY.py 的 [bs,C,frames,freqs] 軸序
        # 跟這裡 [bs,C,freq,T] 軸序的落差，不要用別的 pool_dim 去繞過它。
        x = x.transpose(2, 3)          # [bs, C, T, freq]
        x = self.fdy(x)                # [bs, C, T, freq]，kernel 依 freq 動態組合
        x = self.relu(self.norm(x))
        x = x.transpose(2, 3)          # 轉回 [bs, C, freq, T]
        x = self.freq_pool(x).squeeze(2)  # [bs, C, T]
        x = self.channel_proj(x)          # [bs, out_feats, T]
        if x.shape[2] != self.target_frames:
            x = F.interpolate(x, size=self.target_frames, mode='linear', align_corners=False)
        return x  # [bs, out_feats, target_frames]


class UNetToSEDPatchify(nn.Module):
    """
    DiT 風格的 patchify head：UNet 特徵圖 [bs, C, freq, T] → [bs, out_feats, target_frames]，
    但**不把頻率軸平均掉**。

    DiT 的 PatchEmbed 就是「stride = kernel 的 Conv2d」，這裡照抄，只改兩件事：
      1. patch 只切頻率軸（time_patch 預設 1）—— UNet 出來的時間軸已經降採樣 4 倍
         (626→157, 每格 64ms)，再沿時間切 patch 會直接吃掉事件邊界。
      2. 切出來的 freq patch 收進 channel 維而不是攤成 token 序列，序列軸保持
         **真時間軸**。DiT 的 token_layout='raw' 是 freq-major（index = freq×w + time），
         時序是亂的（見 reports/dit_report.md §1），不要複製那個部分。

    與既有 head 的關係：
      - projection / fdy : freq_pool 把頻率平均掉（丟資訊）
      - weighted_fusion  : Conv2d(kernel=(freq_bins,1)) ≡ 本 head 的 freq_patches=1
      - 本 head          : freq_patches=N → 每個頻帶保證分到 out_feats/N 個 channel，
                           頻帶結構不會在投影時被混掉（結構先驗，非更強的表達力）
    """

    def __init__(self, in_channels=128, freq_bins=32, out_feats=128,
                 target_frames=156, freq_patches=4, time_patch=1):
        super().__init__()
        assert freq_bins % freq_patches == 0, \
            f"freq_bins={freq_bins} 不能被 freq_patches={freq_patches} 整除"
        assert out_feats % freq_patches == 0, \
            f"out_feats={out_feats} 不能被 freq_patches={freq_patches} 整除"
        self.target_frames = target_frames
        self.freq_patches = freq_patches
        self.dim_per_patch = out_feats // freq_patches
        self.proj = nn.Conv2d(
            in_channels, self.dim_per_patch,
            kernel_size=(freq_bins // freq_patches, time_patch),
            stride=(freq_bins // freq_patches, time_patch),
        )

    def forward(self, feats):
        # 統一契約：吃 list of block features，取最後一個（也容忍單一 tensor）
        x = feats[-1] if isinstance(feats, (list, tuple)) else feats  # [bs, C, freq, T]
        x = self.proj(x)                     # [bs, D, freq_patches, T']
        x = x.transpose(1, 2).flatten(1, 2)  # [bs, freq_patches*D, T']，同頻帶的 channel 連續
        if x.shape[2] != self.target_frames:
            x = F.interpolate(x, size=self.target_frames, mode='linear', align_corners=False)
        return x  # [bs, out_feats, target_frames]


if __name__ == "__main__":
    # ponytail: 唯一的 runnable self-check，跑一次 forward 確認 shape 正確、transpose 沒轉錯軸。
    head = UNetToSEDProjectionFDY()
    dummy = [torch.randn(2, 128, 32, 157)]  # list contract，[bs, C, freq, T]
    out = head(dummy)
    assert out.shape == (2, 128, 156), f"unexpected output shape: {out.shape}"
    print("UNetToSEDProjectionFDY self-check OK, output shape:", tuple(out.shape))

    # ponytail: patchify head 的唯一非平凡性質 —— 頻帶結構不會被混掉。
    # 只擾動最高頻那一塊，band 0 的 channel 必須完全不動、band 3 必須改變。
    ph = UNetToSEDPatchify(freq_patches=4)
    x = torch.randn(2, 128, 32, 157)
    x2 = x.clone()
    x2[:, :, 24:, :] += 5.0                      # 只動最高的 8 個 freq bin
    o1, o2 = ph([x]), ph([x2])
    assert o1.shape == (2, 128, 156), f"unexpected output shape: {o1.shape}"
    D = ph.dim_per_patch
    assert torch.allclose(o1[:, :D], o2[:, :D], atol=1e-6), "band 0 不該被高頻影響"
    assert not torch.allclose(o1[:, 3 * D:], o2[:, 3 * D:], atol=1e-3), "band 3 應該要有反應"
    print("UNetToSEDPatchify self-check OK, output shape:", tuple(o1.shape))
