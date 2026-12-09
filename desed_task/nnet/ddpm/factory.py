"""
依 config 建立 DDPM 特徵抽取器與 SED head。

取代原本「靠註解掉 import 來切換實作」的脆弱做法：
    ddpm.yaml:
        ddpm_variant: "standard"   # or "masked"
        sed_head:     "projection" # or "weighted_fusion"
"""

from .ddpm import StandardLitDDPM
from .MaskedDDpm import MaskedLitDDPM
from .SED_head import (
    UNetToSEDProjection,
    UNetToSEDProjectionFDY,
    UNetToSEDPatchify,
    WeightedLayerFusion01,
)


DDPM_VARIANTS = {
    "standard": StandardLitDDPM,
    "masked": MaskedLitDDPM,
}

SED_HEADS = {
    "projection": UNetToSEDProjection,
    "fdy": UNetToSEDProjectionFDY,
    "patchify": UNetToSEDPatchify,
    "weighted_fusion": WeightedLayerFusion01,
}


def build_ddpm_feature(config):
    """依 config['ddpm_variant'] 建立 DDPM 特徵抽取器（預設 standard）。"""
    variant = config.get("ddpm_variant", "standard")
    if variant not in DDPM_VARIANTS:
        raise ValueError(
            f"Unknown ddpm_variant '{variant}'. Choose from {list(DDPM_VARIANTS)}"
        )
    print(f"[factory] ddpm_variant = {variant}")
    return DDPM_VARIANTS[variant](config=config)


def build_sed_head(
    name="projection",
    *,
    in_channels=128,
    freq_bins=32,
    out_feats=128,
    target_frames=156,
    n_blocks=1,
    freq_patches=4,
    time_patch=1,
):
    """
    依名稱建立 SED head（預設 projection）。

    兩種 head 的輸入契約一致：forward 都吃「list of block-feature tensors」。
      - projection      : 單 block head，使用 list 的最後一個 block。
      - fdy             : projection 的動態版，池化前多插一個 Dynamic_conv2d（FDY.py）
                          讓 kernel 依 frequency 動態組合，其餘同 projection。
      - patchify        : DiT 風格 patchify（Conv2d, stride=kernel），頻率切 freq_patches
                          塊收進 channel、不平均，序列軸保持真時間軸。freq_patches/time_patch
                          來自 ddpm.yaml 的 patchify 區塊；其他 head 忽略這兩個參數。
      - weighted_fusion : 對 n_blocks 個 block 做可學習加權融合。
                          這裡用統一的 (in_channels, freq_bins) 建 layer_configs；
                          若各 block 的 channel/freq 不同，需改成 per-block 設定。
    """
    if name not in SED_HEADS:
        raise ValueError(f"Unknown sed_head '{name}'. Choose from {list(SED_HEADS)}")

    if name == "projection":
        return UNetToSEDProjection(
            in_channels=in_channels,
            freq_bins=freq_bins,
            out_feats=out_feats,
            target_frames=target_frames,
        )

    if name == "fdy":
        return UNetToSEDProjectionFDY(
            in_channels=in_channels,
            freq_bins=freq_bins,
            out_feats=out_feats,
            target_frames=target_frames,
        )

    if name == "patchify":
        return UNetToSEDPatchify(
            in_channels=in_channels,
            freq_bins=freq_bins,
            out_feats=out_feats,
            target_frames=target_frames,
            freq_patches=freq_patches,
            time_patch=time_patch,
        )

    layer_configs = tuple((in_channels, freq_bins) for _ in range(n_blocks))
    return WeightedLayerFusion01(
        layer_configs=layer_configs,
        out_feats=out_feats,
        target_frames=target_frames,
    )
