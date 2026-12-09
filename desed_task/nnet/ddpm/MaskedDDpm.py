"""
Masked DDPM feature extractor (MAE / BEATs 風格)。

訓練時 patch-mask + 只在 masked 區域算 loss（MaskedGaussianDiffusion.p_losses）；
抽特徵時不加噪、t=0、三通道輸入（x, x, mask=0）。
共用骨架見 base_ddpm.BaseLitDDPM。

注意：使用此變體時，UNet 的 channels 必須設為 3（見 ddpm.yaml 註解）。
"""

import torch
import torch.nn as nn

from denoising_diffusion_pytorch import GaussianDiffusion

from .base_ddpm import BaseLitDDPM


class PatchMasker(nn.Module):
    def __init__(self, patch_size=(8, 4), mask_ratio=0.75):
        super().__init__()
        self.ph, self.pw = patch_size
        self.mask_ratio = mask_ratio

    def forward(self, x):
        B, C, F, T = x.shape
        num_h, num_w = F // self.ph, T // self.pw
        num_patches = num_h * num_w
        num_masked = int(num_patches * self.mask_ratio)

        mask_flat = torch.zeros(B, num_patches, device=x.device)
        for i in range(B):
            idx = torch.randperm(num_patches, device=x.device)[:num_masked]
            mask_flat[i, idx] = 1.0

        mask = mask_flat.view(B, 1, num_h, num_w)
        mask = mask.repeat_interleave(self.ph, dim=2).repeat_interleave(self.pw, dim=3)
        return mask  # (B, 1, F, T), 1=masked


class MaskedGaussianDiffusion(GaussianDiffusion):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.patch_masker = PatchMasker(patch_size=(8, 4), mask_ratio=0.75)

    def p_losses(self, x_start, t, noise=None, **kwargs):
        noise = torch.randn_like(x_start) if noise is None else noise

        # 1. 標準加噪
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        # 2. 生成 mask
        mask = self.patch_masker(x_start)  # (B, 1, F, T)

        # 3. 組合輸入: masked區域用noisy，visible區域用原始
        x_input = x_noisy * mask + x_start * (1.0 - mask)
        x_visible = x_start * (1.0 - mask)   # visible區域原始值，masked區域=0

        # 4. 三通道輸入
        unet_input = torch.cat([x_input, x_visible, mask], dim=1)  # (B, 3, F, T)

        # 5. UNet 預測
        predicted = self.model(unet_input, t)

        # 6. 只在 masked 區域算 loss
        predicted = predicted[:, :1, :, :]  # 只取對應 x_input 的 noise 預測
        diff = (predicted - noise) ** 2
        loss = (diff * mask).sum() / (mask.sum() + 1e-8)

        return loss


class MaskedLitDDPM(BaseLitDDPM):
    def _build_diffusion(self, config):
        # time 軸強制等於 chunk_size，與 standard 一致
        freq_bins = config['params'].get('image_size', [128])[0]
        image_size = [freq_bins, self.chunk_size]
        return MaskedGaussianDiffusion(
            self.model,
            image_size=image_size,
            timesteps=config['params']['timesteps'],
            sampling_timesteps=config['params'].get('sampling_timesteps', None),
            objective=config['params'].get('objective', 'pred_noise'),
            beta_schedule=config['params'].get('beta_schedule', 'cosine'),
        )

    def extract_features(self, x, t, block_layers=None):
        """
        BEATs-style inference：完整輸入、無加噪、無 patch mask。

        - 不用傳入的 t（改用 t=0：zero-noise step，UNet 仍需要 t 作 conditioning）
        - mask 全 0（全 visible，對應 BEATs 不遮 patch）
        - unet_input 直接由乾淨 x 組成（x, x, mask=0）
        """
        if block_layers is None:
            block_layers = self.block_layers

        B, C, Fr, T = x.shape

        # mask 全 0 → 不遮任何 patch；x_input = x_visible = x
        mask = torch.zeros(B, 1, Fr, T, device=x.device)
        unet_input = torch.cat([x, x, mask], dim=1)  # (B, 3, Fr, T)
        t0 = torch.zeros(B, dtype=torch.long, device=x.device)

        with torch.no_grad():
            blocks_features = self.model(unet_input, t0, return_blocks_features=True)

        num_layers = len(blocks_features)
        if num_layers == 0:
            raise RuntimeError("❌ No decoder features returned from UNet!")

        result = {}
        for bl in block_layers:
            if bl >= num_layers:
                raise RuntimeError(f"❌ block_layer {bl} >= num_layers {num_layers}!")
            result[bl] = blocks_features[bl]

        return result


# backward-compat 別名
LitDDPM = MaskedLitDDPM
