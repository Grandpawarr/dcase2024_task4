"""
Standard DDPM feature extractor.

加噪（q_sample）+ 隨機 timestep，從凍結 UNet 抽中間層特徵。
共用骨架見 base_ddpm.BaseLitDDPM。
"""

import torch

from denoising_diffusion_pytorch import GaussianDiffusion

from .base_ddpm import BaseLitDDPM, _eval_noise


class StandardLitDDPM(BaseLitDDPM):
    def _build_diffusion(self, config):
        # freq_bins 從 yaml 讀（預設 128）；time 軸 = 實際餵給 UNet 的長度
        freq_bins = config['params'].get('image_size', [128])[0]
        image_size = [freq_bins, self.pad_frames if self.whole_clip else self.chunk_size]
        return GaussianDiffusion(
            self.model,
            image_size=image_size,
            timesteps=config['params']['timesteps'],
            sampling_timesteps=config['params'].get('sampling_timesteps', None),
            objective=config['params'].get('objective', 'pred_noise'),
            beta_schedule=config['params'].get('beta_schedule', 'cosine'),
        )

    def extract_features(self, x, t, block_layers=None):
        if block_layers is None:
            block_layers = self.block_layers

        # Add noise：eval 用固定噪聲（可重現），train 維持隨機（augmentation）
        # feature_noise_avg>1 時（僅 eval）對 K 組噪聲各跑一次再平均，降低 ε 造成的特徵變異。
        k = 1 if self.training else max(1, self.feature_noise_avg)
        acc = None
        for i in range(k):
            noise = None if self.training else _eval_noise(x, self.eval_noise_seed + i)
            x_t = self.diffusion.q_sample(x, t, noise=noise)
            # 只有「外層沒關掉 grad」且「有參數要訓練」時才建計算圖。
            # ⚠ 不可用 torch.enable_grad()：它會覆蓋外層的 no_grad，而 mean-teacher 的
            #    teacher 分支正是包在 no_grad 裡（sed_trainer_pretrained.py:453），
            #    覆蓋掉會讓 teacher 也保存 mid_attn 的注意力矩陣，記憶體直接翻倍。
            if torch.is_grad_enabled() and any(
                p.requires_grad for p in self.model.parameters()
            ):
                bf = self.model(x_t, t, return_blocks_features=True)
            else:
                with torch.no_grad():
                    bf = self.model(x_t, t, return_blocks_features=True)
            acc = list(bf) if acc is None else [a + b for a, b in zip(acc, bf)]
        blocks_features = acc if k == 1 else [a / k for a in acc]

        num_layers = len(blocks_features)
        if num_layers == 0:
            raise RuntimeError("❌ No decoder features returned from UNet!")

        result = {}
        for bl in block_layers:
            if bl >= num_layers:
                raise RuntimeError(f"❌ block_layer {bl} >= num_layers {num_layers}!")
            result[bl] = blocks_features[bl]

        return result


# backward-compat 別名（舊 import `from .ddpm import LitDDPM` 仍可用）
LitDDPM = StandardLitDDPM
