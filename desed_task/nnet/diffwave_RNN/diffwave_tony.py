import numpy as np
import torch
from torch import nn as nn
import torch.nn.functional as F

from src.diffwave.model import DiffWave
from src.diffwave.params import params

from src.tool.tool import audio_to_mel

class Diffwave_tony(nn.Module):
    def __init__(self, ckpt_path = None, from_ckpt = False):
        super(Diffwave_tony, self).__init__()

        self.model = DiffWave(params)

        # Noise
        beta = np.array(params.noise_schedule)
        noise_level = np.cumprod(1 - beta)  
        self.noise_level = torch.tensor(noise_level.astype(np.float32))

        # loss function
        self.loss_fn = nn.L1Loss()

        # Checkpoint path
        self.ckpt_path = ckpt_path
        self.from_ckpt = from_ckpt

        # 載入權重並凍結參數
        if self.from_ckpt and self.ckpt_path:
            restored = self.restore_from_checkpoint(self.ckpt_path)
            if restored:
                self.freeze()

        # 加入線性層：將 time 從 626 → 156
        self.time_compression = nn.Linear(626, 156)

    def restore_from_checkpoint(self, path):
        try:
            checkpoint = torch.load(path, map_location='cpu')
            self.load_state_dict(checkpoint)
            print(f"✅ Restored from checkpoint: {path}")
            return True
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {path}")
            print(f"Error: {e}")
            return False

    def freeze(self):
        """Freeze all parameters"""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()  # 切換為 eval 模式（禁用 dropout, BN 等）

    def _post_processing(self, feature):
        # x: [B, 1, 128, 626]
        # → 去掉 channel，轉為 [B, 128, 626]
        feature = feature.squeeze(1)

        # 線性壓縮 time 軸：626 → 156
        feature = self.time_compression(feature)  # [B, 128, 156]

        # 轉為 [B, 156, 128]（符合分類器輸入格式）
        feature = feature.transpose(1, 2)         # [B, time, mel]

        return feature
    
    def forward(self, audio, t = 9):
        # get batch size
        B, T = audio.shape
        device = audio.device
        noise_level = self.noise_level.to(device)

        if isinstance(t, int):
            t = torch.full((B,), t, dtype=torch.long, device=device)

        # t = torch.full((batch_size,), 9, device=audio.device, dtype=torch.long)
        # noise_scale = self.noise_level[t].unsqueeze(1)
        # noise_scale_sqrt = noise_scale**0.5
        # 加入 noise
        noise_scale = noise_level[t].view(B, 1)
        noise = torch.randn_like(audio)
        noisy_audio = noise_scale.sqrt() * audio + ((1.0 - noise_scale) ** 0.5) * noise

        predicted = self.model(noisy_audio, t, None)

        # 移除channel 通道
        predicted = predicted.squeeze(1)

        # Loss: 調整為直接預測原音檔
        p_loss = self.loss_fn(audio, predicted)

        # predicted_noise to feature
        feature = audio_to_mel(predicted)
        feature = self._post_processing(feature)
        
        return feature, p_loss
