
import numpy as np
import os
import torch
import torchaudio

from argparse import ArgumentParser

from diffwave.params import AttrDict, params as base_params
from diffwave.model import DiffWave

# Copyright 2020 LMNT, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import numpy as np
import os
import torch
import torchaudio
from torchaudio.transforms import MelSpectrogram
from argparse import ArgumentParser
from diffwave.params import AttrDict, params as base_params
from diffwave.model import DiffWave
from pytorch_lightning import LightningModule

class DiffWaveLightning(LightningModule):
    def __init__(self, params):
        super().__init__()
        self.params = AttrDict(params)
        self.model = DiffWave(self.params)

    def forward(self, noisy_audio, t, spectrogram=None):
        return self.model(noisy_audio, t, spectrogram)

models = {}

def predict(spectrogram=None, ckpt_path=None, params=None, device=torch.device('cuda'), fast_sampling=False):
    # 載入模型
    if not ckpt_path in models:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        lightning_model = DiffWaveLightning.load_from_checkpoint(ckpt_path, params=params)
        model = lightning_model.model.to(device)
        model.eval()
        models[ckpt_path] = model

    model = models[ckpt_path]
    model.params.override(params)
    with torch.no_grad():
        training_noise_schedule = np.array(model.params.noise_schedule)
        inference_noise_schedule = np.array(model.params.inference_noise_schedule) if fast_sampling else training_noise_schedule
        
        talpha = 1 - training_noise_schedule
        talpha_cum = np.cumprod(talpha)
        
        beta = inference_noise_schedule
        alpha = 1 - beta
        alpha_cum = np.cumprod(alpha)

        T = []
        for s in range(len(inference_noise_schedule)):
            for t in range(len(training_noise_schedule) - 1):
                if talpha_cum[t+1] <= alpha_cum[s] <= talpha_cum[t]:
                    twiddle = (talpha_cum[t]**0.5 - alpha_cum[s]**0.5) / (talpha_cum[t]**0.5 - talpha_cum[t+1]**0.5)
                    T.append(t + twiddle)
                    break
        T = np.array(T, dtype=np.float32)

        if not model.params.unconditional:
            if spectrogram is None:
                raise ValueError("Spectrogram or audio_path must be provided for conditional generation")
            if len(spectrogram.shape) == 2:
                spectrogram = spectrogram.unsqueeze(0)
            spectrogram = spectrogram.to(device)
            audio = torch.randn(spectrogram.shape[0], model.params.hop_samples * spectrogram.shape[-1], device=device)
        else:
            audio = torch.randn(1, params.audio_len, device=device)
        
        noise_scale = torch.from_numpy(alpha_cum**0.5).float().unsqueeze(1).to(device)

        for n in range(len(alpha) - 1, -1, -1):
            c1 = 1 / alpha[n]**0.5
            c2 = beta[n] / (1 - alpha_cum[n])**0.5
            audio = c1 * (audio - c2 * model(audio, torch.tensor([T[n]], device=audio.device), spectrogram).squeeze(1))
            if n > 0:
                noise = torch.randn_like(audio)
                sigma = ((1.0 - alpha_cum[n-1]) / (1.0 - alpha_cum[n]) * beta[n])**0.5
                audio += sigma * noise
            audio = torch.clamp(audio, -1.0, 1.0)

    return audio, model.params.sample_rate
