import torch
import torchaudio
from torchaudio.transforms import InverseMelScale, GriffinLim, MelSpectrogram

# 假設 feat_params 已經定義好
feat_params = {
    "sample_rate": 16000,
    "n_window": 1024,
    "hop_length": 256,
    "f_min": 0,
    "f_max": 8000,
    "n_mels": 128,
}

def audio_to_mel(waveforms):
    # # 補齊或裁切
    # target_len = feat_params["sample_rate"] * 10
    # if waveforms.shape[1] < target_len:
    #     pad_len = target_len - waveforms.shape[1]
    #     waveforms = torch.nn.functional.pad(waveforms, (0, pad_len))
    # else:
    #     waveforms = waveforms[:, :target_len]

    # 建立 MelSpectrogram 轉換器
    mel_transform = MelSpectrogram(
        sample_rate=feat_params["sample_rate"],
        n_fft=feat_params["n_window"],
        win_length=feat_params["n_window"],
        hop_length=feat_params["hop_length"],
        f_min=feat_params["f_min"],
        f_max=feat_params["f_max"],
        n_mels=feat_params["n_mels"],
        power=1.0,
        window_fn=torch.hamming_window,
        wkwargs={"periodic": False}  # 注意：wkwargs 是非標準參數，可能會報錯
    ).to(waveforms.device)

    
    mel_spec = mel_transform(waveforms)
    return mel_spec

def mel_to_wave(mel_spec):
    """
    將 Mel spectrogram 轉回 waveform（使用 Griffin-Lim 演算法重建）
    """

    # 取得必要參數
    sample_rate = feat_params["sample_rate"]
    n_fft = feat_params["n_window"]
    hop_length = feat_params["hop_length"]
    f_min = feat_params["f_min"]
    f_max = feat_params["f_max"]
    n_mels = feat_params["n_mels"]

    device = mel_spec.device

    # 1. 將 mel spectrogram 轉為 linear spectrogram
    inverse_mel = InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=n_mels,
        sample_rate=sample_rate,
        f_min=f_min,
        f_max=f_max
    ).to(device)

    linear_spec = inverse_mel(mel_spec)

    # 2. Griffin-Lim 迭代還原相位並重建 waveform
    griffin_lim = GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        power=1.0,
        n_iter=32
    ).to(device)

    waveform = griffin_lim(linear_spec)

    return waveform
