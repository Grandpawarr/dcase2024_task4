"""
Use for beats test
todo:
    用其做語音標示
"""

import os
import torch
import torchaudio
import librosa
import numpy as np
from BEATs import BEATsModel  # 假設 BEATs.py 和 beats_test.py 在同一個資料夾

# 設定音檔資料夾
audio_path = "/home/mit/Documents/tony/dcase/DESED2024_task4/data/dcase/dataset/audio/validation/validation_16k/YkjGjMDpTzvs_320.000_330.000.wav"
model_path = "/home/mit/Documents/tony/dcase/DESED2024_task4/recipes/dcase2024_task4_baseline_tony/pretrained_models/BEATS_iter3_plus_AS2M.pt"

# 確認檔案路徑
if not os.path.exists(audio_path):
    print("音檔路徑不存在！請確認路徑是否正確。")
    exit()
else:
    print("音檔路徑正確。")

if not os.path.exists(model_path):
    print("模組路徑不存在！請確認路徑是否正確。")
    exit()
else:
    print("模組路徑正確。")

# 載入模型
model = BEATsModel(model_path)


# 讀取音訊
def load_audio(file_path, target_sr=16000):
    wav, sr = librosa.load(file_path, sr=target_sr, mono=True)
    wav = torch.tensor(wav).unsqueeze(0)  # 加上 batch 維度
    return wav


# 載入音訊檔案
wav = load_audio(audio_path)

# 提取特徵
output = model(wav)

# 印出提取的特徵
print("Global Features:")
print(output["global"].detach().numpy())  # 輸出全局特徵

print("Frame Features:")
print(output["frame"].detach().numpy())  # 輸出幀特徵

# 如果只想看一些特徵的前幾個值：
print("Global Features (first 5 values):")
print(output["global"][:5].detach().numpy())  # 輸出全局特徵的前 5 個值

print("Frame Features (first 5 values):")
print(output["frame"][:5].detach().numpy())  # 輸出幀特徵的前 5 個值
