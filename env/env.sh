#!/usr/bin/env bash
# env.sh — create dcase2024 for Blackwell GPU (RTX 5060 Ti, sm_120)
# Python 3.10 + PyTorch cu128 + pytorch-lightning 2.x
set -e

ENV_NAME="dcase2024"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd "$RECIPE_DIR/../.." && pwd)"

# ── 初始化 conda ────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"

# ── 建新環境 ────────────────────────────────────────────────────
echo "==> [1/5] 建立環境: $ENV_NAME (Python 3.10)"
conda create -y -n "$ENV_NAME" python=3.10

# ── conda 二進位套件 ─────────────────────────────────────────────
echo "==> [2/5] 安裝 conda 套件 (librosa / ffmpeg / sox / pandas / numba / scipy)"
conda install -y -n "$ENV_NAME" \
    librosa ffmpeg sox pandas numba scipy \
    -c conda-forge

# ── PyTorch + CUDA 12.8（Blackwell sm_120 支援）───────────────────
echo "==> [3/5] 安裝 PyTorch + CUDA 12.8"
conda run -n "$ENV_NAME" pip install \
    torch torchvision torchaudio torchcodec \
    --index-url https://download.pytorch.org/whl/cu128

# ── 其他 pip 套件 ────────────────────────────────────────────────
echo "==> [4/5] 安裝其他 pip 套件"
conda run -n "$ENV_NAME" pip install \
    "pytorch-lightning>=2.0" \
    torchmetrics==1.5.2 \
    codecarbon==2.3.4 \
    desed==1.3.8 \
    dcase_util==0.2.20 \
    resampy==0.4.3 \
    sed_scores_eval==0.0.4 \
    sed-scores-eval-np2==0.0.4 \
    intervaltree==3.2.1 \
    einops==0.8.1 \
    ema-pytorch==0.7.9 \
    denoising-diffusion-pytorch==2.2.6 \
    psds-eval==0.5.3 \
    optuna==4.5.0 \
    tensorboard==2.14.0 \
    h5py==3.11.0 \
    thop==0.1.1.post2209072238 \
    pre-commit==3.5.0 \
    matplotlib==3.7.5 \
    scikit-learn==1.3.2 \
    accelerate==1.0.1 \
    huggingface_hub==0.36.2 \
    safetensors==0.5.3 \
    tqdm==4.67.3 \
    PyYAML==6.0.3 \
    scaper==1.6.5 \
    mir_eval==0.8.2 \
    sed_eval==0.2.1 \
    sebbs==1.0.2 \
    ptflops==0.7.3 \
    pytorch-fid==0.3.0 \
    yt-dlp==2024.10.22 \
    validators==0.34.0 \
    pynvml==11.5.3 \
    pyloudnorm==0.1.1 \
    soundfile==0.13.1 \
    jams==0.3.5 \
    psutil==7.2.2 \
    black==19.10b0 \
    pytest==8.3.5

# ── 安裝專案本身（desed_task）───────────────────────────────────
echo "==> [5/5 - a] 安裝專案 (pip install -e)"
conda run -n "$ENV_NAME" pip install -e "$PROJECT_DIR/."

# ── 驗證 ────────────────────────────────────────────────────────
echo "==> [5/5 - b] 驗證 GPU 支援"
conda run -n "$ENV_NAME" python - <<'EOF'
import torch
print(f"PyTorch   : {torch.__version__}")
print(f"CUDA avail: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU       : {torch.cuda.get_device_name(0)}")
    major, minor = torch.cuda.get_device_capability(0)
    print(f"Compute   : sm_{major}{minor}")
    if major >= 12:
        print("Blackwell OK")
    else:
        print("WARNING: GPU 不是 Blackwell，請確認")
EOF

echo ""
echo "完成！啟動方式: conda activate $ENV_NAME"
