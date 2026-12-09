#!/bin/bash

# Usage:
#   ./run_train.sh                  # 使用設定檔的預設分支訓練
#   ./run_train.sh train beats      # BEATs-only
#   ./run_train.sh train cnn        # CNN-only
#   ./run_train.sh resume [ckpt]    # 從 checkpoint 續練, ckpt 省略時用下方預設值
#   ./run_train.sh test [ckpt]      # 用 checkpoint 測試, ckpt 省略時用下方預設值

MODE="${1:-train}"
LOG_MODE="$MODE"
DEFAULT_TEST_CKPT="./exp/2024_baseline/version_2/epoch=199-step=11800.ckpt"
DEFAULT_RESUME_CKPT="./exp/2024_baseline/version_2/last.ckpt"

case "$MODE" in
  train)
    CMD="python train_pretrained.py"
    case "${2:-}" in
      "") ;;
      beats|cnn)
        CMD+=" --branch $2"
        LOG_MODE="train_$2"
        ;;
      *)
        echo "Usage: $0 train [beats|cnn]" >&2
        exit 1
        ;;
    esac
    ;;
  resume)
    CKPT="${2:-$DEFAULT_RESUME_CKPT}"
    CMD="python train_pretrained.py --resume_from_checkpoint $CKPT"
    ;;
  test)
    CKPT="${2:-$DEFAULT_TEST_CKPT}"
    CMD="python train_pretrained.py --test_from_checkpoint $CKPT"
    ;;
  *)
    echo "Usage: $0 train [beats|cnn] | $0 [resume|test] [checkpoint.ckpt]" >&2
    exit 1
    ;;
esac

mkdir -p runLogs || exit 1
script -q -c "$CMD" /dev/null 2>&1 | tee "runLogs/$(date +%Y%m%d_%H%M%S)_${LOG_MODE}.log"
