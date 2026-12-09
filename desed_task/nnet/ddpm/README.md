# DDPM-based SED 模組

用**凍結的 DDPM UNet** 當特徵抽取器，接下游 CRNN 做聲音事件偵測（SED），同時輸出 **frame-level（strong）** 與 **clip-level（weak）** 預測。

進入點是 `CRNN`（`CRNN.py`）。它在 `__init__` 讀 `confs/ddpm.yaml`，用 `factory.py` 依 config 組出 DDPM 變體與 SED head。

> ⚠️ **Logits 輸出**：`CRNN` 的 `strong`/`weak` 為 **logits**（forward 內已無輸出 `Sigmoid`）。`Sigmoid` 改在 **loss 端**（`BCEWithLogitsLoss`）與 **decode 端**（`batched_decode_preds` 前 `.sigmoid()`）做，使其在 AMP / bf16 / fp16 下數值穩定。

> 📄 本文件前半（1–7）為**開發實作指南**，後半（8–14）為**架構設計說明**（整合自 `reports/MultiBranchMel_CRNN_Architecture_Report.md`，該報告仍保留為獨立文件）。

---

# Part A — 開發實作指南

## 1. 快速資料流

```
audio / log-mel
   │
   ▼
MultiBranchMel ── (多分支時) ──► 每個 branch 一張 log-mel  [bs, 1, n_mels, T]
   │
   ▼
LitDDPM (凍結 UNet)        forward → dict{block_idx: [bs, C, freq, T']}   ← chunk+overlap 處理
   │
   ▼
SEDHead                    每個 block/branch → [bs, 128, 156]
   │
   ▼
BranchFusion (多分支)      weighted_sum 融合 → [bs, 128, 156]
   │
   ▼
BiGRU + Dense              → strong [bs, nclass, 156], weak [bs, nclass]   (logits)
```

## 2. 模組功能（檔案 → 功能）

| 檔案 | 功能 |
|------|------|
| `CRNN.py` | 下游 SED 模型（進入點）。串接 DDPM 特徵 → SEDHead → fusion → BiGRU → **logits**。單/多分支二擇一。 |
| `base_ddpm.py` | `BaseLitDDPM`：共用骨架 —— UNet 建構、chunk+overlap 處理、freeze/unfreeze、staged 訓練、optimizer、checkpoint 載入、`forward`。 |
| `ddpm.py` | `StandardLitDDPM`：標準擴散，加噪（`q_sample`）+ 隨機 timestep 抽特徵。`LitDDPM` 為其別名。 |
| `MaskedDDpm.py` | `MaskedLitDDPM`：MAE 風格，不加噪、`t=0`、三通道輸入（需 `channels: 3`）。含 `PatchMasker`、`MaskedGaussianDiffusion`。 |
| `factory.py` | `build_ddpm_feature(config)` / `build_sed_head(...)`：依 config 選變體與 head（取代改 import）。 |
| `SED_head.py` | `UNetToSEDProjection`（單 block 投影）、`WeightedLayerFusion01`（多 block 加權融合）。兩者統一吃 `list of block features`。 |
| `multi_branch_mel.py` | 多分支 log-mel front-end。`BRANCH_PRESETS` 提供現成多分支組合。 |
| `branch_fusion.py` | 分支融合：`weighted_sum`（可學習全域權重）/ `concat_linear` / `attention`。 |
| `staged_manager.py` | 分階段訓練設定管理（哪個 epoch 凍結 / 解凍幾層 / lr）。 |
| `stage_callback.py` | Lightning callback：每個 epoch 開始時檢查是否切換階段。 |

## 3. Config 怎麼改（`confs/ddpm.yaml`）

### `params:` — UNet / chunk 基礎設定

| 欄位 | 預設 | 意義 | 備註 |
|------|------|------|------|
| `chunk_size` | `256` | UNet 時間軸切割大小 | UNet 在固定時間長度上跑，長輸入要切 chunk。與 ckpt 檔名的 `128` **無關**（後者是 `freq_bins`） |
| `overlap` | `128` | chunk 間重疊（0=不重疊） | 越大邊界越平滑、越慢 |
| `chunk_batch` | `3` | 一次堆幾個 chunk 進 UNet | `0`=全部一次（最快、VRAM 最高）；OOM 時設小如 `4`。詳見 §6 |
| `dim` / `dim_mults` | `32` / `[1,2,4]` | UNet 寬度與各層倍率 | `dim_mults=[1,2,4]` → 頻率軸降採樣 4 倍（= 2^(層數-1)） |
| `channels` | `1` | UNet 輸入通道 | **standard=1；masked=3** |
| `attn_dim_head` | `32` | attention head 維度 | |
| `timesteps` / `beta_schedule` / `objective` | `1000` / `cosine` / `pred_noise` | 擴散參數 | 須與預訓練 ckpt 一致 |
| `block_layers` | `[3]` | 取哪幾個 UNet 中間層 | `[3]`=只取第 3 層；`[0,1,2,3]`=取多層 |
| `interpolate_to_original` | `false` | 是否把特徵時間軸插回原長(626) | 預設 false |

### 實作選擇

```yaml
ddpm_variant: "standard"   # 或 "masked"（記得同時把 params.channels 改 3 + 換對應 ckpt）
sed_head: "projection"     # 或 "weighted_fusion"
```

### 多分支 `branch_configs`

```yaml
branch_configs: null                       # 單分支（走 x= log-mel 輸入路徑）
# 或 inline list（每個 entry 一個分支的 mel 參數）：
branch_configs:
  - {n_fft: 2048, hop_length: 256, n_mels: 128}
  - {n_fft: 2048, hop_length: 256, n_mels: 256}
# 或用 preset 名（見 multi_branch_mel.BRANCH_PRESETS）：
# branch_configs: "M1-A"
```

可用 preset：`M1-A` / `M1-B` / `M1-C` / `M2-A` / `M2-B` / `BASELINE`（詳見 §10.1 的 preset 表）。

### Checkpoint

```yaml
ckpt_path: 'desed_task/nnet/ddpm/ckpt/ddpm_size_128.ckpt'   # 相對 recipe root，也可填絕對路徑
```

檔名 `ddpm_size_128` 的 `128` 指 DDPM 預訓練的 **freq_bins**（`image_size[0]`），不是 `chunk_size`；另有 `ddpm_size_512.ckpt`。

### 分階段微調 DDPM

```yaml
use_staged_training: False     # True 才會微調 DDPM，否則全程凍結
optimizer: "AdamW"
weight_decay: 0.01
stages:
  - name: "freeze_unet"
    start_epoch: 0
    end_epoch: 199
    ddpm_freeze: true
  # 解凍最後 N 層 decoder 微調的範例：
  # - name: "finetune_last_2"
  #   start_epoch: 200
  #   end_epoch: 299
  #   ddpm_freeze: false
  #   ddpm_finetune_layers: 2      # 解凍 ups 的最後 2 層
  #   ddpm_dropout: 0.2
  #   optimizer: {lr: 0.00001}
```
stage 可用 key：`name` / `start_epoch` / `end_epoch` / `ddpm_freeze` / `ddpm_finetune_layers`(int) / `ddpm_dropout`(float) / `optimizer:{lr}`。階段須連續（前一個 `end_epoch + 1 == 下一個 start_epoch`）。

## 4. 常見任務

| 想做的事 | 改哪裡 |
|----------|--------|
| 切回單分支 | `branch_configs: null` |
| 換多分支組合 | `branch_configs:` 填 list 或 preset 名 |
| 改用 masked 變體 | `ddpm_variant: "masked"` + `params.channels: 3` + 換 masked ckpt |
| 換融合用的 SED head | `sed_head: "weighted_fusion"` |
| 取多個 UNet 層特徵 | `params.block_layers: [0,1,2,3]` |
| 微調 DDPM 末幾層 | `use_staged_training: True` + 加 `ddpm_freeze: false` 的 stage |

## 5. 在程式裡怎麼用

```python
from desed_task.nnet.ddpm.CRNN import CRNN
model = CRNN(**config["net"])          # config 來自 confs/pretrained.yaml 的 net:

# 多分支：吃原始 audio
strong, weak = model(audio=wav, embeddings=beats_emb)
# 單分支：吃 log-mel
strong, weak = model(x=logmel, embeddings=beats_emb)

# strong/weak 皆為 logits；要機率時自行 .sigmoid()
```

## 6. 訓練加速

DDPM 全凍結，但 forward（特徵抽取）每步重跑：`N_branches × (數個 chunk)` 次 UNet（預設 `chunk_size=256, overlap=128`，10s clip ≈ 4 個 chunk）。凍結只省 backward，**forward 仍是瓶頸**。

### 已套用

| # | 改動 | 位置 | 效果 / 注意 |
|---|------|------|------------|
| ① | `precision: 32 → "bf16-mixed"` | `confs/pretrained.yaml` | 混合精度，conv/attention forward 約 1.3~2× + 省 VRAM。bf16 動態範圍同 fp32（不需 GradScaler、幾乎不會 NaN），準確度通常持平。退回完整精度設 `32`。 |
| ② | chunk 向量化 + `chunk_batch` 旋鈕 | `base_ddpm.overlapped_unet_processing` / `confs/ddpm.yaml` | 把 N 個 chunk 堆進 batch 維**一次過 UNet**，取代逐 chunk 串行。**總 FLOPs 不變**，只是提高 GPU 利用率（少 kernel 啟動）。`chunk_batch: 0`=全部一次（最快、VRAM 最高）；OOM 時設小如 `4`。 |

> ②的數值說明：standard 變體因 `q_sample` 每次重抽噪，批次版與舊逐 chunk 版**統計等價但非逐位元相同**（特徵本來就隨機）；masked 變體不加噪 → 逐位元相同。形狀已驗證 `chunk_batch ∈ {0, 3}` 一致。

### 建議（尚未做，依效益排序）

1. **特徵快取（最大效益）** — DDPM 凍結，特徵其實是 `f(clip, t)`。唯一非確定性是隨機 `t`：把 `t` 固定（t=0 或固定值）→ 特徵變每個 clip 的常數 → **預算一次存檔，訓練時直接讀張量、UNet 完全離開訓練迴圈**（凍結 extractor 的正解）。想保留加噪 augmentation 可預存 K 個版本隨機抽。
2. **降 overlap** — `overlap: 128 → 0`（`chunk_size` 綁 ckpt 訓練尺寸，不要動）→ chunk 數變少、約少 UNet 呼叫，代價是邊界稍粗。
3. **砍冗餘分支** — 印出 `branch_fusion` 學到的 `softmax(branch_weights)`，若一支壓倒性（如 0.8/0.2），砍掉弱的那支 = 直接少一整次 DDPM forward（~50%）。

> ⚠️ 已知問題：`local/sed_trainer_pretrained.py` 的 `detect()` 在多分支模式把 mixup 過的 `features` 當 `x` 傳入，但 forward 多分支路徑**忽略 `x`、改用 raw `audio`** → **mixup 對多分支特徵其實沒生效**（可能傷泛化；但也讓「特徵快取」是安全的，因為快取路徑沒有增強）。

## 7. 一致性約束（改 config 時注意）

- **masked 變體**必須 `params.channels: 3`（三通道輸入），且用對應的 masked ckpt。
- 多分支 head 的 `freq_bins = n_mels // 2^(len(dim_mults)-1)`（`dim_mults=[1,2,4]` → `n_mels // 4`），程式已自動推導。
- 融合輸出寬度固定 `SED_FEAT_DIM=128`（見 `CRNN.py`），須等於 CRNN 的 `nb_filters[-1]`，否則 BiGRU 維度對不上。

---

# Part B — 架構設計說明

> 整合自技術報告 `reports/MultiBranchMel_CRNN_Architecture_Report.md`（DCASE 2024 Task 4 – SED，作者 tony）。

## 8. 系統概覽

本架構核心創新在於以「多尺度 Log-Mel 特徵前端」（MultiBranchMel）取代傳統單一頻譜，搭配凍結的 **DDPM UNet** 作為深層特徵萃取器，再透過 **CRNN**（卷積循環神經網路）進行時序建模，最終同時輸出 **frame-level（strong）** 與 **clip-level（weak）** 兩種預測結果。

## 9. 完整架構圖

```
輸入 Input
─────────────────────────────────────────────────────────────────────────────
  Audio Waveform  [bs, samples]        (e.g. 10s @ 16kHz → [bs, 160000])

┌──────────────── MultiBranchMel Front-End (multi_branch_mel.py) ──────────────┐
│  多尺度 Log-Mel 前端（圖示為 M1-A preset，實際 config 可不同）                │
│                                                                              │
│   Branch 0 (細粒度 fine)            Branch 1 (粗粒度 coarse)                  │
│     n_fft=512  hop=128  n_mels=128    n_fft=2048 hop=128 n_mels=256          │
│     MelSpectrogram (Hamming)          MelSpectrogram (Hamming)               │
│     → AmplitudeToDB                   → AmplitudeToDB                        │
│     → clamp(-50, 80) dB               → clamp(-50, 80) dB                    │
│     → unsqueeze(1) → InstanceNorm2d   → unsqueeze(1) → InstanceNorm2d        │
│     Out: [bs,1,128,T0]                Out: [bs,1,256,T1]                     │
└──────────────────────────────────────────────────────────────────────────────┘
            │ (每個 branch 獨立送入)                  │
            ▼                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│           LitDDPM — Frozen UNet Feature Extractor (ddpm.py)                  │
│  凍結的 DDPM UNet（生成模型降噪骨幹）當固定特徵提取器，requires_grad=False     │
│    UNet: dim=32, dim_mults=[1,2,4], attn_dim_head=32                         │
│    Overlapping chunk: chunk_size=256, overlap=128（避免邊界效應）            │
│    取 block_layers[-1]（預設 block[3] bottleneck）的中間特徵                  │
│  ⚠️ 所有參數凍結 (requires_grad=False)，純作特徵萃取                          │
└──────────────────────────────────────────────────────────────────────────────┘
            │ features[bl]                            │ features[bl]
            ▼  [bs, 128, 32, T']                      ▼  [bs, 128, 64, T']
┌───────────────────────┐                  ┌───────────────────────┐
│  SEDHead B0 (SED_head) │                  │  SEDHead B1 (SED_head) │
│  2D→1D 特徵投影：       │                  │  2D→1D 特徵投影：       │
│  1. Ch-Temporal Attn   │                  │  1. Ch-Temporal Attn   │
│     Conv2d(freq)+Sigmoid│                 │     Conv2d(freq)+Sigmoid│  ← 內部注意力閘
│  2. Freq AvgPool→squeeze│                 │  2. Freq AvgPool→squeeze│
│  3. Channel Proj Conv1d │                 │  3. Channel Proj Conv1d │
│  4. Time Interp →156    │                 │  4. Time Interp →156    │
│  Out: [bs, 128, 156]    │                 │  Out: [bs, 128, 156]    │
└───────────┬────────────┘                  └───────────┬───────────┘
            └──────────────────┬───────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              BranchFusion (branch_fusion.py)                                 │
│  多分支融合，預設 weighted_sum：w=softmax(learnable) → Σ w[i]·branch[i]       │
│  （可選 concat_linear / attention）        Out: [bs, 128, 156]               │
└──────────────────────────────────────────────────────────────────────────────┘
                               │  permute → [bs, 156, 128]
                               ▼
        （可選 optional）BEATs Embedding Fusion (CRNN.py)
        embeddings [bs, T_emb, 527] → shrink_emb(527→128) → cat_tf(256→128)
        aggregation_type ∈ {global, frame, interpolate, pool1d}
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              BidirectionalGRU (RNN.py)  雙向時序建模                          │
│  n_in=128, n_hidden=128, num_layers=2, bidirectional=True                   │
│  Out: [bs, 156, 256]  → Dropout(0.5)                                        │
└──────────────────────────────────────────────────────────────────────────────┘
                               │
               ┌───────────────┴────────────────────┐
               ▼                                     ▼
   Dense (strong)                        Dense_softmax (attention)
   Linear(256 → nclass)                  Linear(256 → nclass)
   → strong **logits**                   → Softmax over time + clamp(1e-7,1)
   [bs, 156, nclass]                            │
        │                                        │
        │   weak = Σ_t (strong × attn) / Σ_t attn │  ← weak 亦為 logits
        │◄───────────────────────────────────────┘
        ▼                                     ▼
  Strong Prediction (logits)          Weak Prediction (logits)
  [bs, nclass, 156]                   [bs, nclass]
  Frame-level SED                     Clip-level SED
        └──────── Sigmoid 在 loss(BCEWithLogitsLoss) / decode 端套用 ────────┘
```

## 10. 模組詳細說明（設計理由）

### 10.1 MultiBranchMel — 多尺度對數梅爾前端

**檔案**: `multi_branch_mel.py`

| 元件 | 功能 | 說明 |
|------|------|------|
| `MelSpectrogram` | STFT → Mel 濾波 | 每個 branch 獨立設定 `n_fft`、`hop_length`、`n_mels`，使用 Hamming window |
| `AmplitudeToDB` | 線性幅度 → 對數 dB | `amin=1e-5`，再 clamp 至 [-50, 80] dB |
| `InstanceNorm2d` | 正規化 | 每個樣本、每個通道獨立正規化，消除錄音環境的音量差異 |

**Branch 預設配置（Presets）**：

| Preset | Branches (n_fft/hop/n_mels) | 說明 |
|--------|------|------|
| `M1-A` | (512/128/128), (2048/128/256) | 2 分支：細粒度 × 粗粒度，hop=128 |
| `M1-B` | (512/128/128), (1024/128/128), (2048/128/256) | 3 分支：細→中→粗，hop=128 |
| `M1-C` | (512/128/64), (1024/128/256) | 2 分支：輕量版，hop=128 |
| `M2-A` | (1024/256/128), (2048/256/256) | 2 分支：標準 × 高解析，hop=256 |
| `M2-B` | (512/256/64), (1024/256/128), (2048/256/256) | 3 分支：多尺度，hop=256 |
| `BASELINE` | (2048/256/128) | 單分支基線，等同 DCASE 官方設定 |

> 目前 `confs/ddpm.yaml` 預設為 inline 2 分支：`(2048/256/128)`, `(2048/256/256)`。

**設計動機**：不同 `n_fft` 大小對應不同時頻解析度 trade-off：
- 小 `n_fft`（如 512）：**時間解析度高**，適合捕捉短暫聲音事件的起始/結束
- 大 `n_fft`（如 2048）：**頻率解析度高**，適合區分頻率相近的聲音類別

### 10.2 LitDDPM — 凍結 UNet 特徵萃取器

**檔案**: `ddpm.py` / `base_ddpm.py`

DDPM（Denoising Diffusion Probabilistic Model）中的 **UNet** 本為生成模型的降噪骨幹，此處作為**預訓練特徵萃取器**使用：

- **UNet 結構**: `dim=32`、`dim_mults=[1,2,4]`、`attn_dim_head=32`
- **Overlapping Chunk 處理**: 輸入梅爾圖譜切成 `chunk_size=256` 的片段，`overlap=128` 步進，避免邊界效應
- **特徵層選取**: `block_layers` 指定要取哪幾層的中間特徵（預設取最深的 block[3]）
- **完全凍結**: 所有參數 `requires_grad=False`，訓練時不更新（除非開 staged training）

| UNet Block | 輸出維度 (示意) | 特性 |
|------------|----------------|------|
| block[0] | [bs, 32, n_mels, T] | 淺層，邊緣/紋理特徵 |
| block[1] | [bs, 64, n_mels/2, T/2] | 中層，局部模式 |
| block[2] | [bs, 128, n_mels/4, T/4] | 深層，語義特徵 |
| block[3] | [bs, 128, n_mels/4, T/4] | Bottleneck，最抽象特徵 |

### 10.3 UNetToSEDProjection (SEDHead) — 特徵投影頭

**檔案**: `SED_head.py`

將 UNet 輸出的 2D 特徵圖（頻率 × 時間）投影為 SED 所需的 1D 時序特徵：

```
Input: [bs, 128, freq_bins, T]
  │
  ├─ 1. Channel-Temporal Attention
  │       Conv2d(128, 128, kernel=(freq_bins,1)) + Sigmoid  ← 內部注意力閘（非輸出層）
  │       → attention weights [bs, 128, 1, T]
  │       → x = x * attn_weights  (加權)
  │
  ├─ 2. Frequency Pooling
  │       AdaptiveAvgPool2d → squeeze(2)
  │       [bs, 128, 1, T] → [bs, 128, T]
  │
  ├─ 3. Channel Projection
  │       Conv1d(128, 128, kernel=1)
  │
  └─ 4. Time Interpolation
          F.interpolate → 固定 156 frames
          [bs, 128, 156]
```

**設計要點**：頻率軸使用 **Channel-Temporal Attention** 而非直接 AvgPool，讓模型學習哪些頻率 bin 在哪些時間幀更重要，保留頻率間的差異性。（此處的 Sigmoid 是注意力閘，與已移除的「輸出層 Sigmoid」無關。）

### 10.4 BranchFusion — 多分支特徵融合

**檔案**: `branch_fusion.py`

所有分支的 SEDHead 輸出均對齊至 `[bs, 128, 156]` 後進行融合：

| 模式 | 機制 | 優點 |
|------|------|------|
| `weighted_sum` | `w = softmax(learnable_N)` → `Σ w[i]·x[i]` | 可解釋（全局分支重要性），參數量最少 |
| `concat_linear` | Cat → Conv1d(C×N, C, k=1) | 表達力最強，能學習分支間交互 |
| `attention` | Cat → Conv1d → Softmax → 逐幀加權 | 每個時間幀動態決定各分支貢獻，最靈活 |

**預設**: `weighted_sum`（穩定且可解釋）。

### 10.5 BidirectionalGRU — 時序建模

**檔案**: `RNN.py`

```
Input:  [bs, 156, 128]
GRU forward  →  [bs, 156, 128]
GRU backward →  [bs, 156, 128]  (concat)
Output: [bs, 156, 256]
```

- `n_hidden = 128`，雙向 → 每步輸出 256 維
- `num_layers = 2`（預設），深度疊加
- 雙向 GRU 能同時利用**過去**與**未來**的上下文資訊，對聲音事件的完整建模（onset→offset）非常重要。

### 10.6 Attention Pooling + Dense 輸出頭

**檔案**: `CRNN.py`

```
rnn_out: [bs, 156, 256]
    │
    ├─ Dense(256→nclass)  →  strong **logits** [bs, 156, nclass]  → transpose → [bs, nclass, 156]
    │
    └─ Dense_softmax(256→nclass) + Softmax(dim=time) → attention [bs, 156, nclass]
           ↓
         weak = Σ_t (strong × attention) / Σ_t attention   →   [bs, nclass]  (logits)
```

| 輸出 | Shape | 對應標籤 |
|------|-------|---------|
| `strong` | `[bs, nclass, 156]` | Frame-level（SED 主要目標） |
| `weak` | `[bs, nclass]` | Clip-level（弱標籤訓練訊號） |

> **logits**：forward 已不做輸出 Sigmoid。strong / weak 皆為 logits，`Sigmoid` 在 `BCEWithLogitsLoss` 與 decode 端套用（AMP-safe）。無效類別（classes_mask）在 logits 空間以 `masked_fill(-1e30)` 中和，decode 後 ≈ 0。

## 11. 資料流尺寸追蹤（以 M1-A preset 為例）

```
Audio waveform           [4, 160000]       (4 samples × 10s @ 16kHz)

── Branch 0 (n_fft=512) ───────────────────────────────────────────────
  After MelSpec          [4, 128, 1251]
  After log+clamp        [4, 128, 1251]
  After unsqueeze+norm   [4,   1, 128, 1251]
  After DDPM UNet        [4, 128,  32,  313]   (block[3], freq/4, T/4)
  After SEDHead          [4, 128, 156]

── Branch 1 (n_fft=2048) ──────────────────────────────────────────────
  After MelSpec          [4, 256, 1251]
  After unsqueeze+norm   [4,   1, 256, 1251]
  After DDPM UNet        [4, 128,  64,  313]   (block[3], freq/4, T/4)
  After SEDHead          [4, 128, 156]

── BranchFusion (weighted_sum) ─────────────────────────────────────────
  Fused                  [4, 128, 156]
  After permute          [4, 156, 128]

── BiGRU ──────────────────────────────────────────────────────────────
  After GRU / dropout    [4, 156, 256]

── Output (logits) ─────────────────────────────────────────────────────
  strong                 [4, nclass, 156]
  weak                   [4, nclass]
```

> 註：實際 chunk 數依 `hop_length` 與 mel 時間長度 T 而定；預設 `chunk_size=256, overlap=128` 下 10s clip ≈ 4 個 chunk。上表為 M1-A 示意，與目前 config 的分支設定可能不同。

## 12. 訓練策略

### 12.1 Semi-Supervised Learning（Mean Teacher）
- **Labelled data**: 強標籤（frame-level）+ 弱標籤（clip-level）
- **Unlabelled data**: 透過 Mean Teacher 一致性正則化（self-sup loss，預設 `mse`）

### 12.2 DDPM 凍結策略
- DDPM UNet 在整個訓練過程中保持凍結
- 可選 `use_staged_training=True`：按訓練 epoch 逐步解凍部分 UNet block，實現漸進式微調（見 §3）

### 12.3 可選 BEATs 嵌入
- `use_embeddings=True` 時，BEATs 提取的全局/幀級語義嵌入通過 `shrink_emb` 投影後，與 BGRU 輸入特徵拼接（`cat_tf`）
- 四種聚合模式：`global`、`frame`、`interpolate`、`pool1d`

## 13. 創新點總結

| 創新項目 | 說明 |
|---------|------|
| **Multi-Branch Mel** | 不同 n_fft 組合捕捉互補時頻資訊，突破單一解析度限制 |
| **DDPM as Feature Extractor** | 利用生成模型學到的豐富音頻先驗，提升表示質量 |
| **UNetToSEDProjection** | Channel-Temporal Attention 取代簡單 AvgPool，保留頻率重要性 |
| **Learnable Branch Fusion** | weighted_sum 提供可解釋的分支貢獻分析，訓練後可驗證各尺度的重要性 |
| **Dual Output (Strong+Weak)** | Soft Attention Pooling 連接幀級與片段級預測，支援多種標籤訓練 |

## 14. 關鍵超參數

| 超參數 | 預設值 | 說明 |
|-------|-------|------|
| `n_RNN_cell` | 128 | GRU 隱藏單元數 |
| `n_layers_RNN` | 2 | GRU 堆疊層數 |
| `dropout` | 0.5 | 全域 dropout 率 |
| `nclass` | 10 (DESED) | 聲音事件類別數（DESED+MAESTRO 多 head 時更多） |
| `chunk_size` | 256 | DDPM UNet 輸入時間片段長度 |
| `overlap` | 128 | 相鄰 chunk 的重疊長度 |
| `chunk_batch` | 3 | 一次堆進 batch 維的 chunk 數（0=全部） |
| `target_frames` | 156 | SEDHead 輸出統一幀數 |
| `fusion_mode` | weighted_sum | 分支融合策略 |
| `precision` | bf16-mixed | 訓練精度（`confs/pretrained.yaml`） |
