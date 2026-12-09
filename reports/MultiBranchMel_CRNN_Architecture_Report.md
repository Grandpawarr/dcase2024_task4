# Multi-Branch Mel + CRNN 架構技術報告

**專案**: DCASE 2024 Task 4 – Sound Event Detection (SED)  
**日期**: 2026-06-14  
**作者**: tony

---

## 1. 系統概覽

本架構為針對 DCASE 2024 Task 4（聲音事件偵測）所設計的端對端系統，核心創新在於以「多尺度 Log-Mel 特徵前端」（MultiBranchMel）取代傳統單一頻譜，搭配凍結的 **DDPM UNet** 作為深層特徵萃取器，再透過 **CRNN**（卷積循環神經網路）進行時序建模，最終同時輸出 **frame-level（strong）** 與 **clip-level（weak）** 兩種預測結果。

---

## 2. 完整架構圖

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║                    Multi-Branch Mel + CRNN 系統架構                             ║
╚══════════════════════════════════════════════════════════════════════════════════╝

輸入
─────────────────────────────────────────────────────────────────────────────────
  Audio Waveform  [bs, samples]   (e.g. 10s @ 16kHz → [bs, 160000])

─────────────────────────────────────────────────────────────────────────────────
  ┌──────────────── MultiBranchMel Front-End (multi_branch_mel.py) ─────────────┐
  │                                                                              │
  │  ┌─────────────────────────────┐  ┌─────────────────────────────────────┐  │
  │  │ Branch 0 (細粒度)            │  │ Branch 1 (粗粒度)                    │  │
  │  │  n_fft=512                  │  │  n_fft=2048                         │  │
  │  │  hop_length=128             │  │  hop_length=128                     │  │
  │  │  n_mels=128                 │  │  n_mels=256                         │  │
  │  │                             │  │                                     │  │
  │  │ MelSpectrogram              │  │ MelSpectrogram                      │  │
  │  │ → AmplitudeToDB             │  │ → AmplitudeToDB                     │  │
  │  │ → clamp(−50, 80)            │  │ → clamp(−50, 80)                    │  │
  │  │ → unsqueeze(1)              │  │ → unsqueeze(1)                      │  │
  │  │ → InstanceNorm2d            │  │ → InstanceNorm2d                    │  │
  │  │                             │  │                                     │  │
  │  │ Output: [bs,1,128,T0]       │  │ Output: [bs,1,256,T1]               │  │
  │  └─────────────────────────────┘  └─────────────────────────────────────┘  │
  └──────────────────────────────────────────────────────────────────────────────┘
           │                                        │
           ▼                                        ▼
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │                LitDDPM (ddpm.py) — Frozen UNet Feature Extractor             │
  │                                                                              │
  │   Input: [bs, 1, n_mels, T]     (每個 branch 獨立送入)                       │
  │                                                                              │
  │   ┌─────────────────────────────────────────────────────────────────────┐   │
  │   │                    UNet (denoising_diffusion_pytorch)                │   │
  │   │                                                                      │   │
  │   │  Encoder ──► block[0]: [bs, 32,  n_mels,    T]                      │   │
  │   │           ──► block[1]: [bs, 64,  n_mels/2,  T/2]                   │   │
  │   │           ──► block[2]: [bs, 128, n_mels/4,  T/4]                   │   │
  │   │  Bottleneck─► block[3]: [bs, 128, n_mels/4,  T/4]                   │   │
  │   │                                                                      │   │
  │   │  Overlapping chunk 處理: chunk_size=256, overlap=128                 │   │
  │   │  → 輸出取最後 block_layers[-1] 層特徵（通常為 block[3]）               │   │
  │   └─────────────────────────────────────────────────────────────────────┘   │
  │                                                                              │
  │   ⚠️  所有參數凍結 (requires_grad=False)，純作特徵萃取                        │
  └──────────────────────────────────────────────────────────────────────────────┘
           │                                        │
           ▼ features[block_layers[-1]]             ▼ features[block_layers[-1]]
     [bs, 128, 32, T']                        [bs, 128, 64, T']
           │                                        │
  ┌────────┴────────┐                    ┌──────────┴──────────┐
  │  SEDHead (B0)   │                    │   SEDHead (B1)       │
  │  (SED_head.py)  │                    │   (SED_head.py)      │
  │                 │                    │                      │
  │ UNetToSEDProj   │                    │  UNetToSEDProj       │
  │ ─────────────── │                    │  ──────────────────  │
  │ 1. Ch-Temporal  │                    │  1. Ch-Temporal      │
  │    Attention    │                    │     Attention        │
  │    Conv2d(freq) │                    │     Conv2d(freq)     │
  │    + Sigmoid    │                    │     + Sigmoid        │
  │ 2. Freq Pool    │                    │  2. Freq Pool        │
  │    AvgPool →    │                    │     AvgPool →        │
  │    squeeze(2)   │                    │     squeeze(2)       │
  │ 3. Channel Proj │                    │  3. Channel Proj     │
  │    Conv1d(1×1)  │                    │     Conv1d(1×1)      │
  │ 4. Time Interp  │                    │  4. Time Interp      │
  │    → 156 frames │                    │     → 156 frames     │
  │                 │                    │                      │
  │ Out:[bs,128,156]│                    │ Out:[bs,128,156]     │
  └────────┬────────┘                    └──────────┬──────────┘
           │                                        │
           └──────────────────┬─────────────────────┘
                              ▼
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │                BranchFusion (branch_fusion.py)                               │
  │                                                                              │
  │  Mode: weighted_sum  (可選 concat_linear / attention)                        │
  │                                                                              │
  │  w = softmax(learnable_weights)  [N 個純量]                                  │
  │  out = Σ  w[i] × branch[i]       → [bs, 128, 156]                          │
  └──────────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼  permute(0,2,1)
                        [bs, 156, 128]
                              │
                    ┌─────────┴──────────┐
                    │                    │ (可選)
                    │           ┌────────┴──────────────────────────────────┐
                    │           │  BEATs Embedding Fusion (CRNN.py)         │
                    │           │                                            │
                    │           │  embeddings: [bs, T_emb, 527]             │
                    │           │  aggregation_type ∈ {global, frame,        │
                    │           │                       interpolate, pool1d} │
                    │           │  shrink_emb: Linear(527 → 128)            │
                    │           │  cat_tf: Linear(256 → 128)                │
                    │           └────────────────────────────────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │                BidirectionalGRU (RNN.py)                                     │
  │                                                                              │
  │  n_in  = 128                                                                 │
  │  n_hidden = 128                                                              │
  │  num_layers = 2                                                              │
  │  bidirectional = True                                                        │
  │                                                                              │
  │  → Output: [bs, 156, 256]   (128 × 2 方向)                                  │
  └──────────────────────────────────────────────────────────────────────────────┘
                              │
                        Dropout(0.5)
                              │
             ┌────────────────┴──────────────────────┐
             │                                       │
             ▼                                       ▼
  ┌──────────────────────┐             ┌────────────────────────────┐
  │  Dense (Strong)      │             │  Dense_softmax (Attention)  │
  │  Linear(256 → 10)    │             │  Linear(256 → 10)           │
  │  + Sigmoid           │             │  + Softmax over time        │
  │                      │             │  + clamp(1e-7, 1)           │
  │  [bs, 156, 10]       │             │  [bs, 156, 10]              │
  └──────────┬───────────┘             └────────────┬───────────────┘
             │                                      │
             │            Weighted sum over T        │
             │        weak = (strong × sof).sum(1)  │
             │                / sof.sum(1)           │
             │◄─────────────────────────────────────┘
             │
   ┌─────────┴──────────────────────────────────────┐
   │                                                │
   ▼                                                ▼
Strong Prediction                            Weak Prediction
[bs, 10, 156]                                [bs, 10]
Frame-level SED                              Clip-level SED
(時間解析度保留)                              (Soft attention pooling)
```

---

## 3. 模組詳細說明

### 3.1 MultiBranchMel — 多尺度對數梅爾前端

**檔案**: `desed_task/nnet/ddpm/multi_branch_mel.py`

| 元件 | 功能 | 說明 |
|------|------|------|
| `MelSpectrogram` | STFT → Mel濾波 | 每個 branch 獨立設定 `n_fft`、`hop_length`、`n_mels`，使用 Hamming window |
| `AmplitudeToDB` | 線性幅度 → 對數dB | `amin=1e-5`，再 clamp 至 [-50, 80] dB |
| `InstanceNorm2d` | 正規化 | 每個樣本、每個通道獨立正規化，消除錄音環境的音量差異 |

**Branch 預設配置（Presets）**：

| Preset | Branches | 說明 |
|--------|----------|------|
| `M1-A` | (512/128/128), (2048/128/256) | 2分支：細粒度 × 粗粒度，hop=128 |
| `M1-B` | (512/128/128), (1024/128/128), (2048/128/256) | 3分支：細→中→粗，hop=128 |
| `M1-C` | (512/128/64), (1024/128/256) | 2分支：輕量版，hop=128 |
| `M2-A` | (1024/256/128), (2048/256/256) | 2分支：標準 × 高解析，hop=256 |
| `M2-B` | (512/256/64), (1024/256/128), (2048/256/256) | 3分支：多尺度，hop=256 |
| `BASELINE` | (2048/256/128) | 單分支基線，等同 DCASE 官方設定 |

**設計動機**：不同 `n_fft` 大小對應不同時頻解析度 trade-off：
- 小 `n_fft`（如 512）：**時間解析度高**，適合捕捉短暫聲音事件的起始/結束
- 大 `n_fft`（如 2048）：**頻率解析度高**，適合區分頻率相近的聲音類別

---

### 3.2 LitDDPM — 凍結 UNet 特徵萃取器

**檔案**: `desed_task/nnet/ddpm/ddpm.py`

DDPM（Denoising Diffusion Probabilistic Model）中的 **UNet** 本為生成模型的降噪骨幹，此處作為**預訓練特徵萃取器**使用：

- **UNet 結構**: `dim=32`、`dim_mults=[1,2,4]`、`attn_heads=4`
- **Overlapping Chunk 處理**: 輸入梅爾圖譜切成 `chunk_size=256` 的片段，`overlap=128` 步進，避免邊界效應
- **特徵層選取**: `block_layers` 指定要取哪幾層的中間特徵（通常取最深的 block[3]）
- **完全凍結**: 所有參數 `requires_grad=False`，訓練時不更新，作為固定的特徵提取器

| UNet Block | 輸出維度 (示意) | 特性 |
|------------|----------------|------|
| block[0] | [bs, 32, n_mels, T] | 淺層，邊緣/紋理特徵 |
| block[1] | [bs, 64, n_mels/2, T/2] | 中層，局部模式 |
| block[2] | [bs, 128, n_mels/4, T/4] | 深層，語義特徵 |
| block[3] | [bs, 128, n_mels/4, T/4] | Bottleneck，最抽象特徵 |

---

### 3.3 UNetToSEDProjection (SEDHead) — 特徵投影頭

**檔案**: `desed_task/nnet/ddpm/SED_head.py`

將 UNet 輸出的 2D 特徵圖（頻率 × 時間）投影為 SED 所需的 1D 時序特徵：

```
Input: [bs, 128, freq_bins, T]
  │
  ├─ 1. Channel-Temporal Attention
  │       Conv2d(128, 128, kernel=(freq_bins,1)) + Sigmoid
  │       → attention weights [bs, 128, 1, T]
  │       → x = x * attn_weights  (加權)
  │
  ├─ 2. Frequency Pooling
  │       AdaptiveAvgPool2d → squeeze(2)
  │       [bs, 128, 1, T] → [bs, 128, T]
  │
  ├─ 3. Channel Projection
  │       Conv1d(128, 128, kernel=1)
  │       [bs, 128, T]
  │
  └─ 4. Time Interpolation
          F.interpolate → 固定 156 frames
          [bs, 128, 156]
```

**設計要點**：頻率軸使用 **Channel-Temporal Attention** 而非直接 AvgPool，讓模型學習哪些頻率 bin 在哪些時間幀更重要，保留頻率間的差異性。

---

### 3.4 BranchFusion — 多分支特徵融合

**檔案**: `desed_task/nnet/ddpm/branch_fusion.py`

所有分支的 SEDHead 輸出均對齊至 `[bs, 128, 156]` 後進行融合：

| 模式 | 機制 | 優點 |
|------|------|------|
| `weighted_sum` | `w = softmax(learnable_N)` → `Σ w[i]·x[i]` | 可解釋（全局分支重要性），參數量最少 |
| `concat_linear` | Cat → Conv1d(C×N, C, k=1) | 表達力最強，能學習分支間交互 |
| `attention` | Cat → Conv1d → Softmax → 逐幀加權 | 每個時間幀動態決定各分支貢獻，最靈活 |

**預設**: `weighted_sum`（穩定且可解釋）。

---

### 3.5 BidirectionalGRU — 時序建模

**檔案**: `desed_task/nnet/RNN.py`

```
Input:  [bs, 156, 128]
GRU forward  →  [bs, 156, 128]
GRU backward →  [bs, 156, 128]  (concat)
Output: [bs, 156, 256]
```

- `n_hidden = 128`，雙向 → 每步輸出 256 維
- `num_layers = 2`（預設），深度疊加
- `batch_first=True`，時序維度第二

雙向 GRU 能同時利用**過去**與**未來**的上下文資訊，對聲音事件的完整建模（onset→offset）非常重要。

---

### 3.6 Attention Pooling + Dense 輸出頭

**檔案**: `desed_task/nnet/ddpm/CRNN.py`

```
rnn_out: [bs, 156, 256]
    │
    ├─ Dense(256→10) + Sigmoid  →  strong [bs, 156, 10]  → transpose → [bs, 10, 156]
    │
    └─ Dense_softmax(256→10) + Softmax(dim=time) → attention [bs, 156, 10]
           ↓
         weak = Σ_t (strong × attention) / Σ_t attention   →   [bs, 10]
```

| 輸出 | Shape | 對應標籤 |
|------|-------|---------|
| `strong` | `[bs, 10, 156]` | Frame-level（SED 主要目標） |
| `weak` | `[bs, 10]` | Clip-level（弱標籤訓練訊號） |

---

## 4. 資料流尺寸追蹤（以 M1-A Preset 為例）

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
  After log+clamp        [4, 256, 1251]
  After unsqueeze+norm   [4,   1, 256, 1251]
  After DDPM UNet        [4, 128,  64,  313]   (block[3], freq/4, T/4)
  After SEDHead          [4, 128, 156]

── BranchFusion (weighted_sum) ─────────────────────────────────────────
  Fused                  [4, 128, 156]
  After permute          [4, 156, 128]

── BiGRU ──────────────────────────────────────────────────────────────
  After GRU              [4, 156, 256]
  After dropout          [4, 156, 256]

── Output ─────────────────────────────────────────────────────────────
  strong                 [4,  10, 156]    (10 classes × 156 frames)
  weak                   [4,  10]         (10 classes)
```

---

## 5. 訓練策略

### 5.1 Semi-Supervised Learning（Mean Teacher）
- **Labelled data**: 強標籤（frame-level）+ 弱標籤（clip-level）
- **Unlabelled data**: 透過 Mean Teacher 一致性正則化

### 5.2 DDPM 凍結策略
- DDPM UNet 在整個訓練過程中保持凍結
- 可選 `use_staged_training=True`：按訓練 epoch 逐步解凍部分 UNet block，實現漸進式微調

### 5.3 可選 BEATs 嵌入
- `use_embeddings=True` 時，BEATs 提取的 527 維全局/幀級語義嵌入通過 `shrink_emb` 投影後，與 BGRU 輸入特徵拼接（`cat_tf`）
- 四種聚合模式：`global`、`frame`、`interpolate`、`pool1d`

---

## 6. 模組關係圖

```
desed_task/nnet/
├── ddpm/
│   ├── multi_branch_mel.py   ← 多尺度 Mel 前端
│   ├── ddpm.py               ← 凍結 DDPM UNet 特徵提取
│   ├── SED_head.py           ← 2D→1D 特徵投影（SEDHead）
│   ├── branch_fusion.py      ← 多分支融合策略
│   └── CRNN.py               ← 整合模型主體
├── CNN.py                    ← 輔助 CNN 模組（單分支路徑）
└── RNN.py                    ← BidirectionalGRU
```

---

## 7. 創新點總結

| 創新項目 | 說明 |
|---------|------|
| **Multi-Branch Mel** | 不同 n_fft 組合捕捉互補時頻資訊，突破單一解析度限制 |
| **DDPM as Feature Extractor** | 利用生成模型學到的豐富音頻先驗，提升表示質量 |
| **UNetToSEDProjection** | Channel-Temporal Attention 取代簡單 AvgPool，保留頻率重要性 |
| **Learnable Branch Fusion** | weighted_sum 提供可解釋的分支貢獻分析，訓練後可驗證各尺度的重要性 |
| **Dual Output (Strong+Weak)** | Soft Attention Pooling 連接幀級與片段級預測，支援多種標籤訓練 |

---

## 8. 關鍵超參數

| 超參數 | 預設值 | 說明 |
|-------|-------|------|
| `n_RNN_cell` | 128 | GRU 隱藏單元數 |
| `n_layers_RNN` | 2 | GRU 堆疊層數 |
| `dropout` | 0.5 | 全域 dropout 率 |
| `nclass` | 10 | 聲音事件類別數（DESED） |
| `chunk_size` | 256 | DDPM UNet 輸入時間片段長度 |
| `overlap` | 128 | 相鄰 chunk 的重疊長度 |
| `target_frames` | 156 | SEDHead 輸出統一幀數 |
| `fusion_mode` | weighted_sum | 分支融合策略 |
