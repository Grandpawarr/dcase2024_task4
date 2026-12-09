# DDPM-based SED 效能提升:研究方向評估與 B3 共訓設計報告

**專案**: DCASE 2024 Task 4 – Sound Event Detection
**日期**: 2026-06-18
**作者**: tony
**情境**: 6/30 投稿前的 paper 更新;貢獻必須以 diffusion model 為核心
**狀態**: 純策略/設計討論,**未改動任何程式碼**

> **2026-07-01 進度更新**
> - `version_6`（單分支 bottleneck + BEATs）測完：PSDS1 ≈ 0.49（打平 baseline）、mpAUC ≈ 0.69（落後 baseline 0.73）、PSDS1+mpAUC ≈ 1.18。逐類別與診斷見 `desed_task/nnet/ddpm/reports/report.md`。
> - **生死表（§5.1）tony 已做**：Score = PSDS1+mpAUC。無 DDPM ≈ 1.18、有 DDPM 最佳（Exp A）≈ **1.21** → **DDPM 增益僅 +0.03（薄）**。凍結特徵撐不起強貢獻 → **更凸顯 B3 的必要性**（要靠共訓把 diffusion 變成有份量的貢獻）。
> - version_6（1.18）比 Exp A（1.21）**退步**，差在 mpAUC（0.687 vs 0.721）——需先查。
> - **評分框架**：DCASE 最終分 = PSDS1 + mpAUC，改進要同時顧兩者。
> - **多分支 + mixup 修復暫緩**（tony 先跳過 `mix_mel` 實驗）。

---

## 0. TL;DR

- **timestep、加大 UNet、改架構** → 這些是 **ablation / 工程**,不是論文貢獻。不要當主打。
- **多層 block 融合已被你的實驗判死**(bottleneck + projection head 最強),從貢獻清單移除。
- 真正能變貢獻的是「**讓 label 進到 diffusion**」,但最直覺的版本(diffusion 直接生成 SED 標籤)已被 **DiffSED** 佔走。
- **建議主打 B3:生成–判別共訓**,風味選 (b)「**生成 loss 當正則器、做 label-efficient 的 SED 微調**」。它用 label、又保持半監督,正中 Task 4「異質 + 缺標」主題。
- **6/30 策略**:穩的骨幹 =「生死表 + diffusion⊕BEATs 互補」;**B3 當高風險高回報的主打**。

---

## 1. 背景與目標

現有系統:**MultiBranchMel 前端 → 凍結 DDPM UNet 特徵 → SEDHead → BranchFusion → BiGRU → strong/weak (logits)**。

兩個目標必須同時滿足:
1. **工程**:把 PSDS 做高。
2. **研究**:產出一個**以 diffusion 為核心、可發表**的貢獻。

這兩者最佳解不同——本報告以「研究」為主軸,工程手段(後處理、ensemble)只當衝分工具,不佔貢獻。

---

## 2. 現況盤點(已確認的事實)

| 項目 | 現況 | 來源 |
|---|---|---|
| 最佳特徵層 | **bottleneck (block[3]) + projection head** 最強(1.21);多層融合皆不勝 | 你的 Exp A–E |
| 輸出 | strong/weak 為 **logits**(已移除輸出 sigmoid,改 `BCEWithLogitsLoss` + decode 端 sigmoid) | `ddpm/CRNN.py`、`sed_trainer_pretrained.py` |
| timestep | 特徵抽取用**隨機 t∈[0,1000]**,連 eval 也隨機 | `ddpm.py:34` `q_sample(x, t)` |
| DDPM 狀態 | **凍結**,`choose_model=0`,生成 loss 未使用 | `confs/pretrained.yaml:36` |
| 精度 | `bf16-mixed` | `confs/pretrained.yaml:29` |

**你的層融合實驗(統一 fusion 架構下)**:

| 實驗 | Layer | Score |
|---|---|---|
| Exp A | Bottleneck (projection head) | **1.2119** ← 最佳 |
| Exp A_2 | bottleneck (fusion head) | 0.7111 |
| Exp B | layer0+1+2 | 1.1806 |
| Exp C | layer0+1+2 + bottleneck | 1.2033 |
| Exp D | layer4+5 | 1.1730 |
| Exp E | layer4+5 + bottleneck | 1.1647 |

**結論**:bottleneck 最強,**多層融合不是貢獻方向,架構定案、鎖死。**

---

## 3. 關鍵認知:貢獻 vs 旋鈕

論文貢獻 = **一個 method + 一個 claim + 支撐的 ablation**。據此:

- **timestep**:是 ablation(旋鈕),不是貢獻。有價值(固定 t 還能解鎖特徵快取加速 12 天的實驗),但**撐不起論文新意**。
- **改 diffusion 架構**(加大 UNet / 加時間注意力 / latent diffusion):**新意低、成本高(要重訓)**,本質是 ablation。**不建議當主打**,當附帶 ablation 即可。

---

## 4. 方向選單(全部以 diffusion 為核心)

| 方向 | 是什麼 | 新意(對照已知) | 6/30 可行性 |
|---|---|---|---|
| **B1. diffusion 當 SED 預測器** | 把 [類別×幀] 標籤矩陣當去噪目標,condition 在音訊 → 反擴散生出 SED | **低**:DiffSED 已做邊界版,須改 frame-heatmap + 異質設定才有區隔 | **低**(大改寫) |
| **B2. 類別條件式 diffusion 預訓練** | DDPM 從 `p(mel)` → `p(mel\|labels)`(半監督)→ 特徵 label-aware | **中**:音訊 SED 沒人做 | **中偏難**(要重訓帶條件) |
| **B3. 生成–判別共訓** ⭐ | 同一顆 UNet:生成 loss(無標籤)+ SED loss(有標籤)一起訓 | **中**:影像分割有 Hybrid diffusion 先例,半監督 SED 是新的 | **中**(有 diffwave 範本可搬) |
| **B4. diffusion 當增強/一致性** | 不同 t 去噪視角當 mean-teacher 一致性;或生成合成標註 | 低-中 | 中 |

### 4.1 一定要守住的設計張力

**diffusion 在 Task 4 的存在理由 = 它能從大量「無標籤」音訊學先驗(半監督)。**
若把它改成**全監督**,審稿人會問:「那為什麼不用一顆監督 CNN?」

→ **任何「用 label」的設計都必須保持半監督**(label 只是額外訊號,無標籤的生成訊號要留)。這把 B1(純生成標籤)往下壓,把 **B2 / B3** 往上抬。

---

## 5. 兩根穩的支柱(6/30 骨幹,風險低)

無論主打選哪個,這兩張表幾乎一定有東西寫,先確保它們到位:

### 5.1 生死表(make-or-break ablation)

證明「diffusion 預訓練的特徵真的有用」,回答審稿人「贏是因為架構還是因為 diffusion?」:

| 條件 | 現在能跑? |
|---|---|
| BEATs+CRNN(無 diffusion) | ✅ 官方 baseline 數字現成 |
| diffusion-only(無 BEATs) | ✅ `use_embeddings: False` |
| diffusion + BEATs(完整系統) | ✅ 現在 config |
| 控制組:MAE 預訓練 | ✅ config 已支援(`ddpm_variant: masked` + `channels:3` + `MaskedDDpm.ckpt`) |
| 控制組:random-init(不載預訓練) | ❓ 唯一缺的開關 |

### 5.2 diffusion ⊕ BEATs 互補

主張:**diffusion 是低階生成模型,抓細微時頻/瞬態(onset/offset);BEATs 是高階語意。兩者互補。**

- 三條 ablation:diffusion-only / BEATs-only / 兩者融合 → 證明融合最好。
- **逐類別 PSDS 分析**:指出哪些事件靠 diffusion 贏、哪些靠 BEATs 贏。這張圖是審稿人買單的地方。
- 你其實**已在做基礎版**(`use_embeddings=True` 透過 `cat_tf` 接 BEATs),貢獻是把它講成方法 + 證明互補性。

---

## 6. B3 詳細設計(本報告主體)

### 6.1 概念

**把同一顆 UNet,用兩個目標一起訓練:**

```
                       ┌─────────────────────────────┐
   所有音訊(有/無標籤) →│  共享 UNet (可訓練,非凍結)   │
                       └──────────┬──────────┬───────┘
                                  │          │
                   ┌──────────────┘          └──────────────┐
                   ▼                                          ▼
         生成/去噪 loss  L_gen                       SED head → strong/weak
         (q_sample → 預測 → 重建/去噪)                       │
         無標籤也能算 → 用「全部」資料                 監督 loss L_SED
                                                      (只有有標籤資料能算)
```

**和你現在的關鍵差別**:你現在 ddpm 是「凍結的純特徵抽取器」(`choose_model=0`,生成 loss 沒用)。**B3 把 UNet 解凍,讓「生成 loss」和「SED loss」在同一組權重裡互相拉扯。**

### 6.2 損失函數

```
L = L_SED(有標籤)  +  λ_gen · L_diffusion(全部資料)  +  λ_cons · L_consistency(無標籤, mean-teacher)
```

- `L_SED`:只在有標籤資料 → 讓特徵判別性(你要的「用 label」)。
- `λ_gen · L_diffusion`:**全部資料都能算**(不需標籤)→ 保住生成先驗 + 吃無標籤 → **維持半監督**。
- `λ_cons`:你現有的 mean-teacher 一致性,保留。

### 6.3 命門:凍結 vs 解凍

- **UNet 若仍凍結** → 生成 loss 對特徵毫無作用,B3 空轉。**B3 必然要解凍**(全解或解最後 N 層)。
- **解凍風險**:UNet 很小(dim=32),在有限 strong label 上解凍 → 易過擬合,或 **SED loss 壓垮生成先驗(catastrophic forgetting)** → 退化成普通小 CNN,審稿人又問「diffusion 在哪」。
- **緩解(你 code 都有現成)**:`staged_manager` / `stage_callback` 就是為此而生——前期凍結、後期解凍末幾層、低 LR、小 λ_gen。

### 6.4 兩種風味(建議選 b)

| 風味 | 機制 | 論文故事 |
|---|---|---|
| (a) 完全共訓 | SED loss + 生成 loss 都灌進 UNet,平起平坐(diffwave 範本即此) | 「generative-discriminative 共訓」 |
| **(b) 生成 loss 當正則器** ⭐ | UNet 為 SED 微調,但小 λ 生成 loss **防止它漂離生成先驗** | 「**用 diffusion loss 當生成正則器,做 label-efficient 的 SED 微調**」 |

**(b) 賣點最清楚**:不是「diffusion 取代監督」,而是「**diffusion 先驗防止監督微調過擬合**」,在缺標/低資源下特別有效 → 直接命中 Task 4 主題。

### 6.5 能變論文的 ablation

| 設定 | 問的問題 |
|---|---|
| ① 凍結 diffusion 特徵(你現在) | baseline |
| ② 解凍 UNet + 只有 SED loss | 「解凍會不會過擬合/毀掉先驗?」(對照) |
| ③ 解凍 UNet + SED loss + 生成 loss(B3) | 「生成 loss 有沒有救回來、PSDS 有沒有贏?」 |
| ④ 掃 λ_gen × 低標籤比例 | 「越缺標,B3 優勢越大?」← 主題殺手鐧 |

**故事線**:②過擬合 → ③靠生成正則器修好 → ④證明缺標下贏最多。

### 6.6 程式現況與要動的地方(僅說明,未改)

**好消息:`diffwave_RNN` 已是一個完整可跑的 B3 範本。**

- `diffwave_RNN.py:246` `feature, p_loss = self.diffwave(x)` → 同一 model 同時吐特徵 + 生成 loss。
- `diffwave_tony.py:91` `p_loss = self.loss_fn(audio, predicted)` → 去噪重建 loss。
- `diffwave_RNN.py:313` `return self._get_logits(...), p_loss`。
- `sed_trainer_pretrained.py:481` `tot_loss = supervised + self_sup + p_loss * loss_weight`。

**要搬到 ddpm 模型,需要(未做)**:
1. 讓 `LitDDPM` 吐出 diffusion loss。`StandardLitDDPM` 的 `self.diffusion` 是 `GaussianDiffusion`,其 `forward(x)` 直接回傳擴散訓練 loss;`MaskedDDpm` 有 `p_losses`。
2. 讓 `ddpm/CRNN.py` 的 `forward` 改回傳 `(strong, weak), p_loss`(對齊 `choose_model=1` 的解包)。
3. `choose_model: 1`,並用 `staged_manager` 排解凍時程。

> ⚠️ 注意:`choose_model=1` 那條解包(`(strong,weak), p_loss = self.detect(...)`)現在對應的是 **diffwave**;直接對現在的 ddpm 模型開 `choose_model=1` 會因回傳結構不符而出錯,**必須先做上面第 2 點**。

### 6.7 解凍 + λ_gen 排程草案(供思考,對應 staged_manager config 格式)

```yaml
# 概念草案,非最終值
use_staged_training: True
loss_weight: 0.1          # λ_gen(目前是全域常數,非 per-stage)
stages:
  - name: "warmup_frozen"        # 先凍結,只訓 SED head,讓 head 穩定
    start_epoch: 0
    end_epoch: 99
    ddpm_freeze: true
  - name: "unfreeze_last2_reg"   # 解凍末 2 層,生成 loss 當正則器
    start_epoch: 100
    end_epoch: 259
    ddpm_freeze: false
    ddpm_finetune_layers: 2
    ddpm_dropout: 0.2
    optimizer: {lr: 0.00001}     # 低 LR 防止毀先驗
```

> 註:`staged_manager` 目前排的是 freeze/unfreeze/lr;**λ_gen(`loss_weight`)是全域常數**。v1 先固定 λ_gen;若要 per-stage 排程 λ_gen,需小幅擴充(可當後續)。建議 v1 先掃幾個固定 λ_gen ∈ {0.01, 0.1, 0.5}。

### 6.8 可行性與風險(誠實版)

**可行性**:中等(有 diffwave 範本)。

**真實風險**:
- 解凍動態難調(λ_gen、解幾層、LR),**12 天有可能跑不出贏 baseline 的數字**。
- 小 UNet 容量可能不夠,benefit 有限。
- bf16 下生成 loss 與 SED loss 數值尺度要平衡。

---

## 7. 建議的 6/30 計畫

| 優先 | 動作 | 角色 |
|---|---|---|
| 1 | 補上 random-init 開關,跑完**生死表**(其餘三格現成) | 骨幹(必須) |
| 2 | **diffusion⊕BEATs 互補**三條 + 逐類別分析 | 骨幹(必須) |
| 3 | **B3 (b 風味)**:LitDDPM 吐 loss → CRNN 回傳 p_loss → 解凍排程 → 跑 ②③④ | 高風險高回報主打 |
| 4 | (選)timestep 固定 + 特徵快取,加速上面所有實驗 | 加速器 |
| — | **砍掉**:cSEBBs、ensemble、擴大預訓練資料 | 非貢獻,deadline 前不碰 |

**風險定位**:1+2 幾乎一定有東西寫(保底);3 若 ④「越缺標越贏」跑出來,這篇就從「我們用了 diffusion 特徵」**升級成「我們提出 diffusion 共訓 for 半監督 SED」**。

---

## 8. 相關工作與區隔(投稿必備)

| 文獻 | 它做了什麼 | 你怎麼區隔 |
|---|---|---|
| **DiffSED** (AAAI 2024) | diffusion **生成事件邊界**(noisy proposals → 邊界),Transformer decoder | 你是**共訓 feature backbone**,不是生成標籤;且打半監督異質設定 |
| **Hybrid diffusion** (2408.03433) | 影像分割:監督+生成預訓練共訓 | 你搬到**半監督音訊 SED**,且強調「缺標下的生成正則」 |
| **Revisiting SSL for SED** (2505.11889) | SSL 互補融合 + 自適應後處理 | 你引入**新模態(diffusion)**與 BEATs 互補 |
| diffusion-features 文獻 (survey 2407.00783 等) | 特徵隨 block/timestep 劇變,峰值在 early-middle | 支撐你 timestep / 層選擇的 ablation |

---

## 9. 參考來源

- DiffSED: Sound Event Detection with Denoising Diffusion (AAAI 2024) — https://arxiv.org/abs/2308.07293
- Hybrid diffusion models: supervised + generative pretraining for segmentation — https://arxiv.org/pdf/2408.03433
- Revisiting SSL for SED: complementary fusion and adaptive post-processing — https://arxiv.org/abs/2505.11889
- Diffusion Models and Representation Learning: A Survey — https://arxiv.org/html/2407.00783v1
- Do Text-free Diffusion Models Learn Discriminative Visual Representations? — https://arxiv.org/abs/2311.17921
- DCASE 2024 Task 4 Overview — https://arxiv.org/abs/2406.08056
- Diffusion Models as Masked Audio-Video Learners — https://arxiv.org/pdf/2310.03937

---

## 10. 待你決定的問題

1. 主打要不要押 **B3 (b 風味)**?或先只做 1+2 骨幹、B3 當下一篇?
2. B3 若做,**解凍幾層 / λ_gen 範圍**要不要我先做更細的實驗矩陣(紙上)?
3. 生死表的 **random-init 開關**要不要先做(這格是骨幹唯一缺口,改動很小)?
