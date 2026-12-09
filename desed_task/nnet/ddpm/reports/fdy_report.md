# FreDNet 論文對照分析 — 對本系統的可移植性與路線決策

> 更新：2026-07-15｜對照基準：`report.md`（version_7 / exp-007）
> 論文：Nam, Min, Choi, Choi, Park (KAIST), *Self Training and Ensembling Frequency Dependent Networks with Coarse Prediction Pooling and Sound Event Bounding Boxes*, DCASE2024 Challenge Tech. Report.
> 來源：<https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_Nam_38_t4.pdf>
> 本檔只寫「論文帶來的增量」，不重複 `report.md` 已有的診斷；交叉引用一律指 `report.md` 的章節。

---

## 0. 結論

- **論文的絕對數字不可與本系統混用**（§2）。它的 baseline 是自行重跑的，PSDS1 0.520 / mpAUC 0.637，與本 repo 參考的官方 baseline（0.49 / 0.73）方向相反。**只能借它的 Δ（同設定內相對變化），不能借絕對值。**
- **論文佐證了 §3.3 的 SEBBs 結案**：cSEBBs 增益依賴 ensemble，單模型只值 +0.012~0.020（§3）→ 即使 `csebbs.tune()` 調好，單系統期望增益 ~+0.015，**建議連 tune 都不要花**，§3.3 結案升級為終案。
- **論文的中心論點（頻率軸不具平移等變性）正好打中 `UNetToSEDProjection` 的 `AdaptiveAvgPool2d`**（§4）→ 為 §6 的 **F1（`sed_head: weighted_fusion`）** 提供 motivation，且給出比原 F1 更精確的可證偽預測：**打的是弱 4 類 mpAUC，不是 PSDS1**。
- **新項目：coarse prediction pooling**（§5），`improvements.md` 完全沒有。直接打本系統唯一的缺口（mpAUC）。⚠️ 論文無此項單獨 ablation，機制論證強、增益未知。
- ⚠️ **`confs/ddpm.yaml:20` 現值 `feature_t: 999` 是一顆待發射的啞彈**（§6），與 §5 的實驗計畫直接矛盾。與論文無關，順手查到，優先級最高。
- **路線**：F1（零成本）先跑 → 讀弱 4 類 → 再決定 A（頻率相依 UNet，需重 pretrain）vs 🎯B3（解凍共訓）。**兩個結果都指向 A，但「F1 空手」反而是 A 更強的理由**（§7）。
- **FDY 落點（§4.4，回答「能不能用在 UNet / SED head」）**：塞 UNet ＝ Route A（`FDY.py` 非 drop-in、須重 pretrain）；**塞 SED head 才是甜蜜點**——head 可訓、頻率軸還在、`Dynamic_conv2d` 真 drop-in、不用重 pretrain，是 F1（靜態）與 A（dynamic UNet）之間漏掉的「dynamic head」中間檔（§8 #1.5）。有軸向陷阱須 transpose。

---

## 1. 論文是什麼（三句話）

**FreDNet = frequency-dependent everything。** 中心主張：SED 的時頻圖在**頻率軸上不具平移等變性**（狗叫的低頻諧波和高頻諧波不是同一個東西平移過去），標準 2D conv 的先驗是錯的。

三個貢獻：①**FreDNets**（FDY conv → 輕量化的 PFD / PDFD conv，無 ensemble 就 +15.1%）；②**coarse prediction pooling**（對齊 DESED 與 MAESTRO 的時間解析度差）；③PFD 的多種 dilation 變體天生適合 ensemble。

架構：ATST(frozen) + BEATs(frozen) + **CNN(trainable, PDFD conv)** 三分支 → concat → RNN → FC。外加 AudioSet self-training 與 cSEBBs 後處理。

---

## 2. ⚠️ 數字不可混用 — 先立這條規矩

| | PSDS1 | mpAUC | sum |
|---|---:|---:|---:|
| 論文的 "baseline"（自行重跑） | 0.520 | 0.637 | 1.157 |
| **本 repo 參考的官方 baseline**（`report.md §1.1`） | **0.49** | **0.73** | **≈1.22** |
| 本系統 v7 teacher | 0.4942 | 0.6829 | 1.1772 |
| 論文最佳單模型 PDFD-CRNN(1/8,1223) | 0.526 | 0.772 | 1.298 |
| 論文最佳 ensemble + self-train + cSEBBs | 0.577 | 0.790 | 1.367 |

兩套 baseline **方向相反**：論文的 PSDS1 高 0.03、mpAUC 低 0.09。同一個 dev-test、同樣宣稱 true PSDS1，卻差這麼多 → 論文的 baseline 是它自己的重訓版本，設定與官方公告值不同。

**規矩**：借 Δ，不借絕對值。任何「你比論文的 X 低」的推論一律無效。

（我先前口頭推論「本系統 PSDS1 0.494 落後 baseline 0.520 → 缺 trainable CNN 前端」**是錯的**，正是踩了這個坑。`report.md §0` 早已寫明：PSDS1 已平/略超官方 baseline，**缺口全在 mpAUC**。此論證作廢。）

---

## 3. 論文佐證 §3.3：SEBBs 該終案，連 tune 都別花

`report.md §1.2` 已用 v7 ckpt 做過真 A/B，結論 `use_sebbs: False`（PSDS1 −0.035~−0.040），並留了一條救援路徑：`csebbs.tune()` 網格搜尋。**論文的數據建議連這條都不要走。**

拆開論文 Table 2，同一模型只換後處理：

| 設定 | median | cSEBBs | Δ PSDS1 |
|---|---:|---:|---:|
| PFD-CRNN(1/8)，self-train，**單模型** | 0.539 | 0.551 | **+0.012** |
| PDFD-CRNN(1/8,1123)，self-train，**單模型** | 0.537 | 0.557 | **+0.020** |
| Ensemble 1 | 0.527 | 0.577 | **+0.050** |
| Ensemble 2 / 3 | 0.537 / 0.536 | 0.575 / 0.574 | +0.038 |

**cSEBBs 的增益依賴 ensemble 平滑過的 score 曲線**——單模型只有 ensemble 的 1/3。機制上合理：cSEBBs 靠 change detection 找邊界，單模型的 score 曲線抖動大，change-point 抓不準。

推論：本系統是單系統（`report.md §3`：單系統交 student），即使把 `csebbs.tune()` 的網格全掃過、參數調到論文水準，**期望增益上限也只有 ~+0.015**，而 tune 需要自訂 psds1+mpauc 聯合 selection_fn（內建 `select_best_psds` 只顧 PSDS）。投入產出不成比例。

**處置：§3.3 由「結案」升級為「終案」。若哪天做了 ensemble（`report.md §3` 的待辦），再回頭撿。**

---

## 4. 論文的中心論點打中 `UNetToSEDProjection` → 為 §6 F1 提供 motivation

### 4.1 現況（`SED_head.py:59-70`，即現用的 `sed_head: "projection"`）

```python
self.channel_temporal_attention = Conv2d(C, C, kernel=(freq_bins,1)) + Sigmoid  # 輸出 freq 維 = 1
x = x * self.channel_temporal_attention(x)   # 門控 broadcast → 頻率軸上是常數
x = self.freq_pool(x)                        # AdaptiveAvgPool2d((1,None)) — 32 個 freq bin 無差別平均
```

UNet block[3] 特徵是 `[bs, 128, 32, T]`——**頻率軸還在**（128 mels / 2^(len(dim_mults)-1) = 32 bins，見 `CRNN.py:175`）。head 拿到後：頻率軸**均勻門控 → 直接平均**。attention 的 conv kernel 雖然跨了 32 bins 來算權重，但輸出特徵裡頻率資訊只以「一個純量門控」殘留。

論文 §2.2 反的就是這件事：

> FDY conv applies frequency-adaptive convolution kernel to **release translational equivariance along frequency axis** of time-frequency features.

`improvements.md` 的 F1 已經指出這點（「抹平頻率結構」），並備好了零程式碼的篩選：`sed_head: weighted_fusion`（`WeightedLayerFusion01`，`Conv2d(128,128,(32,1))`，每個 freq bin 對每個 output channel 獨立權重、不平均，`SED_head.py:22-25`）。**論文替 F1 提供了強力外部證據：頻率相依性是 DCASE2024 前段班的共同主軸，無 ensemble 就值 +15.1%。**

### 4.2 論文給了比原 F1 更精確的預測 — 改看弱 4 類 mpAUC

原 F1 標的寫的是「PSDS1」（`improvements.md` 表）。**這個標的可能是錯的**，理由：

- 頻率結構是**分類**線索（哪一類），不是**定位**線索（邊界在哪）。
- `analysis.md §2.1` 的主瓶頸診斷是**時間軸**：「bottleneck（block[3]）時間軸 T/4 再插值回來，語意最強、時間最粗」，定位比 0.636。時間軸的病，頻率軸的藥治不好——那是 B1（加細時間 block）的領域。
- mpAUC 是逐秒排序（偏分類）→ 頻率相依性該打這裡。而 mpAUC 正是本系統**唯一**的缺口（0.68–0.69 vs 0.73，`report.md §0`）。
- 更精確：**弱 4 類的判別資訊物理上就在頻率軸**——brakes_squeaking = 高頻窄帶尖銳、wind_blowing = 低頻寬頻。`AdaptiveAvgPool2d` 平均掉頻率軸，正好抹掉這兩類最有辨識度的東西。而它們是全場最弱（0.34 / 0.49）。

**F1 的可證偽預測（跑前寫下）**：`sed_head: weighted_fusion` 單一變數重訓 200ep，
- 主要看 **brakes_squeaking + wind_blowing 的 teacher mpAUC**，預測 **brakes > 0.42（+0.08）、wind > 0.55（+0.06）**；
- mean mpAUC 預測 **> 0.71**（過噪聲 floor 0.02）；
- **PSDS1 預測不動**（|Δ| < 0.003）——若 PSDS1 大漲反而要懷疑歸因。

此預測與 `report.md §1.3` 的量測規範一致（「必記弱 4 類逐類別 mpAUC；某 t 若專救弱類，mean 沒動也值得」）。

### 4.3 誠實的邊界

`weighted_fusion` 是**靜態** frequency-dependent（每個 freq bin 一組固定權重）；論文的 FDY / PFD 是 **input-adaptive dynamic kernel**（kernel 隨輸入內容變）。**F1 讀到的數字是頻率相依性的下界，不是天花板**——別把 F1 的小增益解讀成「頻率相依性沒用」。這條對 §7 的決策至關重要。

### 4.4 落點盤問：`fdy/FDY.py` 直接塞進 UNet 還是 SED head？

`FDY.py` 提供 `Dynamic_conv2d`（`in→out`，`n_basis_kernels` 個 basis kernel 由 `attention2d` 依輸入算 softmax 權重動態加權）——是 `nn.Conv2d` 的 input-adaptive 替身。兩個落點成本天差地別：

**(A) 塞進 UNet convs ＝ §7 的 Route A，且 `FDY.py` 不是 drop-in**
- UNet 是 pip 套件 `denoising_diffusion_pytorch.Unet`（`base_ddpm.py:20,74`），conv 藏在 `ResnetBlock` 的 `WeightStandardizedConv2d`。要換必須 fork/subclass 套件，config 改不動。
- 更致命：UNet **凍結**、權重從 `ddpm.ckpt` 載入。換 conv 型別 → ckpt 權重不相容 → **必須從頭重 pretrain DDPM**。正是 §7 Route A 那條（貴、需人工批准）。
- 而且 `Dynamic_conv2d` **沒有 timestep conditioning、沒有 weight-standardization/residual** → 它是 CRNN 式 conv，**不能原封貼進 diffusion 的 ResnetBlock**；能借的是「頻率相依 kernel」這個**機制**，不是這段程式碼。§7 早把這條定調為「重寫 UNet 的 inductive bias」，`FDY.py` 只是機制參照。
- 結論：**可行但＝Route A**，貴、需重 pretrain、需批准。不是「拿 `FDY.py` 一貼就好」。

**(B) 塞進 SED head ＝ 便宜、真 drop-in、§7 A/B3 二分法漏掉的中間檔** ⭐
- head（`SED_head.py` 的 `UNetToSEDProjection` / `WeightedLayerFusion01`）是**可訓練**的（`CRNN.py:166` 只凍 `self.feature`，head 現訓），吃 UNet block 特徵 `[bs,128,32,T]`——**頻率軸 32 bins 還在**。
- 現況 head 把頻率軸「均勻門控 ＋ `AdaptiveAvgPool2d` 平均」抹平（§4.1）。把平均前那步換成 `Dynamic_conv2d` → input-adaptive 的頻率相依 kernel，**且完全不用重 pretrain**（head 跟下游 200ep 一起訓）。這正是 §4.3「靜態 `weighted_fusion` 是下界、dynamic 才是天花板」的 dynamic 版本。
- ⚠️ **軸向陷阱（會靜默算錯、必記）**：`FDY.py` forward 註解假設輸入 `[bs, C, frames, freqs]`（time=dim2, freq=dim3），本 repo DDPM/head 一路是 `[bs, C, freq, T]`（freq=dim2, T=dim3）——**兩軸互換**。FDY 的「頻率相依」（attention 沿 freq 變）在其 layout 下是 `pool_dim="time"`，且 `Dynamic_conv2d.forward` 的 `unsqueeze` reshape 全 hardcode 成該 layout。直接餵 `[bs,C,freq,T]` 會軸錯位。**安全做法：進 FDY 前 transpose 成 `[bs,C,T,freq]`、出來轉回**，別靠改 `pool_dim` 硬湊（assert 只擋一部分、語意會糊）。
- 成本：`Dynamic_conv2d(128,128,3)` 權重 ≈ 4×128×128×3×3 ≈ 590K，modest、trainable、compute 便宜。
- **定位：這是 F1（靜態 `weighted_fusion`，零程式、已接好）與 A（dynamic UNet，重 pretrain）之間的第三檔——「dynamic head」。** ROI 排序：先 F1 量頻率結構在不在 → 若在、但靜態撈不夠 → 上 dynamic head（FDY-on-head，見 §8 #1.5）→ 仍不夠再談 A。
- 與 `report.md §1.3` 呼應：固定-t 掃描證明「純加細 t 救不了 UNet 貢獻」，槓桿本就該從 UNet 轉到 head——(B) 正是最便宜的那一手。

### 4.5 已實作：`sed_head: fdy`（FDY-on-head）2026-07-21

**做了什麼**（未重訓、未 commit、未改 yaml；只加 code + self-check）：
- `SED_head.py`：新增 `UNetToSEDProjectionFDY`——`UNetToSEDProjection` 的 dynamic 版。唯一差別：freq 池化「之前」插一顆 `Dynamic_conv2d`（`..fdy.FDY`），kernel 依 frequency 動態組合；池化後的 tail（`freq_pool → channel_proj → interpolate`）與原版逐行相同（隔離變因，只換「怎麼收頻率軸」）。
- `factory.py`：`SED_HEADS` 註冊 `"fdy"`、`build_sed_head` 加 `fdy` 分支（mirror `projection`）。
- **軸向陷阱已處理**（§4.4）：`transpose(2,3)` → `Dynamic_conv2d(pool_dim="time")` → `transpose(2,3)` 轉回；`kernel=3, padding=1` 保長。
- **self-check**（`python -m desed_task.nnet.ddpm.SED_head`）：`[2,128,32,157]` → `[2,128,156]`，assert 通過；`build_sed_head("fdy")` 亦通過。
- **啟用**＝`confs/ddpm.yaml` 設 `sed_head: fdy`（單一旋鈕），其餘比照 v7。

**架構圖（sed_fdy head）**——與 baseline `projection` 對照，重點在「靜態平均 vs 頻率動態」：

```
             UNet block[3] 特徵（凍結 DDPM 抽出）
             feats[-1] = [bs, 128, 32, T]        (C=128, freq=32, T≈157)
                   │
   ┌───────────────┴────────────────────────────────────────────────┐
   │  projection（baseline）           │  fdy（本次實作）              │
   │                                    │                              │
   │  Conv2d(C,C,(32,1))+Sigmoid        │  transpose(2,3)              │
   │     → gate [bs,128,1,T]（freq→1）  │     [bs,128,T,32]  ← 軸橋接   │
   │  x = x * gate（freq 軸常數門控）    │        │                     │
   │                                    │  Dynamic_conv2d(128→128,     │
   │                                    │     k=3,p=1, pool_dim="time")│
   │                                    │   ├ attention2d: mean over T │
   │                                    │   │   → conv1d(k3) → softmax │
   │                                    │   │   → [bs, n_ker=4, 32]    │
   │                                    │   │   （權重沿 freq 變）      │
   │                                    │   └ 4 basis kernel 逐 freq   │
   │                                    │       動態加權               │
   │                                    │  BatchNorm2d + ReLU          │
   │                                    │  transpose(2,3) → [bs,128,32,T]
   └───────────────┬────────────────────────────────────────────────┘
                   ▼           ← 以下 tail 兩者完全相同 ──
   AdaptiveAvgPool2d((1,None))  → [bs,128,1,T] → squeeze → [bs,128,T]
                   │
   Conv1d(128→128, k=1)         → [bs,128,T]
                   │
   interpolate(T→156)           → [bs,128,156]  → 進 BEATs 融合 / RNN
```

**一句話**：projection 用一個**靜態純量門控**把 32 個 freq bin 收成 1（頻率結構被平均抹掉，§4.1）；fdy 在平均「之前」先用**输入相依、逐 freq 變化**的 kernel 處理頻率軸，把 §4.3 說的「靜態下界」升級成「dynamic」——標的仍是弱 4 類 mpAUC（§4.2 的可證偽預測照舊適用）。

---

## 5. 新項目：Coarse Prediction Pooling（`improvements.md` 沒有）

論文 §2.4。MAESTRO 的 label 是 **1s 解析度**（10 frames / 10s），模型輸出 156 frames / 10s。論文的做法：MAESTRO 預測前後 **pad 2 frames → max pool（filter=16, stride=16）**，**再**進 MAESTRO BCE loss。

機制論證：本系統（grep 過 `local/sed_trainer_pretrained.py`，無任何對應實作）現在拿 1s 的粗標籤去逼 6.4ms 的細預測，**loss 算在錯的 granularity 上**——等於在教模型把「標註的時間模糊」當成訊號學。這對逐秒排序指標（mpAUC）是直接的傷害，而 mpAUC 是本系統唯一缺口。

⚠️ **論文沒有這一項的單獨 ablation**——Table 2 每一行都內含 coarse pooling（是他們的標配）。所以：**機制論證強，期望增益未知**。不可引用「論文證明 +X」。

實作前需確認：本系統 MAESTRO label 目前是否已上採樣到 frame level（DESED2024 baseline 的標準做法）。若是，coarse pooling 就是把 prediction 反向 pool 回 1s 對齊，改動落在 loss 端、不碰 eval path、不是 Goodhart → 依 `STRATEGY.md` 屬**自動 OK** 門。

---

## 6. ⚠️ 順帶查到：`feature_t: 999` 是待發射的啞彈（與論文無關）

`confs/ddpm.yaml:20` 現值 `feature_t: 999`。cosine schedule 實算：

```
t=999   sqrt(alpha_bar)=0.000049   signal:noise=0.000049
t=200   sqrt(alpha_bar)=0.947504   signal:noise=2.96
t=150   （介於 100/200 之間）      signal:noise≈4
t=100   sqrt(alpha_bar)=0.985685   signal:noise=5.85
t=50    sqrt(alpha_bar)=0.995854   signal:noise=10.95
```

`ddpm.py:34` 的 `q_sample(x, t)` 在 t=999 給出 `x_t = 0.000049·x₀ + ~1.0·ε` ≈ **純高斯噪聲**。UNet 看到的輸入裡，log-mel 只剩十萬分之五 → DDPM branch 輸出的幾乎是噪聲響應，整個 SED 實際上只靠 BEATs 撐。

三個問題：
1. **與 §5 的計畫直接矛盾**：P0 基準是 v7（`random`/`null`），P1 掃 {0,25,50,100,200,400}，P2 用 t=50/150。**999 不在任何一個掃描點上**，也違反文獻先驗（DDPM-Seg / Baranchuk et al. ICLR'22：判別特徵在小 t 最強）。
2. `confs/ddpm.yaml` 是 **untracked**（`git log -- confs/ddpm.yaml` 空）→ 這個值下次 `loop.py launch` 直接生效，`launch` 的髒工作區檢查擋不住。
3. **真正的代價是假陰性**：跑出來會像「DDPM 特徵沒用」，然後照 §5 的決策規則你會**停止投資 UNet 路線**——而那條路線就是本研究的主張。這個錯誤結論是這個 t 造出來的，不是 UNet 的事實。

**處置：改為 `feature_t: 150`（§5 P2 的文獻先驗點）。零成本，優先級高於本檔其他所有項目。**

> **更新（2026-07-21，`report.md §1.3`）**：E2 已刻意把 t=1000 當一個掃描點重訓，**沒崩、Score 反而最高**。這裡怕的「假陰性」沒發生——但機制解讀要翻面：t=1000 不崩不是「DDPM 特徵有用」，而是 **head 在 t=1000 下學會忽略近噪聲的 UNet 輸出、全押 BEATs**，照樣拿全場最佳 → 正好**坐實「DDPM 加值薄、BEATs 撐全場」**，也印證槓桿該從「掃 t」轉到 head（§4.4）。§6 的「別讓 config 靜默停在 999」仍成立（那是防意外，不是防崩分）。

---

## 7. 路線決策：A（頻率相依 UNet）vs 🎯B3（解凍共訓）

### 7.1 兩條路線

| | **A：frequency-dependent UNet** | **🎯B3：生成–判別共訓**（`improvements.md`） |
|---|---|---|
| 改什麼 | UNet 的 conv → PFD conv（論文 §2.2，1/8 channel 走 dynamic branch，輕量） | 解凍 UNet，生成 loss（無標籤）+ SED loss 共訓 |
| ckpt | **作廢，需重 pretrain** | 從 `ddpm.ckpt` 續，**不需重 pretrain** |
| 成本 | 高（pretrain + 200ep 下游） | 中（200ep 共訓） |
| 對 `improvements.md`「DDPM 加值薄(+0.03)、凍結特徵撐不起強貢獻」的回答 | **修根因**：不是凍結的問題，是 pretrain 的 inductive bias 錯了 | **繞過**：讓 SED loss 去修凍結特徵的不足 |
| 研究賣點 | 生成模型的頻率 inductive bias 設計 — novel，且對 generation 本身成立 | 生成–判別共訓 — 已在計畫中 |

**B3 便宜得多且已列 🎯，A 更 novel 且更貴。兩者都在「generation model for SED」的研究線上，不是二選一的死敵**——A 可以在 B3 之後做（B3 的結論不會作廢 A 的問題）。

### 7.2 A 的框架必須換掉

**不要**寫成「把 UNet 換成 FreDNets」——ckpt 作廢、要重 pretrain，而且 reviewer 第一個問題就是「所以貢獻是什麼？FreDNet 是 KAIST 的」。

**要**寫成一個 research question：

> FreDNet 證明了頻率相依性對**判別式** SED 有用（無 ensemble +15.1%）。但沒人問過：**生成式** mel modeling 該不該有 frequency-dependent 的 inductive bias？生成式訓練學到的頻率相依表徵，遷移到 SED 是否優於判別式訓練的？

這個問題對 generation 本身就成立：現行 UNet 是 `dim=32, dim_mults=[1,2,4]` 的標準 image UNet（~10M params，ckpt 41M）——為自然影像設計，2D conv 在兩個軸都假設平移等變。**用影像的先驗生成頻譜**，這個 bias 在頻率軸上本來就是錯的。FreDNet 幫忙論證了一半 motivation。

**A 的免費副產品**：生成品質。若 frequency-dependent UNet 的 mel 生成更好（FID / reconstruction loss），那是第二個貢獻，完全站在 generation 那一側。「更好的 mel generation → 更好的 SED features」，frequency-dependence 是介入變數——這是一條完整的因果鏈，而不是「換了個 head」。

### 7.3 F1 的兩個結果如何讀（重要且反直覺）

- **F1 動了**（弱 4 類 mpAUC 起來）→ UNet 特徵**有**頻率結構、且 head 在浪費它。A 的上限提高（pretrain 學得更好應該更多）；但也要考慮 **F1 可能就撈夠了，A 的邊際收益變小**。
- **F1 空手** → 排除了「head 浪費」這個解釋。因為 brakes/wind 的判別資訊**物理上必定在頻率軸**，保留頻率軸仍撈不到，只剩一個解釋：**pretrain 沒把這些結構學進特徵** → **A 正是解方，而 F1 的空手是 A 最強的 motivation**。
  - 保留的第三種可能：結構在更早的 block（block[3] 是 bottleneck，freq 已降到 32 bins）→ 那是 B1 的領域，需先排除。

**所以 F1 不是 A 的 go/no-go 開關，它是 A 的 motivation 定性器**——決定論文裡 A 那一章的故事怎麼講。這也是為什麼 F1 必須先跑：**先改 UNet 再看分數，探針還是壞的，測不到自己改對了沒，改動的可解讀性為零**（也違反 `STRATEGY.md` 關卡 1）。

### 7.4 「改 SEDHead 會稀釋 generation 賣點嗎」— 不會，反了

head 是所有 diffusion-feature 論文的標配（DDPM-Seg 也有）。論文裡一句話帶過：「we use a frequency-preserving projection to avoid collapsing the frequency structure of UNet features」——這是**實驗嚴謹性**，reviewer 只會點頭。

**改 head = 控制變數／測量工具。改 UNet = contribution。** 真正稀釋賣點的是另一邊：拿漏水的 head 量出「diffusion features 對 SED 沒用」，然後沒有論文可寫。

---

## 8. 建議順序

| # | 動作 | 變數 | 重訓 | 成本 | 標的 |
|---|---|---|:---:|---|---|
| **0** | `feature_t: 999 → 150`（§6） | — | — | 0 | **防假陰性**，非假設檢驗 |
| **1** | `sed_head: weighted_fusion`（§4，= `report.md` F1） | 1 | 是 | 1×200ep | **弱 4 類 mpAUC** |
| **1.5** | FDY-on-head（`sed_head: fdy`，✅ code 已實作 §4.5，待重訓） | 1 | 是 | 1×200ep | 弱 4 類 mpAUC（F1 撈不夠才上） |
| **2** | coarse prediction pooling（§5） | 1 | 是 | 1×200ep | mpAUC 缺口 |
| **3** | 🎯B3 生成–判別共訓（已在 `improvements.md`） | 1 | 是 | 1×200ep | DDPM 加值薄的根因 |
| **4** | A：PFD conv UNet + 重 pretrain（§7） | 1 | 是 | pretrain + 1×200ep | 研究貢獻；需人工批准 |
| ❌ | `csebbs.tune()`（§3） | — | — | — | **撤銷**，單模型期望 ~+0.015 |

**#0 與 #1 可否併成一個 run？** 兩者都是「修復測量缺陷」而非「檢驗假設」（999 是純噪聲、head 平均掉頻率軸），本質屬 `STRATEGY.md` Tier 0 的精神。若併：該 run 定位為 **instrumentation run，不得宣布勝利**，只產出一個可信基線，之後所有 UNet 改動對它比。若拆：#0 併進 §5 的 P2（`feature_t: 150` 本來就是 P2 的點），#1 獨立——**建議拆**，因為 §5 P2 本來就要跑，#1 才能保持單一變數、其預測（§4.2）才可證偽。

判讀一律照 `analysis.md §3.1` 的噪聲 floor：**PSDS1 > 0.003、mpAUC > 0.02**，單系統看 student。

---

## 9. 論文中確認不可移植的部分

| 論文項目 | 為何不可移植 |
|---|---|
| FilterAugment + frequency warping（§2.1） | 論文明說「只套 CNN branch，因為另兩個 branch 不 trainable」。本系統無 trainable CNN branch（`ddpm/CRNN.py:89` 建了 `self.cnn`，但 `forward()` 從未呼叫 → **dead code**，白佔記憶體不影響正確性）。套在 mel 上會讓 frozen DDPM 吃到 train/test 分布不一致。需先有 trainable 前端才有意義。 |
| AudioSet self-training（§2.6） | 153,977 檔的 pseudo label + ensemble 產標。本系統單 GPU、每月 ~10 run 的預算下不可行。 |
| Ensemble（§2.7、Table 1 每個 ensemble 10+ 模型） | 同上。論文 1.298（最佳單模型）→ 1.367 幾乎全靠 self-train + ensemble——**這 0.07 是資源換來的，不是想法**，與本研究主張無關。 |
| ATST branch | mpAUC 的已知手段（論文特別註明不 fine-tune ATST，因為會傷 MAESTRO 的 MPAUC）。技術上可移植（`extract_embeddings.py` 已有框架），但屬 Tier 3 且與 generation 賣點無關 — 列為備案，非優先。 |
