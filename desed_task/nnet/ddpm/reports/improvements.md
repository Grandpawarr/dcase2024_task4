# 改進細節：待跑實驗的做法、config 與判讀規則

> 更新：2026-08-02
> **本檔只放「怎麼做」**：每個待跑實驗的動機、具體 config、可證偽預測、斃殺條件。
> 概要與優先順序看 [`report.md §2`](report.md)；瓶頸診斷看 [`analysis.md`](analysis.md)。

**共用規則**：一次一變數、200 epoch、單系統看 student、Δ 過噪聲 floor（PSDS1 > 0.003、mpAUC > 0.02）才算真。
⚠️ 跑之前先固定 `feature_t_eval`，否則 eval 隨機（`analysis.md §3.2`）。

---

## E3. DDPM 單獨貢獻消融 ⭐ 最高優先（2026-08 下週跑）

### E3.1 動機

固定-t 掃描（`report.md §1.3`）與 fdy head（`report.md §1.4`）**全部落在噪聲帶內**。共同原因是 **BEATs 一直把負載吸走**——head 學會忽略 DDPM 分支（t=999 純噪聲輸入反而 Score 最高即為明證）。

所以「**DDPM 分支到底有沒有料**」這個問題，**至今從來沒被真正量到**。

### E3.2 做法

拿掉 BEATs，讓 DDPM 特徵成為唯一資訊來源：
```
DDPM 凍結特徵 [bs,128,32,T/4] → SEDHead（投影）→ [bs,156,128] → RNN → dense
```
`CRNN.forward` 本來就有這條路徑（`use_embeddings` 為 False 時跳過 BEATs 融合），**不需改任何程式碼，只動 config**。

### E3.3 三個 run（每個只動一個變數）

**跑法：手改 `confs/ddpm.yaml` + `confs/pretrained.yaml`，一次跑一個。**（不另建 config 檔——那是拋棄式器材，會與母檔走味。）

三個 run **共通**：`pretrained.yaml:106` → `use_embeddings: False`（跑完記得改回 True）

| # | `ddpm.yaml` 要改的 | 回答什麼 |
|:---:|---|---|
| 1 | `feature_t: random`、`feature_t_eval: null`、`ckpt_path: ...ddpm.ckpt`、`sed_head: projection` | 沒有 BEATs 時 t 有沒有影響 |
| **2** | `feature_t: 50`、**`feature_t_eval: 50`**、`ckpt_path: ...ddpm.ckpt`、`sed_head: projection` | 擴散特徵單獨值多少 |
| **3** | `feature_t: 50`、**`feature_t_eval: 50`**、**`ckpt_path: null`**、`sed_head: projection` | ⭐ **預訓練到底有沒有貢獻** |

```bash
python train_pretrained.py --conf_file confs/pretrained.yaml --log_dir exp/e3_<n>
```

**#4 不用跑**——「BEATs 在場 + t=50 + projection」已有：**1.2158**（`report.md §1.3`，那五點就是 projection 跑的）。

**⭐ 關鍵比較是 #2 vs #3**（同 t=50、eval 都確定性）。`#2 − #3` 就是「擴散預訓練的貢獻」——單看「DDPM-only = X 分」**無法解讀**，因為 UNet 就算隨機初始化也是個還不錯的隨機特徵抽取器。#1 只是附帶問「t 有沒有影響」，且其分數**不可重現**（random-t 的固有性質，見 `analysis.md §3.2`）。

### E3.3.1 ⚠️ 四個容易踩的坑

1. **`sed_head` 現值是 `fdy`，三個 run 都要改成 `projection`**，否則跟 #4 的歷史數字多一個變數。
2. **`feature_t_eval` 要顯式寫 50**（#2/#3）。留 `null` 會沿用 train 規則；雖然 `feature_t: 50` 時結果相同，但寫死才不會在改 `feature_t` 時被連帶影響。
3. **`use_embeddings` 跑完要改回 `True`**，否則下一個實驗默默變成 DDPM-only。
4. **每個 run 開頭看 log 的設定摘要框**（`render_summary_box` 會印 `feature_t` / `ckpt_path` / `sed_head`）。**這是唯一的防呆**——`feature_t: 999` 那顆啞彈就是沒看摘要造成的。

**已驗證可跑**（CPU smoke test，2026-08-03）：`use_embeddings: False` 這條路 `CRNN.forward` 本來就有，輸出 `[bs,27,156]` 正常，BEATs 融合層不會被建立（0 參數）；`ckpt_path: null` 走隨機初始化、DDPM 仍正確凍結。**不需改任何程式碼。**

實作依據：`base_ddpm.py:100` 是 `if 'ckpt_path' in config and config['ckpt_path']` → 設 `null` 即跳過載入，summary 印 `(none → random init)`。

### E3.4 可證偽預測（跑前寫下）

- **DDPM-only 明顯低於 BEATs-only（1.18）**，估落在 0.8–1.0
- **#1 與 #3 差距 < 0.03**（過不了 floor）→ 即「預訓練 ≈ 隨機初始化」
- 若此預測錯、預訓練明顯勝過隨機初始化 → **擴散路線復活**，且是本研究第一個「DDPM 特徵確實有料」的正面證據

**另一個看點**：五個固定-t 點全糊在噪聲裡，是因為 BEATs 擋著。拿掉 BEATs 後 DDPM 是唯一資訊源，**t 的影響應該第一次浮出來**；若 #1 與 #2 仍無差別，那非常說明問題。

### E3.5 便宜 20–30 倍的預檢版（可選）

同一問題的 linear probe 版：快取凍結特徵（freq 平均後存 fp16，synth 約 400 MB）→ 只訓一層 linear → frame 標籤。**約 40–60 分鐘 vs 4×29 小時。**

省在：①UNet forward 只算一次而非 200 次 ②凸問題幾個 epoch 收斂 ③無 student/teacher/mixup ④只需強標註子集。

⚠️ 只測**線性可解碼**的資訊、**會低估** → 僅供篩選：
- probe 上「預訓練 ≈ 隨機初始化」→ 省下完整版
- probe 有訊號 → 值得跑完整版
- **probe 沒訊號 ≠ 完整版一定沒訊號**（可能是非線性的）

---

## LR. 拉長訓練 / 放緩 lr decay 🔜 最便宜

**依據**：`analysis.md §2.3` —— val 高點在訓練 90% 處、200ep 無 early-stop，現行 schedule 還沒吃飽。

**做法**：延長 epoch 數或放緩 lr decay，**一次只動這個**。

**為何排前面**：成本低、確定性高，且它會抬升所有後續實驗的基準線。

---

## W1. 弱 4 類處置 🔜

**依據**：`analysis.md §1.1` —— 弱 4 類即整個 mpAUC 缺口；brakes_squeaking 0.34 全場最弱，拉到 0.6 值 +0.024。

**候選手段**（擇一，一次一個）：
1. loss 加權
2. 同類 mixup
3. 查標註域差（brakes 的標註品質／領域分布是否異常）

**標的**：mpAUC 缺口。**必記逐類別 mpAUC**，某手段若專救弱類、mean 沒動也值得。

---

## F1. freq pooling 平均 → 學習式

**問題**：現況 `projection` head 用 `AdaptiveAvgPool2d((1,None))` 把 block[3] 的 32 個 freq bin **平均成 1**，抹平頻率結構（`SED_head.py:63`）。

**零程式篩選**：`sed_head: weighted_fusion`（`WeightedLayerFusion01`，`Conv2d(128,128,(32,1))` 學習式收合，已接好）。有指向再做外科版（只換 projection 的 pool，隔離變因）。

**可證偽預測**（來自 `fdy_report.md §4.2`）：
- 主看 **brakes_squeaking + wind_blowing 的 teacher mpAUC**，預測 brakes > 0.42、wind > 0.55
- mean mpAUC > 0.71（過 floor）
- **PSDS1 不動**（|Δ| < 0.003）——若 PSDS1 大漲反而要懷疑歸因

⚠️ 注意 `fdy` head 已實作並實測（`report.md §1.4`），但**測在 t=999 這個無效點上**。F1 與 fdy 的公平比較需在 t=50 重跑。

---

## F2. BEATs ↔ DDPM 融合平衡

**問題**：pool1d 路徑 `cat([DDPM 128; BEATs 768]) → Linear(896→128)`，**6:1 易被 BEATs 主導**。

**改法**：加 `shrink_emb`（768→128），變成 `cat([128; 128])`。

⚠️ **假設待驗**（Linear 理論上能自學權重），measure-first。

**與 E3 的關係**：E3 若證實 DDPM 分支有料但被 BEATs 蓋掉 → F2 是直接對策；E3 若證實沒料 → F2 沒有意義，跳過。**所以 F2 排在 E3 之後。**

---

## B1. 加細時間 block ⏸️

**依據**：`analysis.md §2.1` —— block[3] 時間軸 T/4 是定位瓶頸的結構原因。

**做法**：`block_layers` 改為 `[2,3]` + `sed_head: weighted_fusion`（多 block 加權融合）。

**標的**：PSDS1 定位。

⏸️ **暫緩原因**：綁多分支 + mixup bug（forward 用 raw audio），要一起處理。

---

## B3. 生成–判別共訓 🎯 高風險高上限

**做法**：解凍 UNet，生成 loss（無標籤）+ SED loss 共訓。

**針對**：「DDPM 加值薄、凍結特徵撐不起強貢獻」的根因（`report.md §1.5`）。

詳見 `../../../../reports/SED_Improvement_and_B3_CoTraining_Report.md`。

**與 E3 的關係**：E3 的結果直接決定 B3 的期望值——若「預訓練 ≈ 隨機初始化」，B3 等於要賭「解凍後能從零長出東西」，賭注過大。**E3 是 B3 的閘門。**

---

## 已否決 / 降級

| 項目 | 處置 | 理由 |
|---|---|---|
| SEBBs `csebbs.tune()` | ❌ **撤銷** | 單模型期望增益僅 ~+0.015，論文數據顯示增益依賴 ensemble（`fdy_report.md §3`） |
| 方案 C 重建誤差 | 🔴 **終案** | V0 實測 AUROC 0.65 輸給音量基線 0.90（`recon_report.md §9`） |
| 方案 B / B' 條件化擴散 | ⏸️ **暫不投資** | 未被證偽，但需完整 pretrain + FiLM 強度風險未驗；最便宜的下一步是免訓練的 BEATs 類別方向探針（`recon_report.md §9.4`） |
| 多-t × 多-block 串接 | ⏸️ 成本過高 | 使用者評估；仍屬特徵路線，受 E3 結果影響 |
| v6 mpAUC 退步之謎 | 🟡 降級觀察 | 大半是 run noise（`analysis.md §2.2`） |
| mask MAESTRO | ⏭️ | 對分數零影響，純報告可讀性 |
| RAG / kNN | ⏭️ | 弱項是定位與弱 4 類，不缺外部知識、非 few-shot |
