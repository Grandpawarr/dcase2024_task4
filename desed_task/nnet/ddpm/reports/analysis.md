# 分析：逐類別成績與瓶頸診斷

> 更新：2026-08-02｜對照基準：`report.md`（version_7 / exp-007）
> **本檔只放「為什麼會這樣」的分析**：逐類別版圖、結構性瓶頸、收斂狀態。
> 實驗結果數字看 [`report.md`](report.md)；要做什麼、怎麼做看 [`improvements.md`](improvements.md)。

---

## 1. 逐類別版圖

### 1.1 MAESTRO 逐類別 mpAUC（`metrics_test/maestro_perclass_mpauc.txt`）

| 類別 | student | teacher | s−t |
|------|--------:|--------:|----:|
| birds_singing | 0.9542 | **0.9611** | −0.007 |
| children voices | 0.8631 | **0.9007** | −0.038 |
| metro approaching | 0.8611 | **0.8635** | −0.002 |
| car | **0.8294** | 0.8293 | +0.000 |
| metro leaving | 0.7614 | **0.7667** | −0.005 |
| footsteps | **0.7091** | 0.7048 | +0.004 |
| people talking | **0.6298** | 0.6090 | +0.021 |
| large_vehicle | 0.5327 | **0.5433** | −0.011 |
| cutlery and dishes | **0.5285** | 0.5059 | +0.023 |
| wind_blowing | **0.5406** | 0.4915 | +0.049 |
| brakes_squeaking | **0.3940** | 0.3369 | +0.057 |
| **mean（mpAUC）** | **0.6913** | 0.6829 | +0.008 |

**三段式版圖**：強（≥0.83）、中（0.70–0.77）、**弱 4 類**（brakes 0.34、wind 0.49、cutlery 0.51、large_vehicle 0.54，teacher）。

**缺口解剖**：teacher 對官方 baseline 差 0.047；**弱 4 類拉到 0.65 就 +0.061 → 弱 4 類即整個缺口**。光 brakes 0.34→0.60 就值 +0.024。

**EMA 的副作用**：弱類全是 student 大勝（brakes +0.057、wind +0.049），teacher 只在 children voices 占優 → **EMA 平滑抹掉難類判別力**。提交策略與 EMA decay 都要留意。

### 1.2 DESED 逐類別 event F1（本次盲區，保留 v6 表）

v7 的 `event_f1.txt` 因 SEBBs 檔名 bug 全空（Nsys=0），**v6 的 Frying 崩盤是否延續無法驗證**；collar_F1 總水位沒大變（0.503/0.484 vs v6 0.500/0.493）。SEBBs 已關閉，下次 test 恢復逐類別追蹤。

| 類別 | Nref | beats | Unet/v0 | prtrain128 | **version_6** | 變化 |
|------|-----:|------:|--------:|-----------:|--------------:|------|
| Vacuum_cleaner | 92 | 73.0 | 64.4 | 62.5 | **60.8** | ↓ |
| Electric_shaver_toothbrush | 65 | 45.3 | 41.5 | 49.3 | **60.2** | ↑↑ |
| Blender | 94 | 55.1 | 53.8 | 54.7 | **58.2** | ↑ |
| Speech | 1752 | 57.0 | 55.9 | 57.5 | **54.5** | ≈ |
| Cat | 341 | 51.6 | 48.7 | 41.7 | **51.7** | ≈ |
| Running_water | 237 | 49.3 | 45.9 | 46.3 | **51.2** | ↑ |
| Alarm_bell_ringing | 420 | 47.5 | 46.7 | 42.9 | **45.6** | ≈ |
| Dishes | 559 | 36.9 | 42.9 | 37.2 | **40.4** | ≈ 仍弱 |
| Dog | 570 | 35.4 | 36.9 | 38.7 | **38.4** | ≈ 仍弱 |
| **Frying** | 94 | 66.3 | 66.0 | 50.7 | **31.6** | **↓↓ 崩盤（v7 未知）** |

（單位 %，teacher / event-based。`nan%`＝Nref=0，MAESTRO 類在 DESED 測試檔無 GT，不是弱項；只看 Nref>0 的 10 類。）

---

## 2. 結構性瓶頸

### 2.1 主瓶頸：時間定位

PSDS1 0.494 ≪ PSDS2 0.777（**定位比 0.636**）——抓得到「有沒有」、抓不準「邊界」。

**結構原因**：bottleneck（`block_layers: [3]`）時間軸為 **T/4**，再插值回原長度。語意最強、但時間最粗 → 邊界天生糊。

→ 對策方向見 `improvements.md` 的 **B1（加細時間 block）**。

### 2.2 mpAUC 落後 baseline：缺口在弱 4 類，不在 config

v7 student 0.691 已逼近 Exp A 的 0.721；同 config 重訓就有 ±0.02 → **「logits/bf16 修復造成退步」假說證據轉弱**，v6 的退步大半是 run noise。

穩定不動的是弱 4 類（§1.1）→ **靶心從「查 config 差異」移到「攻弱類」**。

→ 對策方向見 `improvements.md` 的 **W1（弱 4 類處置）**。

### 2.3 收斂：STILL_RISING

val 12 次創新高、best_val 1.358、**最後一次改善在 log 90% 處、200 epochs 無 early-stop** → 現行 lr schedule 下還沒吃飽。

→ 對策方向見 `improvements.md` 的 **拉長訓練 / 放緩 lr decay**（最便宜的一手）。

---

## 3. 貫穿全域的量測問題（判讀任何實驗前必讀）

### 3.1 噪聲 floor：±0.02 吃掉大半實驗的解析度

v6→v7 **同 config 重訓**就差 ±0.02（集中在 mpAUC）。因此：

> **Δ 要過 PSDS1 > 0.003、mpAUC > 0.02 才算真。**

`report.md §1.3` 的五個固定-t 點全距只有 0.029 ≈ 一個噪聲帶 → n=1 排不出可信名次。**這是本專案實驗速度的真正瓶頸：不是缺點子，是量不準。**

### 3.2 ⚠️ `feature_t: random` 時 eval 也在隨機抽 t

`base_ddpm.py:38-41` 的 `_resolve_t`：`feature_t='random'` 且 `feature_t_eval=null` 時，**eval 路徑也回傳 `'random'`**，`:506` 逐 sample 抽 t。

後果：
- **同一個 ckpt 重跑 test，分數會不一樣**（已由使用者實測確認無法重現）
- random 那個 run 的 1.2119 是**一次不可重現的抽樣**
- 未來每次 A/B 都多背一層變異

→ **做任何 A/B 前先固定 `feature_t_eval`**。

### 3.3 沉默的量測 bug 是本 repo 的歷史常態

三次前例：SEBBs 三個 bug 吃掉整輪實驗（`report.md §1.2`）、`feature_t: 999` 啞彈、FDY 軸向陷阱（`fdy_report.md §4.4`）。**共同特徵：跑得動、不報錯、結論全錯。**

→ 推論：**架構複雜度在這個 repo 不只是不方便，是實打實的風險成本**。這條直接影響路線選擇（見 `recon_report.md §9.4` 對方案 B' 的評估）。

### 3.4 免費基線是必要對照

方案 C 敗在這裡：重建誤差 AUROC 0.65 輸給 `mel.mean(freq)` 的 0.90（`recon_report.md §9.3`）。

> **任何新的定位／顯著度訊號，都必須先跟免費基線比**（音量包絡、原始 mel），否則可能在攻一個已經被解掉的問題。
