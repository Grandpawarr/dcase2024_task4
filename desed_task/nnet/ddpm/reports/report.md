# SED 主報告：實驗結果與改進方向

> 更新：2026-08-02｜DCASE 2024 Task 4（DESED + MAESTRO 多 head, nclass=27）｜test = dev-test
> 基準系統：`exp/2024_baseline/version_7`（= sed_agent **exp-007**），200 epochs（約 29h）。
> 來源：`sed_agent/ledger.jsonl`、`runLogs/`、`exp/2024_baseline/version_7/metrics_test/`。

> ### 📁 本報告群分工（找東西看這裡）
> | 檔案 | 放什麼 |
> |---|---|
> | **`report.md`**（本檔） | **實驗結果**（§1）與**改進方向**（§2）、開放決定（§3） |
> | [`analysis.md`](analysis.md) | **分析**：逐類別版圖、結構性瓶頸、量測問題 |
> | [`improvements.md`](improvements.md) | **改進細節**：每個待跑實驗的做法、config 行號、可證偽預測 |
> | [`fdy_report.md`](fdy_report.md) | FreDNet 論文對照與 FDY 落點分析 |
> | [`recon_report.md`](recon_report.md) | 方案 C（重建誤差定位）全記錄，**§9 終案** |

---

## 0. 結論

> 評分 = **PSDS1（DESED）+ mpAUC（MAESTRO）**，一律以 `sed_scores_eval` backend 為準。
> 判讀噪聲 floor：**PSDS1 > 0.003、mpAUC > 0.02**（詳見 `analysis.md §3.1`）。

- **v7 基準：student 1.1845（0.4932 + 0.6913）**、teacher 1.1772 → 單系統交 **student**。
- 對官方 baseline ≈1.22 差 ~0.04，**全在 mpAUC**；**mpAUC 缺口 ≈ 弱 4 類**（詳見 `analysis.md §1.1`）。
- **五個 t 點 + fdy head + 方案 C，全部沒能過噪聲 floor**（§1.3–§1.5）。共同原因：**BEATs 把負載全吸走，DDPM 分支有沒有料根本量不到**。
- ⭐ **下一步 = E3 消融**（§2.1）：拿掉 BEATs 讓 DDPM 單獨上場，並加 **`ckpt_path: null` 隨機初始化對照**。
  **「擴散預訓練 vs 隨機權重」是本計畫至今未問過、資訊量最高的一個數字。**
- 收斂 **STILL_RISING** → 拉長訓練是最便宜的一手（`analysis.md §2.3`）。

---

# §1. 實驗結果（已跑完）

## 1.1 v7 基準成績

| 指標 | student | teacher | v6（s / t） | 官方 baseline |
|------|--------:|--------:|:-----------:|:-------------:|
| **PSDS1**（DESED，定位嚴格） | 0.4932 | **0.4942** | 0.4935 / 0.4950 | **0.49** |
| **mpAUC**（MAESTRO） | **0.6913** | 0.6829 | 0.6692 / 0.6873 | **0.73** |
| **Score = PSDS1 + mpAUC** | **1.1845** | 1.1772 | 1.1627 / 1.1823 | ≈1.22 |
| PSDS2（寬鬆定位，參考） | 0.7761 | 0.7769 | 0.7771 / 0.7777 | — |
| intersection_F1@0.5 | 0.8056 | 0.8014 | 0.8027 / 0.8038 | — |
| collar_F1@0.5（event） | 0.5026 | 0.4843 | 0.4999 / 0.4927 | — |
| segment_F1（th-opt） | 0.5846 | 0.5866 | — | — |
| segment_mAUC（27 類） | 0.9585 | 0.9585 | — | — |

**判讀**：①PSDS1 四個數字全擠在 0.493–0.495，定位端毫無變化；②變異集中在 mpAUC（對 run noise 敏感）；③student 整體贏 teacher，來自弱類（`analysis.md §1.1`）。

**設定快照**：
```
單分支 bottleneck + BEATs + 凍結 DDPM
branch_configs : null（標準 log-mel）        block_layers : [3]（bottleneck）
sed_head       : projection                  ddpm_variant : standard（ckpt: ddpm.ckpt）
chunk/overlap  : 256 / 128                   precision    : bf16-mixed
use_embeddings : true（BEATs, frame, pool1d） choose_model : 0（DDPM 全凍結）
self_sup_loss  : mse                         mixup        : soft(0.5)
```

## 1.2 SEBBs：3 bug 修復後真 A/B → 關閉 ✅ 終案

v7 訓練時 SEBBs 因三個 bug 等於沒生效：①事件表檔名寫完整路徑 ②時間軸少乘 net_pooling ×4 ③只接到 psds_eval/sed_eval，**官方計分的 sed_scores_eval 完全沒吃到**。（validation 路徑不受影響 → v7 分數乾淨可信。）

2026-07-03 全修後，拿 v7 ckpt 重跑 test 完成真 A/B（同 ckpt、同 precision=32）：

| test log | use_sebbs | student PSDS1 / mpAUC / 合計 | teacher 合計 |
|---|:---:|---|---|
| `113841` | True（全 27 類） | 0.4605 / 0.5626 / 1.0230 | 1.0275 |
| `122458` | **False（乾淨基準）** | **0.4959 / 0.6769 / 1.1728** | **1.1858** |
| `124229` | True（只覆蓋 DESED） | 0.4608 / 0.6769 / 1.1377 | 1.1455 |

- **mpAUC 崩盤原因**：SEBB 曲線是 box 內常數 → 大量同分 tie，partial AUROC（max_fpr=0.1）對 tie 極敏感。已隔離到獨立 buffer，MAESTRO 恆走原始曲線（124229 的 mpAUC 與 122458 逐位元一致，隔離驗證通過）。
- **PSDS1 仍 −0.035~−0.040**：現行參數 box 合併過度、蓋滿全長，過不了 dtc/gtc=0.7。
- **結論：`use_sebbs: False`**。救援路徑 `csebbs.tune()` 已**撤銷**（單模型期望僅 ~+0.015，見 `fdy_report.md §3`）。

## 1.3 固定-t 掃描（E1/E2）：Score 上無 t 勝過 random ✅

五個點，train/eval 一致、200ep 各一 run、單系統 student：

| t | PSDS1 | mpAUC | PSDS2 | **Score** | vs random |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.4933 | 0.7040 | 0.7807 | 1.1973 | −0.0146 |
| 50 | 0.5019 | 0.7139 | **0.7923** | 1.2158 | +0.0039 |
| 500 | **0.5064** | 0.6862 | 0.7856 | 1.1925 | −0.0194 |
| 999 | 0.4986 | **0.7228** | 0.7820 | **1.2214** | +0.0095 |
| **random** | 0.4910 | 0.7209 | 0.7821 | 1.2119 | — |

**結論**：
1. **Score 上沒有任何 t 贏過 random**——最佳（t=999）僅 +0.0095，遠在 mpAUC 噪聲（±0.02）之內。
2. **唯一一致的訊號在 PSDS1**：random 是五者最低，四個固定 t 全部贏它（+0.0023 / +0.0108 / +0.0154 / +0.0076，三個過 floor）。機制上合理：固定 t 給穩定的特徵分布 → 邊界更銳利。
3. **t=500 是唯一結構清楚點**：PSDS1 最高 + mpAUC 最低 = 定位/分類 trade-off，兩邊都過 floor，但淨 Score 墊底 → **別再投**。
4. ⚠️ **反直覺**：t=999 時 UNet 吃的是純高斯噪聲（sqrt(ᾱ)=0.000049），**卻拿 Score 最高**。合理解讀：**head 學會忽略近噪聲的 UNet 特徵、全押 BEATs，而這樣已足以拿全場最佳** → 直接催生 §2.1 的 E3 消融。

⚠️ **random 那個 1.2119 不可重現**——`feature_t: random` 時 eval 也在隨機抽 t（`analysis.md §3.2`）。

## 1.4 fdy head：t=999 下淨負 ✅

`sed_head: fdy`（`Dynamic_conv2d` 進 head，實作見 `fdy_report.md §4.5`），對照同 t=999 的 projection：

| t=999 | PSDS1 | mpAUC | PSDS2 | Score |
|---|---:|---:|---:|---:|
| projection | 0.4986 | **0.7228** | 0.7820 | **1.2214** |
| **fdy** | **0.5019** | 0.6970 | 0.7778 | 1.1989 |
| Δ | +0.0033 | **−0.0258** | −0.0042 | **−0.0225** |

**但這是無效測試點**：fdy 的賣點是挖特徵裡的頻率結構，而 **t=999 的特徵幾乎沒有頻率結構可挖**。多出的容量只在最吵的 mpAUC 上賠錢。
→ **不能推論「fdy 沒用」**；公平比較需在 t=50 重跑（見 `improvements.md` 的 F1）。

## 1.5 方案 C（重建誤差定位）：V0 未通過 🔴 終案

零訓練探針（`v0_recon_probe.py`，CPU）：

| t | 重建誤差 AUROC | **音量包絡（免費基線）** |
|---:|---:|---:|
| 100 / 200 / 300 | 0.586 / 0.631 / 0.646 | **0.898** |
| 200 / 300（8× 噪聲平均） | 0.636 / 0.648 | **0.898** |

**輸給免費基線 0.25。** 三條退路（正規化、抽樣變異、t 選錯）全部檢驗過、全部堵死。

**真正的死因**：`mel.mean(freq)` 就有 0.898 → **類別無關的事件顯著度，響度基本上已經解掉了，方案 C 從一開始就在攻一個沒有空間的問題**。

全記錄見 `recon_report.md §9`。**方法論收穫：一個下午的 CPU 探針擋掉一個 29 小時的 run。**

## 1.6 DDPM 加值「薄」（+0.03）✅

無 DDPM ≈1.18、最佳（Exp A）≈1.21。凍結特徵撐不起強貢獻。
⚠️ 但 §1.3 的 t=999 結果暗示：**這 +0.03 可能是架構／容量效應，而非「擴散特徵有內容」** → 正是 §2.1 E3 要分辨的事。

---

# §2. 改進方向（待跑）

> 規則：一次一變數、200 epoch、單系統看 student、Δ 過噪聲 floor 才算真。
> **每項的完整做法、config 行號、可證偽預測 → 見 [`improvements.md`](improvements.md)。**

| 優先 | # | 實驗 | 動的變數 | 成本 | 針對 | 細節 |
|:---:|---|---|---|---|---|---|
| ⭐ **1** | **E3** | **DDPM 單獨貢獻消融** | `use_embeddings` + `ckpt_path` | 3×200ep<br>（或 1hr probe） | **擴散預訓練有沒有用** | `improvements.md` → E3 |
| 2 | **LR** | 拉長訓練 / 放緩 lr decay | epoch / schedule | 1×200ep | 全面抬升基準 | `improvements.md` → LR |
| 3 | **W1** | 弱 4 類處置 | loss / 取樣 | 1×200ep | mpAUC 缺口 | `improvements.md` → W1 |
| 4 | **F1** | freq pooling 平均→學習式 | `sed_head` | 1×200ep | 弱 4 類 mpAUC | `improvements.md` → F1 |
| 5 | **F2** | BEATs↔DDPM 融合平衡 | `shrink_emb` | 1×200ep | mpAUC | `improvements.md` → F2 |
| ⏸️ | **B1** | 加細時間 block | `block_layers` | 1×200ep | PSDS1 定位 | `improvements.md` → B1 |
| 🎯 | **B3** | 生成–判別共訓 | 解凍 UNet | 1×200ep | DDPM 加值薄的根因 | `improvements.md` → B3 |

## 2.1 為什麼 E3 排第一

§1.3–§1.5 三個實驗全部失敗於同一個原因：**BEATs 在場時，DDPM 分支的貢獻量不到**。t=999（純噪聲輸入）拿最高分就是鐵證——head 直接忽略了那條分支。

E3 拿掉 BEATs，並加上**隨機初始化 UNet 的對照組**。`#1 − #3` 就是「擴散預訓練的貢獻」，而這個數字**整個研究計畫至今沒問過**。

**E3 同時是 B3、F2、以及方案 B' 的閘門**——若預訓練 ≈ 隨機初始化，那些路線的期望值都要重估。

## 2.2 已否決 / 降級

| 項目 | 處置 | 理由 |
|---|---|---|
| SEBBs `csebbs.tune()` | ❌ 撤銷 | 單模型期望僅 ~+0.015（`fdy_report.md §3`） |
| 方案 C 重建誤差 | 🔴 終案 | 輸給免費基線（§1.5、`recon_report.md §9`） |
| 方案 B / B' 條件化擴散 | ⏸️ 暫不投資 | 未證偽，但需完整 pretrain + FiLM 風險未驗（`recon_report.md §9.4`） |
| 多-t × 多-block 串接 | ⏸️ | 成本過高；仍屬特徵路線 |
| v6 mpAUC 退步之謎 | 🟡 降級觀察 | 大半是 run noise（`analysis.md §2.2`） |
| mask MAESTRO / RAG・kNN | ⏭️ | 對分數零影響 / 弱項非 few-shot |

---

# §3. 開放決定

1. **E3 用完整版還是先跑 probe**？GPU 有空檔就直接跑完整版（那是真答案）；要省時間就先 probe（`improvements.md` → E3.5）。
2. **提交策略**：單系統交 student；student/teacher 互有所長（teacher 強 children voices、student 強弱類）→ **ensemble 排入待辦**。
3. **Frying 是否恢復**：SEBBs 已關，下次 test 的 `event_f1.txt` 恢復正常，順便確認 v6 的 31.6 崩盤是否延續（`analysis.md §1.2`）。
4. **fdy head 是否在 t=50 重測**：§1.4 的負面結果測在無效點上，重測才有結論。可與 F1 併為同一組比較。
5. 多分支／mixup 修復：維持暫緩。
