# DDPM-SED 報告索引

> 模組本身的使用說明在上一層 `../README.md`；本資料夾只放**實驗分析與路線決策**。

## 從哪裡開始

**先讀 [`report.md`](report.md)** —— 它是入口，其餘都從那裡連出去。

| 檔案 | 放什麼 | 什麼時候看 |
|---|---|---|
| ⭐ [`report.md`](report.md) | **實驗結果**（§1 已跑完）＋**改進方向**（§2 待跑）＋開放決定（§3） | 想知道「做了什麼、下一步做什麼」 |
| [`analysis.md`](analysis.md) | **分析**：逐類別版圖、結構性瓶頸、貫穿全域的量測問題 | 想知道「為什麼會這樣」 |
| [`improvements.md`](improvements.md) | **改進細節**：每個待跑實驗的動機、config 行號、可證偽預測、斃殺條件 | 準備動手跑實驗時 |
| [`fdy_report.md`](fdy_report.md) | FreDNet 論文對照、FDY 落點分析、`sed_head: fdy` 實作記錄 | 頻率相依性相關 |
| [`recon_report.md`](recon_report.md) | 方案 C（重建誤差定位）全記錄。**🔴 §9：V0 已跑、未通過、終案** | 想知道 C 為何失敗 |
| [`dit_report.md`](dit_report.md) | DiT 架構審查。**🔴 已修正時序錯亂 bug；既有「DiT 比 UNet 差」結論作廢** | 要碰 DiT 之前 |

## 判讀規矩（所有報告共用）

- 評分 = **PSDS1（DESED）+ mpAUC（MAESTRO）**，一律以 `sed_scores_eval` backend 為準
- **噪聲 floor：PSDS1 > 0.003、mpAUC > 0.02**（同 config 重訓的變動量級），Δ 過不了就不算真
- 單系統看 **student**；一次只動一個變數
- ⚠️ `feature_t: random` 時 **eval 也在隨機抽 t**（`base_ddpm.py:38-41, :506`）→ 同一 ckpt 重跑 test 分數會變。做 A/B 前先固定 `feature_t_eval`（`analysis.md §3.2`）
- ⚠️ **任何新的定位／顯著度訊號，先跟「免費基線」比**（音量包絡 `mel.mean(freq)`、原始 mel）。方案 C 就是敗在這裡：誤差 0.65 輸給響度 0.90（`recon_report.md §9.3`）
- **貴實驗前先找便宜的斃殺測試**。V0 花一個下午擋掉 29 小時的 run（`recon_report.md §9.5`）

## 相關檔案

- `../../../../v0_recon_probe.py` — 方案 C 的 V0 探針（零訓練、CPU）
- `../../../../reports/` — recipe 層級的其他報告（B3 共訓、Multi-branch Mel）
