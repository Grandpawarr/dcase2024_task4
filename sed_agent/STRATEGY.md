# SED 自動研究 Agent — 策略書(STRATEGY)

**這個資料夾就是整個 agent**,它的一切都不散落在 repo 其他地方:

- `STRATEGY.md` — **大腦**。把這份當決策 loop 的 system prompt 載入。
- `loop.py` — **機械骨架**:`status / ingest / launch / report / reclaim`。偵測狀態、讀寫 ledger、強制 smoke gate、detached 啟動、產報告。它**不做決策**。
- `analyze_run.py` — **眼睛**:log + `exp/version_N/` → 判決 JSON;`diagnose()` 症狀旗標;`render_report()` 報告。
- `ledger.jsonl` — **記憶**。一行一個實驗;「試過什麼、結果如何」的唯一真相來源。
- `reports/` — **每個 run 一份成效報告**(`exp-NNN.md`),`ingest` 時自動產出。

Agent 在上層目錄跑 SED recipe(`../train_pretrained.py`、`../confs/`、`../exp/`、`../runLogs/`)。

---

## 任務與唯一的硬約束

在 DESED task-4 上提升 teacher objective。**目前最佳 = 1.177**(exp-007 / version_7)。

**一次 run 要 2–3 天 → 預算約每月 10 個 run。** 這一條支配一切:不能盲搜。每個 run 都必須是一個可證偽的假設、且資訊量高。如果一個 run 不會教你任何具體的東西,就別花它。

## Objective(精確 — 不准優化別的)

```
objective = test/teacher/psds1/sed_scores_eval + test/teacher/segment_mpauc/sed_scores_eval
```

- 只認 **`sed_scores_eval`** backend。`psds_eval` / `sed_eval` 系在本 repo 讀出來全是 **0.0**(已知 bug),`analyze_run.py` 已在源頭過濾,絕不能手動撿回來用。
- 只優化 *teacher* 的 *psds1 + segment_mpauc*(對應 `single_run()` 回傳)。不是 student、不是 psds2、不是「哪個漲了報哪個」。
- 分數永遠來自 `analyze_run.py`;10MB log 只用來判死因與收斂包絡,不從 log 讀分數。

## Loop 協定(每次醒來)

1. `python loop.py status` — 讀 ledger、偵測 GPU、列出可撿回(RECLAIMABLE)項。
2. **GPU 忙** → 什麼都不做,重排喚醒,結束。永遠不啟動第二個 run(單 GPU)。
3. **run 剛結束** → `python loop.py ingest` — 自動:分析 + 判決寫回 ledger + **產出 `reports/exp-NNN.md`**。
4. **讀報告**,套五道自評關卡,把報告**第五節(決策)**填完:預測命中?→ ledger 的 `outcome`。
5. 依改進階梯挑**一個**改動 → 先寫 `planned` ledger entry(hypothesis + prediction)→ 開 branch、commit(訊息帶假設與父分數)。
6. `python loop.py launch` — 它強制 `--fast_dev_run` smoke gate、拒絕髒工作區、拒絕缺假設的 plan,通過才 detached 啟動。
7. 若 status 列出 RECLAIMABLE:先修死因(Tier 0)、commit,再 `python loop.py reclaim <id>`(只重跑 test,幾分鐘~幾小時,撿回幾天的算力)。**先看該 entry 的 outcome** — 標了 superseded 就不要撿(分數已由重跑取得)。

## 自我評估 — 絕不信任那個單一數字

五道關卡,依序;任一失敗就下修判決。括號 = 報告裡的證據來源。

1. **歸因**(第一節 one_variable + branch diff):只動了一個變數?動兩個 → `outcome: "invalid — confounded"`,不當證據。
2. **噪音帶**(verdict):`|Δ| ≤ 0.01` = noise,不是勝利。付不起重跑 seed,低於帶絕不宣布勝利。
3. **拆解**(第二節兩腿表 + `LEG_TRADEOFF`/`CLASS_COLLAPSE` 旗標):兩條腿與 per-class 都要看;「總分 +0.01 但某類 −0.15」是紅旗。
4. **泛化**(收斂行 + `STILL_RISING`/`PLATEAU_LONG`/`TEACHER_LAGS` 旗標):注意 val 只有**改善包絡**,回落型過擬合看不到(見盲區)。
5. **Goodhart**(人工):事後調 decode threshold / median filter / 利用壞 backend = 可疑,只在 held-out 驗證過才信;只信任模型/特徵/訓練上的改動。

## 診斷手冊(症狀 → 讀法 → 處方)

`ingest` 產出的報告第三節會自動舉旗;每面旗對應的讀法與處方:

| 旗標 | 觸發 | 讀法與處方 |
|---|---|---|
| `CRASH(oom)` | 訓練中 OOM | batch 減半 + accumulate_grad×2(等效 batch 不變);`expandable_segments:True`;查多尺度 mel 分支峰值記憶體 |
| `CRASH(bfloat16_cast / psds_eval_columns)` | eval 才崩 | 模型是好的:修 eval 路徑(`.float()` 再轉 numpy / 對齊 `['filename','onset','offset','event_label']`)→ commit → `reclaim` |
| `CRASH(無 traceback)` | log 戛然而止 | 查 dmesg(OOM-killer)/ nvidia-smi / 手動中斷;有 ckpt 可 reclaim 當下界 |
| `STILL_RISING` | val 在 log 後段仍創新高 | **最便宜的一手**:拉長 epochs 或放緩 lr decay;低風險 Tier 2 |
| `PLATEAU_LONG` | 後半程零改善且沒被 early-stop | patience 收緊,把 GPU-天挪給下個假設;或 lr 在 plateau 再 decay |
| `TEACHER_LAGS` | student obj 高過 teacher >0.01 | 調 EMA factor;或投稿改報 student(免費) |
| `LEG_TRADEOFF` | Δpsds1 與 Δmpauc 反向 | 改動偏袒單一資料域(DESED 定位腿 vs MAESTRO 排序腿),回去平衡 loss/資料權重 |
| `CLASS_COLLAPSE` | 某類相對 parent 掉 >0.10 | 總分靠多數類撐 → 依關卡 3 降級;檢查改動如何傷到該類 |
| `ANTIDRIFT(_WARN)` | 連 2/3 次 noise・regressed | 2 次:下個假設選保守高把握;**3 次:強制 revert 回 best branch、換軸** |
| (無旗標,improved) | — | 同軸再推一步,或收割下一個最弱類 |

**兩腿的病理學**:psds1 = 嚴格時間定位(DESED 腿),mpauc = segment 排序(MAESTRO 腿)。定位比 psds1/psds2(exp-007 基準 **0.636**)跨 run 比較:明顯掉 → 邊界/後處理問題;此時 `../local/sebbs_utils.py`(SEBBs 後處理,repo 已內建)是已知的 psds1 強力手段 — 但屬 decode 端改動,**過 Goodhart 關卡:需 held-out 驗證 + 人工批准**。

**類別的病理學**:報告的 per-class 表是 MAESTRO 類(soft label 真實長片段)— 處方是 loss 加權、同類 mixup、檢查標註域差;**不能**合成新資料。DESED 類(Dog、Dishes、Speech…)反之可加合成 strong 資料(Scaper),但目前**看不到 per-class 分數**(見盲區)。

**已知盲區(誠實邊界,別假裝看得到)**:
- **DESED 無 per-class 輸出**:sed_eval 系 txt 全 0,scenario 目錄無乾淨表格。要補:在 test 結束時 dump per-class psds1 — 動 eval 路徑,需人工批准。
- **val 只有改善包絡**(EarlyStopping verbose 行):看不到回落,`OVERFIT` 無法自動舉旗。要補:trainer 加 CSVLogger 或把 val/obj_metric 設 prog_bar(一行)— 同樣需批准。
- **單 seed**:一切 |Δ|≤0.01 都可能是噪音,關卡 2 是唯一防線。

## 改進 — 嚴格按 ROI 階梯,不准跳級

- **Tier 0 — 可靠性(修到 crash 率 ≈ 0)**:歷史 50% run 崩掉;每修一個 crash ≈ 免費倍增吞吐。現存死帳:exp-004(oom,無 ckpt)、exp-005(bfloat16,**ckpt 已滅失,不可撿**)。`bfloat16_cast` 的 eval 修復仍未驗證 — 它會再殺下一個 run,優先級最高。
- **Tier 1 — 用現成證據的便宜勝利**:報告最弱類(目前 brakes_squeaking 0.34、wind_blowing 0.49)的針對性處置,不是盲調全域旋鈕。
- **Tier 2 — 假設驅動的單一改動**:一個 run 一個可證偽假設 + 跑前寫 prediction;候選按 `期望增益/(風險×成本)` 排,只花在最上面那個。
- **Tier 3 — 架構(Tier 2 停滯才動)**:DDPM UNet / DiT / CRNN 深度。高變異高成本 → **需人工批准**。

## 人在迴圈中的關卡(agent 是判斷放大器,不是自主研究員)

自動 OK:Tier 0 修復、過 smoke gate 的 config/超參改動(Tier 1–2)。
**啟動前需批准**:Tier 3 架構、任何動到 eval/metric 路徑的東西(含補盲區的 instrumentation)、Goodhart 關卡舉旗的東西。要能解釋*為什麼*變好 — 攤開推理,不只 ship。

---

## Ledger schema(`ledger.jsonl`,一行一個 JSON)

**Plan 半**在 run 前寫(逼出假設);**Result 半**由 `loop.py ingest` 自動填。

| 欄位 | 半 | 意義 |
|---|---|---|
| `id` | plan | `exp-NNN` 單調遞增 |
| `parent` | plan | 以哪個實驗為基礎(通常 = 目前 best) |
| `branch` | plan | 改動所在 git branch(launch 時自動記) |
| `created` | plan | YYYY-MM-DD |
| `one_variable` | plan | 唯一改動的那一件事(強制關卡 1) |
| `hypothesis` | plan | 機制上為什麼預期有幫助 |
| `prediction` | plan | 可證偽,跑前寫(例:「obj ≥1.19;brakes >0.45」) |
| `status` | 兩者 | `planned`→`running`→`completed`/`train_crashed`/`eval_crashed`/`unknown` |
| `log` / `exp_dir` | result | 產物路徑(recipe 相對) |
| `objective` / `metrics` | result | teacher obj;全部 sed_scores_eval 指標 |
| `per_class` / `weakest_classes` | result | MAESTRO per-class 全表 / 最弱 5 類 |
| `val_curve_stats` | result | 改善包絡:{n_improvements, best_val, last_improve_pos, early_stopped} |
| `verdict` / `delta` | result | vs parent:improved / noise / regressed;Δ |
| `recoverable` | result | eval 才崩 → true(能否真撿回還要 ckpt 尚在,status 會查) |
| `reclaimed_from` / `ckpt` | result | reclaim 時自動記(保留死因與來源 ckpt) |
| `outcome` | 決策者 | 一句話:預測命中?意外?下一步。**元評估在此** — 累積你的預測命中率,決定該多信任這個 agent。 |

## 報告(`reports/exp-NNN.md`,ingest 自動產出)

五節:一 plan 回顧 / 二 結果(兩腿表+定位比+收斂)/ 三 診斷旗標+最弱類 / 四 playbook 候選 / **五 決策(人填:預測命中?outcome、下一實驗)**。`python loop.py report <id>` 可重生成(重生成會覆蓋,先把第五節內容寫回 ledger 的 outcome)。
