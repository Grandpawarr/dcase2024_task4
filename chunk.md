# DiT chunk fusion 的 token 排列比較

目前的 `smart_concatenate_chunks()` 按原始 mel 幀位置拼接。**直接沿用這個拼接器時，`freq_mean` 比把 token 依時間優先攤平更合適。** 若希望保留頻帶差異，可以沿用時間優先的排列，把同一時間欄的 token 接成一個 feature 向量，再沿時間插值和拼接。

## 三種排列方式

DiT 的 `DynamicPatchEmbed` 會依序讀完每一列，再移到下一列。下圖每一列是頻帶，每一欄是時間窗。因此原始序列為 `[1, 2, 3, 4, 5, 6, 7, 8, 9]`，索引公式是 `freq_row * w_patches + time_col`。 [DiT 特徵轉換](desed_task/nnet/dit/dit.py#L589)

```text
             時間 0   時間 1   時間 2
頻率列 0        1        2        3
頻率列 1        4        5        6
頻率列 2        7        8        9
```

| 做法 | 輸出示例 | 對拼接的影響 |
|---|---|---|
| `freq_mean` | `[平均(1,4,7), 平均(2,5,8), 平均(3,6,9)]` | 每個時間窗一個向量。插值後可按 mel 幀拼接，頻帶差異會在平均時被合併。 |
| `permute` 後攤平時間和頻率 | `[1,4,7,2,5,8,3,6,9]` | 同一時間窗佔多個序列位置。按 mel 幀索引做加權時，可能混合不同頻帶。 |
| `permute` 後把頻率併入 feature 維 | `[[1,4,7], [2,5,8], [3,6,9]]` | 每個時間窗一個向量，頻帶各佔一段 feature。沿時間插值後，可在重疊區融合對應的 feature。 |

## 為什麼直接攤平會在尾段混到頻帶

切片模式下，`[128, 256]` 的 mel chunk 用 `[8, 16]` 的 patch 會得到 `16 × 16 = 256` 個 token。這個數量剛好等於 chunk 的 256 個 mel 幀。`smart_concatenate_chunks()` 用張量第 1 維和原始 `(start, end)` 位置計算重疊，因此相同的長度會掩蓋索引含義的差異。 [DiT 設定](confs/dit.yaml#L7) · [拼接程式](desed_task/nnet/dit/dit.py#L422)

對 626 幀音訊，以 256 幀的 chunk 和 128 幀的 overlap 切片，最後兩段的起點在第 256 和第 370 幀。融合第 370 幀時，拼接器取前一段的區域索引 `370 - 256 = 114`，以及最後一段的區域索引 `0`。如果將時間和頻率一起攤平，索引 `114` 指向頻帶 `114 % 16 = 2`，索引 `0` 指向頻帶 `0`。我用合成張量呼叫實際的拼接函式，確認了這兩個頻帶會被混合。將各頻帶放在 feature 維的做法則讓同一頻帶固定在相同的 feature 位置。 [尾段擷取](desed_task/nnet/dit/dit.py#L541) · [重疊加權](desed_task/nnet/dit/dit.py#L443)

## 建議比較的實作

以 `B` 為 batch 大小、`T` 為時間 patch 數、`F` 為頻率 patch 數、`D` 為 token 的 hidden size、`W` 為 chunk 的 mel 幀數。還原 patch 網格後，把頻率和 hidden 維接在一起，再用可學的線性投影維持現有 CRNN 的輸入寬度。

```text
[B, F, T, D] → [B, T, F, D] → [B, T, F*D]
    → 線性投影 [B, T, D] → 時間插值 [B, W, D] → chunk fusion
```

目前 `F = 16`、`D = 768`，投影為 `Linear(12288, 768)`，會增加約 944 萬個可訓練參數。每個頻帶在投影前有自己的 feature 區段，投影可學習如何混合各頻帶，輸出維持下游預期的 `768` 維。現有 `freq_mean` 可作為比較基準。 [CRNN 輸入規格](desed_task/nnet/dit/CRNN.py#L149)

## 驗證範圍

目前 `confs/dit.yaml` 設為 `whole_clip: False`、`token_layout: raw`，每片以頻率優先排列送入 chunk fusion。設定檔記錄的切片 PSDS1 為 `freq_mean` 0.4439、原始頻率優先 `raw` 0.4807。這兩筆分數的比較對象是既有的 `freq_mean` 和 `raw`，時間優先排列與線性投影的 PSDS1 尚待實測。 [整段與切片設定](confs/dit.yaml#L22) · [既有量測](confs/dit.yaml#L55)
