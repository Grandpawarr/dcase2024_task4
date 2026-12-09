# DiT 架構審查與修正報告

> 日期：2026-08-03｜對象：`desed_task/nnet/dit/`（LitDiT）+ `/home/mit/Documents/tony/mit/diffusion/DiT/models.py`
> 觸發：討論「UNet vs DiT 誰的特徵好」時，發現 DiT 側的既有結論**建立在一個時序錯亂的實作上**。

---

## 0. 摘要

**第一輪：修 bug（§1–§2）**
- 🔴 **找到並修正一個嚴重 bug**：DiT 的 token 序列被當成時間軸，導致**送進 RNN 的特徵時序完全錯亂**。
- **既有結論「DiT + BEATs 比 UNet + BEATs 差」因此無效** —— 那不是架構比較，是「正常的 UNet」對上「被 bug 破壞的 DiT」。
- 修正只動 `dit.py` 一處（新增 `_tokens_to_time`），**不需重 pretrain**，現有 `dit.ckpt` 可直接用。

**第二輪：重構成可切換（§3b）**
- `confs/dit.yaml` 從「只有 11 行骨幹參數」擴充成**完整旋鈕面板**；`chunk_size`/`ckpt_path`/`freeze`/downsample 等原本**寫死在程式碼**的設定全部搬進 config。
- 新增 `feature_t` / `feature_t_eval`（**複用 DDPM 的 `_resolve_t`**，兩邊規則保證一致）與 `feature_block`（forward hook，不動外部 repo）。
- **開訓練時印一次設定摘要框**（複用 DDPM 的 `render_summary_box`）。
- 順手修掉 `train()` 沒 `return self` 的 bug（`model.eval()` 會回傳 `None`）。
- 其餘 4 個非致命問題**刻意未改**（理由見 §4），其中「時間解析度比 UNet 粗 4 倍」需重 pretrain 才能解。

---

## 1. 🔴 主要 bug：token 網格被當成時間軸

### 1.1 機制

DiT 的 `DynamicPatchEmbed`（`models.py:115-117`）把 2D patch 網格攤平：

```python
x = self.proj(x)                    # [B, 768, 16, 16]  (16 頻率列 × 16 時間行)
x = x.flatten(2).transpose(1, 2)    # [B, 256, 768]
```

`flatten(2)` 是 **row-major，頻率優先**：

```
token_index = freq_row * 16 + time_col

token[  0] → 頻率列  0, 時間行  0
token[ 15] → 頻率列  0, 時間行 15
token[ 16] → 頻率列  1, 時間行  0     ← 時間又回到 0
token[255] → 頻率列 15, 時間行 15
```

但下游三處都把這 256 個 token 當成 **256 個連續時間幀**：

| 位置 | 原文 |
|---|---|
| `dit.py:236` | 註解「每個維度是 `[batch, frames, features]`」 |
| `dit.py:262` | `chunk_frames = chunk.size(1)` ← 以為 256 是幀數 |
| `CRNN.py:343` | 註解「`[bs, frames, feats] = [bs, 626, 768]`」 |

### 1.2 後果

`smart_concatenate_chunks` 把 `token[i]` 寫進時間幀 `i`：

| token | 真實身分 | 被寫到 |
|---|---|---|
| `token[0]` | chunk 內第 ~0 幀，頻率列 0 | 時間幀 0 |
| `token[16]` | chunk 內第 **~0** 幀，頻率列 1 | 時間幀 **16** |
| `token[255]` | chunk 內第 ~240 幀，頻率列 15 | 時間幀 255 |

**一個 16×16 的（頻率 × 時間）網格被攤成一條假的時間軸**，再拿去跟其他 chunk 做重疊加權融合。RNN 收到的時序是亂的。

### 1.3 為什麼一直沒被發現

形狀全對、不報錯、loss 會下降、分數出得來——只是分數偏低。**與本專案歷史上三個 bug 同一類**（SEBBs 三 bug、`feature_t: 999` 啞彈、FDY 軸向陷阱，見 `analysis.md §3.3`）。

---

## 2. 修正內容

**檔案**：`desed_task/nnet/dit/dit.py`（只改這一個檔，未動外部 DiT repo）

新增 `LitDiT._tokens_to_time()`（`:414`），並在 `forward()`（`:463`）回傳前套用：

```python
def _tokens_to_time(self, emb, chunk_shape):
    bs, n_patches, hidden = emb.shape
    _, _, H, W = chunk_shape
    ph, pw = self.model.patch_size
    h_patches = (H + ph - 1) // ph
    w_patches = (W + pw - 1) // pw
    if h_patches * w_patches != n_patches:
        raise RuntimeError(...)                       # 網格對不上就當場爆，不再靜默

    emb = emb.view(bs, h_patches, w_patches, hidden)  # 還原 [bs, 頻率, 時間, hidden]
    emb = emb.mean(dim=1)                             # 收合頻率 → [bs, w_patches, hidden]
    emb = F.interpolate(emb.transpose(1, 2), size=W,  # 16 個時間位置 → chunk 的 W 幀
                        mode="linear", align_corners=False).transpose(1, 2)
    return emb                                        # [bs, W, hidden]
```

**兩段都必要**：
1. `view + mean(dim=1)` —— 把頻率從時間軸拆出來
2. `interpolate` 到 W —— 收合頻率後只剩 16 個時間位置，但 `smart_concatenate_chunks` 假設 dim1 等於 chunk 涵蓋的幀數（256）。不補這段，拼接後會留下大片 0。

下游 `overlapped_dit_processing` / `smart_concatenate_chunks` / `CRNN` **完全不用改**。

---

## 3. 驗證

**單元測試**（合成 token，`token(freq=h, time=w)` 的值設為 `w`）：

| 位置 p | 修正後 `out[p]` | 修正前（當時間軸） |
|---:|---:|---|
| 0 | 0.00 | 0.00 |
| 64 | 3.53 | 0.00 |
| 128 | 7.53 | 0.00 |
| 192 | 11.53 | 0.00 |
| 255 | 15.00 | 15.00 |

修正後**單調遞增**（時序正確 ✅）；修正前是 `p % 16` 的鋸齒（時序錯亂 ❌）。

**端到端**（真實 `dit.ckpt`）：`[2,1,128,626]` → `[2, 626, 768]`，全零幀 0 個，無 NaN/Inf。

> 註：`_load_checkpoint` 印的「⚠️ Missing 4 keys」是 `final_layer`，`dit.py:209` 刻意排除（生成用，特徵抽取不需要）。**不是 bug。**

---

## 3b. 第二輪：重構成「像 DDPM 一樣可切換」（2026-08-03）

### 3b.1 原本的問題：旋鈕散落各處、且大多寫死

| 旋鈕 | 原本在哪 | 能不能切換 |
|---|---|:---:|
| `chunk_size` / `overlap` | **寫死在 `CRNN.py:345` 的呼叫端** | ❌ |
| `ckpt_path` | **寫死絕對路徑在 `LitDiT.__init__` 簽名預設值** | ❌ |
| `dit_config_path` | **寫死絕對路徑**（`CRNN.py:25`） | ❌ |
| `freeze_params` / `finetune_layers` | 寫死在 `CRNN.py` 建構呼叫 | ❌ |
| diffusion timestep | `torch.randint(...)` 直接抽 | ❌ **無法固定** |
| 取第幾層 block 當特徵 | 固定最後一層 | ❌ |
| FeatureDownsampler 設定 | 寫死在 `CRNN.py` | ❌ |
| **設定摘要** | **完全沒有** | — |

`confs/dit.yaml` 原本只有 `params` 一段（11 行骨幹參數），其餘全在程式碼裡。

### 3b.2 改成什麼

**`confs/dit.yaml`** 擴充成完整旋鈕面板（預設值＝原行為，不改變既有語意）：

```yaml
params:
  ...骨幹...
  chunk_size: 256          # ← 從 CRNN.py 搬進來
  overlap: 128
  feature_t: random        # ← 新增，語意同 ddpm.yaml
  feature_t_eval: null
  feature_block: -1        # ← 新增，-1 = 最後一層（原行為）
ckpt_path: 'desed_task/nnet/dit/dit.ckpt'   # 相對 recipe root；null = 隨機初始化
freeze_params: True
finetune_layers: null
downsample: {method: cnn_v2, output_time: 156, output_feature: 128}
```

**`dit.py`（LitDiT）**
- 讀上述所有設定；`_DIT_ARCH_KEYS` 過濾，只把骨幹參數餵給 `DiT(...)`，其餘留在本層
- 新增 `_sample_timesteps()` —— **直接複用 DDPM 的 `_resolve_t`**（`from ..ddpm.base_ddpm import _resolve_t`），兩邊規則保證一致、不會走鐘
- 新增 `feature_block` 支援：用 **forward hook** 掛在指定 block 上（**不動外部 DiT repo**）。`-1` 時 hook 到最後一層，與原行為逐位元相同
- 新增 `_build_summary_items()` —— 回傳摘要項目，不自己印

**`dit/CRNN.py`**
- `dit_config_path` 改用 `Path(__file__).resolve().parents[3]` 推導，不再寫死絕對路徑
- 從 config 建 `LitDiT`（ckpt / freeze / finetune / downsample 全部）
- `overlapped_dit_processing` 的 chunk 參數改吃 config
- **開訓練時印一次設定摘要框**（複用 DDPM 的 `render_summary_box`，`_summary_printed` 保證只印一次）

### 3b.3 順手修掉的 bug：`train()` 沒有 `return self`

`CRNN.py:461` 的 `train()` override 沒有回傳 `self` → **`model.eval()` 回傳 `None`**。
DDPM 版早就修過（docstring 明寫「回傳 self…避免 `x = model.eval()` 變成 None」），DiT 版漏了。
影響：任何 `x = model.eval()` 的寫法會拿到 `None`。已加 `return self`。

### 3b.4 訓練時會看到的摘要框

```
══════════════════════════════════════════════════════════════
  DiT Feature Extractor — Config Summary
══════════════════════════════════════════════════════════════
  ckpt_path              : desed_task/nnet/dit/dit.ckpt
  ── DiT 骨幹 ──
  hidden / depth / heads : 768 / 12 / 16
  patch_size (freq,time) : [8, 16]  → 每 token ≈ 256 ms
  patch 網格             : 16 頻率 × 16 時間 = 256 tokens
  learn_sigma            : True
  ── Diffusion ──
  feature_t (train)      : random
  feature_t_eval         : (follow train)
  ── Chunk / Feature ──
  chunk_size / overlap   : 256 / 128
  feature_block          : 11  (共 12 層, -1=最後一層)
  freq 收合              : mean over freq patches → [bs, time, hidden]
  ── Training ──
  freeze_params          : True
  finetune_layers        : (follow freeze_params)
  trainable params       : 0
  ── SED 前端 ──
  downsample             : cnn_v2 → 156 幀 × 128 維
  use_embeddings         : False  (BEATs 融合)
  aggregation_type       : pool1d
══════════════════════════════════════════════════════════════
```

**「patch 網格」那行是刻意加的** —— §1 那個 bug 的根因就是 `16 × 16 = 256` 恰好等於 chunk 幀數。把網格攤開印出來，下次任何人一眼就能看出 256 不是時間幀數。

### 3b.5 驗證

三種切換各建一次 CRNN + forward，全部通過：

| 設定 | 摘要顯示 | forward |
|---|---|:---:|
| 預設（ckpt + random t + 最後一層） | `feature_block: 11`, `feature_t: random` | ✅ `(1,27,156)` |
| `feature_t: 50` + `feature_block: 6` | `feature_t: 50 / eval 50`, `block 6` | ✅ `(1,27,156)` |
| `ckpt_path: null`（隨機初始化對照） | `(none → random init)` | ✅ `(1,27,156)` |

---

## 4. 其他發現（**刻意未改**）

| # | 問題 | 位置 | 為何未改 |
|:---:|---|---|---|
| **2** | ~~特徵取自最後一層~~ → **已改成可切換** | `dit.yaml: feature_block` | ✅ **§3b 已處理**：預設 `-1`（原行為），要對齊 UNet 的中層可設 `6`。仍需實驗決定用哪個 |
| **3** | **時間解析度比 UNet 粗 4 倍** | `dit.yaml` `patch_size:[8,16]` | ⚠️ 每 token 涵蓋 16 幀 = **256 ms**（UNet block[3] 為 64 ms）。而定位正是本系統瓶頸（`analysis.md §2.1`）。改 `[8,4]` 可追平，但**需重 pretrain** |
| 4 | patch embed 算兩次 | `models.py:442,446` | `seqution = self.x_embedder(img)` 算完從未使用。屬外部 repo，且僅佔約 0.3% 計算量 |
| 5 | 1000 類 label embedder 建了沒用 | `models.py:352` | `forward(x, t)` 只用 `c = t`，`y` 從未傳入。768,000 個死參數（ImageNet 遺留）。屬外部 repo，且移除會動到 ckpt 鍵 |
| 6 | `pos_embed` 尺寸寫死 | `models.py:359` | 用 `max_patches`；輸入尺寸一變就 shape 錯誤。`DynamicPatchEmbed` 的「Dynamic」是半成品。目前 chunk 固定 256 所以不影響 |
| 7 | ~~無法固定 t~~ → **已修** | `dit.yaml: feature_t / feature_t_eval` | ✅ **§3b 已處理**：複用 DDPM 的 `_resolve_t`，規則一致。預設仍是 `random`（原行為）→ **做 A/B 前記得改成固定值**，否則分數不可重現（`analysis.md §3.2`） |

**未動外部 repo（`/home/mit/.../diffusion/DiT/models.py`）的原則**：它可能被其他專案共用，且 #4/#5/#6 都是浪費而非錯誤。要改再說。

---

## 5. 影響與建議

### 5.1 既有結論作廢

> **「DiT + BEATs 比 UNet + BEATs 差」這個結論不成立。**

那是「正常的 UNet」對上「時序錯亂的 DiT」。而且此結論正被用來決策「要不要改造 UNet 架構」——**建立在無效比較上的決策**。

⚠️ 另一層：`report.md §1.3` 顯示 BEATs 在場時 head 會忽略 DDPM 分支（t=999 純噪聲反而最高分）。所以就算修好，**BEATs 在場的 backbone 比較本身解析度就很低**。要真比，得走 E3 那條（拿掉 BEATs）。

### 5.2 建議順序

| | 動作 | 成本 |
|:---:|---|---|
| 1 | **用現有 ckpt 重跑 DiT + BEATs** | 1×200ep，不用重 pretrain |
| 2 | 若要公平比 backbone，DiT 也做一次 E3（`use_embeddings: False`） | 1×200ep |
| 3 | 修 #2（改取中層 block），與 UNet 的 block[3] 對齊 | 幾行 + 1×200ep |
| 4 | 修 #7（加 `feature_t`），讓 DiT 的 eval 可重現 | ~10 行 |
| 5 | 若要追平時間解析度：`patch_size:[8,16]→[8,4]` | **需重 pretrain** |

### 5.3 給研究論述的提醒

DiT 有 130M 參數（UNet 的 50 倍）且**架構上具備 2D 位置編碼**（`get_2d_sincos_pos_embed_rectangular`），天生沒有 conv 的頻率盲點（`fdy_report.md §4` 討論的正是這個問題）。

**修好之後它是否翻盤，會直接影響「要不要投資改造 UNet 架構」這個決定。** 在重跑之前，不建議動 UNet。
