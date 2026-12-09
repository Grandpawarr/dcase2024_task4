"""
逐模組參數量統計 —— 給論文的 model complexity 表用。

三件事是這支腳本存在的理由：
  1. BEATs 不在模型裡（e2e=False，embedding 預先算好存 hdf5），
     Lightning 的參數表看不到它 → 這裡從 ckpt 檔另外算。
  2. **偵測死模組**：用 forward hook 實跑一次，沒被呼叫到的模組標記出來。
     （已抓到兩個：ddpm/CRNN 的 self.cnn 612,688、dit/CRNN 的 self.conformer 4,360,704）
     ⚠️ 不要用字串比對判斷「有沒有被呼叫」——註解掉的呼叫會誤判成有用，
        而從別的 method 呼叫的（如 dense 走 _get_logits）會誤判成沒用。
  3. **驗算**：分項加總必須等於總數，對不上就是有漏。

用法：
    python count_params.py                  # 兩個系統都跑
    python count_params.py --system ddpm    # 只跑 DiUNet
    python count_params.py --no-embeddings  # 看 use_embeddings=False 的版本

註：DCASE 的官方複雜度指標是 MACs（local/utils.py:calculate_macs）與能耗，不是參數量。
    兩者依官方腳本慣例都不含 BEATs。
"""

import argparse
import glob
from pathlib import Path

import torch
import yaml

RECIPE_ROOT = Path(__file__).resolve().parent
DIT_REPO = "/home/mit/Documents/tony/mit/diffusion/DiT"

n_params = lambda m: sum(p.numel() for p in m.parameters())
n_train = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)


def beats_params():
    """BEATs 不在模型裡（e2e=False）→ 從權重檔算。找不到就回 None。"""
    hits = glob.glob(str(RECIPE_ROOT / "pretrained_models" / "BEATS*.pt"))
    if not hits:
        return None, None
    sd = torch.load(hits[0], map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    return sum(v.numel() for v in sd.values() if hasattr(v, "numel")), Path(hits[0]).name


def find_dead_modules(model, dummy_inputs):
    """跑一次 forward，用 hook 記錄哪些子模組真的被呼叫過。"""
    called, handles = set(), []
    for name, mod in model.named_children():
        handles.append(mod.register_forward_hook(
            lambda m, i, o, nm=name: called.add(nm)
        ))
    model.eval()
    with torch.no_grad():
        model(*dummy_inputs[0], **dummy_inputs[1])
    for h in handles:
        h.remove()
    return called


def report(system, use_embeddings):
    cfg = yaml.safe_load(open(RECIPE_ROOT / "confs" / "pretrained.yaml"))
    net, feats = cfg["net"], cfg["feats"]
    net["use_embeddings"] = use_embeddings
    n_frames = int(feats["sample_rate"] * cfg["data"]["audio_max_len"] / feats["hop_length"]) + 1

    if system == "ddpm":
        from desed_task.nnet.ddpm.CRNN import CRNN
        title = "DiUNet (UNet backbone)"
    else:
        import sys
        sys.path.append(DIT_REPO)
        from desed_task.nnet.dit.CRNN import CRNN
        title = "DiT backbone"
    CRNN._summary_printed = True
    m = CRNN(**net)

    mel = torch.randn(1, feats["n_mels"], n_frames)
    kw = {"embeddings": torch.randn(1, net["embedding_size"], 496)} if use_embeddings else {}
    called = find_dead_modules(m, ((mel,), kw))

    print(f"\n{'='*74}\n  {title}   (use_embeddings={use_embeddings})\n{'='*74}")
    print(f"{'模組':30}{'參數量':>14}{'可訓練':>14}  狀態")
    print("-" * 74)
    live_sum = dead_sum = 0
    for name, mod in m.named_children():
        p = n_params(mod)
        if not p:
            continue
        dead = name not in called
        dead_sum, live_sum = (dead_sum + p, live_sum) if dead else (dead_sum, live_sum + p)
        print(f"{name:30}{p:>14,}{n_train(mod):>14,}  {'❌ 死碼（未呼叫）' if dead else ''}")
    print("-" * 74)
    total = n_params(m)
    print(f"{'模型內合計':30}{total:>14,}{n_train(m):>14,}")
    if dead_sum:
        print(f"{'  扣掉死碼後':30}{total - dead_sum:>14,}"
              f"{'':>14}  ← 論文請報這個")

    # 驗算：分項必須加總回總數
    assert live_sum + dead_sum == total, f"驗算失敗：分項 {live_sum+dead_sum:,} ≠ 總數 {total:,}"
    print(f"{'  驗算 分項加總 == 總數':30}{'✓ 通過':>14}")

    bp, bname = beats_params()
    if bp and use_embeddings:
        print(f"\n{'BEATs（外部，不在模型內）':30}{bp:>14,}{0:>14}  {bname}")
        print(f"{'系統合計（含 BEATs）':30}{total - dead_sum + bp:>14,}")
    return total - dead_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["ddpm", "dit", "both"], default="both")
    ap.add_argument("--no-embeddings", action="store_true", help="use_embeddings=False")
    args = ap.parse_args()

    systems = ["ddpm", "dit"] if args.system == "both" else [args.system]
    for s in systems:
        report(s, not args.no_embeddings)
    print()


if __name__ == "__main__":
    main()
