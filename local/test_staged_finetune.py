"""分階段微調的最小健檢：解凍後梯度必須只落在能影響 block_layers 的模組上。

背景：抽取點是 Mid-Block（block_layers=[3]），ups.*/final_* 在它之後，
設成可訓練也收不到梯度。舊版的 _unfreeze_last_n_layers 解的正是 ups.*，
加上 extract_features 全程包在 no_grad 裡，微調曾經是完全的 no-op。

跑法（在 recipe root）: python -m local.test_staged_finetune
"""
import torch

from desed_task.nnet.ddpm.CRNN import CRNN, load_config, ddpm_config_path
from desed_task.utils.schedulers import ExponentialWarmup

AFTER_POINT = ("ups", "final")          # 抽取點之後，不該有梯度


def _grad_groups(model):
    """把 named_parameters 依頂層模組分組，回傳 {模組: (張量數, 有梯度數)}。"""
    out = {}
    for n, p in model.named_parameters():
        key = n.split(".")[0]
        a, b = out.get(key, (0, 0))
        out[key] = (a + 1, b + (p.grad is not None))
    return out


def main():
    cfg = load_config(ddpm_config_path)
    assert cfg["use_staged_training"], "confs/ddpm.yaml 的 use_staged_training 必須為 True"

    net = CRNN(nclass=27, use_embeddings=False).train()
    feat = net.feature

    # ---- 階段 1：全凍結 ----
    n_train = sum(p.numel() for p in feat.parameters() if p.requires_grad)
    assert n_train == 0, f"階段 1 應全凍結，卻有 {n_train:,} 個可訓練參數"
    print(f"階段 1（epoch 0）  可訓練 {n_train:,}  ✓")

    # ---- 切到階段 2 ----
    feat.staged_manager.apply_stage_to_model(feat, 100)
    n_train = sum(p.numel() for p in feat.parameters() if p.requires_grad)
    print(f"階段 2（epoch 100）可訓練 {n_train:,}")

    # ---- forward + backward，看梯度落在哪 ----
    x = torch.randn(2, 128, 626)
    strong, _ = net(x)
    strong.sum().backward()

    groups = _grad_groups(feat.model)
    print(f"\n{'模組':<18}{'張量':>6}{'有梯度':>8}   判定")
    ok = True
    for k, (tot, got) in groups.items():
        after = k.startswith(AFTER_POINT)
        good = (got == 0) if after else (got == tot)
        ok &= good
        note = "應為 0（抽取點之後）" if after else "應全部有梯度"
        print(f"{k:<18}{tot:>6}{got:>8}   {'✓' if good else '✗'} {note}")
    assert ok, "梯度分佈不符預期"

    # ---- optimizer 的 param group 與 lr_scale ----
    lr, ddpm_lr = 1e-3, 1e-5
    ids = {id(p) for p in feat.parameters()}
    opt = torch.optim.Adam([
        {"params": [p for p in net.parameters() if id(p) not in ids],
         "lr": lr, "lr_scale": 1.0, "name": "downstream"},
        {"params": [p for p in net.parameters() if id(p) in ids],
         "lr": ddpm_lr, "lr_scale": ddpm_lr / lr, "name": "ddpm"},
    ], lr)
    sched = ExponentialWarmup(opt, lr, rampup_length=100)
    for _ in range(50):
        sched.step()
    got = {g["name"]: g["lr"] for g in opt.param_groups}
    ratio = got["ddpm"] / got["downstream"]
    print(f"\nscheduler 走 50 步後  downstream={got['downstream']:.3e}  "
          f"ddpm={got['ddpm']:.3e}  比值={ratio:.4g}")
    assert abs(ratio - ddpm_lr / lr) < 1e-9, "lr_scale 沒有生效，兩組被設成同一個 lr"

    print("\n✅ staged finetune self-check passed")


if __name__ == "__main__":
    main()
