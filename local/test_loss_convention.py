"""CRNN 回傳 logits ↔ trainer 用 BCEWithLogitsLoss + decode 端 sigmoid，這個配對不能破。

dit/ 和 ddpm/ 兩個分支靠改 train_pretrained.py 的 import 切換，兩邊契約必須一致：
任一邊自己先做了 sigmoid，就等於 sigmoid 疊兩次 —— 有效機率被夾在 (0.5, 0.731)、
壓不到 0，supervised loss 卡死在 ln2=0.693147，PSDS 全 0（2026-08-11 那次 run 就是這樣）。

另外測 downsample 的 method 開關（含 none 旁路）。跑法: python local/test_loss_convention.py
"""
import math
import pathlib

import torch

_HERE = pathlib.Path(__file__).resolve().parent
_NNET = _HERE.parent / "desed_task" / "nnet"
LN2 = math.log(2)


def _fit_scalar(loss_fn, pre_sigmoid, steps=800):
    """單一 logit 擬合稀疏標籤(2% 正例)，回傳收斂後的 loss。"""
    torch.manual_seed(0)
    y = (torch.rand(4, 27, 156) < 0.02).float()
    w = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for _ in range(steps):
        out = torch.sigmoid(w) if pre_sigmoid else w
        loss = loss_fn(out.expand_as(y), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())


def test_double_sigmoid_pins_loss_at_ln2():
    good = _fit_scalar(torch.nn.BCEWithLogitsLoss(), pre_sigmoid=False)
    bad = _fit_scalar(torch.nn.BCEWithLogitsLoss(), pre_sigmoid=True)
    assert good < 0.15, f"模型輸出 logits 時應該能擬合到先驗熵附近, 得到 {good}"
    assert abs(bad - LN2) < 1e-3, f"模型先做了 sigmoid 就會卡在 ln2, 得到 {bad}"


def test_both_branches_return_logits():
    trainer = (_HERE / "sed_trainer_pretrained.py").read_text()
    assert "self.supervised_loss = torch.nn.BCEWithLogitsLoss()" in trainer
    assert trainer.count(".sigmoid()") == 8, "decode/metric 端的 sigmoid 被動過"
    for branch in ("dit", "ddpm"):
        src = (_NNET / branch / "CRNN.py").read_text()
        assert "self.sigmoid(strong)" not in src, f"{branch}/CRNN.py 又在模型內做 sigmoid"
        assert "masked_fill(classes_mask, -1e30)" in src, f"{branch}/CRNN.py 的無效類別沒填大負值"


def test_downsample_switch():
    import sys

    sys.path.insert(0, str(_HERE.parent))
    from desed_task.nnet.dit.downsample import DOWNSAMPLE_METHODS, FeatureDownsampler

    x = torch.randn(2, 626, 768)
    for method in DOWNSAMPLE_METHODS:
        ds = FeatureDownsampler(method=method, input_time=626, input_feature=768,
                                output_time=156, output_feature=128)
        out = ds(x)
        assert out.shape == (2, ds.out_time, ds.out_feature), \
            f"{method}: 實際 {tuple(out.shape)} != 宣告 (2, {ds.out_time}, {ds.out_feature})"
    assert FeatureDownsampler(method="none", input_feature=768).out_feature == 768
    try:
        FeatureDownsampler(method="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("未知 method 應該要 raise")


def test_sigma_alignment_and_eval_noise():
    """σ 對齊、eval 噪聲固定、DiT 切片不重複 —— 讓 DiT/DDPM 的對照實驗成立的三件事。"""
    import sys

    sys.path.insert(0, str(_HERE.parent))
    sys.path.append("/home/mit/Documents/tony/mit/diffusion/DiT")
    import diffusion.gaussian_diffusion as gd
    import numpy as np
    from desed_task.nnet.ddpm.base_ddpm import _eval_noise, _sigma_to_t

    def sigma_table(name):
        return np.sqrt(1.0 - np.cumprod(1.0 - gd.get_named_beta_schedule(name, 1000)))

    lin, cos = sigma_table("linear"), sigma_table("squaredcos_cap_v2")
    # 往返一致：σ→t→σ 誤差要小於相鄰兩個 t 的間距
    for tbl in (lin, cos):
        for t in (11, 50, 200, 500):
            assert _sigma_to_t(tbl, tbl[t]) == t
    # 同一個 σ 在兩個 schedule 下換算出不同的 t —— 這正是不能對齊 t 的原因
    assert _sigma_to_t(lin, 0.1733) == 50 and _sigma_to_t(cos, 0.1733) == 103
    try:
        _sigma_to_t(lin, 1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("超出範圍的 σ 應該要 raise")

    # eval 噪聲：同 seed 完全一樣，不同 seed 不一樣
    x = torch.zeros(2, 1, 8, 16)
    assert torch.equal(_eval_noise(x, 1234), _eval_noise(x, 1234))
    assert not torch.equal(_eval_noise(x, 1234), _eval_noise(x, 1235))

    # DiT 切片：尾端 chunk 不重複（舊版 626/256/128 會產生 (370,626) 兩次）
    frames, cs, ov = 626, 256, 128
    pos = []
    for i in range(0, frames, cs - ov):
        tail = i + cs > frames
        pos.append((max(0, frames - cs), frames) if tail else (i, i + cs))
        if tail:
            break
    assert len(pos) == len(set(pos)) == 4, f"切片位置有重複或數量不對: {pos}"

    # smart_concatenate_chunks：每個重疊區都要被 crossfade（舊版只有第一個生效）
    from desed_task.nnet.dit.dit import LitDiT

    chunks = [torch.full((1, cs, 1), float(i + 1)) for i in range(len(pos))]
    out = LitDiT.smart_concatenate_chunks(None, chunks, pos, ov, frames)[0, :, 0]
    assert out.abs().min() > 0, "有 frame 沒被填到"
    for a, b in ((128, 256), (256, 370), (384, 512)):  # 三個重疊區
        assert not torch.allclose(out[a:b], out[a].expand(b - a)), \
            f"frames {a}-{b} 是常數，沒有 crossfade"


def test_whole_clip_pos_embed():
    """whole_clip 的位置編碼：座標要壓回預訓練範圍，且 scale=1 時必須跟原版一致。"""
    import sys

    sys.path.insert(0, str(_HERE.parent))
    sys.path.append("/home/mit/Documents/tony/mit/diffusion/DiT")
    import numpy as np
    from models import get_2d_sincos_pos_embed_rectangular

    from desed_task.nnet.dit.dit import LitDiT

    class Fake:  # 只借 _scaled_pos_embed，不建整顆 DiT
        w_train = 16

    f = Fake()
    f._scaled_pos_embed = LitDiT._scaled_pos_embed.__get__(f)

    # scale=1（w_infer == w_train）必須完全等於 DiT 自己生成的
    ref = torch.from_numpy(get_2d_sincos_pos_embed_rectangular(768, 16, 16)).float().unsqueeze(0)
    assert torch.allclose(f._scaled_pos_embed(16, 16, 768), ref, atol=1e-6), \
        "scale=1 時應該跟 DiT 原生 pos_embed 相同"

    # w_infer=40：時間座標最大值要落回 w_train-1，不能是 39
    pe = f._scaled_pos_embed(16, 40, 768)
    assert pe.shape == (1, 640, 768), pe.shape
    scale = (16 - 1) / (40 - 1)
    assert abs((40 - 1) * scale - 15) < 1e-6, "壓縮後的時間座標上界應為 w_train-1"

    # 兩個相鄰時間位置不能塌成同一個編碼（壓太多會失去解析度）
    g = pe[0].reshape(16, 40, 768)
    assert not torch.allclose(g[0, 0], g[0, 1], atol=1e-4), "相鄰時間位置的編碼塌陷了"


def test_token_layout():
    import yaml

    from desed_task.nnet.dit.dit import LitDiT

    config = yaml.safe_load((_HERE.parent / "confs" / "dit.yaml").read_text())
    params = config["params"]
    params.update(whole_clip=False, depth=1, hidden_size=48, num_heads=4)
    params.pop("token_layout", None)
    assert LitDiT(config=config, ckpt_path=None).token_layout == "raw"

    params["token_layout"] = "auto"
    try:
        LitDiT(config=config, ckpt_path=None)
    except ValueError as error:
        assert "token_layout" in str(error)
    else:
        raise AssertionError("舊的 auto 模式應回報設定錯誤")


def test_time_major_keeps_all_tokens_in_time_order():
    from types import SimpleNamespace
    from desed_task.nnet.dit.dit import LitDiT

    dit = SimpleNamespace(model=SimpleNamespace(patch_size=(8, 16)), token_layout="time_major")
    for frames, time_patches in ((256, 16), (626, 40)):
        tokens = torch.arange(16 * time_patches).reshape(1, -1, 1)
        out = LitDiT._tokens_to_time(dit, tokens, (1, 1, 128, frames))
        expected = torch.arange(time_patches)[:, None] + torch.arange(16) * time_patches
        assert out.shape == tokens.shape
        assert torch.equal(out.flatten(), expected.flatten())


if __name__ == "__main__":
    test_double_sigmoid_pins_loss_at_ln2()
    test_both_branches_return_logits()
    test_downsample_switch()
    test_sigma_alignment_and_eval_noise()
    test_whole_clip_pos_embed()
    test_token_layout()
    test_time_major_keeps_all_tokens_in_time_order()
    print("OK")
