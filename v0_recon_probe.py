"""
V0 探針：擴散重建誤差能不能定位事件？（見 desed_task/nnet/ddpm/reports/recon_report.md §5 V0）

零訓練、預設走 CPU（不干擾 GPU 上的訓練）。用現有 ddpm.ckpt 對幾個有 GT 的
DESED 檔案做「一步 x̂₀ 預測」，畫出：
    重建誤差曲線（原始 / 逐頻率 z-score 正規化） + GT 事件框 + 音量包絡

斃殺條件：誤差曲線若與音量包絡重合、而非與 GT 事件框重合 → 只是在量響度，方案 C 停手。
故本腳本同時印出 AUROC（誤差 vs GT）與 AUROC（音量 vs GT）作為對照基線。

用法：
    python v0_recon_probe.py                    # 預設 10 檔、t={100,200,300}、CPU
    python v0_recon_probe.py --n 5 --ts 50,150,300 --device cuda
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchaudio
import yaml
from sklearn.metrics import roc_auc_score
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

from desed_task.nnet.ddpm.factory import build_ddpm_feature

RECIPE_ROOT = Path(__file__).resolve().parent


def load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f)


def build_mel(feat_params):
    return MelSpectrogram(
        sample_rate=feat_params["sample_rate"],
        n_fft=feat_params["n_window"],
        win_length=feat_params["n_window"],
        hop_length=feat_params["hop_length"],
        f_min=feat_params["f_min"],
        f_max=feat_params["f_max"],
        n_mels=feat_params["n_mels"],
        window_fn=torch.hamming_window,
        wkwargs={"periodic": False},
        power=1,
    )


def take_log(mels):
    # 與 local/sed_trainer_pretrained.py:take_log 一致
    amp_to_db = AmplitudeToDB(stype="amplitude")
    amp_to_db.amin = 1e-5
    return amp_to_db(mels).clamp(min=-50, max=80)


def scale_instance_minmax(x, dims=(1, 2), eps=1e-8):
    # 與 confs/pretrained.yaml 的 scaler(instance/minmax/dims=[1,2]) 一致 → 值域 [-1,1]
    mn = torch.amin(x, dim=dims, keepdim=True)
    mx = torch.amax(x, dim=dims, keepdim=True)
    return ((x - mn) / (mx - mn + eps)) * 2 - 1


@torch.no_grad()
def predict_x0_chunked(ddpm, x0, t_val, chunk_size, overlap):
    """
    一步預測 x̂₀。依原 pipeline 切 chunk 過 UNet，重疊處平均後拼回。
    x0: [1, 1, freq, frames] → 回傳同形狀的 x̂₀。
    """
    _, _, _, frames = x0.shape
    stride = chunk_size - overlap
    acc = torch.zeros_like(x0)
    cnt = torch.zeros_like(x0)

    starts = []
    for i in range(0, frames, stride):
        if i >= frames:
            break
        if i + chunk_size > frames:
            starts.append(max(0, frames - chunk_size))
            break
        starts.append(i)

    for s in starts:
        chunk = x0[:, :, :, s:s + chunk_size]
        t = torch.full((chunk.shape[0],), t_val, dtype=torch.long, device=chunk.device)
        x_t = ddpm.diffusion.q_sample(chunk, t)
        eps_pred = ddpm.model(x_t, t)
        x0_hat = ddpm.diffusion.predict_start_from_noise(x_t, t, eps_pred)
        acc[:, :, :, s:s + chunk_size] += x0_hat
        cnt[:, :, :, s:s + chunk_size] += 1

    return acc / cnt.clamp(min=1)


def frame_labels(gt_rows, n_frames, audio_len, encoder_labels=None):
    """把 GT 的 onset/offset 轉成逐幀的 0/1（類別無關：有任何事件即 1）。"""
    y = np.zeros(n_frames, dtype=np.int64)
    for _, r in gt_rows.iterrows():
        on = int(np.floor(float(r["onset"]) / audio_len * n_frames))
        off = int(np.ceil(float(r["offset"]) / audio_len * n_frames))
        y[max(0, on):min(n_frames, off)] = 1
    return y


def event_coverage(gt_rows, audio_len):
    """事件佔整段的比例（區間聯集，不是相加——事件會重疊）。"""
    iv = sorted((max(0.0, float(r["onset"])), min(audio_len, float(r["offset"])))
                for _, r in gt_rows.iterrows())
    total, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / audio_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="檔案數")
    ap.add_argument("--ts", type=str, default="100,200,300", help="要掃的 t，逗號分隔")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--outdir", type=str, default="v0_recon_out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cov-lo", type=float, default=0.1, help="事件覆蓋率下限")
    ap.add_argument("--cov-hi", type=float, default=0.7, help="事件覆蓋率上限")
    ap.add_argument("--navg", type=int, default=1,
                    help="每個 t 重抽幾次噪聲取平均（壓掉 q_sample 的抽樣變異）")
    args = ap.parse_args()

    ts = [int(x) for x in args.ts.split(",")]
    device = torch.device(args.device)
    outdir = RECIPE_ROOT / args.outdir
    outdir.mkdir(exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg_sed = load_yaml(RECIPE_ROOT / "confs" / "pretrained.yaml")
    cfg_ddpm = load_yaml(RECIPE_ROOT / "confs" / "ddpm.yaml")
    feat_params = cfg_sed["feats"]
    audio_len = cfg_sed["data"]["audio_max_len"]

    # --- DDPM（凍結，CPU）---
    ddpm = build_ddpm_feature(cfg_ddpm).to(device).eval()
    chunk_size = cfg_ddpm["params"].get("chunk_size", 256)
    overlap = cfg_ddpm["params"].get("overlap", 128)

    mel_spec = build_mel(feat_params).to(device)
    sr = feat_params["sample_rate"]

    # --- 資料：挑有 GT 的檔 ---
    tsv = pd.read_csv(RECIPE_ROOT / cfg_sed["data"]["test_tsv"], sep="\t")
    audio_dir = RECIPE_ROOT / cfg_sed["data"]["test_folder"]
    tsv = tsv.dropna(subset=["onset", "offset"])

    # 只挑「事件覆蓋率適中」的檔：全滿(=1.0)或幾乎全滿的檔沒有對比，AUROC 無意義。
    cand = []
    for f in tsv["filename"].unique():
        if not (audio_dir / f).exists():
            continue
        cov = event_coverage(tsv[tsv["filename"] == f], audio_len)
        if args.cov_lo <= cov <= args.cov_hi:
            cand.append((f, cov))
    files = [f for f, _ in cand[: args.n]]
    if not files:
        raise SystemExit(f"沒有檔案的事件覆蓋率落在 [{args.cov_lo}, {args.cov_hi}]，放寬 --cov-lo/--cov-hi 再試")
    print(f"[V0] {len(files)} 檔（覆蓋率 {args.cov_lo}~{args.cov_hi}，候選 {len(cand)}）"
          f" | t={ts} | device={args.device} | chunk={chunk_size}/{overlap}")

    rows = []
    for fi, fname in enumerate(files):
        wav, wav_sr = torchaudio.load(audio_dir / fname)
        if wav_sr != sr:
            wav = torchaudio.functional.resample(wav, wav_sr, sr)
        wav = wav.mean(0, keepdim=True)  # mono
        need = int(audio_len * sr)
        wav = wav[:, :need] if wav.shape[1] >= need else torch.nn.functional.pad(wav, (0, need - wav.shape[1]))
        wav = wav.to(device)

        mel = take_log(mel_spec(wav))          # [1, 128, T]
        x0 = scale_instance_minmax(mel).unsqueeze(0)  # [1, 1, 128, T]
        n_frames = x0.shape[-1]

        gt = tsv[tsv["filename"] == fname]
        y = frame_labels(gt, n_frames, audio_len)
        # 音量包絡（對照基線）：scaled mel 沿頻率平均
        energy = x0[0, 0].mean(0).cpu().numpy()

        curves = {}
        for t_val in ts:
            # q_sample 每次重抽噪聲 → |x₀−x̂₀| 含該次抽樣的隨機性。
            # 多抽 navg 次平均，把估計變異壓掉，才是對「訊號」的公平量測。
            err = torch.stack([
                (x0 - predict_x0_chunked(ddpm, x0, t_val, chunk_size, overlap)).abs()[0, 0]
                for _ in range(args.navg)
            ]).mean(0)                                          # [128, T]
            raw = err.mean(0).cpu().numpy()                     # 原始：沿頻率平均
            # 正規化（recon_report §4.2 選項 1）：逐頻率 z-score 後再平均
            z = (err - err.mean(1, keepdim=True)) / (err.std(1, keepdim=True) + 1e-8)
            norm = z.mean(0).cpu().numpy()
            curves[t_val] = (raw, norm)

        # --- AUROC（斃殺條件的量化版）---
        if y.sum() == 0 or y.sum() == len(y):
            auc_e = float("nan")
        else:
            auc_e = roc_auc_score(y, energy)
        for t_val in ts:
            raw, norm = curves[t_val]
            a_raw = roc_auc_score(y, raw) if not np.isnan(auc_e) else float("nan")
            a_nrm = roc_auc_score(y, norm) if not np.isnan(auc_e) else float("nan")
            rows.append(dict(file=fname, t=t_val, auc_err_raw=a_raw,
                             auc_err_norm=a_nrm, auc_energy=auc_e, pos_ratio=y.mean()))

        # --- 畫圖 ---
        fig, axes = plt.subplots(len(ts) + 1, 1, figsize=(13, 2.2 * (len(ts) + 1)), sharex=True)
        tt = np.arange(n_frames) / n_frames * audio_len

        axes[0].imshow(x0[0, 0].cpu().numpy(), aspect="auto", origin="lower",
                       extent=[0, audio_len, 0, feat_params["n_mels"]], cmap="magma")
        axes[0].set_ylabel("mel bin")
        axes[0].set_title(f"{fname}   (log-mel, scaled)")

        for ax, t_val in zip(axes[1:], ts):
            raw, norm = curves[t_val]
            ax.plot(tt, (raw - raw.mean()) / (raw.std() + 1e-8), lw=1.1, label="recon err (raw)")
            ax.plot(tt, (norm - norm.mean()) / (norm.std() + 1e-8), lw=1.1, label="recon err (per-freq z)")
            ax.plot(tt, (energy - energy.mean()) / (energy.std() + 1e-8), lw=1.0,
                    ls="--", color="gray", label="energy envelope (baseline)")
            for _, r in gt.iterrows():
                ax.axvspan(float(r["onset"]), float(r["offset"]), color="tab:green", alpha=0.18)
            a = [x for x in rows if x["file"] == fname and x["t"] == t_val][0]
            ax.set_title(f"t={t_val}   AUROC: err_raw={a['auc_err_raw']:.3f} "
                         f"err_norm={a['auc_err_norm']:.3f}  vs  energy={a['auc_energy']:.3f}",
                         fontsize=9)
            ax.set_ylabel("z")
            ax.legend(fontsize=7, loc="upper right")
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(outdir / f"{fi:02d}_{Path(fname).stem}.png", dpi=110)
        plt.close(fig)
        print(f"  [{fi+1}/{len(files)}] {fname}  done")

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "v0_auroc.csv", index=False)

    print("\n=== 逐 t 平均 AUROC（類別無關的逐幀事件/非事件）===")
    summ = df.groupby("t")[["auc_err_raw", "auc_err_norm", "auc_energy"]].mean()
    print(summ.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n斃殺條件：err 的 AUROC 若沒有明顯高於 energy → 只是在量響度，方案 C 停手。")
    print(f"圖與 csv 已存到 {outdir}")


if __name__ == "__main__":
    main()
