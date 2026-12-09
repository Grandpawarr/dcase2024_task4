"""
Multi-branch Log-Mel spectrogram front-end.

Usage:
    mb = MultiBranchMel(branch_configs=[
        {"n_fft": 512,  "hop_length": 128, "n_mels": 128},
        {"n_fft": 2048, "hop_length": 128, "n_mels": 256},
    ])
    outputs = mb(audio)   # list of [bs, 1, n_mels, T] tensors
"""

import torch
import torch.nn as nn
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram


# ---------------------------------------------------------------------------
# Preset branch configs (可直接用名字選，或自定義 branch_configs list)
# ---------------------------------------------------------------------------
BRANCH_PRESETS = {
    "M1-A": {
        "description": "2-branch hop=128: fine × coarse freq",
        "branches": [
            {"n_fft": 512,  "hop_length": 128, "n_mels": 128},
            {"n_fft": 2048, "hop_length": 128, "n_mels": 256},
        ],
    },
    "M1-B": {
        "description": "3-branch hop=128: fine → mid → coarse",
        "branches": [
            {"n_fft": 512,  "hop_length": 128, "n_mels": 128},
            {"n_fft": 1024, "hop_length": 128, "n_mels": 128},
            {"n_fft": 2048, "hop_length": 128, "n_mels": 256},
        ],
    },
    "M1-C": {
        "description": "2-branch hop=128: lightweight",
        "branches": [
            {"n_fft": 512,  "hop_length": 128, "n_mels": 64},
            {"n_fft": 1024, "hop_length": 128, "n_mels": 256},
        ],
    },
    "M2-A": {
        "description": "2-branch hop=256: standard × high-res",
        "branches": [
            {"n_fft": 1024, "hop_length": 256, "n_mels": 128},
            {"n_fft": 2048, "hop_length": 256, "n_mels": 256},
        ],
    },
    "M2-B": {
        "description": "3-branch hop=256: multi-scale",
        "branches": [
            {"n_fft": 512,  "hop_length": 256, "n_mels": 64},
            {"n_fft": 1024, "hop_length": 256, "n_mels": 128},
            {"n_fft": 2048, "hop_length": 256, "n_mels": 256},
        ],
    },
    "BASELINE": {
        "description": "Single-branch DCASE baseline",
        "branches": [
            {"n_fft": 2048, "hop_length": 256, "n_mels": 128},
        ],
    },
}


class MultiBranchMel(nn.Module):
    """
    Audio → N × Log-Mel spectrograms.

    Args:
        branch_configs : list of dicts, each with keys:
                           n_fft, hop_length, n_mels
                         (optional per-branch overrides: f_min, f_max, sample_rate)
        sample_rate    : default sample rate (can be overridden per branch)
        f_min          : default mel filter min freq
        f_max          : default mel filter max freq
        power          : 1 = magnitude, 2 = power spectrogram
        top_db         : AmplitudeToDB clamp ceiling (None = no clamp)
        norm_per_branch: how to normalize each branch output
                         "instance" → InstanceNorm2d  (default)
                         "none"     → raw log-mel (caller handles norm)

    Forward input:
        audio: [bs, samples]  or  [bs, 1, samples]

    Forward output:
        list of tensors, one per branch, each [bs, 1, n_mels_i, T_i]
        T_i depends on hop_length of that branch.
    """

    def __init__(
        self,
        branch_configs,
        sample_rate=16000,
        f_min=0,
        f_max=8000,
        power=1,
        top_db=None,
        norm_per_branch="instance",
    ):
        super().__init__()

        if len(branch_configs) == 0:
            raise ValueError("branch_configs must have at least one entry")

        self.n_branches = len(branch_configs)
        self.norm_mode = norm_per_branch
        self.configs = branch_configs  # keep resolved list for external access

        self.mel_transforms = nn.ModuleList()
        self.amp_to_db = nn.ModuleList()
        self.norms = nn.ModuleList()

        for cfg in branch_configs:
            sr   = cfg.get("sample_rate", sample_rate)
            fmin = cfg.get("f_min", f_min)
            fmax = cfg.get("f_max", f_max)

            self.mel_transforms.append(
                MelSpectrogram(
                    sample_rate=sr,
                    n_fft=cfg["n_fft"],
                    win_length=cfg["n_fft"],
                    hop_length=cfg["hop_length"],
                    f_min=fmin,
                    f_max=fmax,
                    n_mels=cfg["n_mels"],
                    window_fn=torch.hamming_window,
                    wkwargs={"periodic": False},
                    power=power,
                )
            )

            adb = AmplitudeToDB(stype="amplitude")
            adb.amin = 1e-5
            self.amp_to_db.append(adb)

            if norm_per_branch == "instance":
                self.norms.append(nn.InstanceNorm2d(1, affine=False))
            else:
                self.norms.append(nn.Identity())

        self._printed = False

    # ------------------------------------------------------------------
    def _take_log(self, mel, amp_to_db):
        return amp_to_db(mel).clamp(min=-50, max=80)

    def forward(self, audio):
        """
        Args:
            audio: [bs, samples] or [bs, 1, samples]

        Returns:
            list of [bs, 1, n_mels_i, T_i], length == n_branches
        """
        if audio.dim() == 3:
            audio = audio.squeeze(1)  # [bs, samples]

        outputs = []
        for i, (mel_t, adb, norm) in enumerate(
            zip(self.mel_transforms, self.amp_to_db, self.norms)
        ):
            x = mel_t(audio)              # [bs, n_mels, T]
            x = self._take_log(x, adb)   # log-mel
            x = x.unsqueeze(1)            # [bs, 1, n_mels, T]
            x = norm(x)                   # normalize
            outputs.append(x)

        if not self._printed:
            self._print_info(outputs)
            self._printed = True

        return outputs

    def _print_info(self, outputs):
        print("\n======= MultiBranchMel =======")
        for i, (cfg_out, mel_t) in enumerate(zip(outputs, self.mel_transforms)):
            print(
                f"  Branch {i}: n_fft={mel_t.n_fft}, "
                f"hop={mel_t.hop_length}, "
                f"n_mels={mel_t.n_mels} "
                f"→ shape {list(cfg_out.shape)}"
            )
        print(f"  norm_mode: {self.norm_mode}")
        print("==============================\n")


# ---------------------------------------------------------------------------
# Helper: build from preset name or raw list
# ---------------------------------------------------------------------------
def build_multi_branch_mel(branch_configs, **shared_kwargs):
    """
    branch_configs: str (preset name) or list of dicts

    Example:
        mb = build_multi_branch_mel("M1-A")
        mb = build_multi_branch_mel([
            {"n_fft": 512, "hop_length": 128, "n_mels": 128},
            {"n_fft": 2048, "hop_length": 128, "n_mels": 256},
        ], sample_rate=16000)
    """
    if isinstance(branch_configs, str):
        preset = BRANCH_PRESETS.get(branch_configs)
        if preset is None:
            raise ValueError(
                f"Unknown preset '{branch_configs}'. "
                f"Available: {list(BRANCH_PRESETS.keys())}"
            )
        print(f"[MultiBranchMel] preset={branch_configs}: {preset['description']}")
        branch_configs = preset["branches"]

    return MultiBranchMel(branch_configs, **shared_kwargs)


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    preset_name = sys.argv[1] if len(sys.argv) > 1 else "M1-A"

    print(f"Testing preset: {preset_name}")
    mb = build_multi_branch_mel(preset_name, sample_rate=16000)

    # 模擬 10s @ 16kHz
    audio = torch.randn(4, 160000)
    outputs = mb(audio)

    print("Output shapes:")
    for i, o in enumerate(outputs):
        print(f"  branch[{i}]: {list(o.shape)}")

    # 確認值域合理（InstanceNorm 後應接近 0 mean）
    for i, o in enumerate(outputs):
        print(f"  branch[{i}] mean={o.mean():.4f}, std={o.std():.4f}")
