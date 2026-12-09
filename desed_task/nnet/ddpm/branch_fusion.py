"""
Multi-branch feature fusion after SEDHead.

All branches arrive as [bs, C, T] (e.g. C=128, T=156).
Three strategies:
  concat_linear : cat → Conv1d            (most common)
  weighted_sum  : learnable global weights (interpretable)
  attention     : per-frame branch weights (most flexible)

Usage:
    fusion = BranchFusion(n_branches=2, channels=128, mode="concat_linear")
    out = fusion([branch_0, branch_1])   # [bs, 128, 156]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BranchFusion(nn.Module):
    """
    Args:
        n_branches : number of input branches
        channels   : feature channels per branch (C)
        mode       : "concat_linear" | "weighted_sum" | "attention"
    """

    def __init__(self, n_branches: int, channels: int = 128, mode: str = "concat_linear"):
        super().__init__()

        self.n_branches = n_branches
        self.channels = channels
        self.mode = mode

        if mode == "concat_linear":
            # [bs, C*N, T] → [bs, C, T]
            self.proj = nn.Conv1d(channels * n_branches, channels, kernel_size=1, bias=False)
            nn.init.xavier_uniform_(self.proj.weight)

        elif mode == "weighted_sum":
            # 每個分支一個可學習純量，softmax 後相加
            self.branch_weights = nn.Parameter(torch.ones(n_branches))

        elif mode == "attention":
            # 每個 time frame 自己決定各分支權重
            # query: 先 concat 所有分支 → project 出 N 個 score
            self.attn_proj = nn.Conv1d(channels * n_branches, n_branches, kernel_size=1, bias=True)

        else:
            raise ValueError(f"Unknown fusion mode: '{mode}'. "
                             f"Choose from: concat_linear, weighted_sum, attention")

    def forward(self, branches: list) -> torch.Tensor:
        """
        Args:
            branches: list of N tensors, each [bs, C, T]

        Returns:
            [bs, C, T]
        """
        assert len(branches) == self.n_branches, (
            f"Expected {self.n_branches} branches, got {len(branches)}"
        )

        if self.mode == "concat_linear":
            return self._concat_linear(branches)
        elif self.mode == "weighted_sum":
            return self._weighted_sum(branches)
        elif self.mode == "attention":
            return self._attention(branches)

    # ------------------------------------------------------------------
    def _concat_linear(self, branches):
        # [bs, C*N, T] → Conv1d → [bs, C, T]
        x = torch.cat(branches, dim=1)   # [bs, C*N, T]
        return self.proj(x)              # [bs, C, T]

    def _weighted_sum(self, branches):
        # w: [N] → softmax → 各分支全局權重
        w = torch.softmax(self.branch_weights, dim=0)  # [N]
        out = sum(w[i] * branches[i] for i in range(self.n_branches))
        return out  # [bs, C, T]

    def _attention(self, branches):
        # cat all branches → compute per-frame score for each branch
        x_cat = torch.cat(branches, dim=1)        # [bs, C*N, T]
        scores = self.attn_proj(x_cat)             # [bs, N, T]
        attn = torch.softmax(scores, dim=1)        # [bs, N, T]  (sum over N = 1)

        # weighted sum: attn[:,i,:] is the weight map for branch i
        # branches[i]: [bs, C, T]
        # attn[:,i:i+1,:]: [bs, 1, T]
        out = sum(
            attn[:, i:i+1, :] * branches[i]
            for i in range(self.n_branches)
        )
        return out  # [bs, C, T]

    # ------------------------------------------------------------------
    def extra_repr(self):
        return f"n_branches={self.n_branches}, channels={self.channels}, mode={self.mode}"


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    bs, C, T = 4, 128, 156

    for mode in ["concat_linear", "weighted_sum", "attention"]:
        for n in [2, 3]:
            branches = [torch.randn(bs, C, T) for _ in range(n)]
            fusion = BranchFusion(n_branches=n, channels=C, mode=mode)
            out = fusion(branches)
            assert out.shape == (bs, C, T), f"Wrong shape: {out.shape}"

            # weighted_sum 可以印出學到的權重分布
            if mode == "weighted_sum":
                w = torch.softmax(fusion.branch_weights, dim=0)
                print(f"  [{mode} n={n}] init weights: {w.detach().tolist()}")
            else:
                print(f"  [{mode} n={n}] output: {list(out.shape)}")

    print("All fusion modes OK.")
