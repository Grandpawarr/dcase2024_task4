import torch
from torch import nn
from torch.nn import functional as F
from math import log, pi
import numpy as np
from scipy import linalg as la

logabs = lambda x: torch.log(torch.abs(x))

# 1D ActNorm
class ActNorm1D(nn.Module):
    def __init__(self, num_features, logdet=True):
        super().__init__()
        self.loc = nn.Parameter(torch.zeros(1, num_features))
        self.scale = nn.Parameter(torch.ones(1, num_features))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))
        self.logdet = logdet

    def initialize(self, input):
        with torch.no_grad():
            mean = input.mean(dim=0, keepdim=True)
            std = input.std(dim=0, keepdim=True)
            self.loc.data.copy_(-mean)
            self.scale.data.copy_(1 / (std + 1e-6))

    def forward(self, input):
        if self.initialized.item() == 0:
            self.initialize(input)
            self.initialized.fill_(1)
        log_abs = logabs(self.scale)
        logdet = torch.sum(log_abs) * input.size(0)  # batch_size
        if self.logdet:
            return self.scale * (input + self.loc), logdet
        return self.scale * (input + self.loc)

    def reverse(self, output):
        return output / self.scale - self.loc

# 1D InvConv (可逆線性變換)
class InvConv1D(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        weight = torch.randn(num_features, num_features)
        q, _ = torch.qr(weight)
        self.weight = nn.Parameter(q)

    def forward(self, input):
        out = F.linear(input, self.weight)
        logdet = torch.slogdet(self.weight)[1] * input.size(0)
        return out, logdet

    def reverse(self, output):
        return F.linear(output, self.weight.inverse())

# 1D AffineCoupling
class AffineCoupling1D(nn.Module):
    def __init__(self, in_features, filter_size=512, affine=True):
        super().__init__()
        self.affine = affine
        self.net = nn.Sequential(
            nn.Linear(in_features // 2, filter_size),
            nn.ReLU(inplace=True),
            nn.Linear(filter_size, filter_size),
            nn.ReLU(inplace=True),
            nn.Linear(filter_size, in_features if affine else in_features // 2)
        )
        self.net[0].weight.data.normal_(0, 0.05)
        self.net[0].bias.data.zero_()
        self.net[2].weight.data.normal_(0, 0.05)
        self.net[2].bias.data.zero_()

    def forward(self, input):
        in_a, in_b = input.chunk(2, dim=1)
        net_out = self.net(in_a)
        if self.affine:
            log_s, t = net_out.chunk(2, dim=1)
            s = F.sigmoid(log_s + 2)
            out_b = (in_b + t) * s
            logdet = torch.sum(torch.log(s), dim=1)
        else:
            out_b = in_b + net_out
            logdet = None
        return torch.cat([in_a, out_b], dim=1), logdet

    def reverse(self, output):
        out_a, out_b = output.chunk(2, dim=1)
        net_out = self.net(out_a)
        if self.affine:
            log_s, t = net_out.chunk(2, dim=1)
            s = F.sigmoid(log_s + 2)
            in_b = out_b / s - t
        else:
            in_b = out_b - net_out
        return torch.cat([out_a, in_b], dim=1)

# 1D Flow
class Flow1D(nn.Module):
    def __init__(self, num_features, affine=True):
        super().__init__()
        self.actnorm = ActNorm1D(num_features)
        self.invconv = InvConv1D(num_features)
        self.coupling = AffineCoupling1D(num_features, affine=affine)

    def forward(self, input):
        out, logdet = self.actnorm(input)
        out, det1 = self.invconv(out)
        out, det2 = self.coupling(out)
        logdet = logdet + det1
        if det2 is not None:
            logdet = logdet + det2
        return out, logdet

    def reverse(self, output):
        input = self.coupling.reverse(output)
        input = self.invconv.reverse(input)
        input = self.actnorm.reverse(input)
        return input

# 1D Glow
class Glow1D(nn.Module):
    def __init__(self, num_features, n_flow, affine=True):
        super().__init__()
        self.flows = nn.ModuleList([Flow1D(num_features, affine=affine) for _ in range(n_flow)])

    def forward(self, input):
        logdet = 0
        out = input
        for flow in self.flows:
            out, det = flow(out)
            logdet = logdet + det
        return out, logdet

    def reverse(self, z):
        input = z
        for flow in self.flows[::-1]:
            input = flow.reverse(input)
        return input