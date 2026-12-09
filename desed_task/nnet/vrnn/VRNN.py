import torch
import torch.nn as nn
import torch.utils
import torch.utils.data

"""implementation of the Variational Recurrent
Neural Network (VRNN) from https://arxiv.org/abs/1506.02216
using unimodal isotropic gaussian distributions for 
inference, prior, and generating models."""

EPS = torch.finfo(torch.float).eps  # numerical logs

class VRNN(nn.Module):
    def __init__(self, x_dim, h_dim, z_dim, n_layers, dropout=0, bias=False):
        super(VRNN, self).__init__()

        self.x_dim = x_dim  # 128 (時間幀的特徵維度)
        self.h_dim = h_dim  # 192 (隱藏層維度)
        self.z_dim = z_dim  # 32 (VAE's Z)
        self.n_layers = n_layers # 2

        # feature-extracting transformations
        self.phi_x = nn.Sequential(
            nn.Linear(x_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU())
        self.phi_z = nn.Sequential(
            nn.Linear(z_dim, h_dim),
            nn.ReLU())

        # encoder
        self.enc = nn.Sequential(
            nn.Linear(h_dim + h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU())
        self.enc_mean = nn.Linear(h_dim, z_dim)
        self.enc_std = nn.Sequential(
            nn.Linear(h_dim, z_dim),
            nn.Softplus())

        # prior
        self.prior = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU())
        self.prior_mean = nn.Linear(h_dim, z_dim)
        self.prior_std = nn.Sequential(
            nn.Linear(h_dim, z_dim),
            nn.Softplus())

        # decoder
        self.dec = nn.Sequential(
            nn.Linear(h_dim + h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU())
        self.dec_std = nn.Sequential(
            nn.Linear(h_dim, x_dim),
            nn.Softplus())
        self.dec_mean = nn.Sequential(
            nn.Linear(h_dim, x_dim),
            nn.Sigmoid())

        # RNN
        self.rnn_linear = nn.Linear(h_dim * 2, h_dim)
        self.rnn = nn.GRU(
            h_dim,
            h_dim,
            bidirectional=True,
            dropout=dropout,
            batch_first=False,
            num_layers=n_layers,
        )
        self.out_linear = nn.Linear(128, 156)

    def _kld_gauss(self, mean_1, std_1, mean_2, std_2):
        """Using std to compute KLD"""
        kld_element = (2 * torch.log(std_2 + EPS) - 2 * torch.log(std_1 + EPS) + 
                    (std_1.pow(2) + (mean_1 - mean_2).pow(2)) / std_2.pow(2) - 1)
        return 0.5 * torch.sum(kld_element)

    def _nll_gauss(self, mean, std, x):
        # 确保 EPS 是张量，并且与 std 在同一设备上
        EPS = torch.tensor(1e-8, device=std.device, dtype=std.dtype)
        # 将 2*torch.pi 转换为张量
        pi_term = torch.tensor(2 * torch.pi, device=std.device, dtype=std.dtype)
        return torch.sum(torch.log(std + EPS) + torch.log(pi_term) / 2 + (x - mean).pow(2) / (2 * std.pow(2)))
    
    def _reparameterized_sample(self, mean, std, device):
        """使用標準差進行採樣"""
        eps = torch.empty(size=std.size(), dtype=torch.float).normal_().to(device)
        return eps.mul(std).add_(mean)
    
    def forward(self, x):
        #x [bs, frames, features] = [bs, 156, 128]
        device = x.device
        # Get bs, frames, features
        bs, frames, features = x.size()

        # Initialize loss
        kld_loss = 0
        nll_loss = 0
        output_seq = []

        # 初始化隱藏狀態，雙向 GRU 的層數要乘以 2
        h = torch.zeros(self.n_layers * 2, bs, self.h_dim , device=device)  # [4, batch, 96] -> [4, batch, 192]

    
        # along frames do loop: 128
        for t in range(frames):
            phi_x_t = self.phi_x(x[:,t,:]) # [batch, features] = [batchs, 128]

            # encoder
            enc_t = self.enc(torch.cat([phi_x_t, h[-1]], 1))  # cat([batch, 192] and [batch, 192]) -> [batch,192]
            enc_mean_t = self.enc_mean(enc_t) # [batch, 32]
            enc_std_t = self.enc_std(enc_t)  #[batch,32]

            # prior
            prior_t = self.prior(h[-1])
            prior_mean_t = self.prior_mean(prior_t) # [batch, 32]
            prior_std_t = self.prior_std(prior_t) #[batch,32]

            # sampling and reparameterization
            z_t = self._reparameterized_sample(enc_mean_t, enc_std_t, device=device)
            phi_z_t = self.phi_z(z_t) # [batch, 192]

            # decoder 
            dec_t = self.dec(torch.cat([phi_z_t, h[-1]], 1))
            dec_mean_t = self.dec_mean(dec_t)
            dec_std_t = self.dec_std(dec_t) # [1, 128]

            # RNN
            rnn_input_t = torch.cat([phi_x_t, phi_z_t], 1).unsqueeze(0)  # [1, batch, 384]
            rnn_input_t = self.rnn_linear(rnn_input_t)
            output_t, h = self.rnn(rnn_input_t, h)  # GRU([1, batch, 192], [4, batch, 192]) = [1,30,192]. [4,30,192]
            output_seq.append(output_t)

            # computing losses
            kld_loss += self._kld_gauss(enc_mean_t, enc_std_t, prior_mean_t, prior_std_t)
            nll_loss += self._nll_gauss(dec_mean_t, dec_std_t, x[:,t,:])

        output_seq = torch.cat(output_seq, dim=0)
        # 128 -> 156 
        output_seq = output_seq.permute(1,0,2)

        kld_loss = kld_loss / bs
        nll_loss = nll_loss / bs


        return output_seq,kld_loss,nll_loss
