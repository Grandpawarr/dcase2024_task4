import torch
import torch.nn as nn
import torch.utils
import torch.utils.data
from .GLOW import Glow

class GRNN(nn.Module):
    def __init__(self, x_dim, h_dim, n_layers, dropout = 0, bias = False):
        super().__init__()
        
        self.x_dim = x_dim
        self.h_dim = h_dim # 192
        self.n_layers = n_layers
        
        # feature-extracting transformations
        self.enc = nn.Sequential(
            nn.Linear(x_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU())
        
        self.dec = nn.Sequential(
            
        )
        
        # input [bs, feature_size, sequence_length, channel]
        self.glow_model = Glow(
            in_channel = 1, 
            n_flow = 8,
            n_block = 1,
            affine = True, 
            conv_lu = True
        )   
        
        self.rnn_linear = nn.Linear(384, 192)
        self.rnn = nn.GRU(
            h_dim,
            h_dim,
            bidirectional=True,
            dropout=dropout,
            batch_first=False,
            num_layers=n_layers,
        )
        

    def decoder(self, z, device):
        bs, _, _, _ = z.size()
        z = z.view(bs, 4 * 8 * 12 ) # [bs, 384]
        
        z_linear = nn.Linear(384, self.h_dim).to(device)
        z = z_linear(z)
        
        return z
        
    def forward(self, x):
        #x [bs, frames, features] = [bs, 156, 128]
        device = x.device
        # Get bs, frames, features
        bs, frames, features = x.size()

        # Initial loss, output, and rnn_hidden
        log_p_sum, logdet_sum = 0, 0
        # rnn_hidden = [n_layrs, bs, h_dim] 
        rnn_hidden = torch.zeros(self.n_layers * 2, bs, self.h_dim, device=device) 
        output_seq = []
        
        for t in range(frames):
            x_in = x[:,t,:] # [batch, features] = [batchs, 128]
            x_enc = self.enc(x_in) # [bs, features] = [bs, 192]
                  
            # Glow
            glow_x  = torch.cat([x_enc, rnn_hidden[-1]], 1 )
            glow_x = glow_x.view(bs, 1, 16, 24)  # [batch, features]: (30, 1, 16, 24)
            logdet, log_p, z = self.glow_model(glow_x)
            z_out = z[0]
            z_out = self.decoder(z_out,device = device)
            
            # RNN
            rnn_x = torch.cat([x_enc, z_out],1).unsqueeze(0) # [1, batch, 384]
            rnn_x = self.rnn_linear(rnn_x)
            rnn_out, rnn_hidden = self.rnn(rnn_x, rnn_hidden)
            
            # Get output and loss
            output_seq.append(rnn_out)
            log_p_sum += log_p
            logdet_sum += logdet
    
        output_seq = torch.cat(output_seq, dim=0)
        output_seq = output_seq.permute(1,0,2)
        total_loss = log_p_sum + logdet_sum
        
        return output_seq, total_loss
