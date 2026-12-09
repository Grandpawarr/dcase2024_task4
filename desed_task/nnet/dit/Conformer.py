import torch
import torch.nn as nn
from torchaudio.models import Conformer

class ConformerEncoder(nn.Module):
    def __init__(
        self, 
        input_dim=128,
        output_dim=384,
        num_layers=3,
        num_heads=8,
    ):
        super().__init__()
        
        # 輸入投影到目標維度
        self.input_proj = nn.Linear(input_dim, output_dim)
        
        # torchaudio Conformer
        self.conformer = Conformer(
            input_dim=output_dim,
            num_heads=num_heads,
            ffn_dim=256,
            num_layers=num_layers,
            depthwise_conv_kernel_size=7,
            use_group_norm=False,  # 使用 BatchNorm
            convolution_first=False  # 標準順序: FFN → Attention → Conv → FFN
        )
    
    
    def forward(self, x, lengths=None):
        """
        Args:
            x: [batch, time, input_dim] = [batch, 156, 128]
            lengths: [batch] 可選，每個序列的實際長度
        Returns:
            [batch, time, output_dim] = [batch, 156, 384]
        """
        batch_size, seq_len, _ = x.shape
        
        x = self.input_proj(x)  # [batch, 156, 384]
        
        # 2. Conformer 需要 [batch, time, dim] 格式 
        # 如果有長度信息，可以傳入
        if lengths is None:
            lengths = torch.full((batch_size,), seq_len, device=x.device)
        
        x, lengths = self.conformer(x, lengths)
        
        return x