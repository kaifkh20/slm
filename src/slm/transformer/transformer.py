import torch
import torch.nn as nn

from slm.attention.attention import SLMAttention
from slm.ffn.ffn import SLMFeedForwardNetwork


class SLMTransformer(nn.Module):
    def __init__(self,d_model=60,n_heads=4):
        super().__init__()
        self.attention = SLMAttention(in_dim=d_model,out_dim=d_model,n_heads=n_heads)
        self.ffn = SLMFeedForwardNetwork(in_dim=d_model)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

    def forward(self,x):
        x_layernorm1 = self.layer_norm1(x)
        x_attentioned = self.attention(x_layernorm1)
        x_residual = x_attentioned+x
        x_ffn = x_residual + self.ffn(self.layer_norm2(x_residual))

        return x_ffn