import torch
import torch.nn as nn

class SLMFeedForwardNetwork(nn.Module):
    def __init__(self,in_dim):
        super().__init__()
        self.in_dim = in_dim
        self.layers = nn.Sequential(
            nn.Linear(in_dim,4*in_dim),
            nn.GELU(),
            nn.Linear(4*in_dim,in_dim)
        )

    def forward(self,x):
        output = self.layers(x)
        return output