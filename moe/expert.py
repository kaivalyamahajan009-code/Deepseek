import torch
import torch.nn as nn
from .activations import sigmoid

class Expert(nn.Module):

    def __init__(self, cfg):
         
        super().__init__()#runs the parent's constructor on the child object
        # nn.param req grad by default 
        self.gate_proj = nn.Parameter(
            torch.randn(cfg.expert_dim, cfg.dim) )
        self.up_proj = nn.Parameter(
            torch.randn(cfg.expert_dim, cfg.dim) )

        self.down_proj = nn.Parameter(
            torch.randn(cfg.dim, cfg.expert_dim) )


    @staticmethod
    def silu(x):
        return x * sigmoid(x)

    def forward(self, x):
        gate = x@self.gate_proj.T
        actv = self.silu(gate)

        hidden = x @ self.up_proj.T
        op = actv*hidden

        return op@self.down_proj.T 
