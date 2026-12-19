# moe.py

import torch
import torch.nn as nn

from .router import Router
from .expert import Expert
from .dispatcher import TokenDispatcher
from .aux_loss import sequence_balance_loss


class MoE(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k

        # Router
        self.router = Router(cfg)

        # Shared expert
        self.shared_expert = Expert(cfg)

        # Routed experts
        self.experts = nn.ModuleList([Expert(cfg) for _ in range(self.n_experts)])

        # Token dispatcher
        self.dispatcher = TokenDispatcher()

    def forward(self, x):

        B, T, D = x.shape 

        # combine the batch dim
        x = x.reshape(-1, D) 

        # Routing
        weights, ids, scores = self.router(x)

        # Shared expert computation
        shared_output = self.shared_expert(x)
  
        # Routed expert computation
        routed_output = self.dispatcher(x,weights,ids,self.experts)

        # Combine expert outputs
        output = shared_output + routed_output

        # Restore original shape
        output = output.reshape(B, T, D)

        # Expert utilization counts
        counts = torch.bincount(
            ids.reshape(-1),
            minlength=self.n_experts
        )

        # Sequence-wise auxiliary loss
        aux_loss = x.new_zeros((), dtype=torch.float32)

        if self.training:
            scores = scores.reshape(B, T, self.n_experts)

            aux_ids = scores.topk(self.top_k, dim=-1).indices

            aux_loss = sequence_balance_loss(scores,aux_ids)

        return output, aux_loss, counts