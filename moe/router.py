import torch
import torch.nn as nn
from .activations import sigmoid

class Router(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.top_k
        self.scale = cfg.route_scale
        self.u = cfg.bias_step
        self.weight = nn.Parameter(torch.randn(cfg.n_experts, cfg.dim) * 0.02)
        self.register_buffer("bias_int", torch.zeros(cfg.n_experts))


    def compute_scores(self, x):

        R = x @ self.weight.T
        scores = sigmoid(R.float())

        return scores # original scores


    def select_experts(self, scores):
        
        R = scores + self.bias_int
        return torch.topk(R, self.k, dim=-1).indices

    def compute_weights(self, scores, indices):

        weights = torch.gather(scores, dim=-1, index=indices)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
       

        return weights*self.scale #<-- scalable param


    def forward(self, x):
         
        scores = self.compute_scores(x)

        indices = self.select_experts(scores)

        weights = self.compute_weights(scores, indices)

        return weights, indices, scores

    @torch.no_grad()
    def update_bias(self, counts):
        avg_load = counts.float().mean()
        self.bias_int.add_(self.u * torch.sign(avg_load - counts))
