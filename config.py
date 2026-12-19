from dataclasses import dataclass

@dataclass
class dsConfig:
    dim: int = 512
    expert_dim: int = 256
    n_experts: int = 8
    top_k: int = 2
    route_scale: float = 1.0
    bias_step: float = 0.001
    
