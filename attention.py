import torch
import torch.nn as nn
from config import dsConfig


def projection_weight(in_dim, out_dim):
    # Store one row per output feature, as in Expert. Use x @ W.T.
    bound = in_dim ** -0.5
    return nn.Parameter(torch.empty(out_dim, in_dim).uniform_(-bound, bound))


def rms_norm(x, weight, eps=1e-6):
    # Normalize each token independently over its final dimension.
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    rms = torch.sqrt((values * values).mean(dim=-1, keepdim=True) + eps)
    return (values / rms * weight).to(x.dtype)


class decoupledRoPE(nn.Module):
    def __init__(self, dsConfig: dsConfig):
        super().__init__()
        dim = dsConfig.dim
        self.n_heads = getattr(dsConfig, "n_heads", 8)
        self.d = getattr(dsConfig, "qk_nope_head_dim", dim // self.n_heads)
        self.d_hr = getattr(dsConfig, "qk_rope_head_dim", max(2, 2 * (self.d // 4)))
        self.v_dim = getattr(dsConfig, "v_head_dim", self.d)
        self.base = getattr(dsConfig, "rope_theta", 10000.0)
        dc = getattr(dsConfig, "kv_lora_rank", max(1, dim // 8))
        dc_dash = getattr(dsConfig, "q_lora_rank", max(1, dim // 4))
        if min(self.d, self.d_hr, self.v_dim, dc, dc_dash) <= 0 or self.d_hr % 2:
            raise ValueError("MLA dimensions must be positive and the RoPE dimension even")

        # Compress keys and values together, then expand per head.
        self.W_dkv = projection_weight(dim, dc)
        self.kv_norm = nn.Parameter(torch.ones(dc))
        self.W_uk = projection_weight(dc, self.n_heads * self.d)
        self.W_uv = projection_weight(dc, self.n_heads * self.v_dim)

        self.W_dq = projection_weight(dim, dc_dash)
        self.q_norm = nn.Parameter(torch.ones(dc_dash))
        self.W_uq = projection_weight(dc_dash, self.n_heads * self.d)

        # One rotary key shared across heads, one rotary query per head
        self.W_kr = projection_weight(dim, self.d_hr)
        self.W_qr = projection_weight(dc_dash, self.n_heads * self.d_hr)
        self.W_o = projection_weight(self.n_heads * self.v_dim, dim)

    @staticmethod
    def RoPE(Mat, start_pos=0, base=10000.0):
        # Mat is [batch, heads, rotary dimension, sequence].
        B, H, D, S = Mat.shape
        freq = torch.arange(0, D, 2, device=Mat.device, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (freq / D))
        position = torch.arange(start_pos, start_pos + S, device=Mat.device,
                                dtype=torch.float32)
        angles = torch.outer(inv_freq, position)
        sin, cos = angles.sin(), angles.cos()

        x_even = Mat[:, :, 0::2, :]
        x_odd = Mat[:, :, 1::2, :]
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos
        output = torch.stack((rotated_even, rotated_odd), dim=3).flatten(2, 3)
        return output.to(Mat.dtype)

    def forward(self, X, start_pos=0):
        B, S, _ = X.shape
        H = self.n_heads

        # Content projections [B, H, S, head_dim].
        L_kv = X @ self.W_dkv.T
        L_kv = rms_norm(L_kv, self.kv_norm)
        K_c = (L_kv @ self.W_uk.T).view(B, S, H, self.d).transpose(1, 2)# .view => interpretatrion across the heads
        V_c = (L_kv @ self.W_uv.T).view(B, S, H, self.v_dim).transpose(1, 2) # transpose is done to swap the token, head position so as to multiply across heads and not tokens ( per token)
        C_q = X @ self.W_dq.T # down proj #.T reverses all dimensions 
        C_q = rms_norm(C_q, self.q_norm)
        Q_c = (C_q @ self.W_uq.T).view(B, S, H, self.d).transpose(1, 2) # up proj

        # Rotate feature pairs then restore sequence before features.
        k_r = (X @ self.W_kr.T).transpose(1, 2).unsqueeze(1) 
        q_r = (C_q @ self.W_qr.T).view(B, S, H, self.d_hr).permute(0, 2, 3, 1) # original : [B,S,H,d_hr] changed : [B,H,dh_r,S]
        K_r = self.RoPE(k_r, start_pos, self.base).transpose(-2, -1) # transp to get in oruiginal format
        Q_r = self.RoPE(q_r, start_pos, self.base).transpose(-2, -1)

        Q = torch.cat((Q_c, Q_r), dim=-1)
        K = torch.cat((K_c, K_r.expand(-1, H, -1, -1)), dim=-1) # k_r across all heads is same 
        # Each row scores one query against all keys [B, H, S, S].
        scores = (Q @ K.transpose(-2, -1)) / (self.d + self.d_hr) ** 0.5
        future = torch.ones(S, S, device=X.device, dtype=torch.bool).triu(1) # -> upper trinagle 
        scores = scores.masked_fill(future, float("-inf")) # would for loop work                                                                                                         -> comments for the primary author only

        # Stable softmax over keys. Masked entries become exp(-inf) = 0.
        weights = torch.softmax(scores,dim=-1,dtype=torch.float32)

        attens = weights.to(V_c.dtype) @ V_c
        merged = attens.transpose(1, 2).reshape(B, S, H * self.v_dim)
        return merged @ self.W_o.T



