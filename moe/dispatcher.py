import torch
import torch.nn as nn

class TokenDispatcher(nn.Module):

    def __init__(self):
        super().__init__()

    def dispatch(self, x, expert_ids, expert_id):
        # expert_ids - a tensor containing the selected expert indices for every token.
        # expert_id - a single integer identifying the expert currently being processed.
        token_idx, slot_idx = torch.where(expert_ids == expert_id)
        expert_ip = x[token_idx]
        return expert_ip, token_idx, slot_idx
    


    def combine(self, output, expert_output, weights, token_idx, slot_idx):
               
        w = weights[token_idx, slot_idx].unsqueeze(-1) # topk -> all epx
        output.index_add_(0, token_idx, (expert_output * w).to(output.dtype))# perfomr the addition along the token dim 
 
        return output

    def forward(self, x, weights, expert_ids, experts):

        output = torch.zeros_like(x)
        for expert_id, expert in enumerate(experts):

            # Dispatch
            expert_input, token_idx, slot_idx = self.dispatch(x, expert_ids, expert_id)

            if token_idx.numel() == 0:
                continue
            # Expert execution
            expert_output = expert(expert_input)
            # Combine
            output = self.combine(output, expert_output,weights, token_idx, slot_idx)
        return output
