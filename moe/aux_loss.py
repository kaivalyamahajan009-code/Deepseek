import torch


def sequence_balance_loss(scores,ids):
    B, T, E = scores.shape
    K = ids.shape[-1]
    scores = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    # Step 1: Normalize scores across all experts
    aff = scores.sum(dim=1)/T # Pi
    # Calculate average affinity per expert

    # Calculate expert utilization
     
    counts = torch.zeros(B, E  , device=ids.device)

    for i in range(E):
        counts[:,i] = (ids == i).sum(dim=(1,2))

    
    frac = counts/ (K * T)
    # Step 5: Multiply utilization and average affinity
    loss = aff*frac
    # Step 6: Sum over experts and average over batch
    loss = loss.sum(dim=1).mean()
    return loss
