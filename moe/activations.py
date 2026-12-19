import torch


def sigmoid(x):
    # Keep the exponent nonpositive so large negative inputs cannot overflow.
    positive = x >= 0
    z = torch.exp(torch.where(positive, -x, x))
    return torch.where(positive, 1 / (1 + z), z / (1 + z))
