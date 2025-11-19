import torch
import torch.nn as nn
import numpy as np
import random
from scipy.linalg import hadamard
import torch.nn.functional as F
from torch.autograd import Variable
from math import comb
from torch.autograd import Function

class CSQ_Loss(nn.Module):
    def __init__(self, n_class, hash_bit, device='cpu', lamb=0.1):
        super().__init__()
        self.n_class = n_class
        self.hash_bit = hash_bit
        self.device = device
        self.lamb = lamb

        # single-label setting
        self.hash_targets = self.get_hash_targets(n_class, hash_bit).to(device)
        self.criterion = nn.BCELoss().to(device)

    def forward(self, u, y):
        """
        u: (B, hash_bit) logits
        y: (B,) integer labels (non one-hot)
        """
        u = torch.tanh(u)
        hash_center = self.hash_targets[y]  # (B, hash_bit)
        center_loss = self.criterion(0.5 * (u + 1), 0.5 * (hash_center + 1))  # binary cross-entropy loss
        q_loss = (u.abs() - 1).pow(2).mean()  # quantization penalty
        return center_loss + self.lamb * q_loss

    def get_hash_targets(self, n_class, hash_bit):
        # Hadamard center code generation
        # The Hadamard matrix size must be a power of two; hash_bit must be 2,4,8,16,32,64,128,...
        H_K = hadamard(hash_bit)
        H_2K = np.concatenate([H_K, -H_K], axis=0)
        hash_targets = torch.from_numpy(H_2K[:n_class]).float()
        # If the number of classes exceeds rows in H_2K (rare), pad additional rows
        if H_2K.shape[0] < n_class:
            hash_targets.resize_(n_class, hash_bit)
            for index in range(H_2K.shape[0], n_class):
                ones = torch.ones(hash_bit)
                sa = random.sample(list(range(hash_bit)), hash_bit // 2)
                ones[sa] = -1
                hash_targets[index] = ones
        return hash_targets


