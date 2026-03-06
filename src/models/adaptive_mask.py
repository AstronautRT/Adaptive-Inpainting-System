from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskSelectionMLP(nn.Module):
    """
    对应论文第三章 MSM：输入全局特征 V_img，输出 (alpha, beta, rho)
    """
    def __init__(self, in_dim: int = 768, hidden_dim: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 3)
        self.act = nn.GELU()

    def forward(self, v: torch.Tensor, rho_min: float, rho_max: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        v: (B,D)
        returns alpha,beta,rho each (B,1)
        """
        x = self.act(self.ln1(self.fc1(v)))
        x = self.act(self.ln2(self.fc2(x)))
        out = torch.sigmoid(self.fc_out(x))  # (B,3) in (0,1)
        alpha_p, beta_p, t = out[:, 0:1], out[:, 1:2], out[:, 2:3]
        denom = alpha_p + beta_p + 1e-6
        alpha = alpha_p / denom
        beta = beta_p / denom
        rho = rho_min + (rho_max - rho_min) * t
        return alpha, beta, rho

def _logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = torch.clamp(p, eps, 1 - eps)
    return torch.log(p) - torch.log(1 - p)

class AdaptiveSampler(nn.Module):
    """
    对应论文第三章 ASM：融合 H_sem/H_att -> S -> Binary-Concrete 采样 soft mask
    """
    def __init__(self, tau: float = 0.3):
        super().__init__()
        self.tau = tau

    def forward(
        self,
        hsem: torch.Tensor,     # (B,N)
        hatt: torch.Tensor,     # (B,N)
        alpha: torch.Tensor,    # (B,1)
        beta: torch.Tensor,     # (B,1)
        rho: torch.Tensor,      # (B,1)
        gumbel_tau: float = 1.0,
        hard_topk: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          S: (B,N) score in (0,1)
          m_soft: (B,N) in (0,1)
          m_hard: (B,N) {0,1} (Top-K on S if hard_topk else threshold on m_soft)
        """
        # S_i = sigmoid((alpha*Hsem + beta*Hatt)/tau)
        S = torch.sigmoid((alpha * hsem + beta * hatt) / max(self.tau, 1e-6))  # (B,N)

        # Binary-Concrete: m = sigmoid((logit(S)+g)/lambda)
        u = torch.rand_like(S)
        g = torch.log(u + 1e-6) - torch.log(1 - u + 1e-6)
        m_soft = torch.sigmoid((_logit(S) + g) / max(gumbel_tau, 1e-6))

        if hard_topk:
            B, N = S.shape
            k = torch.clamp((rho * N).long(), 1, N-1)  # (B,1)
            m_hard = torch.zeros_like(S)
            for b in range(B):
                kk = int(k[b].item())
                _, idx = torch.topk(S[b], kk, largest=True)
                m_hard[b, idx] = 1.0
        else:
            m_hard = (m_soft > 0.5).float()

        return S, m_soft, m_hard

def ratio_penalty(m_soft: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """
    可微约束：让 soft mask 的平均值接近目标 rho。
    """
    # m_soft.mean over patches -> (B,1)
    m_mean = m_soft.mean(dim=1, keepdim=True)
    return ((m_mean - rho) ** 2).mean()
