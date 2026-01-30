"""
总损失函数组合模块（动态长度 + hit GT-gating版）

职责：
  1) 组合损失：L_total = λ_Δ L_Δ + λ_hit L_hit + λ_energy L_energy
  2) 支持任意预测长度 H（不写死 20/21）
  3) hit loss 使用方案B（推荐）：
       - 先用 GT 判断该窗口是否存在 hit（向下穿越 hit_plane_z）
       - 若 GT 无 hit：该样本 L_hit = 0
       - 若 GT 有 hit：使用 SoftHitpointLoss 的“软击球点”思想计算可导损失

说明：
  - L_Δ：在标准化空间计算的 MSE（delta_mse.py 本身已支持任意长度）
  - L_energy：对 p_pred_abs 的能量上升惩罚（energy.py 用 diff，天然支持任意 T）
  - reconstruct_abs_position_from_delta：由 delta 长度 H 推导输出 H+1 个点
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.losses.delta_mse import DeltaMSELoss, DeltaMSELossDetailed
from src.losses.energy import EnergyRegularizer


def reconstruct_abs_position_from_delta(p_anchor: torch.Tensor, delta_p: torch.Tensor) -> torch.Tensor:
    """
    从锚点和增量还原绝对位置（动态长度）。

    参数：
      p_anchor: (B,3)
      delta_p:  (B,H,3)

    返回：
      p_abs: (B,H+1,3)
        p_abs[:,0] = p_anchor
        p_abs[:,k+1] = p_abs[:,k] + delta_p[:,k]
    """
    if p_anchor.dim() != 2 or p_anchor.size(-1) != 3:
        raise ValueError(f"p_anchor must be (B,3), got {tuple(p_anchor.shape)}")
    if delta_p.dim() != 3 or delta_p.size(-1) != 3:
        raise ValueError(f"delta_p must be (B,H,3), got {tuple(delta_p.shape)}")

    B = p_anchor.shape[0]
    H = delta_p.shape[1]

    p_abs = torch.zeros(B, H + 1, 3, device=p_anchor.device, dtype=p_anchor.dtype)
    p_abs[:, 0, :] = p_anchor
    # cumulative sum for positions 1..H
    p_abs[:, 1:, :] = p_anchor.unsqueeze(1) + torch.cumsum(delta_p, dim=1)
    return p_abs


class TotalLoss(nn.Module):
    """
    总损失（动态长度）。

    输入约定：
      pred_delta_p_norm: (B,H,3)
      true_delta_p_norm: (B,H,3)
      p_pred_abs:        (B,H+1,3)
      p_true_abs:        (B,H+1,3)
    """

    def __init__(
        self,
        use_detailed: bool = False,
        lambda_delta: float = 1.0,
        lambda_hit: float = 20.0,
        lambda_energy: float = 0.1,
        hit_plane_z: float = 1.5,
        hit_alpha: float = 30.0,
        hit_beta: float = 10.0,
        dt: float = 1.0 / 120.0,
        g: float = 9.81,
        energy_epsilon: float = 0.0,
    ):
        super().__init__()
        self.use_detailed = use_detailed

        self.lambda_delta = float(lambda_delta)
        self.lambda_hit = float(lambda_hit)
        self.lambda_energy = float(lambda_energy)

        self.hit_plane_z = float(hit_plane_z)
        self.hit_alpha = float(hit_alpha)
        self.hit_beta = float(hit_beta)

        self.delta_loss = DeltaMSELoss()
        self.delta_loss_detailed = DeltaMSELossDetailed()

        self.energy_loss = EnergyRegularizer(dt=dt, g=g, epsilon=energy_epsilon)

    @staticmethod
    def _gt_has_hit(p_true_abs: torch.Tensor, hit_plane_z: float) -> torch.Tensor:
        """
        用 GT 绝对轨迹判断窗口内是否存在 hit（向下穿越）。

        规格书条件（离散）：
          (z_i - z_hit > 0) AND (z_{i+1} - z_hit < 0) AND (z_{i+1} - z_i < 0)

        输入：
          p_true_abs: (B,T,3), T=H+1

        返回：
          has_hit: (B,) bool
        """
        z = p_true_abs[..., 2]  # (B,T)
        z_i = z[:, :-1]
        z_n = z[:, 1:]
        above = (z_i - hit_plane_z) > 0
        below = (z_n - hit_plane_z) < 0
        moving_down = (z_n - z_i) < 0
        hit_any = (above & below & moving_down).any(dim=1)
        return hit_any

    def _soft_hitpoint_xy_loss_per_sample(self, p_true_abs: torch.Tensor, p_pred_abs: torch.Tensor) -> torch.Tensor:
        """
        计算 SoftHitpointLoss 的 per-sample 版本（可导，返回 (B,)）。
        思路与 hitpoint.py 的 SoftHitpointLoss 相同，但这里返回每个样本的 loss，便于 GT-gating。
        """
        # 候选点 i=0..T-2，因为要用到 i+1
        p_gt_i = p_true_abs[:, :-1, :]   # (B,T-1,3)
        p_pr_i = p_pred_abs[:, :-1, :]   # (B,T-1,3)

        z_gt_i = p_true_abs[:, :-1, 2]   # (B,T-1)
        z_pr_i = p_pred_abs[:, :-1, 2]   # (B,T-1)

        dz_gt = p_true_abs[:, 1:, 2] - p_true_abs[:, :-1, 2]  # (B,T-1)
        dz_pr = p_pred_abs[:, 1:, 2] - p_pred_abs[:, :-1, 2]  # (B,T-1)

        score_plane_gt = -self.hit_alpha * torch.abs(z_gt_i - self.hit_plane_z)
        score_plane_pr = -self.hit_alpha * torch.abs(z_pr_i - self.hit_plane_z)

        score_down_gt = self.hit_beta * torch.relu(-dz_gt)
        score_down_pr = self.hit_beta * torch.relu(-dz_pr)

        score_gt = score_plane_gt + score_down_gt
        score_pr = score_plane_pr + score_down_pr

        w_gt = torch.softmax(score_gt, dim=1)  # (B,T-1)
        w_pr = torch.softmax(score_pr, dim=1)

        x_gt = torch.sum(w_gt.unsqueeze(-1) * p_gt_i, dim=1)  # (B,3)
        x_pr = torch.sum(w_pr.unsqueeze(-1) * p_pr_i, dim=1)  # (B,3)

        # per-sample squared distance
        loss_per = torch.sum((x_pr - x_gt) ** 2, dim=1)       # (B,)
        return loss_per

    def forward(
        self,
        pred_delta_p_norm: torch.Tensor,
        true_delta_p_norm: torch.Tensor,
        p_pred_abs: torch.Tensor,
        p_true_abs: torch.Tensor,
    ) -> torch.Tensor:
        # shape checks（避免隐蔽错位）
        if pred_delta_p_norm.shape != true_delta_p_norm.shape:
            raise ValueError(
                f"pred_delta_p_norm and true_delta_p_norm must have same shape, "
                f"got {tuple(pred_delta_p_norm.shape)} vs {tuple(true_delta_p_norm.shape)}"
            )
        if p_pred_abs.shape != p_true_abs.shape:
            raise ValueError(
                f"p_pred_abs and p_true_abs must have same shape, "
                f"got {tuple(p_pred_abs.shape)} vs {tuple(p_true_abs.shape)}"
            )
        if p_pred_abs.size(1) != pred_delta_p_norm.size(1) + 1:
            raise ValueError(
                "abs length must be H+1. "
                f"got p_pred_abs T={p_pred_abs.size(1)} but pred_delta H={pred_delta_p_norm.size(1)}"
            )

        # L_delta（标准化空间）
        L_delta = self.delta_loss(pred_delta_p_norm, true_delta_p_norm)

        # L_hit（GT-gating + soft hitpoint）
        if self.lambda_hit != 0.0:
            has_hit = self._gt_has_hit(p_true_abs, self.hit_plane_z)  # (B,)
            if torch.any(has_hit):
                loss_per = self._soft_hitpoint_xy_loss_per_sample(p_true_abs, p_pred_abs)  # (B,)
                gate = has_hit.to(dtype=loss_per.dtype)
                # 只对有 hit 的样本取平均；无 hit 的样本贡献为 0
                denom = torch.clamp(gate.sum(), min=1.0)
                L_hit = (loss_per * gate).sum() / denom
            else:
                L_hit = torch.zeros((), device=p_true_abs.device, dtype=p_true_abs.dtype)
        else:
            L_hit = torch.zeros((), device=p_true_abs.device, dtype=p_true_abs.dtype)

        # L_energy（对 p_pred_abs）
        L_energy = self.energy_loss(p_pred_abs) if self.lambda_energy != 0.0 else torch.zeros(
            (), device=p_true_abs.device, dtype=p_true_abs.dtype
        )

        loss_total = (
            self.lambda_delta * L_delta
            + self.lambda_hit * L_hit
            + self.lambda_energy * L_energy
        )
        return loss_total

    def forward_detailed(
        self,
        pred_delta_p_norm: torch.Tensor,
        true_delta_p_norm: torch.Tensor,
        p_pred_abs: torch.Tensor,
        p_true_abs: torch.Tensor,
    ) -> Dict:
        L_delta_dict = self.delta_loss_detailed(pred_delta_p_norm, true_delta_p_norm)
        L_delta = L_delta_dict["total"]

        if self.lambda_hit != 0.0:
            has_hit = self._gt_has_hit(p_true_abs, self.hit_plane_z)
            if torch.any(has_hit):
                loss_per = self._soft_hitpoint_xy_loss_per_sample(p_true_abs, p_pred_abs)
                gate = has_hit.to(dtype=loss_per.dtype)
                denom = torch.clamp(gate.sum(), min=1.0)
                L_hit = (loss_per * gate).sum() / denom
            else:
                L_hit = torch.zeros((), device=p_true_abs.device, dtype=p_true_abs.dtype)
        else:
            L_hit = torch.zeros((), device=p_true_abs.device, dtype=p_true_abs.dtype)

        L_energy_dict = self.energy_loss.forward_detailed(p_pred_abs)
        L_energy = L_energy_dict["loss"]

        loss_total = (
            self.lambda_delta * L_delta
            + self.lambda_hit * L_hit
            + self.lambda_energy * L_energy
        )

        return {
            "total": loss_total,
            "delta": {"loss": L_delta, "detailed": L_delta_dict},
            "hit": {
                "loss": L_hit,
                "gt_has_hit_frac": float(has_hit.float().mean().item()) if "has_hit" in locals() else 0.0,
            },
            "energy": {"loss": L_energy, "detailed": L_energy_dict},
            "weights": {
                "lambda_delta": self.lambda_delta,
                "lambda_hit": self.lambda_hit,
                "lambda_energy": self.lambda_energy,
            },
        }

    def get_loss_weights(self) -> Dict[str, float]:
        return {
            "lambda_delta": self.lambda_delta,
            "lambda_hit": self.lambda_hit,
            "lambda_energy": self.lambda_energy,
        }
