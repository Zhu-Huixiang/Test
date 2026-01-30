"""
击球点检测与损失函数模块

职责：
  1. 从绝对轨迹检测击球点（向下穿越 z=1.5m）
  2. 计算击球点损失 L_hit
  
规格书定义：
  - 击球平面：z_hit = 1.5 米
  - 穿越条件（检测指标 i）：
    (z_i - z_hit > 0) AND (z_{i+1} - z_hit < 0) AND (z_{i+1} - z_i < 0)
  - 击球点为最早满足条件的离散点 p_i（不插值）
  - L_hit = ||x̂_hit - x_hit||_2^2（若两者都检测到）
  - 否则 L_hit = 0
"""

import torch
import numpy as np
from typing import Tuple, Optional


class HitpointDetector:
    """击球点检测器。
    
    在绝对位置轨迹中检测击球点。
    """
    
    HIT_PLANE_Z = 1.5  # 击球平面高度（米）
    
    @staticmethod
    def detect_hit_in_trajectory(p: np.ndarray,
                                  hit_z: float = HIT_PLANE_Z) -> Optional[int]:
        """
        在单条轨迹中检测击球点。
        
        参数：
          p: 绝对位置序列，shape=(T, 3)，单位米
          hit_z: 击球平面高度（默认 1.5m）
        
        返回：
          hit_index: 击球点索引（离散点），如果未检测到返回 None
        
        规格书约束：
          检测向下穿越：(z_i - z_hit > 0) AND (z_{i+1} - z_hit < 0) AND (z_{i+1} - z_i < 0)
        """
        T = len(p)
        
        for i in range(T - 1):
            z_i = p[i, 2]
            z_next = p[i + 1, 2]
            
            # 检测穿越条件
            above_plane = (z_i - hit_z) > 0
            below_plane = (z_next - hit_z) < 0
            moving_down = (z_next - z_i) < 0
            
            if above_plane and below_plane and moving_down:
                # 找到第一个穿越点，返回离散点 p_i
                return i
        
        return None
    
    @staticmethod
    def detect_hit_in_batch_trajectories(
            batch_p: np.ndarray,
            batch_indices: list,
            hit_z: float = HIT_PLANE_Z) -> list:
        """
        批量检测多条轨迹的击球点。
        
        参数：
          batch_p: 轨迹列表
          batch_indices: 对应的起始索引 s（用于记录）
          hit_z: 击球平面高度
        
        返回：
          hit_results: 列表，每个元素为 (hit_index, s_value) 或 (None, s_value)
        """
        results = []
        
        for p, s in zip(batch_p, batch_indices):
            hit_idx = HitpointDetector.detect_hit_in_trajectory(p, hit_z)
            results.append((hit_idx, s))
        
        return results


class HitpointLoss(torch.nn.Module):
    """击球点损失函数。
    
    L_hit = ||x̂_hit - x_hit||_2^2
    
    其中 x_hit 和 x̂_hit 为击球点的绝对位置。
    如果 GT 或预测中任一方未检测到击球点，则 L_hit = 0。
    """
    
    def __init__(self, seq_len: int = 20, hit_plane_z: float = 1.5):
        """
        初始化击球点损失函数。
        
        参数：
          seq_len: 序列长度（固定为 20）
          hit_plane_z: 击球平面高度（固定为 1.5m）
        """
        super().__init__()
        self.seq_len = seq_len
        self.hit_plane_z = hit_plane_z
    
    def forward(self, p_gt: torch.Tensor, p_pred: torch.Tensor) -> torch.Tensor:
        """
        计算击球点损失（批处理）。
        
        参数：
          p_gt: 真实绝对位置，shape=(batch_size, 21, 3)
               （从锚点 p_s 开始的 21 个点，对应增量序列的 21 个累加点）
          p_pred: 预测绝对位置，shape=(batch_size, 21, 3)
               （同样是 21 个点）
        
        返回：
          loss: 批次的平均击球点损失，shape=()
        
        说明：
          由于输入是已经还原的绝对位置（21 个点），可以直接在这些点上
          检测击球。检测规则：寻找穿越 z=1.5m 平面的位置。
        """
        batch_size = p_gt.shape[0]
        losses = []
        
        for b in range(batch_size):
            p_gt_b = p_gt[b].detach().cpu().numpy()  # (21, 3)
            p_pred_b = p_pred[b].detach().cpu().numpy()  # (21, 3)
            
            # 检测击球点
            hit_idx_gt = HitpointDetector.detect_hit_in_trajectory(
                p_gt_b, self.hit_plane_z
            )
            hit_idx_pred = HitpointDetector.detect_hit_in_trajectory(
                p_pred_b, self.hit_plane_z
            )
            
            # 计算损失
            if hit_idx_gt is not None and hit_idx_pred is not None:
                # 两个都检测到，计算欧式距离平方
                x_gt = p_gt_b[hit_idx_gt]  # (3,)
                x_pred = p_pred_b[hit_idx_pred]  # (3,)
                
                loss_b = torch.tensor(
                    np.sum((x_pred - x_gt) ** 2),
                    dtype=torch.float32,
                    device=p_gt.device
                )
            else:
                # 至少一个未检测到，损失为 0
                loss_b = torch.tensor(0.0, device=p_gt.device)
            
            losses.append(loss_b)
        
        # 批次平均
        if losses:
            total_loss = torch.stack(losses).mean()
        else:
            total_loss = torch.tensor(0.0, device=p_gt.device)
        
        return total_loss


class HitpointLossVectorized(torch.nn.Module):
    """击球点损失函数（矢量化版本，用于更高效的计算）。
    
    与 HitpointLoss 逻辑相同，但预处理批次数据以减少循环。
    """
    
    def __init__(self, seq_len: int = 20, hit_plane_z: float = 1.5):
        """初始化。"""
        super().__init__()
        self.seq_len = seq_len
        self.hit_plane_z = hit_plane_z
    
    def _detect_hits_batch(self, p_batch: np.ndarray) -> np.ndarray:
        """
        批量检测轨迹的击球索引。
        
        参数：
          p_batch: shape=(batch_size, 21, 3)
        
        返回：
          hit_indices: shape=(batch_size,)，值为击球点索引或 -1（未检测）
        """
        batch_size = p_batch.shape[0]
        hit_indices = np.full(batch_size, -1, dtype=np.int32)
        
        for b in range(batch_size):
            hit_idx = HitpointDetector.detect_hit_in_trajectory(
                p_batch[b], self.hit_plane_z
            )
            if hit_idx is not None:
                hit_indices[b] = hit_idx
        
        return hit_indices
    
    def forward(self, p_gt: torch.Tensor, p_pred: torch.Tensor) -> torch.Tensor:
        """计算击球点损失。"""
        p_gt_np = p_gt.detach().cpu().numpy()
        p_pred_np = p_pred.detach().cpu().numpy()
        
        # 检测击球点
        hit_indices_gt = self._detect_hits_batch(p_gt_np)
        hit_indices_pred = self._detect_hits_batch(p_pred_np)
        
        # 计算损失
        valid_hits = (hit_indices_gt >= 0) & (hit_indices_pred >= 0)
        
        if np.any(valid_hits):
            losses = []
            for b in np.where(valid_hits)[0]:
                i_gt = hit_indices_gt[b]
                i_pred = hit_indices_pred[b]
                
                x_gt = p_gt_np[b, i_gt]
                x_pred = p_pred_np[b, i_pred]
                
                loss_b = np.sum((x_pred - x_gt) ** 2)
                losses.append(loss_b)
            
            total_loss = np.mean(losses)
        else:
            total_loss = 0.0
        
        return torch.tensor(total_loss, dtype=p_gt.dtype, device=p_gt.device)

class SoftHitpointLoss(torch.nn.Module):
    """
    可导的击球点损失（训练用近似版）

    思路：
      - 对每个时刻 i（0..T-2），计算一个“击球发生在 i”的软权重 w_i
      - w_i 同时鼓励：
          1) z_i 靠近 hit_plane_z（接近击球平面）
          2) 运动向下（z_{i+1} - z_i < 0）
      - 用 softmax(w_i) 得到分布 alpha_i
      - 软击球点位置 = Σ alpha_i * p_i
      - L_hit = ||x̂_hit_soft - x_hit_soft||_2^2

    这是可导的，能对 p_pred 反传梯度。
    """

    def __init__(self, hit_plane_z: float = 1.5, alpha: float = 30.0, beta: float = 10.0):
        """
        参数：
          hit_plane_z: 击球平面高度（规格书固定 1.5）
          alpha: 平面吸引强度（越大越“接近离散选择”）
          beta: 向下运动强度（越大越偏好向下）
        """
        super().__init__()
        self.hit_plane_z = hit_plane_z
        self.alpha = alpha
        self.beta = beta

    def forward(self, p_gt: torch.Tensor, p_pred: torch.Tensor) -> torch.Tensor:
        """
        参数：
          p_gt:  (B, 21, 3)
          p_pred:(B, 21, 3)
        返回：
          标量 loss
        """
        # 取 0..19 的点做“击球点候选”（因为用到了 i+1）
        p_gt_i = p_gt[:, :-1, :]      # (B, 20, 3)
        p_pr_i = p_pred[:, :-1, :]    # (B, 20, 3)

        z_gt_i = p_gt[:, :-1, 2]      # (B, 20)
        z_pr_i = p_pred[:, :-1, 2]    # (B, 20)

        dz_gt = p_gt[:, 1:, 2] - p_gt[:, :-1, 2]   # (B, 20)
        dz_pr = p_pred[:, 1:, 2] - p_pred[:, :-1, 2] # (B, 20)

        # 1) 越接近平面，分数越高（负的距离）
        score_plane_gt = -self.alpha * torch.abs(z_gt_i - self.hit_plane_z)  # (B,20)
        score_plane_pr = -self.alpha * torch.abs(z_pr_i - self.hit_plane_z)

        # 2) 越向下（dz越负），分数越高：用 relu(-dz)
        score_down_gt = self.beta * torch.relu(-dz_gt)  # (B,20)
        score_down_pr = self.beta * torch.relu(-dz_pr)

        score_gt = score_plane_gt + score_down_gt
        score_pr = score_plane_pr + score_down_pr

        # softmax 得到“击球发生在 i”的概率分布
        w_gt = torch.softmax(score_gt, dim=1)  # (B,20)
        w_pr = torch.softmax(score_pr, dim=1)  # (B,20)

        # 软击球点 = Σ w_i * p_i
        x_gt = torch.sum(w_gt.unsqueeze(-1) * p_gt_i, dim=1)  # (B,3)
        x_pr = torch.sum(w_pr.unsqueeze(-1) * p_pr_i, dim=1)  # (B,3)

        # 欧氏距离平方（batch mean）
        loss = torch.mean(torch.sum((x_pr - x_gt) ** 2, dim=1))
        return loss

if __name__ == "__main__":
    import torch
    
    # 测试击球点检测
    p = np.array([
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 1.8],
        [0.0, 0.0, 1.6],
        [0.0, 0.0, 1.4],  # 穿越 z=1.5m
        [0.0, 0.0, 1.2],
        [0.0, 0.0, 1.0],
    ])
    
    hit_idx = HitpointDetector.detect_hit_in_trajectory(p)
    print(f"检测到的击球点索引：{hit_idx}")
    print(f"击球点坐标：{p[hit_idx] if hit_idx is not None else 'None'}")
    
    # 测试损失函数
    loss_fn = HitpointLoss()
    
    # 创建批处理数据
    p_gt = torch.randn(4, 21, 3)
    p_pred = torch.randn(4, 21, 3)
    
    # 确保有穿越（调整 z 值）
    for b in range(4):
        p_gt[b, :10, 2] = torch.linspace(2.0, 1.4, 10)
        p_gt[b, 10:, 2] = torch.linspace(1.2, 0.5, 11)
        p_pred[b, :10, 2] = torch.linspace(2.0, 1.4, 10)
        p_pred[b, 10:, 2] = torch.linspace(1.2, 0.5, 11)
    
    loss = loss_fn(p_gt, p_pred)
    print(f"\n击球点损失：{loss.item():.6f}")
