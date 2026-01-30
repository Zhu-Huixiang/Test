"""
能量耗散正则化损失函数模块

职责：
  1. 从预测绝对位置计算机械能
  2. 实现能量上升惩罚正则项
  
规格书定义：
  固定常量：g = 9.81，Δt = 1/120，容忍 ε = 0
  
  速度：v_j = (p_{j+1} - p_j) / Δt
  机械能：E_j = 0.5 * ||v_j||_2^2 + g * z_j
  能量上升惩罚：L_energy = (1/19) * Σ max(0, E_{j+1} - E_j)^2，j=s..s+18
"""

import torch
import numpy as np


class EnergyRegularizer(torch.nn.Module):
    """能量耗散正则化项。
    
    物理约束：理想情况下，羽毛球运动应满足能量单调递减
    （忽略空气阻力等非保守力的影响）。
    
    通过惩罚能量上升的情况，鼓励网络学习符合物理规律的轨迹。
    """
    
    def __init__(self, dt: float = 1.0 / 120.0, g: float = 9.81, epsilon: float = 0.0):
        """
        初始化能量正则化器。
        
        参数：
          dt: 时间步长，Δt = 1/120 秒（固定）
          g: 重力加速度，9.81 m/s^2（固定）
          epsilon: 容忍值，用于数值稳定性（固定为 0）
        """
        super().__init__()
        self.dt = dt
        self.g = g
        self.epsilon = epsilon
    
    def compute_energy(self, p: torch.Tensor) -> torch.Tensor:
        """
        计算轨迹上每个点的机械能。
        
        参数：
          p: 绝对位置序列，shape=(batch_size, T, 3) 或 (T, 3)
             其中 T 为轨迹点数
        
        返回：
          E: 机械能，shape同输入去掉最后一维后
             （因为能量在 T-1 个时间间隔上定义）
        
        计算逻辑：
          v_j = (p_{j+1} - p_j) / Δt
          E_j = 0.5 * ||v_j||_2^2 + g * z_j
        """
        # 计算速度：v = Δp / Δt
        # p 的形状处理：支持 (batch_size, T, 3) 或 (T, 3)
        dp = torch.diff(p, dim=-2)  # (batch_size, T-1, 3) 或 (T-1, 3)
        v = dp / self.dt  # 速度向量
        
        # 计算速度的平方模
        v_norm_sq = torch.sum(v ** 2, dim=-1)  # (batch_size, T-1) 或 (T-1,)
        
        # 提取高度（z 坐标）
        z = p[..., 2]  # (batch_size, T) 或 (T,)
        
        # 机械能：E = 0.5 * v^2 + g * z
        # 注：这里为了对齐 v 和 z 的长度，取 z 的前 T-1 个点
        # （也可以取后 T-1 个点，效果类似）
        kinetic_energy = 0.5 * v_norm_sq  # (batch_size, T-1) 或 (T-1,)
        potential_energy = self.g * z[..., :-1]  # (batch_size, T-1) 或 (T-1,)
        E = kinetic_energy + potential_energy
        
        return E
    
    def forward(self, p_pred: torch.Tensor) -> torch.Tensor:
        """
        计算能量上升惩罚损失。
        
        参数：
          p_pred: 预测绝对位置，shape=(batch_size, 21, 3)
                 （对应预测窗口的 21 个点）
        
        返回：
          loss: 能量正则化损失，标量
        
        规格书约束：
          L_energy = (1/19) * Σ max(0, E_{j+1} - E_j)^2，j=s..s+18
          
          其中 j=s..s+18 对应 20 个时间间隔（因为有 21 个点）。
          但由于我们计算的 E 已经对应 20 个时间间隔（T-1 = 21-1 = 20），
          所以这里直接计算相邻能量的差值。
        """
        # 计算预测轨迹的能量
        E_pred = self.compute_energy(p_pred)  # (batch_size, 20)
        
        # 计算能量差：ΔE = E_{j+1} - E_j
        dE = torch.diff(E_pred, dim=-1)  # (batch_size, 19)
        
        # 能量上升惩罚：max(0, ΔE)
        energy_increase = torch.clamp(dE, min=0.0)  # (batch_size, 19)
        
        # 平方并求平均
        energy_loss = torch.mean(energy_increase ** 2)
        
        return energy_loss
    
    def forward_detailed(self, p_pred: torch.Tensor) -> dict:
        """
        详细计算能量正则化损失（返回中间结果用于分析）。
        
        参数：
          p_pred: 预测绝对位置，shape=(batch_size, 21, 3)
        
        返回：
          result_dict: 包含以下键的字典：
            'loss': 总损失
            'energy': 各点能量
            'dE': 能量差
            'energy_increase': 能量上升部分
            'num_increasing': 上升的时间间隔数
        """
        E_pred = self.compute_energy(p_pred)
        dE = torch.diff(E_pred, dim=-1)
        energy_increase = torch.clamp(dE, min=0.0)
        
        loss = torch.mean(energy_increase ** 2)
        
        return {
            'loss': loss,
            'energy': E_pred,
            'dE': dE,
            'energy_increase': energy_increase,
            'num_increasing': torch.sum(energy_increase > self.epsilon).item(),
        }


class EnergyRegularizerWithGT(torch.nn.Module):
    """能量正则化器（包含 GT 对比）。
    
    可以同时计算 GT 和预测的能量损失，用于比较和分析。
    """
    
    def __init__(self, dt: float = 1.0 / 120.0, g: float = 9.81):
        """初始化。"""
        super().__init__()
        self.dt = dt
        self.g = g
        self.regularizer = EnergyRegularizer(dt=dt, g=g)
    
    def forward(self, p_gt: torch.Tensor, p_pred: torch.Tensor) -> dict:
        """
        同时计算 GT 和预测的能量损失。
        
        参数：
          p_gt: 真实绝对位置
          p_pred: 预测绝对位置
        
        返回：
          result_dict: 包含 'gt_loss' 和 'pred_loss' 的字典
        """
        gt_result = self.regularizer.forward_detailed(p_gt)
        pred_result = self.regularizer.forward_detailed(p_pred)
        
        return {
            'gt_loss': gt_result['loss'],
            'pred_loss': pred_result['loss'],
            'gt_result': gt_result,
            'pred_result': pred_result,
        }


class EnergyConstraintValidator:
    """能量约束验证工具。
    
    用于验证轨迹是否满足能量单调递减的约束。
    """
    
    def __init__(self, dt: float = 1.0 / 120.0, g: float = 9.81, tolerance: float = 1e-3):
        """初始化。"""
        self.dt = dt
        self.g = g
        self.tolerance = tolerance
    
    @staticmethod
    def compute_energy_np(p: np.ndarray, dt: float = 1.0 / 120.0, g: float = 9.81) -> np.ndarray:
        """用 NumPy 计算能量（用于 NumPy 数组）。
        
        参数：
          p: shape=(T, 3)
        
        返回：
          E: shape=(T-1,)
        """
        dp = np.diff(p, axis=0)  # (T-1, 3)
        v = dp / dt
        v_norm_sq = np.sum(v ** 2, axis=1)  # (T-1,)
        z = p[:-1, 2]  # (T-1,)
        E = 0.5 * v_norm_sq + g * z
        return E
    
    def is_monotonic_decreasing(self, p: np.ndarray) -> bool:
        """检查轨迹能量是否单调递减。"""
        E = self.compute_energy_np(p, self.dt, self.g)
        dE = np.diff(E)
        return np.all(dE <= self.tolerance)
    
    def get_violations(self, p: np.ndarray) -> np.ndarray:
        """获取能量上升的位置。"""
        E = self.compute_energy_np(p, self.dt, self.g)
        dE = np.diff(E)
        violations = np.where(dE > self.tolerance)[0]
        return violations


if __name__ == "__main__":
    import torch
    
    # 创建能量正则化器
    regularizer = EnergyRegularizer()
    
    # 创建模拟轨迹（下落运动）
    batch_size = 2
    n_points = 21
    
    # 轨迹 1：理想自由落体（能量单调递减）
    p_gt = torch.zeros(batch_size, n_points, 3)
    for i in range(n_points):
        p_gt[:, i, 2] = 2.0 - 0.05 * i  # z 线性下降
    
    # 轨迹 2：有噪声的预测
    p_pred = p_gt + 0.01 * torch.randn_like(p_gt)
    p_pred[:, :, 2] = p_gt[:, :, 2] + 0.01 * torch.randn(batch_size, n_points)
    
    # 计算损失
    loss_gt = regularizer(p_gt)
    loss_pred = regularizer(p_pred)
    
    print(f"GT 能量损失：{loss_gt.item():.6f}")
    print(f"Pred 能量损失：{loss_pred.item():.6f}")
    
    # 详细分析
    result = regularizer.forward_detailed(p_pred)
    print(f"\n详细分析（Pred）：")
    print(f"  损失：{result['loss'].item():.6f}")
    print(f"  能量上升时间间隔数：{result['num_increasing']}")
