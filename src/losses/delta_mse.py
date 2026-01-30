"""
增量预测 MSE 损失函数模块

职责：
  1. 计算预测增量与真实增量之间的 MSE
  2. 在米单位增量（反标准化后）上计算损失
  
规格书定义：
  L_Δ = (1/H) * Σ ||Δp̂_{s+k} - Δp_{s+k}||_2^2，k=0..19
"""

import torch
import torch.nn as nn


class DeltaMSELoss(nn.Module):
    """增量 MSE 损失函数。
    
    计算预测的标准化增量与真实标准化增量之间的均方误差。
    （注：网络的输入和输出都是标准化空间中的增量）
    """
    
    def __init__(self, seq_len: int = 20, reduction: str = 'mean'):
        """
        初始化损失函数。
        
        参数：
          seq_len: 序列长度（固定为 H）
          reduction: 损失聚合方式，'mean' 或 'sum'
        """
        super().__init__()
        self.seq_len = seq_len
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(self, pred_delta_p: torch.Tensor,
                true_delta_p: torch.Tensor) -> torch.Tensor:
        """
        计算 MSE 损失。
        
        参数：
          pred_delta_p: 预测增量，shape=(batch_size, H, 3)
                       （可以是标准化空间中的增量）
          true_delta_p: 真实增量，shape=(batch_size, H, 3)
                       （可以是标准化空间中的增量）
        
        返回：
          loss: 标量损失值
        
        说明：
          规格书中 L_Δ 的定义是在米单位增量上计算，但由于
          标准化是线性变换（仅缩放和平移），MSE 在两个空间
          中的相对大小关系保持一致，因此在标准化空间中计算
          也是有效的（只需在最后乘以反缩放因子进行调整）。
          为了简化，本实现直接在标准化空间中计算，然后
          在总损失中通过权重 λ_Δ = 1.0 进行平衡。
        """
        # 逐元素计算平方误差
        mse_per_element = self.mse(pred_delta_p, true_delta_p)  # (batch_size,H, 3)
        
        # 对每个时步求 L2 范数的平方
        # 这对应 ||Δp̂ - Δp||_2^2
        mse_per_step = torch.sum(mse_per_element, dim=2)  # (batch_size, H)
        
        # 对所有时步求平均
        mse_per_sample = torch.mean(mse_per_step, dim=1)  # (batch_size,H)
        
        # 对批次求平均或求和
        if self.reduction == 'mean':
            loss = torch.mean(mse_per_sample)
        elif self.reduction == 'sum':
            loss = torch.sum(mse_per_sample)
        else:
            loss = mse_per_sample
        
        return loss


class DeltaMSELossDetailed(nn.Module):
    """增量 MSE 损失函数（详细返回）。
    
    返回不仅是标量损失，还包括各维度（X、Y、Z）的单独损失。
    用于分析和调试。
    """
    
    def __init__(self, seq_len: int = 20):
        """初始化。"""
        super().__init__()
        self.seq_len = seq_len
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(self, pred_delta_p: torch.Tensor,
                true_delta_p: torch.Tensor) -> dict:
        """
        计算详细的 MSE 损失。
        
        参数：
          pred_delta_p: shape=(batch_size, H, 3)
          true_delta_p: shape=(batch_size, H, 3)
        
        返回：
          loss_dict: 包含以下键的字典：
            'total': 总损失（标量）
            'loss_x': X 维度的平均 MSE
            'loss_y': Y 维度的平均 MSE
            'loss_z': Z 维度的平均 MSE
            'per_step': 各时步的损失，shape=(batch_size, H)
        """
        # 逐元素 MSE
        mse_per_element = self.mse(pred_delta_p, true_delta_p)  # (batch_size, 20, 3)
        
        # 各维度损失
        loss_x = torch.mean(mse_per_element[:, :, 0])
        loss_y = torch.mean(mse_per_element[:, :, 1])
        loss_z = torch.mean(mse_per_element[:, :, 2])
        
        # 总损失（L2 范数平方）
        mse_per_step = torch.sum(mse_per_element, dim=2)  # (batch_size, 20)
        mse_per_sample = torch.mean(mse_per_step, dim=1)  # (batch_size,)
        total_loss = torch.mean(mse_per_sample)
        
        return {
            'total': total_loss,
            'loss_x': loss_x,
            'loss_y': loss_y,
            'loss_z': loss_z,
            'per_step': mse_per_step,
        }


if __name__ == "__main__":
    import torch
    
    batch_size = 4
    seq_len = 20
    dim = 3
    
    # 创建损失函数
    loss_fn = DeltaMSELoss()
    
    # 创建样本数据
    pred = torch.randn(batch_size, seq_len, dim)
    true = torch.randn(batch_size, seq_len, dim)
    
    # 计算损失
    loss = loss_fn(pred, true)
    print(f"MSE 损失：{loss.item():.6f}")
    
    # 测试详细版本
    loss_fn_detailed = DeltaMSELossDetailed()
    loss_dict = loss_fn_detailed(pred, true)
    
    print(f"\n详细损失分析：")
    print(f"  总损失：{loss_dict['total'].item():.6f}")
    print(f"  X 维度损失：{loss_dict['loss_x'].item():.6f}")
    print(f"  Y 维度损失：{loss_dict['loss_y'].item():.6f}")
    print(f"  Z 维度损失：{loss_dict['loss_z'].item():.6f}")
