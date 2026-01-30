"""
增量标准化模块

职责：
  1. 计算训练集上所有 Δp 的均值与方差（逐维）
  2. 对输入增量进行 z-score 标准化：Δp_norm = (Δp - μ) / σ
  3. 保存标准化参数供推理使用
  4. 提供反标准化函数还原到米单位
"""

import numpy as np
import json
from pathlib import Path
from typing import Tuple, List
from dataclasses import dataclass


@dataclass
class NormalizationParams:
    """标准化参数存储类。
    
    属性：
      mu: 增量均值，shape=(3,)
      sigma: 增量标准差，shape=(3,)
    """
    mu: np.ndarray
    sigma: np.ndarray
    
    def to_dict(self) -> dict:
        """转换为字典（便于 JSON 序列化）。"""
        return {
            'mu': self.mu.tolist(),
            'sigma': self.sigma.tolist()
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'NormalizationParams':
        """从字典加载。"""
        return cls(
            mu=np.array(d['mu']),
            sigma=np.array(d['sigma'])
        )
    
    def save(self, save_path: str):
        """保存到 JSON 文件。"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        print(f"✓ 标准化参数已保存到 {save_path}")
    
    @classmethod
    def load(cls, load_path: str) -> 'NormalizationParams':
        """从 JSON 文件加载。"""
        with open(load_path, 'r') as f:
            d = json.load(f)
        
        print(f"✓ 标准化参数已从 {load_path} 加载")
        return cls.from_dict(d)


class DeltaNormalizer:
    """增量标准化器。
    
    根据规格书，标准化仅对 Δp 进行 z-score：
      Δp_norm = (Δp - μ) / σ
    
    其中 μ 和 σ 在训练集上计算并固定。
    """
    
    @staticmethod
    def compute_normalization_params(delta_p_list: List[np.ndarray]) -> NormalizationParams:
        """
        从多条轨迹的增量数据计算标准化参数。
        
        参数：
          delta_p_list: 各轨迹增量数组的列表，每个形状 (T_i - 1, 3)
        
        返回：
          NormalizationParams 对象
        """
        # 合并所有增量
        all_delta_p = np.vstack(delta_p_list)  # shape: (total_deltas, 3)
        
        # 逐维计算均值与标准差
        mu = np.mean(all_delta_p, axis=0)  # shape: (3,)
        sigma = np.std(all_delta_p, axis=0)  # shape: (3,)
        
        print(f"计算标准化参数（基于 {len(all_delta_p)} 个增量）：")
        print(f"  μ (均值)  = {mu}")
        print(f"  σ (方差) = {sigma}")
        
        return NormalizationParams(mu=mu, sigma=sigma)
    
    @staticmethod
    def compute_normalization_params_from_trajectories(
            trajectories: dict) -> NormalizationParams:
        """
        直接从轨迹字典计算标准化参数。
        
        参数：
          trajectories: 轨迹字典（来自 read_csv_and_convert）
        
        返回：
          NormalizationParams 对象
        """
        delta_p_list = [traj['delta_p'] for traj in trajectories.values()]
        return DeltaNormalizer.compute_normalization_params(delta_p_list)
    
    @staticmethod
    def normalize(delta_p: np.ndarray, params: NormalizationParams) -> np.ndarray:
        """
        标准化增量。
        
        参数：
          delta_p: 增量数组，shape=(T, 3)，单位米
          params: 标准化参数
        
        返回：
          delta_p_norm: 标准化后的增量，shape同输入
        """
        return (delta_p - params.mu) / params.sigma
    
    @staticmethod
    def denormalize(delta_p_norm: np.ndarray, params: NormalizationParams) -> np.ndarray:
        """
        反标准化增量（从标准化空间恢复到米单位）。
        
        参数：
          delta_p_norm: 标准化增量，shape=(T, 3)
          params: 标准化参数
        
        返回：
          delta_p: 米单位增量，shape同输入
        """
        return delta_p_norm * params.sigma + params.mu
    
    @staticmethod
    def normalize_batch(X_batch: np.ndarray, Y_batch: np.ndarray,
                       params: NormalizationParams) -> Tuple[np.ndarray, np.ndarray]:
        """
        标准化一个批次的样本。
        
        参数：
          X_batch: 输入增量批，shape=(N, 20, 3)
          Y_batch: 输出增量批，shape=(N, 20, 3)
          params: 标准化参数
        
        返回：
          X_norm: 标准化后的输入
          Y_norm: 标准化后的输出
        """
        # 对每个维度进行标准化
        # X_batch 和 Y_batch 的最后一维（坐标维）应用相同的标准化参数
        X_norm = (X_batch - params.mu) / params.sigma
        Y_norm = (Y_batch - params.mu) / params.sigma
        
        return X_norm, Y_norm
    
    @staticmethod
    def denormalize_batch(pred_delta_p_norm: np.ndarray,
                         params: NormalizationParams) -> np.ndarray:
        """
        反标准化预测增量（从标准化空间恢复）。
        
        参数：
          pred_delta_p_norm: 标准化的预测增量，shape=(N, T_pred, 3)
          params: 标准化参数
        
        返回：
          pred_delta_p: 米单位的预测增量
        """
        return pred_delta_p_norm * params.sigma + params.mu


class ValidationNormalizer:
    """验证标准化的工具类。"""
    
    @staticmethod
    def verify_statistics(delta_p_norm: np.ndarray, tolerance: float = 1e-5):
        """
        验证标准化后的数据是否满足标准正态分布特性。
        
        参数：
          delta_p_norm: 标准化增量数组
          tolerance: 允许误差范围
        """
        mean = np.mean(delta_p_norm, axis=0)
        std = np.std(delta_p_norm, axis=0)
        
        print(f"\n标准化数据验证：")
        print(f"  均值（应≈0）: {mean}")
        print(f"  方差（应≈1）: {std}")
        
        if np.allclose(mean, 0, atol=tolerance) and np.allclose(std, 1, atol=tolerance):
            print("  ✓ 标准化验证通过")
        else:
            print("  ✗ 标准化验证失败")


if __name__ == "__main__":
    # 示例用法
    from read_csv_and_convert import load_all_trajectories, validate_trajectory_length
    
    data_root = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\sliced_data"
    
    trajectories = load_all_trajectories(data_root)
    valid_trajectories = validate_trajectory_length(trajectories)
    
    # 计算标准化参数
    norm_params = DeltaNormalizer.compute_normalization_params_from_trajectories(
        valid_trajectories
    )
    
    # 测试标准化
    test_delta_p = next(iter(valid_trajectories.values()))['delta_p']
    delta_p_norm = DeltaNormalizer.normalize(test_delta_p, norm_params)
    
    print(f"\n测试数据标准化：")
    print(f"  原始 Δp 均值: {np.mean(test_delta_p, axis=0)}")
    print(f"  标准化 Δp 均值: {np.mean(delta_p_norm, axis=0)}")
    print(f"  标准化 Δp 方差: {np.std(delta_p_norm, axis=0)}")
    
    # 保存参数
    output_dir = Path("outputs/normalization")
    output_dir.mkdir(parents=True, exist_ok=True)
    norm_params.save(str(output_dir / "norm_params.json"))
