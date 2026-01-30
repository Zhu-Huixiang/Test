"""
评估指标模块

职责：
  1. 计算 PointError（三维欧式距离）
  2. 计算验证集平均 PointError（用于模型选择）
  3. 其他辅助指标
"""

import numpy as np
from typing import Tuple


class PointErrorMetric:
    """PointError 计算器。
    
    规格书定义：
      PointError_j = √((X_prd - X1)^2 + (Y_prd - Y1)^2 + (Z_prd - Z1)^2)
    """
    
    @staticmethod
    def compute_point_error(p_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
        """
        计算单条轨迹的 PointError。
        
        参数：
          p_true: 真实绝对位置，shape=(T, 3)
          p_pred: 预测绝对位置，shape=(T, 3)
        
        返回：
          errors: 逐点欧式距离，shape=(T,)
        """
        diff = p_pred - p_true  # (T, 3)
        errors = np.sqrt(np.sum(diff ** 2, axis=1))  # (T,)
        return errors
    
    @staticmethod
    def compute_batch_error(p_true_batch: np.ndarray,
                           p_pred_batch: np.ndarray) -> float:
        """
        计算批次的平均 PointError。
        
        参数：
          p_true_batch: shape=(batch_size, T, 3)
          p_pred_batch: shape=(batch_size, T, 3)
        
        返回：
          mean_error: 批次平均 PointError
        """
        errors = []
        
        for i in range(p_true_batch.shape[0]):
            error = PointErrorMetric.compute_point_error(
                p_true_batch[i], p_pred_batch[i]
            )
            errors.append(np.mean(error))  # 每条轨迹的平均
        
        mean_error = np.mean(errors)  # 批次平均
        
        return mean_error
    
    @staticmethod
    def compute_detailed_metrics(p_true: np.ndarray,
                                p_pred: np.ndarray) -> dict:
        """
        计算详细的评估指标。
        
        参数：
          p_true: 真实轨迹，shape=(T, 3)
          p_pred: 预测轨迹，shape=(T, 3)
        
        返回：
          metrics: 包含以下的字典：
            'point_errors': 逐点误差
            'mean_error': 平均 PointError
            'max_error': 最大 PointError
            'std_error': 标准差
            'median_error': 中位数
            'dim_errors': 各维度误差统计
        """
        errors = PointErrorMetric.compute_point_error(p_true, p_pred)
        
        dim_errors = p_pred - p_true  # (T, 3)
        
        return {
            'point_errors': errors,
            'mean_error': np.mean(errors),
            'max_error': np.max(errors),
            'std_error': np.std(errors),
            'median_error': np.median(errors),
            'min_error': np.min(errors),
            'dim_errors_x': dim_errors[:, 0],
            'dim_errors_y': dim_errors[:, 1],
            'dim_errors_z': dim_errors[:, 2],
            'mean_error_x': np.mean(np.abs(dim_errors[:, 0])),
            'mean_error_y': np.mean(np.abs(dim_errors[:, 1])),
            'mean_error_z': np.mean(np.abs(dim_errors[:, 2])),
        }


class ValidationMetric:
    """验证集指标计算（用于模型选择）。"""
    
    @staticmethod
    def compute_validation_metrics(predictions: list,
                                   ground_truths: list) -> dict:
        """
        计算验证集上的指标。
        
        参数：
          predictions: 预测轨迹列表（每个 shape=(21, 3)）
          ground_truths: 真实轨迹列表（每个 shape=(21, 3)）
        
        返回：
          metrics: 包含以下的字典：
            'mean_point_error': 平均 PointError（主要指标）
            'all_point_errors': 所有样本的 PointError
            'trajectory_mean_errors': 各轨迹的平均 PointError
        """
        all_point_errors = []
        trajectory_mean_errors = []
        
        for pred, gt in zip(predictions, ground_truths):
            errors = PointErrorMetric.compute_point_error(gt, pred)
            all_point_errors.extend(errors)
            trajectory_mean_errors.append(np.mean(errors))
        
        mean_point_error = np.mean(all_point_errors)
        
        return {
            'mean_point_error': mean_point_error,
            'all_point_errors': np.array(all_point_errors),
            'trajectory_mean_errors': np.array(trajectory_mean_errors),
        }


class RegressionMetrics:
    """回归任务通用指标。"""
    
    @staticmethod
    def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """均方误差。"""
        return np.mean((y_pred - y_true) ** 2)
    
    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """平均绝对误差。"""
        return np.mean(np.abs(y_pred - y_true))
    
    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """均方根误差。"""
        return np.sqrt(RegressionMetrics.mse(y_true, y_pred))
    
    @staticmethod
    def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """决定系数 R^2。"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return 0.0
        
        return 1 - (ss_res / ss_tot)


class ErrorAnalyzer:
    """错误分析工具。"""
    
    @staticmethod
    def analyze_temporal_error(errors: np.ndarray) -> dict:
        """
        分析误差的时间趋势。
        
        参数：
          errors: 逐点误差，shape=(T,)
        
        返回：
          analysis: 包含以下的字典：
            'error_by_step': 各时步的误差
            'early_stage': 前 1/3 时步的平均误差
            'middle_stage': 中间 1/3 时步的平均误差
            'late_stage': 后 1/3 时步的平均误差
        """
        T = len(errors)
        split_point_1 = T // 3
        split_point_2 = 2 * T // 3
        
        early_errors = errors[:split_point_1]
        middle_errors = errors[split_point_1:split_point_2]
        late_errors = errors[split_point_2:]
        
        return {
            'error_by_step': errors,
            'early_stage_mean': np.mean(early_errors),
            'middle_stage_mean': np.mean(middle_errors),
            'late_stage_mean': np.mean(late_errors),
            'early_stage_std': np.std(early_errors),
            'middle_stage_std': np.std(middle_errors),
            'late_stage_std': np.std(late_errors),
        }
    
    @staticmethod
    def analyze_spatial_error(dim_errors: np.ndarray) -> dict:
        """
        分析误差的空间分布。
        
        参数：
          dim_errors: 维度误差，shape=(T, 3)，对应 (X, Y, Z) 误差
        
        返回：
          analysis: 各维度的误差统计
        """
        return {
            'x_error_mean': np.mean(np.abs(dim_errors[:, 0])),
            'y_error_mean': np.mean(np.abs(dim_errors[:, 1])),
            'z_error_mean': np.mean(np.abs(dim_errors[:, 2])),
            'x_error_std': np.std(dim_errors[:, 0]),
            'y_error_std': np.std(dim_errors[:, 1]),
            'z_error_std': np.std(dim_errors[:, 2]),
            'x_error_max': np.max(np.abs(dim_errors[:, 0])),
            'y_error_max': np.max(np.abs(dim_errors[:, 1])),
            'z_error_max': np.max(np.abs(dim_errors[:, 2])),
        }


if __name__ == "__main__":
    # 测试指标计算
    p_true = np.random.randn(21, 3)
    p_pred = p_true + 0.1 * np.random.randn(21, 3)
    
    # 计算详细指标
    metrics = PointErrorMetric.compute_detailed_metrics(p_true, p_pred)
    
    print(f"评估指标：")
    print(f"  平均 PointError：{metrics['mean_error']:.6f}")
    print(f"  最大 PointError：{metrics['max_error']:.6f}")
    print(f"  标准差：{metrics['std_error']:.6f}")
    
    # 时间分析
    temporal = ErrorAnalyzer.analyze_temporal_error(metrics['point_errors'])
    print(f"\n时间分析：")
    print(f"  早期阶段：{temporal['early_stage_mean']:.6f}")
    print(f"  中期阶段：{temporal['middle_stage_mean']:.6f}")
    print(f"  晚期阶段：{temporal['late_stage_mean']:.6f}")
