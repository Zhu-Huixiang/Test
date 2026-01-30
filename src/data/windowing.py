"""
按固定规则切窗生成样本模块

职责：
  1. 按 s=20 的规则从增量序列中切窗
  2. 生成 (X, Y) 样本对：X 为过去 20 增量，Y 为未来 20 增量
  3. 保存锚点 p_s 信息用于后续还原绝对位置
"""

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class Sample:
    """单个样本的数据结构。
    
    属性：
      trajectory_id: 轨迹标识符
      s: 样本起始索引（表示要开始预测的增量下标）
      X: 输入增量序列，shape=(20, 3)，单位米
      Y: 输出增量序列（真实值），shape=(20, 3)，单位米
      p_s: 锚点绝对位置，shape=(3,)，单位米
      index_in_traj: 该样本在轨迹中的增量序列索引范围 (s-20, s+20)
    """
    trajectory_id: str
    s: int
    X: np.ndarray  # (20, 3)
    Y: np.ndarray  # (20, 3)
    p_s: np.ndarray  # (3,)，锚点
    index_in_traj: Tuple[int, int]  # (input_start_idx, output_end_idx)


class WindowingSlicer:
    """轨迹切窗器。
    
    固定约束（来自规格书）：
      - 输入窗口长度：L_obs = 20
      - 预测窗口长度：L_pred = 20
      - 样本起始索引 s 必须满足：s ∈ [20, T-21]
        其中 T 为轨迹长度（绝对位置数量）
    """
    
    L_OBS = 20  # 输入增量步数
    L_PRED = 20  # 预测增量步数
    
    @staticmethod
    def get_valid_indices(trajectory_length: int) -> List[int]:
        """
        获取有效的样本起始索引 s。
        
        对于增量序列长度 T-1（其中 T 为绝对位置数量），
        需要满足：
          - s - 20 >= 0（输入窗口不超界）
          - s + 19 <= T - 2（输出窗口不超界，即 s + 20 - 1 <= T - 2）
        因此：
          - s >= 20
          - s <= T - 21
        
        参数：
          trajectory_length: 轨迹中绝对位置的数量 T
        
        返回：
          有效索引列表
        """
        min_s = WindowingSlicer.L_OBS
        max_s = trajectory_length - WindowingSlicer.L_OBS - 1
        
        if min_s > max_s:
            return []
        
        return list(range(min_s, max_s + 1))
    
    @staticmethod
    def generate_samples(trajectory_id: str,
                        p: np.ndarray,
                        delta_p: np.ndarray) -> List[Sample]:
        """
        从单条轨迹生成所有样本（不进行标准化）。
        
        参数：
          trajectory_id: 轨迹标识符
          p: 绝对位置序列，shape=(T, 3)，单位米
          delta_p: 位移增量序列，shape=(T-1, 3)，单位米
        
        返回：
          samples: Sample 对象列表
        """
        T = len(p)  # 绝对位置数量
        
        # 获取有效的样本起始索引
        valid_indices = WindowingSlicer.get_valid_indices(T)
        
        if not valid_indices:
            return []
        
        samples = []
        
        for s in valid_indices:
            # 输入：过去 20 增量 Δp_{s-20}, Δp_{s-19}, ..., Δp_{s-1}
            X = delta_p[s - WindowingSlicer.L_OBS:s]  # shape: (20, 3)
            
            # 输出：未来 20 增量 Δp_s, Δp_{s+1}, ..., Δp_{s+19}
            Y = delta_p[s:s + WindowingSlicer.L_PRED]  # shape: (20, 3)
            
            # 锚点：p_s（预测开始时刻的绝对位置）
            p_s = p[s].copy()
            
            # 样本
            sample = Sample(
                trajectory_id=trajectory_id,
                s=s,
                X=X,
                Y=Y,
                p_s=p_s,
                index_in_traj=(s - WindowingSlicer.L_OBS, s + WindowingSlicer.L_PRED)
            )
            
            samples.append(sample)
        
        return samples
    
    @staticmethod
    def generate_samples_from_dict(trajectories: Dict[str, Dict]) -> List[Sample]:
        """
        从轨迹字典生成所有样本。
        
        参数：
          trajectories: 轨迹字典（来自 read_csv_and_convert.load_all_trajectories）
        
        返回：
          所有样本的列表
        """
        all_samples = []
        
        for traj_id, traj_data in trajectories.items():
            p = traj_data['p']
            delta_p = traj_data['delta_p']
            
            samples = WindowingSlicer.generate_samples(traj_id, p, delta_p)
            all_samples.extend(samples)
            
            print(f"轨迹 {traj_id}：生成 {len(samples)} 个样本（总长度 {len(p)}）")
        
        print(f"\n总共生成 {len(all_samples)} 个样本")
        
        return all_samples


class SampleBatch:
    """样本批处理器。
    
    用于将 Sample 对象转换为 PyTorch 可用的 NumPy 数组。
    """
    
    @staticmethod
    def collate_samples(samples: List[Sample]) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        将样本列表整理成张量。
        
        参数：
          samples: Sample 对象列表
        
        返回：
          X_batch: shape=(N, 20, 3)，输入增量
          Y_batch: shape=(N, 20, 3)，输出增量
          metadata: 包含样本元数据的列表（用于索引和还原）
        """
        if not samples:
            return np.array([]), np.array([]), []
        
        N = len(samples)
        X_batch = np.zeros((N, WindowingSlicer.L_OBS, 3), dtype=np.float32)
        Y_batch = np.zeros((N, WindowingSlicer.L_PRED, 3), dtype=np.float32)
        metadata = []
        
        for i, sample in enumerate(samples):
            X_batch[i] = sample.X.astype(np.float32)
            Y_batch[i] = sample.Y.astype(np.float32)
            
            metadata.append({
                'trajectory_id': sample.trajectory_id,
                's': sample.s,
                'p_s': sample.p_s,
                'index_in_traj': sample.index_in_traj
            })
        
        return X_batch, Y_batch, metadata
    
    @staticmethod
    def get_sample_at_index(batch_idx: int, metadata: List) -> Dict:
        """获取某个样本的元数据。"""
        return metadata[batch_idx]


if __name__ == "__main__":
    # 示例用法
    from read_csv_and_convert import load_all_trajectories, validate_trajectory_length
    
    data_root = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\sliced_data"
    
    trajectories = load_all_trajectories(data_root)
    valid_trajectories = validate_trajectory_length(trajectories)
    
    # 生成样本
    all_samples = WindowingSlicer.generate_samples_from_dict(valid_trajectories)
    
    # 整理成批
    X_batch, Y_batch, metadata = SampleBatch.collate_samples(all_samples)
    
    print(f"\n批处理结果：")
    print(f"  X_batch shape: {X_batch.shape}")
    print(f"  Y_batch shape: {Y_batch.shape}")
    print(f"  样本数量: {len(metadata)}")
