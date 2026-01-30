"""
数据集划分模块（按文件级别）

职责：
  1. 按文件级别划分 train/val/test，防止数据泄漏
  2. 保证同一条轨迹的所有样本只出现在一个集合中
  3. 返回样本索引映射
"""

import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path
import json


class FileBasedSplitter:
    """按文件级别进行数据集划分的工具类。
    
    规格书规定：必须防止同一条轨迹的样本泄露到不同集合。
    本分割器在文件（轨迹）级别进行划分。
    """
    
    @staticmethod
    def split_trajectories(
            trajectory_ids: List[str],
            train_ratio: float = 0.7,
            val_ratio: float = 0.1,
            test_ratio: float = 0.2,
            random_seed: int = 42
    ) -> Dict[str, List[str]]:
        """
        按给定比例划分轨迹集合（文件级别）。
        
        参数：
          trajectory_ids: 所有轨迹的 ID 列表
          train_ratio: 训练集比例
          val_ratio: 验证集比例
          test_ratio: 测试集比例
          random_seed: 随机种子
        
        返回：
          split: 字典，键为 'train'/'val'/'test'，值为对应的轨迹 ID 列表
        """
        # 验证比例
        total_ratio = train_ratio + val_ratio + test_ratio
        assert abs(total_ratio - 1.0) < 1e-5, f"比例之和应为 1.0，实际 {total_ratio}"
        
        np.random.seed(random_seed)
        
        # 打乱轨迹顺序
        shuffled_ids = np.random.permutation(trajectory_ids).tolist()
        
        n_total = len(shuffled_ids)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        split = {
            'train': shuffled_ids[:n_train],
            'val': shuffled_ids[n_train:n_train + n_val],
            'test': shuffled_ids[n_train + n_val:]
        }
        
        print(f"数据集划分（文件级别）：")
        print(f"  总轨迹数: {n_total}")
        print(f"  训练集: {len(split['train'])} 条轨迹")
        print(f"  验证集: {len(split['val'])} 条轨迹")
        print(f"  测试集: {len(split['test'])} 条轨迹")
        
        return split
    
    @staticmethod
    def split_samples(
            samples: List,
            trajectory_split: Dict[str, List[str]]
    ) -> Dict[str, List[int]]:
        """
        根据轨迹级别的划分，对样本进行划分。
        
        参数：
          samples: Sample 对象列表
          trajectory_split: 轨迹划分字典
        
        返回：
          sample_split: 字典，键为 'train'/'val'/'test'，值为样本索引列表
        """
        sample_split = {
            'train': [],
            'val': [],
            'test': []
        }
        
        for idx, sample in enumerate(samples):
            traj_id = sample.trajectory_id
            
            # 确定该样本属于哪个集合
            if traj_id in trajectory_split['train']:
                sample_split['train'].append(idx)
            elif traj_id in trajectory_split['val']:
                sample_split['val'].append(idx)
            elif traj_id in trajectory_split['test']:
                sample_split['test'].append(idx)
            else:
                raise ValueError(f"轨迹 {traj_id} 未在任何集合中")
        
        print(f"\n样本划分（基于文件级别）：")
        print(f"  训练集: {len(sample_split['train'])} 个样本")
        print(f"  验证集: {len(sample_split['val'])} 个样本")
        print(f"  测试集: {len(sample_split['test'])} 个样本")
        
        return sample_split
    
    @staticmethod
    def save_split(
            trajectory_split: Dict[str, List[str]],
            sample_split: Dict[str, List[int]],
            save_dir: str
    ):
        """保存数据集划分信息到文件。"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存轨迹级别划分
        traj_split_path = save_dir / "trajectory_split.json"
        with open(traj_split_path, 'w') as f:
            json.dump(trajectory_split, f, indent=2)
        print(f"✓ 轨迹划分已保存到 {traj_split_path}")
        
        # 保存样本级别划分
        sample_split_path = save_dir / "sample_split.json"
        # 需要转换为可 JSON 序列化的格式
        sample_split_serializable = {
            k: v for k, v in sample_split.items()
        }
        with open(sample_split_path, 'w') as f:
            json.dump(sample_split_serializable, f, indent=2)
        print(f"✓ 样本划分已保存到 {sample_split_path}")
    
    @staticmethod
    def load_split(save_dir: str) -> Tuple[Dict[str, List[str]], Dict[str, List[int]]]:
        """加载数据集划分信息。"""
        save_dir = Path(save_dir)
        
        traj_split_path = save_dir / "trajectory_split.json"
        with open(traj_split_path, 'r') as f:
            trajectory_split = json.load(f)
        
        sample_split_path = save_dir / "sample_split.json"
        with open(sample_split_path, 'r') as f:
            sample_split = json.load(f)
        
        print(f"✓ 数据集划分已从 {save_dir} 加载")
        
        return trajectory_split, sample_split


class DatasetWrapper:
    """数据集包装类，便于访问不同集合的数据。"""
    
    def __init__(self, X_batch: np.ndarray, Y_batch: np.ndarray,
                 metadata: List, sample_split: Dict[str, List[int]]):
        """
        初始化数据集包装类。
        
        参数：
          X_batch: 所有输入增量，shape=(N, 20, 3)
          Y_batch: 所有输出增量，shape=(N, 20, 3)
          metadata: 所有样本的元数据列表
          sample_split: 样本划分字典
        """
        self.X_batch = X_batch
        self.Y_batch = Y_batch
        self.metadata = metadata
        self.sample_split = sample_split
    
    def get_split(self, split_name: str) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        获取某个集合的数据。
        
        参数：
          split_name: 'train', 'val' 或 'test'
        
        返回：
          X, Y, metadata 三元组
        """
        indices = self.sample_split[split_name]
        
        X = self.X_batch[indices]
        Y = self.Y_batch[indices]
        metadata = [self.metadata[i] for i in indices]
        
        return X, Y, metadata
    
    def get_all_splits(self) -> Dict[str, Tuple[np.ndarray, np.ndarray, List]]:
        """一次性获取所有数据集的数据。"""
        return {
            split_name: self.get_split(split_name)
            for split_name in ['train', 'val', 'test']
        }


if __name__ == "__main__":
    # 示例用法
    from read_csv_and_convert import load_all_trajectories, validate_trajectory_length
    from windowing import WindowingSlicer, SampleBatch
    
    data_root = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\sliced_data"
    
    # 加载轨迹并生成样本
    trajectories = load_all_trajectories(data_root)
    valid_trajectories = validate_trajectory_length(trajectories)
    
    samples = WindowingSlicer.generate_samples_from_dict(valid_trajectories)
    X_batch, Y_batch, metadata = SampleBatch.collate_samples(samples)
    
    # 划分数据集
    trajectory_ids = list(valid_trajectories.keys())
    trajectory_split = FileBasedSplitter.split_trajectories(trajectory_ids)
    sample_split = FileBasedSplitter.split_samples(samples, trajectory_split)
    
    # 包装数据集
    dataset = DatasetWrapper(X_batch, Y_batch, metadata, sample_split)
    
    # 获取各集合
    train_X, train_Y, train_meta = dataset.get_split('train')
    val_X, val_Y, val_meta = dataset.get_split('val')
    test_X, test_Y, test_meta = dataset.get_split('test')
    
    print(f"\n最终数据集信息：")
    print(f"  训练集: X {train_X.shape}, Y {train_Y.shape}")
    print(f"  验证集: X {val_X.shape}, Y {val_Y.shape}")
    print(f"  测试集: X {test_X.shape}, Y {test_Y.shape}")
