"""
随机种子管理模块

职责：
  1. 设置所有随机种子（NumPy、PyTorch 等）
  2. 确保实验的可重复性
"""

import numpy as np
import torch
import random
import os


class RandomSeedManager:
    """随机种子管理器。
    
    设置各个库的随机种子，确保实验可重复性。
    """
    
    # 固定种子（来自规格书）
    FIXED_SEED = 42
    
    @staticmethod
    def set_all_seeds(seed: int = FIXED_SEED, deterministic: bool = True):
        """
        设置所有库的随机种子。
        
        参数：
          seed: 随机种子
          deterministic: 是否启用确定性模式
        """
        # 设置 Python 随机种子
        random.seed(seed)
        
        # 设置 NumPy 随机种子
        np.random.seed(seed)
        
        # 设置 PyTorch 随机种子
        torch.manual_seed(seed)
        
        # 如果使用 CUDA
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        
        # 设置环境变量以提高可重复性
        os.environ['PYTHONHASHSEED'] = str(seed)
        
        # 启用确定性行为
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            
            # 警告：某些操作在确定性模式下可能较慢
            import warnings
            warnings.filterwarnings('ignore', category=UserWarning,
                                  message='.*requires deterministic mode.*')
        
        print(f"✓ 随机种子已设置为 {seed}")
        if deterministic:
            print(f"✓ 已启用确定性模式（可能影响性能）")
    
    @staticmethod
    def get_seed() -> int:
        """获取固定的随机种子。"""
        return RandomSeedManager.FIXED_SEED
    
    @staticmethod
    def verify_reproducibility(seed: int = FIXED_SEED, num_tests: int = 5) -> bool:
        """
        验证随机数生成的可重复性。
        
        参数：
          seed: 随机种子
          num_tests: 测试次数
        
        返回：
          is_reproducible: 是否可重复
        """
        print(f"n验证可重复性（种子={seed}）...")
        
        results1 = []
        results2 = []
        
        # 第一次运行
        RandomSeedManager.set_all_seeds(seed)
        for _ in range(num_tests):
            results1.append(np.random.randn(10).sum())
        
        # 第二次运行
        RandomSeedManager.set_all_seeds(seed)
        for _ in range(num_tests):
            results2.append(np.random.randn(10).sum())
        
        # 比较
        is_reproducible = np.allclose(results1, results2)
        
        if is_reproducible:
            print(f"✓ 验证通过：随机数生成可重复")
        else:
            print(f"✗ 验证失败：随机数生成不可重复")
            print(f"  结果 1：{results1}")
            print(f"  结果 2：{results2}")
        
        return is_reproducible


class ExperimentSeeds:
    """实验用的多个不同种子。"""
    
    # 为了进行多次运行实验（ensemble、error bars 等）
    SEEDS = [42, 123, 456, 789, 999]
    
    @staticmethod
    def get_seed_list() -> list:
        """获取种子列表。"""
        return ExperimentSeeds.SEEDS.copy()
    
    @staticmethod
    def get_seed_by_run(run_id: int) -> int:
        """
        根据运行编号获取种子。
        
        参数：
          run_id: 运行编号（0-indexed）
        
        返回：
          seed: 对应的随机种子
        """
        if run_id >= len(ExperimentSeeds.SEEDS):
            raise ValueError(f"运行编号 {run_id} 超出范围（最多 {len(ExperimentSeeds.SEEDS)} 次）")
        
        return ExperimentSeeds.SEEDS[run_id]


if __name__ == "__main__":
    # 测试随机种子管理
    print("测试随机种子管理...")
    
    # 设置种子
    RandomSeedManager.set_all_seeds(42, deterministic=False)
    
    # 验证可重复性
    is_reproducible = RandomSeedManager.verify_reproducibility(42)
    
    # 获取种子列表
    seeds = ExperimentSeeds.get_seed_list()
    print(f"n实验种子列表：{seeds}")
    
    # 获取特定运行的种子
    seed_run_2 = ExperimentSeeds.get_seed_by_run(2)
    print(f"运行 2 的种子：{seed_run_2}")
