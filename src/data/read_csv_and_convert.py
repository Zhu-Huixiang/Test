"""
读取 CSV 并转换单位模块（mm → m）

职责：
  1. 读取原始 CSV 文件 (Frame#, Time, X1, Y1, Z1 in mm)
  2. 转换单位到米
  3. 生成绝对位置序列 p_t 和位移增量序列 Δp_t
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict


def read_csv_trajectory(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    读取单条轨迹 CSV 文件并转换到米单位。
    
    参数：
      csv_path: CSV 文件路径
    
    返回：
      p: 绝对位置数组，shape=(T, 3)，单位米
      delta_p: 位移增量数组，shape=(T-1, 3)，单位米
      frame_info: DataFrame 包含 Frame# 和 Time 列（用于后续导出）
    """
    df = pd.read_csv(csv_path)
    
    # 验证列名（假设标准格式）
    required_cols = ['Frame#', 'Time', 'X1', 'Y1', 'Z1']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV {csv_path} 缺少必需列：{required_cols}")
    
    # 提取坐标并转换单位（mm → m）
    x = df['X1'].values / 1000.0  # 球场短边方向
    y = df['Y1'].values / 1000.0  # 长边方向
    z = df['Z1'].values / 1000.0  # 竖直方向
    
    # 绝对位置序列 p_t (T, 3)
    p = np.column_stack([x, y, z])  # shape: (T, 3)
    
    # 位移增量序列 Δp_t = p_{t+1} - p_t，shape: (T-1, 3)
    delta_p = np.diff(p, axis=0)
    
    # 保存帧信息用于后续导出
    frame_info = df[['Frame#', 'Time']].copy()
    
    return p, delta_p, frame_info


def load_all_trajectories(data_root: str) -> Dict[str, Dict]:
    """
    加载所有轨迹文件（Take_005_Ball ~ Take_009_Ball）。
    
    参数：
      data_root: 数据根目录路径（.../badminton_predict_1_24/sliced_data/）
    
    返回：
      trajectories: 字典，键为 "Take_00X_Ball_stroke_N"，值为包含以下的字典：
        {
          'p': 绝对位置 (T, 3),
          'delta_p': 位移增量 (T-1, 3),
          'frame_info': DataFrame with Frame# and Time,
          'csv_path': 原始 CSV 路径,
          'length': 轨迹长度 T
        }
    """
    data_root = Path(data_root)
    trajectories = {}
    
    # 遍历 Take 目录
    take_dirs = sorted([d for d in data_root.iterdir() if d.is_dir() and 'Take_' in d.name])
    
    for take_dir in take_dirs:
        # 列举该目录下所有 CSV 文件
        csv_files = sorted(take_dir.glob('*.csv'))
        
        for csv_file in csv_files:
            try:
                p, delta_p, frame_info = read_csv_trajectory(str(csv_file))
                
                # 生成轨迹标识符（不含 .csv）
                trajectory_id = csv_file.stem
                
                trajectories[trajectory_id] = {
                    'p': p,
                    'delta_p': delta_p,
                    'frame_info': frame_info,
                    'csv_path': str(csv_file),
                    'length': len(p)
                }
                
                print(f"✓ 已加载轨迹 {trajectory_id}（长度={len(p)}, 增量数={len(delta_p)}）")
            
            except Exception as e:
                print(f"✗ 读取失败 {csv_file}: {e}")
    
    return trajectories


def validate_trajectory_length(trajectories: Dict[str, Dict], 
                               min_required_length: int = 41) -> Dict[str, Dict]:
    """
    验证轨迹长度是否满足最小要求。
    
    为了能够生成采样点 s=20 的窗口，轨迹长度 T 需满足：
      s + 20 <= T - 1（增量序列索引上限）
      即 20 + 20 <= T - 1
      因此 T >= 41
    
    参数：
      trajectories: 轨迹字典
      min_required_length: 最小长度（默认 41）
    
    返回：
      valid_trajectories: 长度满足的轨迹字典
    """
    valid_trajectories = {}
    skipped = []
    
    for traj_id, traj_data in trajectories.items():
        if traj_data['length'] >= min_required_length:
            valid_trajectories[traj_id] = traj_data
        else:
            skipped.append((traj_id, traj_data['length']))
    
    print(f"\n轨迹长度验证：{len(valid_trajectories)} 个有效，{len(skipped)} 个被跳过")
    for traj_id, length in skipped:
        print(f"  跳过 {traj_id}（长度 {length} < {min_required_length}）")
    
    return valid_trajectories


def get_trajectory_stats(trajectories: Dict[str, Dict]) -> Dict:
    """
    获取轨迹集合的统计信息。
    
    返回：
      stats: 包含以下的字典：
        {
          'num_trajectories': 轨迹总数,
          'total_frames': 总帧数,
          'avg_length': 平均长度,
          'min_length': 最小长度,
          'max_length': 最大长度,
          'all_delta_p': 所有增量的合并数组
        }
    """
    if not trajectories:
        return {}
    
    lengths = [traj['length'] for traj in trajectories.values()]
    all_delta_p = np.vstack([traj['delta_p'] for traj in trajectories.values()])
    
    stats = {
        'num_trajectories': len(trajectories),
        'total_frames': sum(lengths),
        'avg_length': np.mean(lengths),
        'min_length': np.min(lengths),
        'max_length': np.max(lengths),
        'all_delta_p': all_delta_p,
        'delta_p_mean': np.mean(all_delta_p, axis=0),
        'delta_p_std': np.std(all_delta_p, axis=0),
    }
    
    print(f"\n轨迹统计信息：")
    print(f"  轨迹数量：{stats['num_trajectories']}")
    print(f"  总帧数：{stats['total_frames']}")
    print(f"  平均长度：{stats['avg_length']:.1f}")
    print(f"  长度范围：{stats['min_length']} - {stats['max_length']}")
    print(f"  Δp 全局均值：{stats['delta_p_mean']}")
    print(f"  Δp 全局方差：{stats['delta_p_std']}")
    
    return stats


if __name__ == "__main__":
    # 示例用法
    data_root = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\sliced_data"
    
    # 加载所有轨迹
    trajectories = load_all_trajectories(data_root)
    print(f"\n总共加载了 {len(trajectories)} 条轨迹")
    
    # 验证长度
    valid_trajectories = validate_trajectory_length(trajectories)
    
    # 统计信息
    stats = get_trajectory_stats(valid_trajectories)
