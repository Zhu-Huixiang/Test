"""
路径管理工具模块

职责：
  1. 枚举所有数据目录与文件
  2. 管理输出目录结构
  3. 提供统一的路径访问接口
"""

from pathlib import Path
from typing import List, Dict
import json


class ProjectPaths:
    """项目路径管理器。
    
    固定的工程结构（来自规格书）：
      badminton_predict_1_24/
        sliced_data/              # 原始数据
        outputs/                  # 所有输出
          checkpoints/
          csv_eval/
          gifs/
          figures/
            3d/
            proj_xy/
            proj_xz/
            proj_yz/
        configs/
        src/
    """
    
    def __init__(self, root_dir: str):
        """
        初始化路径管理器。
        
        参数：
          root_dir: 项目根目录
        """
        self.root = Path(root_dir)
        
        # 数据目录
        self.data_root = self.root / 'sliced_data'
        
        # 输出根目录
        self.outputs_root = self.root / 'outputs'
        
        # 输出子目录
        self.checkpoints_dir = self.outputs_root / 'checkpoints'
        self.csv_eval_dir = self.outputs_root / 'csv_eval'
        self.gifs_dir = self.outputs_root / 'gifs'
        self.figures_3d_dir = self.outputs_root / 'figures' / '3d'
        self.proj_xy_dir = self.outputs_root / 'figures' / 'proj_xy'
        self.proj_xz_dir = self.outputs_root / 'figures' / 'proj_xz'
        self.proj_yz_dir = self.outputs_root / 'figures' / 'proj_yz'
        self.logs_dir = self.outputs_root / 'logs'
        
        # 配置目录
        self.configs_dir = self.root / 'configs'
        
        # 源代码目录
        self.src_dir = self.root / 'src'
    
    def create_all_dirs(self):
        """创建所有必要的输出目录。"""
        directories = [
            self.checkpoints_dir,
            self.csv_eval_dir,
            self.gifs_dir,
            self.figures_3d_dir,
            self.proj_xy_dir,
            self.proj_xz_dir,
            self.proj_yz_dir,
            self.logs_dir,
            self.configs_dir,
            self.src_dir,
        ]
        
        for dir_path in directories:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ 所有输出目录已创建")
    
    def enumerate_take_directories(self) -> List[Path]:
        """
        枚举所有 Take 目录。
        
        返回：
          take_dirs: Take_005_Ball, Take_006_Ball, ... 目录列表
        """
        take_dirs = sorted([
            d for d in self.data_root.iterdir()
            if d.is_dir() and 'Take_' in d.name
        ])
        
        return take_dirs
    
    def enumerate_all_csv_files(self) -> Dict[str, List[Path]]:
        """
        枚举所有 CSV 文件。
        
        返回：
          csv_dict: 字典，键为 Take 目录名，值为该目录内的 CSV 文件列表
        """
        csv_dict = {}
        
        for take_dir in self.enumerate_take_directories():
            csv_files = sorted(take_dir.glob('*.csv'))
            csv_dict[take_dir.name] = csv_files
        
        return csv_dict
    
    def get_csv_info(self) -> Dict:
        """
        获取 CSV 文件统计信息。
        
        返回：
          info: 包含以下的字典：
            'total_files': 总文件数
            'by_take': 各 Take 下的文件数
        """
        csv_dict = self.enumerate_all_csv_files()
        
        total_files = sum(len(files) for files in csv_dict.values())
        
        return {
            'total_files': total_files,
            'by_take': {take: len(files) for take, files in csv_dict.items()},
        }
    
    def get_checkpoint_path(self, epoch: int = None, best: bool = False) -> Path:
        """
        获取 checkpoint 路径。
        
        参数：
          epoch: epoch 编号（若为 None 则忽略）
          best: 是否为最佳 checkpoint
        
        返回：
          checkpoint_path: checkpoint 文件路径
        """
        if best:
            return self.checkpoints_dir / 'best.pt'
        elif epoch is not None:
            return self.checkpoints_dir / f'checkpoint_epoch_{epoch}.pt'
        else:
            return self.checkpoints_dir / 'final_model.pt'
    
    def get_csv_eval_path(self, traj_id: str, exp_tag: str, s: int = 20) -> Path:
        """
        获取导出 CSV 的路径。
        
        参数：
          traj_id: 轨迹 ID（如 Take_005_Ball_stroke_2）
          exp_tag: 实验标签
          s: 窗口起点
        
        返回：
          csv_path: CSV 文件路径
        """
        filename = f"{traj_id}__{exp_tag}__fulltraj__eval.csv"
        return self.csv_eval_dir / filename
    
    def get_gif_path(self, traj_id: str, exp_tag: str, s: int = 20) -> Path:
        """获取 GIF 文件路径。"""
        filename = f"{traj_id}__{exp_tag}__fulltraj__roll.gif"
        return self.gifs_dir / filename
    
    def get_3d_plot_path(self, traj_id: str, exp_tag: str, s: int = 20) -> Path:
        """获取 3D 图片路径。"""
        filename = f"{traj_id}__{exp_tag}__fulltraj__last3d.png"
        return self.figures_3d_dir / filename
    
    def get_projection_path(self, traj_id: str, exp_tag: str,
                           proj_type: str = 'xy', s: int = 20) -> Path:
        """
        获取投影图路径。
        
        参数：
          traj_id: 轨迹 ID
          exp_tag: 实验标签
          proj_type: 投影类型 ('xy', 'xz', 'yz')
          s: 窗口起点
        
        返回：
          proj_path: 投影图文件路径
        """
        proj_dirs = {
            'xy': self.proj_xy_dir,
            'xz': self.proj_xz_dir,
            'yz': self.proj_yz_dir,
        }
        
        if proj_type not in proj_dirs:
            raise ValueError(f"投影类型必须是 {list(proj_dirs.keys())} 之一")
        
        filename = f"{traj_id}__{exp_tag}__fulltraj__last_{proj_type}.png"
        return proj_dirs[proj_type] / filename
    
    def get_norm_params_path(self) -> Path:
        """获取标准化参数文件路径。"""
        return self.checkpoints_dir / 'norm_params.json'
    
    def get_train_log_path(self) -> Path:
        """获取训练日志路径。"""
        return self.logs_dir / 'training_log.json'
    
    def get_val_log_path(self) -> Path:
        """获取验证日志路径。"""
        return self.logs_dir / 'validation_log.json'
    
    def get_split_info_dir(self) -> Path:
        """获取数据划分信息目录。"""
        split_dir = self.logs_dir / 'split_info'
        split_dir.mkdir(parents=True, exist_ok=True)
        return split_dir
    
    def print_structure(self):
        """打印项目目录结构。"""
        print(f"n项目结构：")
        print(f"  根目录：{self.root}")
        print(f"  数据目录：{self.data_root}")
        print(f"  输出目录：{self.outputs_root}")
        print(f"    - 模型 checkpoint：{self.checkpoints_dir}")
        print(f"    - CSV 导出：{self.csv_eval_dir}")
        print(f"    - GIF 动画：{self.gifs_dir}")
        print(f"    - 3D 图：{self.figures_3d_dir}")
        print(f"    - XY 投影：{self.proj_xy_dir}")
        print(f"    - XZ 投影：{self.proj_xz_dir}")
        print(f"    - YZ 投影：{self.proj_yz_dir}")
        print(f"    - 日志：{self.logs_dir}")


class DataFileLister:
    """数据文件列表管理。"""
    
    def __init__(self, paths: ProjectPaths):
        """初始化。"""
        self.paths = paths
    
    def list_all_trajectories(self) -> List[str]:
        """
        列出所有轨迹的 ID。
        
        返回：
          traj_ids: 轨迹 ID 列表（格式：Take_00X_Ball_stroke_N）
        """
        traj_ids = []
        
        for take_dir in self.paths.enumerate_take_directories():
            for csv_file in sorted(take_dir.glob('*.csv')):
                traj_id = csv_file.stem
                traj_ids.append(traj_id)
        
        return traj_ids
    
    def group_by_take(self) -> Dict[str, List[str]]:
        """
        按 Take 分组轨迹。
        
        返回：
          grouped: 字典，键为 Take 编号，值为该 Take 下的轨迹列表
        """
        grouped = {}
        
        for take_dir in self.paths.enumerate_take_directories():
            take_name = take_dir.name  # e.g., 'Take_005_Ball'
            traj_list = [csv_file.stem for csv_file in sorted(take_dir.glob('*.csv'))]
            grouped[take_name] = traj_list
        
        return grouped
    
    def save_to_json(self, output_path: str):
        """
        保存轨迹列表到 JSON 文件。
        
        参数：
          output_path: 输出路径
        """
        grouped = self.group_by_take()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(grouped, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 轨迹列表已保存到 {output_path}")


if __name__ == "__main__":
    # 测试路径管理
    root_dir = r"D:Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24"
    
    paths = ProjectPaths(root_dir)
    
    # 创建所有目录
    paths.create_all_dirs()
    
    # 打印结构
    paths.print_structure()
    
    # 列出 CSV 文件信息
    csv_info = paths.get_csv_info()
    print(f"nCSV 文件信息：")
    print(f"  总文件数：{csv_info['total_files']}")
    print(f"  各 Take：{csv_info['by_take']}")
    
    # 列表数据文件
    lister = DataFileLister(paths)
    all_trajs = lister.list_all_trajectories()
    print(f"n总轨迹数：{len(all_trajs)}")
    print(f"首个轨迹：{all_trajs[0]}")
