"""
推理、导出与可视化主程序（轨迹级版本）

职责：
  1. 加载训练好的最优模型
  2. 对所有轨迹进行“整条轨迹滚动推理”
  3. 导出 CSV 评估文件（每条轨迹一个 CSV，行数 = 轨迹长度 T）
  4. 生成 GIF 和投影图可视化（整条轨迹）
"""

import sys
from typing import Dict
import numpy as np

# 导入自定义模块（按 src 包结构）
from src.data.read_csv_and_convert import load_all_trajectories, validate_trajectory_length

from src.inference.predict_best import BestModelPredictor, InferenceEngine
from src.inference.export_csv import CSVExporter
from src.inference.make_gif import GifGenerator
from src.inference.plot_last_proj import ProjectionPlotter

from src.utils.paths import ProjectPaths
from src.utils.metrics import PointErrorMetric


class ExportAndVisualizationPipeline:
    """导出与可视化流程管理器（轨迹级）。"""

    def __init__(
        self,
        project_root: str,
        checkpoint_path: str = None,
        exp_tag: str = "lstm_seq2seq_obs20_pred20_deltaOnly_m",
    ):
        self.paths = ProjectPaths(project_root)
        self.exp_tag = exp_tag

        # 创建输出目录
        self.paths.create_all_dirs()

        # 确定 checkpoint 路径
        if checkpoint_path is None:
            checkpoint_path = str(self.paths.get_checkpoint_path(best=True))

        self.checkpoint_path = checkpoint_path
        self.norm_params_path = str(self.paths.get_norm_params_path())

    def run(self):
        print("=" * 60)
        print("推理、导出与可视化流程（轨迹级整条）")
        print("=" * 60)

        # 1. 加载数据
        print("\n步骤 1：加载数据...")
        trajectories = load_all_trajectories(str(self.paths.data_root))
        valid_trajectories = validate_trajectory_length(trajectories)
        print(f"✓ 已加载 {len(valid_trajectories)} 条有效轨迹")

        # 2. 初始化推理器
        print("\n步骤 2：初始化推理器...")
        predictor = BestModelPredictor(self.checkpoint_path, self.norm_params_path)
        engine = InferenceEngine(predictor, valid_trajectories)
        print("✓ 推理器初始化完毕")

        # 3. 推理（整条轨迹）
        print("\n步骤 3：对所有轨迹进行整条滚动推理...")
        inference_results = engine.predict_all_trajectories()  # 不再传 s=20
        print(f"✓ 推理完毕：{len(inference_results)} 条轨迹")

        # 4. 导出 CSV（整条轨迹）
        print("\n步骤 4：导出评估 CSV（整条轨迹）...")
        trajectory_results_for_export = {}
        for traj_id, result in inference_results.items():
            traj = valid_trajectories[traj_id]
            trajectory_results_for_export[traj_id] = {
                "p_true": result["p_true"],       # (T,3)
                "p_pred": result["p_pred"],       # (T,3)
                "frame_info": traj["frame_info"], # 期望长度 T
            }

        export_log = CSVExporter.export_batch_trajectories(
            trajectory_results_for_export,
            str(self.paths.csv_eval_dir),
            self.exp_tag,
        )
        print("✓ CSV 导出完毕")

        # 5. 生成可视化
        print("\n步骤 5：生成可视化（GIF 和投影图，整条轨迹）...")
        self._generate_visualizations(inference_results, export_log)
        print("✓ 可视化生成完毕")

        # 6. 计算评估指标
        print("\n步骤 6：计算评估指标...")
        self._compute_metrics(inference_results)
        print("✓ 评估指标计算完毕")

        print("\n" + "=" * 60)
        print("流程完成！")
        print("=" * 60)

    def _generate_visualizations(self, inference_results: Dict, export_log: Dict):
        gif_gen = GifGenerator()

        for export_item in export_log["success"]:
            traj_id = export_item["trajectory_id"]
            result = inference_results.get(traj_id)

            if result is None:
                print(f"⊘ 跳过 {traj_id}（推理结果缺失）")
                continue

            p_true = result["p_true"]  # (T,3)
            p_pred = result["p_pred"]  # (T,3)

            # 检测击球点
            from src.losses.hitpoint import HitpointDetector
            hit_gt_idx = HitpointDetector.detect_hit_in_trajectory(p_true, 1.5)
            hit_pred_idx = HitpointDetector.detect_hit_in_trajectory(p_pred, 1.5)

            # 生成 GIF
            gif_path = self.paths.get_gif_path(traj_id, self.exp_tag)
            gif_gen.generate_gif_from_arrays(
                p_true, p_pred, hit_gt_idx, hit_pred_idx, str(gif_path)
            )

            # 生成 3D 图
            plot_3d_path = self.paths.get_3d_plot_path(traj_id, self.exp_tag)
            from src.inference.make_gif import Plot3DTrajectory
            Plot3DTrajectory.plot_trajectories(
                p_true, p_pred, hit_gt_idx, hit_pred_idx,
                title=f"3D Trajectory - {traj_id}",
                output_path=str(plot_3d_path),
            )

            # 生成投影图
            for proj_type in ["xy", "xz", "yz"]:
                proj_path = self.paths.get_projection_path(traj_id, self.exp_tag, proj_type)

                if proj_type == "xy":
                    ProjectionPlotter.plot_xy_projection(
                        p_true, p_pred, hit_gt_idx, hit_pred_idx, str(proj_path)
                    )
                elif proj_type == "xz":
                    ProjectionPlotter.plot_xz_projection(
                        p_true, p_pred, hit_gt_idx, hit_pred_idx, str(proj_path)
                    )
                elif proj_type == "yz":
                    ProjectionPlotter.plot_yz_projection(
                        p_true, p_pred, hit_gt_idx, hit_pred_idx, str(proj_path)
                    )

            print(f"✓ {traj_id} 的可视化已生成（整条轨迹）")

    def _compute_metrics(self, inference_results: Dict):
        all_point_errors = []

        for traj_id, result in inference_results.items():
            p_true = result["p_true"]
            p_pred = result["p_pred"]
            valid_start_idx = int(result.get("valid_start_idx", 0))

            # 建议跳过前 valid_start_idx（因为那段是用 GT 填的，误差=0 会影响统计）
            p_true_eval = p_true[valid_start_idx:]
            p_pred_eval = p_pred[valid_start_idx:]

            if len(p_true_eval) <= 0:
                continue

            errors = PointErrorMetric.compute_point_error(p_true_eval, p_pred_eval)
            all_point_errors.extend(errors)

        all_point_errors = np.array(all_point_errors, dtype=np.float64)

        print("\n评估指标统计（已跳过每条轨迹前 valid_start_idx 段）：")
        print(f"  总数据点：{len(all_point_errors)}")
        print(f"  平均 PointError：{np.mean(all_point_errors):.6f} m")
        print(f"  中位数 PointError：{np.median(all_point_errors):.6f} m")
        print(f"  最大 PointError：{np.max(all_point_errors):.6f} m")
        print(f"  最小 PointError：{np.min(all_point_errors):.6f} m")
        print(f"  标准差 PointError：{np.std(all_point_errors):.6f} m")

        q25 = np.percentile(all_point_errors, 25)
        q75 = np.percentile(all_point_errors, 75)
        print(f"  25% 分位数：{q25:.6f} m")
        print(f"  75% 分位数：{q75:.6f} m")


def main():
    project_root = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24"
    checkpoint_path = None  # 自动查找最优 checkpoint
    exp_tag = "lstm_seq2seq_obs20_pred20_deltaOnly_m"

    pipeline = ExportAndVisualizationPipeline(
        project_root=project_root,
        checkpoint_path=checkpoint_path,
        exp_tag=exp_tag,
    )

    try:
        pipeline.run()
    except Exception as e:
        print(f"\n错误：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
