"""
导出 CSV 模块（轨迹级整条导出版）

职责：
  1. 将预测结果与真实结果逐帧对齐并导出为 CSV（行数 = 轨迹长度 T）
  2. CSV 列包括：
     Frame#, Time, X1, Y1, Z1, X_prd, Y_prd, Z_prd, PointError, HitGT_Flag, HitPred_Flag

说明：
  - 不再固定 21 行窗口（不再使用 s=20 的窗口导出）
  - 若你希望跳过前段“用 GT 填充”的部分，请在调用 export 时先裁剪 p_true/p_pred/frame_info，
    或者自行在此文件里增加 valid_start_idx 参数做裁剪。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
from src.losses.hitpoint import HitpointDetector
import traceback


class CSVExporter:
    """CSV 导出器（整条轨迹）。"""

    HIT_PLANE_Z = 1.5

    @staticmethod
    def export_single_trajectory(
        traj_id: str,
        p_true: np.ndarray,
        p_pred: np.ndarray,
        frame_info: pd.DataFrame,
    ) -> Optional[pd.DataFrame]:
        """
        导出单个轨迹的预测结果（整条轨迹）。

        参数：
          traj_id: 轨迹 ID
          p_true: 真实绝对位置，shape=(T, 3)
          p_pred: 预测绝对位置，shape=(T, 3)
          frame_info: DataFrame，至少包含 Frame#, Time，两列长度应为 T

        返回：
          result_df: 导出的 DataFrame；若长度不匹配/过短则返回 None
        """
        if p_true is None or p_pred is None or frame_info is None:
            print(f"⊘ 跳过 {traj_id}（输入为空）")
            return None

        p_true = np.asarray(p_true)
        p_pred = np.asarray(p_pred)

        T_true = int(p_true.shape[0]) if p_true.ndim == 2 else 0
        T_pred = int(p_pred.shape[0]) if p_pred.ndim == 2 else 0
        T_info = int(len(frame_info))

        if T_true == 0 or T_pred == 0 or T_info == 0:
            print(f"⊘ 跳过 {traj_id}（长度为0）")
            return None

        # 对齐长度：取三者最短，避免越界（更鲁棒）
        T = min(T_true, T_pred, T_info)

        if T < 2:
            print(f"⊘ 跳过 {traj_id}（长度过短：T={T}）")
            return None

        p_true_aligned = p_true[:T, :]
        p_pred_aligned = p_pred[:T, :]
        frame_info_aligned = frame_info.iloc[:T]

        # PointError
        point_errors = np.sqrt(np.sum((p_pred_aligned - p_true_aligned) ** 2, axis=1))

        # 检测击球点（整条轨迹）
        hit_idx_true = HitpointDetector.detect_hit_in_trajectory(p_true_aligned, CSVExporter.HIT_PLANE_Z)
        hit_idx_pred = HitpointDetector.detect_hit_in_trajectory(p_pred_aligned, CSVExporter.HIT_PLANE_Z)

        hit_gt_flag = np.zeros(T, dtype=int)
        hit_pred_flag = np.zeros(T, dtype=int)

        if hit_idx_true is not None and 0 <= int(hit_idx_true) < T:
            hit_gt_flag[int(hit_idx_true)] = 1
        if hit_idx_pred is not None and 0 <= int(hit_idx_pred) < T:
            hit_pred_flag[int(hit_idx_pred)] = 1

        # 构建 DataFrame
        # 兼容列名可能的细微差异：Frame# / Frame / frame 等（可按你数据实际情况调整）
        if "Frame#" not in frame_info_aligned.columns or "Time" not in frame_info_aligned.columns:
            raise KeyError(f"{traj_id} frame_info 缺少必要列 Frame#/Time，现有列：{list(frame_info_aligned.columns)}")

        result_df = pd.DataFrame({
            "Frame#": frame_info_aligned["Frame#"].values,
            "Time": frame_info_aligned["Time"].values,
            "X1": p_true_aligned[:, 0],
            "Y1": p_true_aligned[:, 1],
            "Z1": p_true_aligned[:, 2],
            "X_prd": p_pred_aligned[:, 0],
            "Y_prd": p_pred_aligned[:, 1],
            "Z_prd": p_pred_aligned[:, 2],
            "PointError": point_errors,
            "HitGT_Flag": hit_gt_flag,
            "HitPred_Flag": hit_pred_flag,
        })

        return result_df

    @staticmethod
    def export_batch_trajectories(
        trajectory_results: Dict[str, Dict],
        output_dir: str,
        exp_tag: str = "lstm_seq2seq_obs20_pred20_deltaOnly_m",
    ) -> Dict[str, object]:
        """
        批量导出轨迹结果（整条轨迹）。

        参数：
          trajectory_results: 字典，键为 traj_id，值包含 p_true, p_pred, frame_info
          output_dir: 输出目录
          exp_tag: 实验标签（用于命名）

        返回：
          export_log: 记录 success/skipped/failed
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        export_log = {
            "success": [],
            "skipped": [],
            "failed": [],
        }

        for traj_id, result in trajectory_results.items():
            try:
                p_true = result.get("p_true")
                p_pred = result.get("p_pred")
                frame_info = result.get("frame_info")

                export_df = CSVExporter.export_single_trajectory(traj_id, p_true, p_pred, frame_info)

                if export_df is None:
                    export_log["skipped"].append(traj_id)
                    print(f"⊘ 跳过 {traj_id}（长度不足或数据不完整）")
                    continue

                new_csv_name = f"{traj_id}__{exp_tag}__eval_fulltraj.csv"
                new_csv_path = output_dir / new_csv_name

                export_df.to_csv(new_csv_path, index=False)

                export_log["success"].append({
                    "trajectory_id": traj_id,
                    "file_name": new_csv_name,
                    "output_path": str(new_csv_path),
                    "num_rows": int(len(export_df)),
                })

                print(f"✓ 已导出 {traj_id} → {new_csv_name}（行数={len(export_df)}）")

            except Exception as e:
                export_log["failed"].append(traj_id)
                print(f"✗ 导出失败 {traj_id}: {e}")
                traceback.print_exc()

        print("\n导出总结：")
        print(f"  成功：{len(export_log['success'])} 个")
        print(f"  跳过：{len(export_log['skipped'])} 个")
        print(f"  失败：{len(export_log['failed'])} 个")

        return export_log


class CSVLoader:
    """从导出的 CSV 加载数据（用于可视化和分析）。"""

    @staticmethod
    def load_eval_csv(csv_path: str) -> Dict:
        df = pd.read_csv(csv_path)

        p_true = df[["X1", "Y1", "Z1"]].values
        p_pred = df[["X_prd", "Y_prd", "Z_prd"]].values

        hit_gt_flag = df["HitGT_Flag"].values
        hit_pred_flag = df["HitPred_Flag"].values

        point_errors = df["PointError"].values
        mean_error = float(np.mean(point_errors)) if len(point_errors) > 0 else float("nan")
        max_error = float(np.max(point_errors)) if len(point_errors) > 0 else float("nan")

        hit_idx_gt = np.where(hit_gt_flag == 1)[0]
        hit_idx_pred = np.where(hit_pred_flag == 1)[0]

        hit_gt = int(hit_idx_gt[0]) if len(hit_idx_gt) > 0 else None
        hit_pred = int(hit_idx_pred[0]) if len(hit_idx_pred) > 0 else None

        return {
            "p_true": p_true,
            "p_pred": p_pred,
            "point_errors": point_errors,
            "mean_error": mean_error,
            "max_error": max_error,
            "hit_gt_idx": hit_gt,
            "hit_pred_idx": hit_pred,
            "frame_info": df[["Frame#", "Time"]],
            "dataframe": df,
        }
