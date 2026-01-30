"""
plot_last_proj.py (slim)

兼容 main_export_viz.py 的投影可视化模块。

main_export_viz.py 期望接口：
  ProjectionPlotter.plot_xy_projection(p_true, p_pred, hit_gt_idx, hit_pred_idx, output_path)
  ProjectionPlotter.plot_xz_projection(...)
  ProjectionPlotter.plot_yz_projection(...)

保留/实现的功能：
- 画 XY / XZ / YZ 投影
- 标注 hit 信息（GT/Pred 的 hit idx）
- 标注误差：
    * 有 hit：优先 pred hit，否则 gt hit，对应帧的 3D 欧氏误差
    * no hit：倒数第三帧 (T-3) 的 3D 欧氏误差
- 标题包含 stroke 来源（自动用 output_path stem）

说明：
- 这个瘦身版不再提供 CLI，也不依赖 pandas。
- 若你仍需要“从 CSV 读取 PointError 画图”的功能，可以再加一个 CSV 入口函数（但你的 pipeline 当前不需要）。
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 小工具函数
# ============================================================

def _euclidean_3d(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(np.sqrt(np.sum(d * d)))


def _pick_error_index(T: int, hit_gt_idx: Optional[int], hit_pred_idx: Optional[int]) -> Tuple[str, int]:
    if (hit_gt_idx is not None) or (hit_pred_idx is not None):
        idx = int(hit_pred_idx) if hit_pred_idx is not None else int(hit_gt_idx)
        idx = max(0, min(T - 1, idx))
        return "hit", idx
    idx = max(0, T - 3)
    return "last3", idx


def _error_label_from_arrays(
    p_true: np.ndarray,
    p_pred: np.ndarray,
    hit_gt_idx: Optional[int],
    hit_pred_idx: Optional[int],
) -> str:
    T = min(len(p_true), len(p_pred))
    mode, idx = _pick_error_index(T, hit_gt_idx, hit_pred_idx)
    v = _euclidean_3d(p_pred[idx], p_true[idx])
    prefix = "Hit error (3D)" if mode == "hit" else "Frame -3 error (3D)"
    return f"{prefix}: {v:.4f} m"


# ============================================================
# 投影绘图
# ============================================================

class ProjectionPlotter:
    """
    保留你原先的绘图风格，并补齐 main_export_viz.py 需要的方法名：
      plot_xy_projection / plot_xz_projection / plot_yz_projection

    同时内部仍提供更通用的 plot_xy/plot_xz/plot_yz（带更多可选参数）。
    """

    GT_COLOR = "green"
    PRED_COLOR = "red"
    HIT_GT_COLOR = "blue"
    HIT_PRED_COLOR = "red"

    GT_MARKER = "o"
    PRED_MARKER = "x"
    HIT_MARKER = "o"

    GT_MARKERSIZE = 100
    PRED_MARKERSIZE = 100
    HIT_MARKERSIZE = 200

    @staticmethod
    def _annotate(ax, hit_gt_idx, hit_pred_idx, err_label: Optional[str]):
        txt_gt = "GT: no hit" if hit_gt_idx is None else f"GT: hit@{int(hit_gt_idx)}"
        txt_pd = "Pred: no hit" if hit_pred_idx is None else f"Pred: hit@{int(hit_pred_idx)}"
        ax.text(0.02, 0.97, txt_gt, transform=ax.transAxes, color="green", fontsize=11, va="top")
        ax.text(0.02, 0.92, txt_pd, transform=ax.transAxes, color="red", fontsize=11, va="top")
        if err_label:
            ax.text(0.02, 0.87, err_label, transform=ax.transAxes, color="black", fontsize=11, va="top")

    @staticmethod
    def _base_style(ax, xlabel: str, ylabel: str, title: str, stroke_name: Optional[str]):
        ax.set_xlabel(f"{xlabel} (m)", fontsize=12)
        ax.set_ylabel(f"{ylabel} (m)", fontsize=12)
        ax.set_title(f"{title} | {stroke_name}" if stroke_name else title, fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="box")

    # ----------------------------
    # 通用绘图（带 stroke_name/err_label）
    # ----------------------------

    @staticmethod
    def plot_xy(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
        stroke_name: Optional[str] = None,
        err_label: Optional[str] = None,
    ):
        p_true = np.asarray(p_true)
        p_pred = np.asarray(p_pred)
        T = min(len(p_true), len(p_pred))
        p_true = p_true[:T]
        p_pred = p_pred[:T]

        if stroke_name is None:
            stroke_name = Path(output_path).stem
        if err_label is None:
            err_label = _error_label_from_arrays(p_true, p_pred, hit_gt_idx, hit_pred_idx)

        fig, ax = plt.subplots(figsize=(10, 8), dpi=100)

        ax.scatter(
            p_true[:, 0], p_true[:, 1],
            c=ProjectionPlotter.GT_COLOR, marker=ProjectionPlotter.GT_MARKER, s=ProjectionPlotter.GT_MARKERSIZE,
            label="GT", alpha=0.6, edgecolors="darkgreen", linewidth=1
        )
        ax.plot(p_true[:, 0], p_true[:, 1], "g-", alpha=0.3, linewidth=1)

        ax.scatter(
            p_pred[:, 0], p_pred[:, 1],
            c=ProjectionPlotter.PRED_COLOR, marker=ProjectionPlotter.PRED_MARKER, s=ProjectionPlotter.PRED_MARKERSIZE,
            label="Prediction", alpha=0.8
        )
        ax.plot(p_pred[:, 0], p_pred[:, 1], "r--", alpha=0.3, linewidth=1)

        if hit_gt_idx is not None and 0 <= int(hit_gt_idx) < T:
            i = int(hit_gt_idx)
            ax.scatter(
                p_true[i, 0], p_true[i, 1],
                c=ProjectionPlotter.HIT_GT_COLOR, marker=ProjectionPlotter.HIT_MARKER, s=ProjectionPlotter.HIT_MARKERSIZE,
                label="Hit GT", edgecolors="darkblue", linewidth=2
            )
        if hit_pred_idx is not None and 0 <= int(hit_pred_idx) < T:
            i = int(hit_pred_idx)
            ax.scatter(
                p_pred[i, 0], p_pred[i, 1],
                c=ProjectionPlotter.HIT_PRED_COLOR, marker=ProjectionPlotter.HIT_MARKER, s=ProjectionPlotter.HIT_MARKERSIZE,
                label="Hit Pred", edgecolors="darkred", linewidth=2
            )

        ProjectionPlotter._annotate(ax, hit_gt_idx, hit_pred_idx, err_label)
        ProjectionPlotter._base_style(ax, "X", "Y", "XY Projection", stroke_name)
        ax.legend(fontsize=10)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved: {output_path}")

    @staticmethod
    def plot_xz(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
        stroke_name: Optional[str] = None,
        err_label: Optional[str] = None,
    ):
        p_true = np.asarray(p_true)
        p_pred = np.asarray(p_pred)
        T = min(len(p_true), len(p_pred))
        p_true = p_true[:T]
        p_pred = p_pred[:T]

        if stroke_name is None:
            stroke_name = Path(output_path).stem
        if err_label is None:
            err_label = _error_label_from_arrays(p_true, p_pred, hit_gt_idx, hit_pred_idx)

        fig, ax = plt.subplots(figsize=(10, 8), dpi=100)

        ax.scatter(
            p_true[:, 0], p_true[:, 2],
            c=ProjectionPlotter.GT_COLOR, marker=ProjectionPlotter.GT_MARKER, s=ProjectionPlotter.GT_MARKERSIZE,
            label="GT", alpha=0.6, edgecolors="darkgreen", linewidth=1
        )
        ax.plot(p_true[:, 0], p_true[:, 2], "g-", alpha=0.3, linewidth=1)

        ax.scatter(
            p_pred[:, 0], p_pred[:, 2],
            c=ProjectionPlotter.PRED_COLOR, marker=ProjectionPlotter.PRED_MARKER, s=ProjectionPlotter.PRED_MARKERSIZE,
            label="Prediction", alpha=0.8
        )
        ax.plot(p_pred[:, 0], p_pred[:, 2], "r--", alpha=0.3, linewidth=1)

        if hit_gt_idx is not None and 0 <= int(hit_gt_idx) < T:
            i = int(hit_gt_idx)
            ax.scatter(
                p_true[i, 0], p_true[i, 2],
                c=ProjectionPlotter.HIT_GT_COLOR, marker=ProjectionPlotter.HIT_MARKER, s=ProjectionPlotter.HIT_MARKERSIZE,
                label="Hit GT", edgecolors="darkblue", linewidth=2
            )
        if hit_pred_idx is not None and 0 <= int(hit_pred_idx) < T:
            i = int(hit_pred_idx)
            ax.scatter(
                p_pred[i, 0], p_pred[i, 2],
                c=ProjectionPlotter.HIT_PRED_COLOR, marker=ProjectionPlotter.HIT_MARKER, s=ProjectionPlotter.HIT_MARKERSIZE,
                label="Hit Pred", edgecolors="darkred", linewidth=2
            )

        ProjectionPlotter._annotate(ax, hit_gt_idx, hit_pred_idx, err_label)
        ProjectionPlotter._base_style(ax, "X", "Z", "XZ Projection", stroke_name)
        ax.legend(fontsize=10)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved: {output_path}")

    @staticmethod
    def plot_yz(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
        stroke_name: Optional[str] = None,
        err_label: Optional[str] = None,
    ):
        p_true = np.asarray(p_true)
        p_pred = np.asarray(p_pred)
        T = min(len(p_true), len(p_pred))
        p_true = p_true[:T]
        p_pred = p_pred[:T]

        if stroke_name is None:
            stroke_name = Path(output_path).stem
        if err_label is None:
            err_label = _error_label_from_arrays(p_true, p_pred, hit_gt_idx, hit_pred_idx)

        fig, ax = plt.subplots(figsize=(10, 8), dpi=100)

        ax.scatter(
            p_true[:, 1], p_true[:, 2],
            c=ProjectionPlotter.GT_COLOR, marker=ProjectionPlotter.GT_MARKER, s=ProjectionPlotter.GT_MARKERSIZE,
            label="GT", alpha=0.6, edgecolors="darkgreen", linewidth=1
        )
        ax.plot(p_true[:, 1], p_true[:, 2], "g-", alpha=0.3, linewidth=1)

        ax.scatter(
            p_pred[:, 1], p_pred[:, 2],
            c=ProjectionPlotter.PRED_COLOR, marker=ProjectionPlotter.PRED_MARKER, s=ProjectionPlotter.PRED_MARKERSIZE,
            label="Prediction", alpha=0.8
        )
        ax.plot(p_pred[:, 1], p_pred[:, 2], "r--", alpha=0.3, linewidth=1)

        if hit_gt_idx is not None and 0 <= int(hit_gt_idx) < T:
            i = int(hit_gt_idx)
            ax.scatter(
                p_true[i, 1], p_true[i, 2],
                c=ProjectionPlotter.HIT_GT_COLOR, marker=ProjectionPlotter.HIT_MARKER, s=ProjectionPlotter.HIT_MARKERSIZE,
                label="Hit GT", edgecolors="darkblue", linewidth=2
            )
        if hit_pred_idx is not None and 0 <= int(hit_pred_idx) < T:
            i = int(hit_pred_idx)
            ax.scatter(
                p_pred[i, 1], p_pred[i, 2],
                c=ProjectionPlotter.HIT_PRED_COLOR, marker=ProjectionPlotter.HIT_MARKER, s=ProjectionPlotter.HIT_MARKERSIZE,
                label="Hit Pred", edgecolors="darkred", linewidth=2
            )

        ProjectionPlotter._annotate(ax, hit_gt_idx, hit_pred_idx, err_label)
        ProjectionPlotter._base_style(ax, "Y", "Z", "YZ Projection", stroke_name)
        ax.legend(fontsize=10)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved: {output_path}")

    # ----------------------------
    # 兼容 main_export_viz.py 的旧方法名（只做转发 + 自动补参）
    # ----------------------------

    @staticmethod
    def plot_xy_projection(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
    ):
        ProjectionPlotter.plot_xy(p_true, p_pred, hit_gt_idx, hit_pred_idx, output_path)

    @staticmethod
    def plot_xz_projection(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
    ):
        ProjectionPlotter.plot_xz(p_true, p_pred, hit_gt_idx, hit_pred_idx, output_path)

    @staticmethod
    def plot_yz_projection(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
    ):
        ProjectionPlotter.plot_yz(p_true, p_pred, hit_gt_idx, hit_pred_idx, output_path)
