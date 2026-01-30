"""
make_gif.py (slim)

给 main_export_viz.py 使用的可视化模块（轨迹级整条）：

保留功能：
1) Rolling（默认 stride=pred_len）逐窗口展示：
   - 每个窗口：GT 的 obs 段一次性“加入并保留”
   - Pred 的 pred 段逐点“加入并保留”
   - 历史不消失（accumulated）
2) 可选封面帧：完整 GT+Pred 作为 GIF 第一帧
3) 标题显示 stroke 来源（stroke_name；若不传，会尽量自动推断）
4) 误差显示规则：
   - 有 hit（GT 或 Pred 任意存在）：显示击球点误差
     * 优先用 hit_pred_idx，否则 hit_gt_idx
   - no hit：显示倒数第三帧误差（T-3）
   - arrays 调用：若没提供 err_label，则自动用 3D 欧氏距离计算
   - CSV 调用：优先使用 CSV 的 PointError 列

并且提供 Plot3DTrajectory 以兼容：
  from src.inference.make_gif import Plot3DTrajectory
"""

import io
from pathlib import Path
from typing import Optional, Tuple, List
import re
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 小工具函数（尽量精简，但保持稳定性）
# ============================================================

def _get_first_one_index(arr: np.ndarray) -> Optional[int]:
    """返回 arr 中第一个 ==1 的索引；不存在则 None。"""
    if arr is None:
        return None
    idx = np.where(arr == 1)[0]
    return int(idx[0]) if idx.size > 0 else None


def _euclidean_3d(a: np.ndarray, b: np.ndarray) -> float:
    """三维欧氏距离。"""
    d = a - b
    return float(np.sqrt(np.sum(d * d)))


def _pick_error_index(T: int, hit_gt_idx: Optional[int], hit_pred_idx: Optional[int]) -> Tuple[str, int]:
    """
    按规则选择“显示误差用的帧索引”：
      - 有 hit：优先 pred hit，否则 gt hit
      - no hit：T-3
    """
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
    """arrays 模式：用欧氏距离自动生成误差文本。"""
    T = min(len(p_true), len(p_pred))
    mode, idx = _pick_error_index(T, hit_gt_idx, hit_pred_idx)
    v = _euclidean_3d(p_pred[idx], p_true[idx])
    prefix = "Hit error (3D)" if mode == "hit" else "Frame -3 error (3D)"
    return f"{prefix}: {v:.4f} m"


def _error_label_from_csv(df, hit_gt_idx: Optional[int], hit_pred_idx: Optional[int]) -> str:
    """CSV 模式：优先使用 PointError 列生成误差文本。"""
    if "PointError" not in df.columns:
        raise ValueError("CSV missing required column: PointError")

    T = len(df)
    mode, idx = _pick_error_index(T, hit_gt_idx, hit_pred_idx)
    v = float(df.loc[idx, "PointError"])
    prefix = "Hit error (3D)" if mode == "hit" else "Frame -3 error (3D)"
    return f"{prefix}: {v:.4f} m"


# ============================================================
# GIF 生成器
# ============================================================

class GifGenerator:
    """Rolling + accumulated + cover frame 的 3D GIF 生成器。"""

    # Colors
    GT_COLOR = "green"
    PRED_COLOR = "red"
    HIT_GT_COLOR = "blue"
    HIT_PRED_COLOR = "red"

    # Markers
    GT_MARKER = "o"
    PRED_MARKER = "x"
    HIT_MARKER = "o"

    # Sizes / widths
    GT_MARKERSIZE = 6
    PRED_MARKERSIZE = 9
    GT_LINEWIDTH = 2

    def __init__(self, dpi: int = 100, figsize: Tuple[int, int] = (10, 8)):
        self.dpi = dpi
        self.figsize = figsize

    @staticmethod
    def _compute_axis_limits(p_true: np.ndarray, p_pred: np.ndarray, pad: float = 0.01):
        """用全轨迹固定坐标轴范围，避免 GIF 抖动。"""
        x_all = np.concatenate([p_true[:, 0], p_pred[:, 0]])
        y_all = np.concatenate([p_true[:, 1], p_pred[:, 1]])
        z_all = np.concatenate([p_true[:, 2], p_pred[:, 2]])
        return (
            (float(x_all.min()) - pad, float(x_all.max()) + pad),
            (float(y_all.min()) - pad, float(y_all.max()) + pad),
            (float(z_all.min()) - pad, float(z_all.max()) + pad),
        )

    @staticmethod
    def _plot_3d_frame(
        ax,
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        frame_idx: int,
        num_frames: int,
        xlim, ylim, zlim,
        gt_visible_end: int,
        pred_visible_end: int,
        title: Optional[str],
        window_id: Optional[int],
        stage: str,
        stroke_name: Optional[str],
        err_label: Optional[str],
    ):
        """
        绘制单帧 3D 图（注意：这是 staticmethod，不能用 self）。
        """
        ax.clear()
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)

        # 组合标题
        if title is not None:
            base_title = title
        else:
            if window_id is None:
                base_title = f"Frame {frame_idx + 1}/{num_frames}"
            else:
                extra = f" - {stage}" if stage else ""
                base_title = f"Window {window_id}{extra} - Frame {frame_idx + 1}/{num_frames}"
        short_name = re.search(r"(Take_\d+_Ball_stroke_\d+)", stroke_name).group(1) if stroke_name and re.search(
            r"(Take_\d+_Ball_stroke_\d+)", stroke_name) else stroke_name
        ax.set_title(f"{base_title} | {short_name}" if short_name else base_title)

        T = len(p_true)
        gt_end = max(0, min(T, int(gt_visible_end)))
        pd_end = max(0, min(T, int(pred_visible_end)))

        # GT：累计线 + 空心点
        if gt_end > 0:
            ax.plot(
                p_true[:gt_end, 0], p_true[:gt_end, 1], p_true[:gt_end, 2],
                color=GifGenerator.GT_COLOR,
                linestyle="-",
                linewidth=GifGenerator.GT_LINEWIDTH,
                marker=GifGenerator.GT_MARKER,
                markersize=GifGenerator.GT_MARKERSIZE,
                markerfacecolor="none",
                markeredgecolor=GifGenerator.GT_COLOR,
                markeredgewidth=1.5,
                alpha=0.85,
                label="GT (accumulated)",
            )

        # Pred：累计叉号点
        if pd_end > 0:
            ax.plot(
                p_pred[:pd_end, 0], p_pred[:pd_end, 1], p_pred[:pd_end, 2],
                color=GifGenerator.PRED_COLOR,
                linestyle="None",
                marker=GifGenerator.PRED_MARKER,
                markersize=GifGenerator.PRED_MARKERSIZE,
                markeredgewidth=2,
                alpha=0.9,
                label="Prediction (accumulated)",
            )

        # hit 点（只在已可见范围内才画）
        if hit_gt_idx is not None and 0 <= int(hit_gt_idx) < T and int(hit_gt_idx) < gt_end:
            i = int(hit_gt_idx)
            ax.scatter(
                p_true[i, 0], p_true[i, 1], p_true[i, 2],
                c=GifGenerator.HIT_GT_COLOR,
                marker=GifGenerator.HIT_MARKER,
                s=120,
                edgecolors="darkblue",
                linewidth=2,
                label="Hit GT",
            )

        if hit_pred_idx is not None and 0 <= int(hit_pred_idx) < T and int(hit_pred_idx) < pd_end:
            i = int(hit_pred_idx)
            ax.scatter(
                p_pred[i, 0], p_pred[i, 1], p_pred[i, 2],
                c=GifGenerator.HIT_PRED_COLOR,
                marker=GifGenerator.HIT_MARKER,
                s=120,
                edgecolors="darkred",
                linewidth=2,
                label="Hit Pred",
            )

        # 角落文字
        txt_gt = "GT: no hit" if hit_gt_idx is None else f"GT: hit@{int(hit_gt_idx)}"
        txt_pd = "Pred: no hit" if hit_pred_idx is None else f"Pred: hit@{int(hit_pred_idx)}"
        ax.text2D(0.02, 0.95, txt_gt, transform=ax.transAxes, color=GifGenerator.GT_COLOR, fontsize=11)
        ax.text2D(0.02, 0.90, txt_pd, transform=ax.transAxes, color=GifGenerator.PRED_COLOR, fontsize=11)
        if err_label:
            ax.text2D(0.02, 0.85, err_label, transform=ax.transAxes, color="black", fontsize=11)

        ax.legend(loc="upper right", fontsize=10)

    @staticmethod
    def _render_frame_to_rgb_array(fig) -> np.ndarray:
        """matplotlib figure -> RGB numpy array。"""
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=fig.dpi, bbox_inches="tight")
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))

    @staticmethod
    def _save_gif_direct(frames: List[np.ndarray], output_path: str, duration_ms: int):
        """frames -> GIF。"""
        from PIL import Image
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            output_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )

    def generate_gif_from_csv(
        self,
        csv_path: str,
        output_path: str,
        fps: float = 10,
        obs_len: int = 20,
        pred_len: int = 20,
        stride: Optional[int] = None,
        add_cover_fulltraj: bool = True,
        hold_last_n: int = 0,
        stroke_name: Optional[str] = None,
    ):
        """
        CSV 入口：读取 PointError / Hit flags（若存在）并生成 GIF。
        """
        import pandas as pd  # 按需 import（瘦身）

        df = pd.read_csv(csv_path)
        if stroke_name is None:
            stroke_name = Path(csv_path).stem

        p_true = df[["X1", "Y1", "Z1"]].values
        p_pred = df[["X_prd", "Y_prd", "Z_prd"]].values

        hit_gt_idx = _get_first_one_index(df["HitGT_Flag"].values) if "HitGT_Flag" in df.columns else None
        hit_pred_idx = _get_first_one_index(df["HitPred_Flag"].values) if "HitPred_Flag" in df.columns else None

        err_label = _error_label_from_csv(df, hit_gt_idx, hit_pred_idx)

        self.generate_gif_from_arrays(
            p_true=p_true,
            p_pred=p_pred,
            hit_gt_idx=hit_gt_idx,
            hit_pred_idx=hit_pred_idx,
            output_path=output_path,
            fps=fps,
            obs_len=obs_len,
            pred_len=pred_len,
            stride=stride,
            add_cover_fulltraj=add_cover_fulltraj,
            hold_last_n=hold_last_n,
            stroke_name=stroke_name,
            err_label=err_label,
        )

    def generate_gif_from_arrays(
        self,
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int],
        hit_pred_idx: Optional[int],
        output_path: str,
        fps: float = 10,
        obs_len: int = 20,
        pred_len: int = 20,
        stride: Optional[int] = None,
        add_cover_fulltraj: bool = True,
        hold_last_n: int = 0,
        # 这两个参数对你的 pipeline 是“可选增强”；不传也能跑
        stroke_name: Optional[str] = None,
        err_label: Optional[str] = None,
    ):
        """
        arrays 入口：你的 main_export_viz.py 就是调用这个。
        若 err_label=None，会自动用欧氏距离算出来并显示。
        """
        p_true = np.asarray(p_true, dtype=np.float32)
        p_pred = np.asarray(p_pred, dtype=np.float32)

        T = min(len(p_true), len(p_pred))
        if T < 2:
            raise ValueError(f"Trajectory too short: T={T}")
        p_true = p_true[:T]
        p_pred = p_pred[:T]

        # 自动推断 stroke 名：不改你 main_export_viz.py 也能在标题里显示来源
        if stroke_name is None:
            stroke_name = Path(output_path).stem

        # 自动误差文本
        if err_label is None:
            err_label = _error_label_from_arrays(p_true, p_pred, hit_gt_idx, hit_pred_idx)

        obs_len = int(obs_len)
        pred_len = int(pred_len)
        if stride is None:
            stride = pred_len
        stride = int(stride)

        need = obs_len + pred_len
        max_s = T - need
        if max_s < 0:
            raise ValueError(f"T={T} is too short for rolling: need at least obs_len+pred_len={need}")

        hold_last_n = max(0, int(hold_last_n))
        duration_ms = int(round(1000.0 / float(fps)))

        xlim, ylim, zlim = self._compute_axis_limits(p_true, p_pred, pad=0.01)
        window_starts = list(range(0, max_s + 1, stride))

        base_frames = len(window_starts) * (1 + pred_len)
        cover_frames = 1 if add_cover_fulltraj else 0
        num_frames = base_frames + cover_frames

        frames: List[np.ndarray] = []
        frame_counter = 0

        # 1) 封面帧：完整轨迹
        if add_cover_fulltraj:
            fig = plt.figure(figsize=self.figsize, dpi=self.dpi)
            ax = fig.add_subplot(111, projection="3d")
            self._plot_3d_frame(
                ax=ax,
                p_true=p_true,
                p_pred=p_pred,
                hit_gt_idx=hit_gt_idx,
                hit_pred_idx=hit_pred_idx,
                frame_idx=frame_counter,
                num_frames=num_frames,
                xlim=xlim, ylim=ylim, zlim=zlim,
                gt_visible_end=T,
                pred_visible_end=T,
                title="Full Trajectory (Cover)",
                window_id=None,
                stage="",
                stroke_name=stroke_name,
                err_label=err_label,
            )
            frames.append(self._render_frame_to_rgb_array(fig))
            plt.close(fig)
            frame_counter += 1

        # 2) Rolling + Accumulated
        gt_visible_end = 0
        pred_visible_end = 0

        for w_id, s in enumerate(window_starts, start=1):
            # GT appear
            gt_visible_end = max(gt_visible_end, s + obs_len)
            fig = plt.figure(figsize=self.figsize, dpi=self.dpi)
            ax = fig.add_subplot(111, projection="3d")
            self._plot_3d_frame(
                ax=ax,
                p_true=p_true,
                p_pred=p_pred,
                hit_gt_idx=hit_gt_idx,
                hit_pred_idx=hit_pred_idx,
                frame_idx=frame_counter,
                num_frames=num_frames,
                xlim=xlim, ylim=ylim, zlim=zlim,
                gt_visible_end=gt_visible_end,
                pred_visible_end=pred_visible_end,
                title=None,
                window_id=w_id,
                stage="GT appear",
                stroke_name=stroke_name,
                err_label=err_label,
            )
            frames.append(self._render_frame_to_rgb_array(fig))
            plt.close(fig)
            frame_counter += 1

            # Pred progressive
            for k in range(1, pred_len + 1):
                pred_visible_end = max(pred_visible_end, s + obs_len + k)
                fig = plt.figure(figsize=self.figsize, dpi=self.dpi)
                ax = fig.add_subplot(111, projection="3d")
                self._plot_3d_frame(
                    ax=ax,
                    p_true=p_true,
                    p_pred=p_pred,
                    hit_gt_idx=hit_gt_idx,
                    hit_pred_idx=hit_pred_idx,
                    frame_idx=frame_counter,
                    num_frames=num_frames,
                    xlim=xlim, ylim=ylim, zlim=zlim,
                    gt_visible_end=gt_visible_end,
                    pred_visible_end=pred_visible_end,
                    title=None,
                    window_id=w_id,
                    stage=f"Pred +{k}/{pred_len}",
                    stroke_name=stroke_name,
                    err_label=err_label,
                )
                frames.append(self._render_frame_to_rgb_array(fig))
                plt.close(fig)
                frame_counter += 1

        # 末尾停留
        if hold_last_n > 0 and frames:
            last = frames[-1]
            for _ in range(hold_last_n):
                frames.append(last.copy())

        # 保存
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._save_gif_direct(frames, output_path, duration_ms)

        print(
            f"✓ GIF saved: {output_path} "
            f"(frames={len(frames)}, fps={fps}, obs={obs_len}, pred={pred_len}, stride={stride}, cover={add_cover_fulltraj})"
        )


# ============================================================
# Static 3D plot helper (required by main_export_viz.py)
# ============================================================

class Plot3DTrajectory:
    """
    兼容 main_export_viz.py 的静态 3D 轨迹图绘制器：
      from src.inference.make_gif import Plot3DTrajectory
    """

    @staticmethod
    def plot_trajectories(
        p_true: np.ndarray,
        p_pred: np.ndarray,
        hit_gt_idx: Optional[int] = None,
        hit_pred_idx: Optional[int] = None,
        title: str = "3D Trajectory",
        output_path: Optional[str] = None,
        stroke_name: Optional[str] = None,
        err_label: Optional[str] = None,
    ):
        p_true = np.asarray(p_true)
        p_pred = np.asarray(p_pred)
        T = min(len(p_true), len(p_pred))
        if T <= 0:
            raise ValueError("Empty trajectory: p_true/p_pred length is 0")
        p_true = p_true[:T]
        p_pred = p_pred[:T]

        # 自动补 stroke / error（与 GIF 逻辑一致）
        if stroke_name is None and output_path:
            stroke_name = Path(output_path).stem
        if err_label is None:
            err_label = _error_label_from_arrays(p_true, p_pred, hit_gt_idx, hit_pred_idx)

        fig = plt.figure(figsize=(10, 8), dpi=100)
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(
            p_true[:, 0], p_true[:, 1], p_true[:, 2],
            color="green", linestyle="-", linewidth=2,
            marker="o", markersize=6,
            markerfacecolor="none", markeredgecolor="green", markeredgewidth=1.5,
            alpha=0.85, label="GT",
        )
        ax.plot(
            p_pred[:, 0], p_pred[:, 1], p_pred[:, 2],
            color="red", linestyle="None",
            marker="x", markersize=9, markeredgewidth=2,
            alpha=0.8, label="Prediction",
        )

        if hit_gt_idx is not None and 0 <= int(hit_gt_idx) < T:
            i = int(hit_gt_idx)
            ax.scatter(
                p_true[i, 0], p_true[i, 1], p_true[i, 2],
                c="blue", marker="o", s=150,
                edgecolors="darkblue", linewidth=2, label="Hit GT",
            )
        if hit_pred_idx is not None and 0 <= int(hit_pred_idx) < T:
            i = int(hit_pred_idx)
            ax.scatter(
                p_pred[i, 0], p_pred[i, 1], p_pred[i, 2],
                c="red", marker="o", s=150,
                edgecolors="darkred", linewidth=2, label="Hit Pred",
            )

        txt_gt = "GT: no hit" if hit_gt_idx is None else f"GT: hit@{int(hit_gt_idx)}"
        txt_pd = "Pred: no hit" if hit_pred_idx is None else f"Pred: hit@{int(hit_pred_idx)}"
        ax.text2D(0.02, 0.95, txt_gt, transform=ax.transAxes, color="green", fontsize=11)
        ax.text2D(0.02, 0.90, txt_pd, transform=ax.transAxes, color="red", fontsize=11)
        ax.text2D(0.02, 0.85, err_label, transform=ax.transAxes, color="black", fontsize=11)

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        ax.set_title(title)
        ax.legend()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=100, bbox_inches="tight")
            print(f"✓ Image saved: {output_path}")
        else:
            plt.show()

        plt.close(fig)
