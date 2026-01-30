import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ====== 配置 ======
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "sliced_data_ori")
OUT_DIR = os.path.join(BASE_DIR, "outputs_ori", "figures_gt_3d")
SHOW_FIG = False          # True: 逐张弹窗显示；False: 只保存
MAX_FILES = None          # None: 全部；或填整数限制数量（调试用）
DPI = 160

# 列名（你的GT列就是这些）
COLS = ["X1", "Y1", "Z1"]

# ====== 主逻辑 ======
def plot_one(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)

    # 兼容列名两侧可能有空格
    df.columns = [c.strip() for c in df.columns]

    for c in COLS:
        if c not in df.columns:
            raise ValueError(f"{os.path.basename(csv_path)} 缺少列: {c}, 实际列: {list(df.columns)}")

    # 转数值，剔除非数值/缺失
    x = pd.to_numeric(df["X1"], errors="coerce")
    y = pd.to_numeric(df["Y1"], errors="coerce")
    z = pd.to_numeric(df["Z1"], errors="coerce")
    m = x.notna() & y.notna() & z.notna()
    x, y, z = x[m].to_numpy(), y[m].to_numpy(), z[m].to_numpy()

    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(x, y, z, color="green", linewidth=2, label="GT")
    ax.scatter(x[0], y[0], z[0], color="black", s=25, label="start")
    ax.scatter(x[-1], y[-1], z[-1], color="blue", s=25, label="end")

    title = os.path.splitext(os.path.basename(csv_path))[0]
    ax.set_title(f"GT 3D Trajectory - {title}")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="upper right")

    # 视角可按需调整
    ax.view_init(elev=22, azim=-60)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI)

    if SHOW_FIG:
        plt.show()
    plt.close(fig)


def main():
    pattern = os.path.join(INPUT_DIR, "**", "*.csv")
    csv_files = sorted(glob.glob(pattern, recursive=True))

    if not csv_files:
        print(f"[WARN] 未找到CSV: {pattern}")
        return

    if MAX_FILES is not None:
        csv_files = csv_files[:MAX_FILES]

    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"[INFO] 找到 {len(csv_files)} 个CSV，输出到: {OUT_DIR}")

    for i, p in enumerate(csv_files, 1):
        rel = os.path.relpath(p, INPUT_DIR)
        # 保持子目录结构，避免重名覆盖
        out_path = os.path.join(OUT_DIR, os.path.splitext(rel)[0] + ".png")

        try:
            plot_one(p, out_path)
            print(f"[{i:04d}/{len(csv_files)}] OK  {rel} -> {os.path.relpath(out_path, BASE_DIR)}")
        except Exception as e:
            print(f"[{i:04d}/{len(csv_files)}] FAIL {rel}  ({e})")


if __name__ == "__main__":
    main()
