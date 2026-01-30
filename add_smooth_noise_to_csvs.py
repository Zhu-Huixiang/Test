import os
import glob
import hashlib
import numpy as np
import pandas as pd


# =========================
# 可调参数（你先用默认即可）
# =========================
FPS = 120

# 目标：每个轴“最终平滑噪声”的标准差（单位：mm）
# 1cm = 10mm
SIGMA_MM_X = 20.0
SIGMA_MM_Y = 20.0
SIGMA_MM_Z = 20.0

# 平滑时间尺度（秒）：越大越平滑、越不“抖”
# 120fps 下 0.08s 约等于 10 帧左右的平滑
SMOOTH_SEC = 0.08

# 高斯核半径：用几倍 sigma 的范围做卷积（3~4 常用）
KERNEL_RADIUS_SIGMA = 3.0

# 基础随机种子：保证“同一文件每次运行噪声一致”
BASE_SEED = 42


# =========================
# 路径配置（按你给的）
# =========================
SLICED_DATA_DIR = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\sliced_data_ori"
OUTPUT_NOISY_DIR = os.path.join(os.path.dirname(SLICED_DATA_DIR), "sliced_data_noise_20mm")


# =========================
# 工具：为每个文件派生独立 seed（与处理顺序无关）
# =========================
def seed_from_string(s: str, base_seed: int = 42) -> int:
    """
    将字符串稳定映射到 [0, 2^32) 的 seed。
    同一个 rel_path 每次运行都会得到相同 seed，从而噪声可复现且与遍历顺序无关。
    """
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return (int(h[:8], 16) + int(base_seed)) % (2**32)


# =========================
# 实现：高斯平滑噪声（band-limited）
# =========================
def gaussian_kernel1d(sigma_frames: float, radius_sigma: float = 3.0) -> np.ndarray:
    """返回 1D 高斯核，长度为 2*radius+1，归一化后 sum=1"""
    if sigma_frames <= 0:
        return np.array([1.0], dtype=np.float64)

    radius = int(np.ceil(radius_sigma * sigma_frames))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_frames) ** 2)
    k /= k.sum()
    return k


def smooth_noise(n: int, sigma_out: float, sigma_frames: float, rng: np.random.Generator) -> np.ndarray:
    """
    生成长度为 n 的平滑噪声：
    白噪声 -> 高斯卷积平滑 -> 将平滑后 std 缩放到 sigma_out（mm）
    """
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    # 1) 白噪声
    w = rng.normal(0.0, 1.0, size=n).astype(np.float64)

    # 2) 高斯平滑（反射 padding，避免边缘突变）
    k = gaussian_kernel1d(sigma_frames=sigma_frames, radius_sigma=KERNEL_RADIUS_SIGMA)
    pad = len(k) // 2
    w_pad = np.pad(w, (pad, pad), mode="reflect")
    s = np.convolve(w_pad, k, mode="valid")

    # 3) 缩放到目标标准差
    s_std = s.std(ddof=0)
    if s_std < 1e-12:
        return np.zeros(n, dtype=np.float64)
    return s * (sigma_out / s_std)


def add_noise_to_dataframe(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    required_cols = ["X1", "Y1", "Z1"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"CSV 缺少列 {c}，实际列：{list(df.columns)}")

    n = len(df)
    sigma_frames = SMOOTH_SEC * FPS  # 秒 -> 帧（作为高斯核 sigma）

    nx = smooth_noise(n, SIGMA_MM_X, sigma_frames, rng)
    ny = smooth_noise(n, SIGMA_MM_Y, sigma_frames, rng)
    nz = smooth_noise(n, SIGMA_MM_Z, sigma_frames, rng)

    out = df.copy()
    out["X1"] = out["X1"].astype(np.float64) + nx
    out["Y1"] = out["Y1"].astype(np.float64) + ny
    out["Z1"] = out["Z1"].astype(np.float64) + nz
    return out


def main():
    os.makedirs(OUTPUT_NOISY_DIR, exist_ok=True)

    # 遍历 sliced_data 下所有 csv（含子目录），并排序保证日志一致
    pattern = os.path.join(SLICED_DATA_DIR, "**", "*.csv")
    csv_files = sorted(glob.glob(pattern, recursive=True))

    if not csv_files:
        print(f"未找到任何 csv：{pattern}")
        return

    print(f"输入目录: {SLICED_DATA_DIR}")
    print(f"输出目录: {OUTPUT_NOISY_DIR}")
    print(f"FPS={FPS}, smooth={SMOOTH_SEC}s, sigma(mm)=({SIGMA_MM_X},{SIGMA_MM_Y},{SIGMA_MM_Z})")
    print(f"共找到 {len(csv_files)} 个 CSV，开始处理...\n")

    ok, fail = 0, 0
    for in_path in csv_files:
        rel_path = os.path.relpath(in_path, SLICED_DATA_DIR)
        out_path = os.path.join(OUTPUT_NOISY_DIR, rel_path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        try:
            # 每个文件独立 RNG（同一文件每次运行噪声一致，且与处理顺序无关）
            file_seed = seed_from_string(rel_path.replace("\\", "/"), base_seed=BASE_SEED)
            rng_file = np.random.default_rng(file_seed)

            df = pd.read_csv(in_path)
            df_noisy = add_noise_to_dataframe(df, rng_file)
            df_noisy.to_csv(out_path, index=False)

            ok += 1
        except Exception as e:
            fail += 1
            print(f"[失败] {rel_path} -> {e}")

    print("\n处理完成")
    print(f"成功: {ok}")
    print(f"失败: {fail}")
    if fail == 0:
        print(f"已输出到：{OUTPUT_NOISY_DIR}")


if __name__ == "__main__":
    main()
