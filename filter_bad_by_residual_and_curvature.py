import os
import glob
import argparse
import shutil
import numpy as np
import pandas as pd


def moving_average(a, w=5):
    if w <= 1:
        return a
    w = int(w)
    pad = w // 2
    a_pad = np.pad(a, (pad, pad), mode="edge")
    k = np.ones(w) / w
    return np.convolve(a_pad, k, mode="valid")


def load_xyz(csv_path, cols=("X1", "Y1", "Z1")):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"missing col {c}, got {list(df.columns)}")
    x = pd.to_numeric(df[cols[0]], errors="coerce")
    y = pd.to_numeric(df[cols[1]], errors="coerce")
    z = pd.to_numeric(df[cols[2]], errors="coerce")
    m = x.notna() & y.notna() & z.notna()
    xyz = np.stack([x[m].to_numpy(), y[m].to_numpy(), z[m].to_numpy()], axis=1)
    return xyz


def polyfit_rmse(t, s, deg):
    # 返回 rmse / std(s) (归一化)，std很小则用绝对rmse
    coef = np.polyfit(t, s, deg)
    pred = np.polyval(coef, t)
    err = s - pred
    rmse = float(np.sqrt(np.mean(err * err)))
    std = float(np.std(s))
    if std < 1e-9:
        return rmse
    return rmse / std


def curvature_sequence(p, smooth_w=5, eps=1e-9):
    """
    离散曲率近似：kappa = ||v x a|| / ||v||^3
    其中 v = p[t]-p[t-1], a = v[t]-v[t-1]
    """
    p = np.asarray(p, dtype=float)
    if p.shape[0] < 6:
        return np.array([])

    # 可选平滑（对每维做滑动平均）
    px = moving_average(p[:, 0], smooth_w)
    py = moving_average(p[:, 1], smooth_w)
    pz = moving_average(p[:, 2], smooth_w)
    ps = np.stack([px, py, pz], axis=1)

    v = ps[1:] - ps[:-1]          # (N-1, 3)
    a = v[1:] - v[:-1]            # (N-2, 3)

    v2 = v[1:]                    # 对齐 a (N-2, 3)
    cross = np.cross(v2, a)
    num = np.linalg.norm(cross, axis=1)
    den = (np.linalg.norm(v2, axis=1) ** 3) + eps
    kappa = num / den
    return kappa


def robust_thresh(x, k=6.0):
    """median + k*MAD"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.inf
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    return med + k * mad


def count_peaks(x, th, min_gap=5):
    """
    统计超过阈值th的“峰”数量：用简单局部极大值 + 最小间隔合并
    """
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return 0

    cand = []
    for i in range(1, x.size - 1):
        if x[i] > th and x[i] >= x[i - 1] and x[i] >= x[i + 1]:
            cand.append(i)

    if not cand:
        return 0

    # 合并距离太近的峰
    peaks = [cand[0]]
    for idx in cand[1:]:
        if idx - peaks[-1] >= min_gap:
            peaks.append(idx)
    return len(peaks)


def is_bad_track(xyz, *,
                 # 拟合模型阶数：x,y用1/2都可；z通常2
                 deg_x=2, deg_y=2, deg_z=2,
                 # 归一化残差阈值：越小越严格（更容易判坏）
                 fit_th=0.08,
                 # 曲率峰：超过 robust 阈值的峰数量 > peak_th 判坏
                 peak_th=3,
                 peak_k_mad=6.0,
                 peak_min_gap=6,
                 smooth_w=7):
    n = xyz.shape[0]
    if n < 10:
        return False, {"reason": "too_short", "n": n}

    # 时间轴用帧序（没有dt也行）
    t = np.linspace(0.0, 1.0, n)

    # 1) 拟合残差：坏漂移通常拟合不住（残差大）
    rx = polyfit_rmse(t, xyz[:, 0], deg_x)
    ry = polyfit_rmse(t, xyz[:, 1], deg_y)
    rz = polyfit_rmse(t, xyz[:, 2], deg_z)
    fit_score = max(rx, ry, rz)

    # 2) 曲率峰：坏轨迹常出现多个“异常折点/拐点峰”
    kappa = curvature_sequence(xyz, smooth_w=smooth_w)
    if kappa.size == 0:
        return False, {"reason": "too_short_after_smooth", "n": n}

    th = robust_thresh(kappa, k=peak_k_mad)
    peaks = count_peaks(kappa, th, min_gap=peak_min_gap)

    bad = (fit_score > fit_th) or (peaks > peak_th)

    info = {
        "n": n,
        "fit_score": float(fit_score),
        "rx": float(rx), "ry": float(ry), "rz": float(rz),
        "kappa_th": float(th),
        "peaks": int(peaks),
        "bad_by_fit": bool(fit_score > fit_th),
        "bad_by_peaks": bool(peaks > peak_th),
    }
    return bad, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="sliced_data", help="输入目录（递归搜CSV）")
    ap.add_argument("--pattern", default="**/*.csv", help="glob pattern")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不移动/删除")
    ap.add_argument("--delete", action="store_true", help="直接删除（不建议）")
    ap.add_argument("--quarantine", default=os.path.join("outputs", "quarantine_bad_tracks"),
                    help="隔离目录")

    # 拟合残差阈值
    ap.add_argument("--fit-th", type=float, default=0.12,
                    help="拟合归一化RMSE阈值，越小越严格（更容易判坏）")

    # 曲率峰阈值
    ap.add_argument("--peak-th", type=int, default=5,
                    help="曲率异常峰数量阈值：peaks > peak_th 判坏")
    ap.add_argument("--peak-k-mad", type=float, default=8.0,
                    help="曲率阈值 = median + k*MAD 的 k")
    ap.add_argument("--peak-min-gap", type=int, default=6,
                    help="峰之间最小间隔（帧）")

    # 平滑窗口
    ap.add_argument("--smooth-w", type=int, default=11, help="曲率计算前的滑动平均窗口")

    # 拟合阶数
    ap.add_argument("--deg-x", type=int, default=2)
    ap.add_argument("--deg-y", type=int, default=2)
    ap.add_argument("--deg-z", type=int, default=2)

    # 打印更多
    ap.add_argument("--verbose", action="store_true")

    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    in_dir = os.path.join(base_dir, args.input)
    pattern = os.path.join(in_dir, args.pattern)
    csvs = sorted(glob.glob(pattern, recursive=True))

    if not csvs:
        print(f"[WARN] 未找到CSV: {pattern}")
        return

    quarantine_dir = os.path.join(base_dir, args.quarantine)
    if (not args.dry_run) and (not args.delete):
        os.makedirs(quarantine_dir, exist_ok=True)

    bad_list = []
    for p in csvs:
        rel = os.path.relpath(p, in_dir)
        try:
            xyz = load_xyz(p)
            bad, info = is_bad_track(
                xyz,
                deg_x=args.deg_x, deg_y=args.deg_y, deg_z=args.deg_z,
                fit_th=args.fit_th,
                peak_th=args.peak_th,
                peak_k_mad=args.peak_k_mad,
                peak_min_gap=args.peak_min_gap,
                smooth_w=args.smooth_w,
            )
        except Exception as e:
            print(f"[SKIP] {rel} 读取失败: {e}")
            continue

        if bad:
            bad_list.append((p, rel, info))

    print(f"[INFO] 扫描: {len(csvs)} 个CSV")
    print(f"[INFO] 命中(坏轨迹): {len(bad_list)} 个")
    for i, (p, rel, info) in enumerate(bad_list, 1):
        msg = f"[BAD {i:04d}] peaks={info['peaks']}, fit={info['fit_score']:.4f}  {rel}"
        print(msg)
        if args.verbose:
            print("       detail:", info)

        if args.dry_run:
            continue

        if args.delete:
            os.remove(p)
        else:
            dst = os.path.join(quarantine_dir, os.path.splitext(rel)[0] + ".csv")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(p, dst)

    if args.dry_run:
        print("[INFO] dry-run 完成：未做任何文件操作")
    else:
        if args.delete:
            print("[INFO] 已删除命中CSV（不可恢复，谨慎）")
        else:
            print(f"[INFO] 已移动命中CSV到隔离目录: {args.quarantine}")


if __name__ == "__main__":
    main()
