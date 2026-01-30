import os
import glob
import numpy as np
import pandas as pd


CSV_DIR = r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\outputs_ori\csv_eval"
OUT_PATH = os.path.join(CSV_DIR, "data_character.csv")

# HitPred_Flag==1 有多行时怎么取：
# "first"：第一行；"last"：最后一行；"min_error"：PointError 最小那行
HITPRED_PICK_MODE = "first"

# 标准差类型：
# ddof=0 => 总体标准差；ddof=1 => 样本标准差
STD_DDOF = 0


def pick_error_from_one_csv(path: str) -> dict:
    """
    返回一个 dict，包含：
    - file: 文件名
    - rule: 命中(hitpred)还是fallback(last3)
    - point_error: 该文件选择到的 PointError（float 或 NaN）
    """
    df = pd.read_csv(path)

    required = ["PointError", "HitPred_Flag"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"缺少列 {c}，实际列：{list(df.columns)}")

    # 转为数值，避免字符串/空值导致问题
    df["PointError"] = pd.to_numeric(df["PointError"], errors="coerce")
    df["HitPred_Flag"] = pd.to_numeric(df["HitPred_Flag"], errors="coerce").fillna(0).astype(int)

    hit_df = df[df["HitPred_Flag"] == 1]

    if len(hit_df) > 0:
        if HITPRED_PICK_MODE == "first":
            pe = float(hit_df["PointError"].iloc[0])
        elif HITPRED_PICK_MODE == "last":
            pe = float(hit_df["PointError"].iloc[-1])
        elif HITPRED_PICK_MODE == "min_error":
            pe = float(hit_df["PointError"].min())
        else:
            raise ValueError(f"未知 HITPRED_PICK_MODE: {HITPRED_PICK_MODE}")

        return {
            "file": os.path.basename(path),
            "rule": f"hitpred_{HITPRED_PICK_MODE}",
            "point_error": pe,
        }

    # fallback：倒数第三帧
    if len(df) < 3:
        return {
            "file": os.path.basename(path),
            "rule": "fallback_insufficient_rows(<3)",
            "point_error": float("nan"),
        }

    pe = float(df["PointError"].iloc[-3])
    return {
        "file": os.path.basename(path),
        "rule": "fallback_last3",
        "point_error": pe,
    }


def main():
    pattern = os.path.join(CSV_DIR, "*.csv")
    csv_files = sorted(glob.glob(pattern))

    # 排除可能已存在的输出文件（避免被当输入再读一次）
    csv_files = [p for p in csv_files if os.path.basename(p).lower() != os.path.basename(OUT_PATH).lower()]

    if not csv_files:
        print(f"未找到 csv：{pattern}")
        return

    rows = []
    errors = []

    ok, fail = 0, 0
    for p in csv_files:
        try:
            r = pick_error_from_one_csv(p)
            rows.append(r)

            if not np.isnan(r["point_error"]):
                errors.append(r["point_error"])

            ok += 1
        except Exception as e:
            fail += 1
            rows.append({
                "file": os.path.basename(p),
                "rule": f"error:{type(e).__name__}",
                "point_error": float("nan"),
                "message": str(e),
            })

    errors = np.array(errors, dtype=float)

    mean = float(np.mean(errors)) if errors.size > 0 else float("nan")
    std = float(np.std(errors, ddof=STD_DDOF)) if errors.size > 0 else float("nan")

    summary_df = pd.DataFrame([{
        "csv_dir": CSV_DIR,
        "num_csv_total": len(csv_files),
        "num_csv_ok": ok,
        "num_csv_fail": fail,
        "num_valid_errors": int(errors.size),
        "hitpred_pick_mode": HITPRED_PICK_MODE,
        "fallback_rule": "use PointError at df.iloc[-3] when HitPred_Flag all 0",
        "mean_point_error": mean,
        f"std_point_error_ddof{STD_DDOF}": std,
    }])

    per_file_df = pd.DataFrame(rows)

    # 写到同一个 csv：用空行隔开两段
    with open(OUT_PATH, "w", encoding="utf-8-sig", newline="") as f:
        summary_df.to_csv(f, index=False)
        f.write("\n")
        per_file_df.to_csv(f, index=False)

    print(f"处理完成：总数 {len(csv_files)}，有效误差 {errors.size}")
    print(f"均值 mean = {mean}")
    print(f"标准差 std(ddof={STD_DDOF}) = {std}")
    print(f"已写出：{OUT_PATH}")


if __name__ == "__main__":
    main()
