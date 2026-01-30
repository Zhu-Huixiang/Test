"""
训练主程序（轨迹级滚动训练/验证）- 统一 pred_len + 提速版

目标：
  1) 统一部署/训练预测长度 H=pred_len（默认 5），全链路不写死 20/21
  2) Teacher Forcing 使用 shifted-right + START（已在模型内实现）
  3) 训练用 TF+AR 混合 loss：loss = alpha * loss_tf + (1-alpha) * loss_ar
     alpha 随 epoch 线性退火（更贴近部署自回归）
  4) hit loss 使用 GT-gating：GT 窗口内无 hit -> L_hit=0（在 TotalLoss 内实现）
  5) 提速：
      - 每条轨迹一次性搬到 GPU（避免每窗口小 tensor 拷贝）
      - 窗口组成 mini-batch（window_batch_size）
      - 可选：每条轨迹随机采样窗口上限（max_windows_per_traj）
      - AMP 混合精度（cuda）
"""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.data.read_csv_and_convert import (
    load_all_trajectories,
    validate_trajectory_length,
    get_trajectory_stats,
)
from src.data.normalize_delta import DeltaNormalizer, NormalizationParams
from src.data.split_by_file import FileBasedSplitter

from src.models.lstm_seq2seq import Seq2SeqModel, ModelConfig
from src.losses.total import TotalLoss, reconstruct_abs_position_from_delta
from src.utils.metrics import PointErrorMetric


class TrajectoryDataset(Dataset):
    """一个 item = 一条轨迹（按 traj_id 索引），返回原始 numpy 序列与 id。"""

    def __init__(self, trajectories: Dict, traj_ids: List[str]):
        self.trajectories = trajectories
        self.traj_ids = list(traj_ids)

    def __len__(self):
        return len(self.traj_ids)

    def __getitem__(self, idx):
        traj_id = self.traj_ids[idx]
        traj = self.trajectories[traj_id]
        p = np.asarray(traj["p"], dtype=np.float32)               # (T,3)
        delta_p = np.asarray(traj["delta_p"], dtype=np.float32)   # (T-1,3)
        return {"trajectory_id": traj_id, "p": p, "delta_p": delta_p}


def collate_trajectories(batch):
    return batch


class Trainer:
    """训练器类：轨迹级滚动（TF+AR 混合），支持 pred_len 可配置 + 提速。"""

    def __init__(self, config: Dict, device: Optional[torch.device] = None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备：{self.device}")

        self.output_dir = Path(config["output_dir"])
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.train_log = []
        self.val_log = []

        self.best_val_error = float("inf")
        self.best_val_loss = float("inf")
        self.best_epoch = -1

    def load_data(self):
        print("\n" + "=" * 60)
        print("加载数据（轨迹级）...")
        print("=" * 60)

        trajectories = load_all_trajectories(self.config["data_root"])
        print(f"\n总共加载了 {len(trajectories)} 条轨迹（含可能不合格的）")

        valid_trajectories = validate_trajectory_length(trajectories)
        _ = get_trajectory_stats(valid_trajectories)

        traj_ids = list(valid_trajectories.keys())
        trajectory_split = FileBasedSplitter.split_trajectories(
            traj_ids,
            train_ratio=self.config["train_ratio"],
            val_ratio=self.config["val_ratio"],
            test_ratio=self.config["test_ratio"],
            random_seed=self.config["seed"],
        )

        print("\n计算标准化参数（仅训练轨迹）...")
        train_delta_list = [valid_trajectories[tid]["delta_p"] for tid in trajectory_split["train"]]
        norm_params = DeltaNormalizer.compute_normalization_params(train_delta_list)
        norm_params.save(str(self.checkpoint_dir / "norm_params.json"))

        print("\n数据准备完毕：")
        print(f"  训练轨迹：{len(trajectory_split['train'])} 条")
        print(f"  验证轨迹：{len(trajectory_split['val'])} 条")
        print(f"  测试轨迹：{len(trajectory_split['test'])} 条")

        return valid_trajectories, trajectory_split, norm_params

    def build_model(self):
        print("\n" + "=" * 60)
        print("构建模型...")
        print("=" * 60)

        cfg = ModelConfig()

        pred_len = int(self.config.get("pred_len", 5))
        model = Seq2SeqModel(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            output_size=cfg.output_size,
            seq_len=pred_len,  # 关键：模型预测长度由 pred_len 决定
        ).to(self.device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n模型信息：")
        print(f"  总参数数：{total_params:,}")
        print(f"  可训练参数数：{trainable_params:,}")
        print(f"  pred_len(H)={pred_len}")

        return model, cfg

    @staticmethod
    def _normalize_delta_np(delta_np: np.ndarray, norm_params: NormalizationParams) -> np.ndarray:
        return (delta_np - norm_params.mu) / (norm_params.sigma + 1e-12)

    @staticmethod
    def _make_window_starts(T_points: int, input_len: int, pred_len: int, stride: int) -> np.ndarray:
        """
        p: (T_points,3)
        delta_p has length (T_points-1)
        window start index t is on p indexing:
          X_hist uses delta[t-input_len : t] length input_len
          Y_fut uses delta[t : t+pred_len] length pred_len
          p_true_abs uses p[t : t+pred_len+1] length pred_len+1
        valid t: input_len <= t <= T_points - (pred_len+1)
        """
        t_min = input_len
        t_max_inclusive = T_points - (pred_len + 1)
        if t_max_inclusive < t_min:
            return np.zeros((0,), dtype=np.int64)
        return np.arange(t_min, t_max_inclusive + 1, stride, dtype=np.int64)

    def _alpha_schedule(self, epoch_idx_zero_based: int, num_epochs: int) -> float:
        """TF/AR 混合权重 alpha（TF 权重），线性衰减。"""
        a0 = float(self.config.get("alpha_start", 0.9))
        a1 = float(self.config.get("alpha_end", 0.2))
        if num_epochs <= 1:
            return float(max(0.0, min(1.0, a1)))
        frac = float(epoch_idx_zero_based) / float(num_epochs - 1)
        alpha = a0 + (a1 - a0) * frac
        return float(max(0.0, min(1.0, alpha)))

    def _batch_windows_on_gpu(
        self,
        p_t: torch.Tensor,          # (T,3) on GPU
        delta_norm_t: torch.Tensor, # (T-1,3) on GPU
        t_indices: np.ndarray,      # (B,) on CPU
        input_len: int,
        pred_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        组一个 window mini-batch（仍有少量 Python 循环，但比逐窗口 tensor 拷贝快很多）。
        返回：
          X_b: (B,input_len,3)
          Y_b: (B,pred_len,3)
          p_anchor: (B,3)
          p_true_abs: (B,pred_len+1,3)
        """
        X_list = []
        Y_list = []
        anchor_list = []
        pabs_list = []

        for t in t_indices.tolist():
            X_list.append(delta_norm_t[t - input_len : t, :])
            Y_list.append(delta_norm_t[t : t + pred_len, :])
            anchor_list.append(p_t[t, :])
            pabs_list.append(p_t[t : t + pred_len + 1, :])

        X_b = torch.stack(X_list, dim=0)
        Y_b = torch.stack(Y_list, dim=0)
        p_anchor = torch.stack(anchor_list, dim=0)
        p_true_abs = torch.stack(pabs_list, dim=0)
        return X_b, Y_b, p_anchor, p_true_abs

    def train(
        self,
        trajectories: Dict,
        trajectory_split: Dict,
        model: torch.nn.Module,
        model_cfg: ModelConfig,
        norm_params: NormalizationParams,
    ):
        print("\n" + "=" * 60)
        print("开始训练（轨迹级滚动：TF+AR混合，pred_len统一 + 提速版）...")
        print("=" * 60)

        pred_len = int(self.config.get("pred_len", 5))
        input_len = int(self.config.get("hist_len", 20))  # encoder 观测历史长度（可独立于 pred_len）
        stride = int(self.config.get("roll_stride", 1))

        # 优化器/调度器
        optimizer = optim.Adam(model.parameters(), lr=self.config["learning_rate"])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

        # 损失/指标
        loss_fn = TotalLoss(
            lambda_delta=float(self.config.get("lambda_delta", 1.0)),
            lambda_hit=float(self.config.get("lambda_hit", 20.0)),
            lambda_energy=float(self.config.get("lambda_energy", 0.1)),
            hit_plane_z=float(self.config.get("hit_plane_z", 1.5)),
            hit_alpha=float(self.config.get("hit_alpha", 30.0)),
            hit_beta=float(self.config.get("hit_beta", 10.0)),
            dt=float(self.config.get("dt", 1.0 / 120.0)),
            g=float(self.config.get("g", 9.81)),
            energy_epsilon=float(self.config.get("energy_epsilon", 0.0)),
        ).to(self.device)

        metric = PointErrorMetric()

        # DataLoader：依然按轨迹 batch=1（但轨迹内窗口会组 batch）
        train_ds = TrajectoryDataset(trajectories, trajectory_split["train"])
        val_ds = TrajectoryDataset(trajectories, trajectory_split["val"])

        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=int(self.config.get("num_workers", 0)),
            pin_memory=(self.device.type == "cuda"),
            collate_fn=collate_trajectories,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=int(self.config.get("num_workers", 0)),
            pin_memory=(self.device.type == "cuda"),
            collate_fn=collate_trajectories,
        )

        # 标准化参数 tensor（用于反标准化）
        mu_t = torch.tensor(norm_params.mu, dtype=torch.float32, device=self.device).view(1, 1, 3)
        sigma_t = torch.tensor(norm_params.sigma, dtype=torch.float32, device=self.device).view(1, 1, 3)

        # 提速/稳定性配置
        grad_clip = float(self.config.get("grad_clip", 1.0))
        input_noise_std = float(self.config.get("input_noise_std", 0.0))  # normalized space noise
        window_batch_size = int(self.config.get("window_batch_size", 64))
        max_windows_per_traj = int(self.config.get("max_windows_per_traj", 256))  # 每条轨迹每轮最多采样窗口数
        grad_accum_steps = int(self.config.get("grad_accum_steps", 1))

        use_amp = bool(self.config.get("use_amp", True)) and (self.device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        num_epochs = int(self.config["num_epochs"])
        train_start_time = time.time()
        epoch_times = []

        print("\n配置摘要：")
        print(f"  hist_len={input_len} | pred_len={pred_len} | stride={stride}")
        print(f"  window_batch_size={window_batch_size} | max_windows_per_traj={max_windows_per_traj}")
        print(f"  use_amp={use_amp} | grad_accum_steps={grad_accum_steps}")

        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            alpha = self._alpha_schedule(epoch, num_epochs)

            print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
            print(f"  [Schedule] alpha(TF)={alpha:.3f} | input_noise_std={input_noise_std:g}")

            # =========================
            # Train
            # =========================
            model.train()
            loss_fn.train()

            epoch_train_traj_losses = []
            epoch_train_traj_count = 0

            optimizer.zero_grad(set_to_none=True)

            for batch_idx, batch_list in enumerate(train_loader):
                traj = batch_list[0]
                traj_id = traj["trajectory_id"]
                p = traj["p"]           # (T,3) numpy
                delta_p = traj["delta_p"]  # (T-1,3) numpy

                T_points = int(p.shape[0])
                if T_points < (input_len + pred_len + 1):
                    continue

                # 轨迹一次性 normalize（CPU）后搬到 GPU（避免每窗口小拷贝）
                delta_norm = self._normalize_delta_np(delta_p, norm_params).astype(np.float32)

                if input_noise_std > 0:
                    delta_norm = delta_norm + np.random.randn(*delta_norm.shape).astype(np.float32) * input_noise_std

                p_t = torch.from_numpy(p).to(self.device, non_blocking=True)                    # (T,3)
                delta_norm_t = torch.from_numpy(delta_norm).to(self.device, non_blocking=True)  # (T-1,3)

                # 构造窗口起点，并随机采样以提速
                t_starts = self._make_window_starts(T_points=T_points, input_len=input_len, pred_len=pred_len, stride=stride)
                if t_starts.size == 0:
                    continue

                if max_windows_per_traj > 0 and t_starts.size > max_windows_per_traj:
                    t_starts = np.random.choice(t_starts, size=max_windows_per_traj, replace=False)
                    t_starts.sort()

                traj_loss_sum = 0.0
                traj_n = 0

                # 按 window_batch_size 分 batch
                num_window_batches = int(np.ceil(t_starts.size / window_batch_size))
                for wb in range(num_window_batches):
                    t_batch = t_starts[wb * window_batch_size : (wb + 1) * window_batch_size]
                    X_b, Y_b, p_anchor_b, p_true_abs_b = self._batch_windows_on_gpu(
                        p_t=p_t,
                        delta_norm_t=delta_norm_t,
                        t_indices=t_batch,
                        input_len=input_len,
                        pred_len=pred_len,
                    )

                    with torch.amp.autocast("cuda", enabled=use_amp):
                        # TF 分支
                        pred_tf_norm = model(X_b, decoder_target=Y_b, mode="tf")  # (B,pred_len,3)

                        # AR 分支（部署一致）
                        pred_ar_norm = model(X_b, mode="ar")                      # (B,pred_len,3)

                        # 反标准化到米单位增量，再重建绝对轨迹
                        pred_tf = pred_tf_norm * sigma_t + mu_t
                        pred_ar = pred_ar_norm * sigma_t + mu_t

                        p_pred_tf_abs = reconstruct_abs_position_from_delta(p_anchor_b, pred_tf)  # (B,pred_len+1,3)
                        p_pred_ar_abs = reconstruct_abs_position_from_delta(p_anchor_b, pred_ar)  # (B,pred_len+1,3)

                        loss_tf = loss_fn(pred_tf_norm, Y_b, p_pred_tf_abs, p_true_abs_b)
                        loss_ar = loss_fn(pred_ar_norm, Y_b, p_pred_ar_abs, p_true_abs_b)

                        loss = alpha * loss_tf + (1.0 - alpha) * loss_ar
                        loss = loss / float(max(1, grad_accum_steps))

                    scaler.scale(loss).backward()

                    traj_loss_sum += float(loss.detach().cpu().item()) * float(max(1, grad_accum_steps))
                    traj_n += 1

                    # 梯度累计
                    if (traj_n % grad_accum_steps) == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                # 如果最后没对齐 grad_accum_steps，也要 step 一次（避免残留梯度）
                # 这里用一个简单判定：若最后一次已经 step，则梯度为 None/0；否则补 step
                # 为稳妥起见：检查任一参数 grad 是否存在
                needs_step = False
                for p_ in model.parameters():
                    if p_.grad is not None:
                        needs_step = True
                        break
                if needs_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if traj_n > 0:
                    traj_avg_loss = traj_loss_sum / traj_n
                    epoch_train_traj_losses.append(traj_avg_loss)
                    epoch_train_traj_count += 1

                if (batch_idx + 1) % int(self.config.get("log_interval_traj", 5)) == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    last = epoch_train_traj_losses[-1] if epoch_train_traj_losses else float("nan")
                    print(
                        f"  [Train] traj_batch={batch_idx + 1}/{len(train_loader)} "
                        f"| last_traj_loss={last:.6f} | lr={lr:.6g} | traj_id={traj_id}"
                    )

            avg_train_loss_traj = float(np.mean(epoch_train_traj_losses)) if epoch_train_traj_losses else float("inf")
            print(f"训练（轨迹级）平均损失：{avg_train_loss_traj:.6f} | 轨迹数：{epoch_train_traj_count}")

            self.train_log.append(
                {
                    "epoch": epoch + 1,
                    "train_traj_avg_loss": avg_train_loss_traj,
                    "train_traj_count": int(epoch_train_traj_count),
                    "alpha_tf": float(alpha),
                    "pred_len": int(pred_len),
                    "hist_len": int(input_len),
                }
            )

            # =========================
            # Validate（AR only）
            # =========================
            model.eval()
            loss_fn.eval()

            val_traj_losses = []
            val_traj_pes = []

            with torch.no_grad():
                for batch_list in val_loader:
                    traj = batch_list[0]
                    p = traj["p"]
                    delta_p = traj["delta_p"]

                    T_points = int(p.shape[0])
                    if T_points < (input_len + pred_len + 1):
                        continue

                    delta_norm = self._normalize_delta_np(delta_p, norm_params).astype(np.float32)

                    p_t = torch.from_numpy(p).to(self.device, non_blocking=True)
                    delta_norm_t = torch.from_numpy(delta_norm).to(self.device, non_blocking=True)

                    t_starts = self._make_window_starts(T_points=T_points, input_len=input_len, pred_len=pred_len, stride=stride)
                    if t_starts.size == 0:
                        continue

                    traj_loss_sum = 0.0
                    traj_pe_sum = 0.0
                    traj_n = 0

                    num_window_batches = int(np.ceil(t_starts.size / window_batch_size))
                    for wb in range(num_window_batches):
                        t_batch = t_starts[wb * window_batch_size : (wb + 1) * window_batch_size]
                        X_b, Y_b, p_anchor_b, p_true_abs_b = self._batch_windows_on_gpu(
                            p_t=p_t,
                            delta_norm_t=delta_norm_t,
                            t_indices=t_batch,
                            input_len=input_len,
                            pred_len=pred_len,
                        )

                        with torch.amp.autocast("cuda", enabled=use_amp):
                            pred_norm = model(X_b, mode="ar")
                            pred = pred_norm * sigma_t + mu_t
                            p_pred_abs = reconstruct_abs_position_from_delta(p_anchor_b, pred)

                            loss_w = loss_fn(pred_norm, Y_b, p_pred_abs, p_true_abs_b)

                        pe_w = metric.compute_batch_error(
                            p_true_abs_b.detach().cpu().numpy(),
                            p_pred_abs.detach().cpu().numpy(),
                        )

                        traj_loss_sum += float(loss_w.detach().cpu().item())
                        traj_pe_sum += float(pe_w)
                        traj_n += 1

                    if traj_n > 0:
                        val_traj_losses.append(traj_loss_sum / traj_n)
                        val_traj_pes.append(traj_pe_sum / traj_n)

            avg_val_loss_traj = float(np.mean(val_traj_losses)) if val_traj_losses else float("inf")
            avg_val_pe_traj = float(np.mean(val_traj_pes)) if val_traj_pes else float("inf")

            print(f"验证（轨迹级）平均损失：{avg_val_loss_traj:.6f} | 轨迹级 PointError：{avg_val_pe_traj:.6f}")

            scheduler.step(avg_val_loss_traj)
            lr = optimizer.param_groups[0]["lr"]
            print(f"当前学习率 lr={lr:.6g}")

            self.val_log.append(
                {
                    "epoch": epoch + 1,
                    "val_traj_avg_loss": avg_val_loss_traj,
                    "val_traj_avg_point_error": avg_val_pe_traj,
                    "val_traj_count": int(len(val_traj_losses)),
                    "pred_len": int(pred_len),
                    "hist_len": int(input_len),
                }
            )

            # =========================
            # Save best / checkpoints
            # =========================
            if avg_val_pe_traj < self.best_val_error:
                self.best_val_error = avg_val_pe_traj
                self.best_val_loss = avg_val_loss_traj
                self.best_epoch = epoch + 1

                best_path = self.checkpoint_dir / "best.pt"
                torch.save(
                    {
                        "epoch": self.best_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_point_error_traj": self.best_val_error,
                        "best_val_loss_traj": self.best_val_loss,
                        "norm_params": norm_params.to_dict(),
                        "config": self.config,
                    },
                    best_path,
                )
                print(f"✓ Best 已更新（轨迹级）：epoch={self.best_epoch}, PE={self.best_val_error:.6f} -> {best_path}")

            if (epoch + 1) % int(self.config.get("save_interval", 10)) == 0:
                ckpt_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "norm_params": norm_params.to_dict(),
                        "config": self.config,
                        "best_val_point_error_traj": self.best_val_error,
                        "best_val_loss_traj": self.best_val_loss,
                    },
                    ckpt_path,
                )
                print(f"✓ Checkpoint 已保存到 {ckpt_path}")

            # ETA
            epoch_sec = time.time() - epoch_start_time
            epoch_times.append(epoch_sec)

            avg_epoch_sec = sum(epoch_times) / len(epoch_times)
            remain_epochs = num_epochs - (epoch + 1)
            eta_sec = avg_epoch_sec * remain_epochs

            elapsed_sec = time.time() - train_start_time
            finish_time = datetime.now() + timedelta(seconds=eta_sec)

            print(
                f"[进度] epoch {epoch + 1}/{num_epochs} | "
                f"本轮 {epoch_sec / 60:.1f} min | "
                f"已用 {elapsed_sec / 3600:.2f} h | "
                f"预计剩余 {eta_sec / 3600:.2f} h | "
                f"预计结束 {finish_time.strftime('%Y-%m-%d %H:%M:%S')}"
            )

        # =========================
        # Final save logs
        # =========================
        final_model_path = self.checkpoint_dir / "final_model.pt"
        torch.save(model.state_dict(), final_model_path)
        print(f"\n✓ 最终模型已保存到 {final_model_path}")

        train_log_path = self.log_dir / "training_log_traj.json"
        with open(train_log_path, "w", encoding="utf-8") as f:
            json.dump(self.train_log, f, indent=2, ensure_ascii=False)
        print(f"✓ 训练日志已保存到 {train_log_path}")

        val_log_path = self.log_dir / "validation_log_traj.json"
        with open(val_log_path, "w", encoding="utf-8") as f:
            json.dump(self.val_log, f, indent=2, ensure_ascii=False)
        print(f"✓ 验证日志已保存到 {val_log_path}")


def main():
    config = {
        "data_root": r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\sliced_data",
        "output_dir": r"D:\Code\Python\Badminton_Robot_Perception-dev-main\Badminton_Robot_Perception-dev-main\badminton_predict_1_24\outputs",

        "train_ratio": 0.7,
        "val_ratio": 0.1,
        "test_ratio": 0.2,
        "seed": 42,

        # 统一预测长度（部署=训练）
        "pred_len": 5,
        # 历史观测长度（encoder 输入长度）
        "hist_len": 20,

        "num_epochs": 50,
        "learning_rate": 0.001,
        "save_interval": 10,

        # 轨迹内滚动设置（提速优先：stride 可适当增大）
        "roll_stride": 1,

        # 提速关键参数
        "window_batch_size": 64,       # 窗口 mini-batch（越大 GPU 越吃满）
        "max_windows_per_traj": 256,   # 每条轨迹每轮最多采样窗口数（0/负数表示不限制）
        "grad_accum_steps": 1,         # 显存不够可设 2/4
        "use_amp": True,
        "num_workers": 0,

        "grad_clip": 1.0,
        "input_noise_std": 0.0,        # 想增强鲁棒性再开，先关提速

        # TF/AR 混合策略（方案A）
        "alpha_start": 0.9,
        "alpha_end": 0.2,

        # loss 权重/参数（可调）
        "lambda_delta": 1.0,
        "lambda_hit": 20.0,
        "lambda_energy": 0.1,
        "hit_plane_z": 1.5,
        "hit_alpha": 30.0,
        "hit_beta": 10.0,
        "dt": 1.0 / 120.0,
        "g": 9.81,
        "energy_epsilon": 0.0,

        "log_interval_traj": 5,
    }

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(config, device=device)

    trajectories, trajectory_split, norm_params = trainer.load_data()
    model, model_cfg = trainer.build_model()

    trainer.train(
        trajectories=trajectories,
        trajectory_split=trajectory_split,
        model=model,
        model_cfg=model_cfg,
        norm_params=norm_params,
    )

    print("\n训练完成！")


if __name__ == "__main__":
    main()
