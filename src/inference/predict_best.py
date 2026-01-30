"""
推理模块（轨迹级整条滚动版本）

职责：
  1. 加载训练好的最优 checkpoint
  2. 对每条轨迹进行“整条滚动推理”
  3. 返回整条轨迹的绝对位置 p_pred（长度 T，与 p_true 对齐）

说明：
  - 模型一次输出 20 步未来 delta（shape=(20,3)）
  - 为了得到整条轨迹预测，采用“滚动一步拼接”：
      对每个 t，从模型输出中只取第 1 步 delta（k=0），用于更新 p_pred[t+1]
  - 前 L_in+1 段由于历史不足，默认用 GT 填充，保证导出/可视化全长
"""
import inspect
import torch
import numpy as np
from typing import Dict

from src.models.lstm_seq2seq import Seq2SeqModel, ModelConfig
from src.data.normalize_delta import NormalizationParams, DeltaNormalizer


class BestModelPredictor:
    """最优模型推理器。"""

    def __init__(self, checkpoint_path: str, norm_params_path: str, device: torch.device = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载模型
        self.model_cfg = ModelConfig()
        self.model = self._load_model(checkpoint_path)
        self.model = self.model.to(self.device)
        self.model.eval()

        # 加载标准化参数
        self.norm_params = NormalizationParams.load(norm_params_path)

        # 输入长度（通常=20）
        self.input_len = int(self.model_cfg.seq_len)

        print("✓ 推理器初始化完毕")
        print(f"  设备：{self.device}")
        print("  模型：已加载")
        print("  标准化参数：已加载")

    def _load_model(self, checkpoint_path: str) -> torch.nn.Module:
        """加载模型（兼容 checkpoint(dict) / 纯 state_dict）。"""
        cfg = self.model_cfg
        model = Seq2SeqModel(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            output_size=cfg.output_size,
            seq_len=cfg.seq_len,
        )

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)

        print(f"✓ 模型已从 {checkpoint_path} 加载")
        return model

    def predict_batch(self, X_batch_norm: np.ndarray) -> np.ndarray:
        """
        对一个批次输入进行推理。

        参数：
          X_batch_norm: 标准化后的输入增量，shape=(B, L_in, 3)

        返回：
          pred_delta_p: 反标准化后的预测增量，shape=(B, H, 3)
        """
        X_tensor = torch.tensor(X_batch_norm, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            sig = inspect.signature(self.model.forward)
            params = sig.parameters

            kwargs = {}

            # 关键：你的模型默认 mode="tf"，推理必须切到自回归/推理模式
            if "mode" in params:
                # 如果你的 forward 里支持 mode，这里优先用 "ar"
                kwargs["mode"] = "ar"

            # 兼容：有些版本用 teacher_forcing 开关或比例控制
            if "teacher_forcing" in params:
                kwargs["teacher_forcing"] = False
            if "teacher_forcing_ratio" in params:
                kwargs["teacher_forcing_ratio"] = 0.0

            pred_delta_norm = self.model(X_tensor, **kwargs)
            pred_delta_norm = pred_delta_norm.detach().cpu().numpy()
        pred_delta = DeltaNormalizer.denormalize_batch(pred_delta_norm, self.norm_params)
        return pred_delta

    def predict_single(self, X_single_norm: np.ndarray) -> np.ndarray:
        """
        单样本推理。

        参数：
          X_single_norm: 标准化后的输入增量，shape=(L_in,3)

        返回：
          pred_delta_p: 反标准化后的预测增量，shape=(20,3)
        """
        X_batch = X_single_norm[np.newaxis, ...]  # (1,L_in,3)
        pred_delta = self.predict_batch(X_batch)
        return pred_delta[0]


class InferenceEngine:
    """推理引擎（整条轨迹滚动）。"""

    def __init__(self, predictor: BestModelPredictor, trajectories: Dict[str, Dict]):
        self.predictor = predictor
        self.trajectories = trajectories

    def predict_trajectory(self, traj_id: str) -> Dict:
        """
        对单条轨迹进行“整条滚动推理”。

        返回：
          dict:
            - p_true: (T,3)
            - p_pred: (T,3)
            - valid_start_idx: 从该 idx 开始是真正模型滚动预测（之前用 GT 填充）
        """
        traj = self.trajectories[traj_id]
        p_true = np.asarray(traj["p"], dtype=np.float32)          # (T,3)
        delta_p = np.asarray(traj["delta_p"], dtype=np.float32)   # (T-1,3)

        T = int(p_true.shape[0])
        L_in = int(self.predictor.input_len)

        # 长度不足则跳过：至少要能在 t=L_in 预测 t+1
        if T < (L_in + 2):
            return None

        # 初始化整条预测轨迹
        p_pred = np.zeros_like(p_true, dtype=np.float32)

        # 前段历史不足：用 GT 填充，保证导出/可视化全长
        fill_upto = min(T, L_in + 1)
        p_pred[:fill_upto] = p_true[:fill_upto]
        valid_start_idx = int(fill_upto)

        # 从 t=L_in 开始，预测 p_pred[t+1]
        for t in range(L_in, T - 1):
            # 输入历史 delta：delta_p[t-L_in : t]
            x_hist = delta_p[t - L_in : t]  # (L_in,3)

            # 标准化
            x_hist_norm = DeltaNormalizer.normalize(x_hist, self.predictor.norm_params)

            # 推理得到未来 20 步 delta
            pred_delta_20 = self.predictor.predict_single(x_hist_norm)  # (20,3)

            # 只取第 1 步用于滚动
            d1 = pred_delta_20[0]

            # 更新下一点
            p_pred[t + 1] = p_pred[t] + d1

        return {
            "traj_id": traj_id,
            "p_true": p_true,
            "p_pred": p_pred,
            "valid_start_idx": valid_start_idx,
        }

    def predict_all_trajectories(self) -> Dict[str, Dict]:
        """对所有轨迹进行整条滚动推理。"""
        results = {}
        skipped = []

        for traj_id in self.trajectories.keys():
            result = self.predict_trajectory(traj_id)

            if result is None:
                skipped.append(traj_id)
            else:
                results[traj_id] = result
                print(f"✓ 已推理 {traj_id}（整条轨迹）")

        print(f"\n推理完毕：{len(results)} 个成功，{len(skipped)} 个跳过")
        return results
