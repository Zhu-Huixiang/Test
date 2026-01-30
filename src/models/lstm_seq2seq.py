"""
LSTM Seq2Seq 模型定义模块（修正版）

关键修正：
  1) Teacher Forcing 采用 shifted-right 输入：
     decoder_in = [START, y0, y1, ..., y_{T-2}]
     target     = [y0,    y1, y2, ..., y_{T-1}]
     避免“同位输入=学复制器”的信息泄露
  2) 推理自回归第 0 步输入与训练一致：使用同一个可学习 START token
  3) forward 提供 mode: "tf" / "ar"，清晰可控
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class LSTMEncoder(nn.Module):
    """LSTM 编码器（Seq2Seq 的第一部分）。"""

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, (h, c) = self.lstm(X)
        return h, c


class LSTMDecoder(nn.Module):
    """LSTM 解码器（Seq2Seq 的第二部分）。"""

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 3,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.output_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, output_size),
        )

    def forward(self, X: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(X, (h, c))          # (B, T, H)
        output = self.output_head(lstm_out)         # (B, T, 3)
        return output


class Seq2SeqModel(nn.Module):
    """
    完整 Seq2Seq（Encoder-Decoder）。

    mode:
      - "tf": teacher forcing（shifted-right 输入，不泄露）
      - "ar": autoregressive 推理（用 START token 启动，然后喂上一时刻预测）
    """

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 3,
        seq_len: int = 20,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.seq_len = seq_len

        self.encoder = LSTMEncoder(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = LSTMDecoder(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            output_size=output_size,
        )

        # 可学习的 START token（在 normalized delta space）
        # shape=(1,1,3) -> broadcast to (B,1,3)
        self.start_token = nn.Parameter(torch.zeros(1, 1, input_size))

    def forward(
        self,
        encoder_input: torch.Tensor,
        decoder_target: Optional[torch.Tensor] = None,
        mode: str = "tf",
    ) -> torch.Tensor:
        """
        参数：
          encoder_input: (B, 20, 3) 过去 delta（normalized）
          decoder_target: (B, 20, 3) 未来 delta 真值（normalized），仅 mode="tf" 需要
          mode: "tf" or "ar"
        返回：
          pred: (B, 20, 3) 预测未来 delta（normalized）
        """
        h, c = self.encoder(encoder_input)
        if mode == "tf":
            if decoder_target is None:
                raise ValueError('mode="tf" requires decoder_target (ground truth future sequence).')
            return self._teacher_forcing_decode(h, c, decoder_target)
        elif mode == "ar":
            return self._autoregressive_decode(h, c, batch_size=encoder_input.shape[0], device=encoder_input.device)
        else:
            raise ValueError(f"Unknown mode={mode}. Expected 'tf' or 'ar'.")

    def _teacher_forcing_decode(self, h: torch.Tensor, c: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Teacher forcing（shift-right）：
          decoder_in[:,0] = START
          decoder_in[:,t] = y_true[:,t-1] for t>=1
          predict y_true[:,t]
        """
        B, T, D = y_true.shape
        if T != self.seq_len:
            raise ValueError(f"decoder_target length mismatch: got T={T}, expected seq_len={self.seq_len}")

        start = self.start_token.expand(B, 1, D)          # (B,1,3)
        dec_in = torch.cat([start, y_true[:, :-1, :]], dim=1)  # (B,T,3)

        pred = self.decoder(dec_in, h, c)                 # (B,T,3)
        return pred

    def _autoregressive_decode(self, h: torch.Tensor, c: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        自回归推理：
          step0 input = START
          stept input = pred_{t-1}
        """
        preds = []
        dec_in = self.start_token.expand(batch_size, 1, self.input_size).to(device)

        for _ in range(self.seq_len):
            out, (h, c) = self.decoder.lstm(dec_in, (h, c))   # out: (B,1,H)
            pred = self.decoder.output_head(out)              # (B,1,3)
            preds.append(pred)
            dec_in = pred

        return torch.cat(preds, dim=1)                         # (B,T,3)

    def encode(self, encoder_input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(encoder_input)


class ModelConfig:
    """模型配置类（便于管理和保存配置）。"""

    def __init__(self):
        self.input_size = 3
        self.hidden_size = 128
        self.num_layers = 2
        self.dropout = 0.1
        self.output_size = 3
        self.seq_len = 20

    def to_dict(self) -> dict:
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "output_size": self.output_size,
            "seq_len": self.seq_len,
        }


if __name__ == "__main__":
    # 简单自测
    B, T, D = 4, 20, 3
    model = Seq2SeqModel()
    x = torch.randn(B, T, D)
    y = torch.randn(B, T, D)

    y_tf = model(x, decoder_target=y, mode="tf")
    print("TF:", y_tf.shape)

    y_ar = model(x, mode="ar")
    print("AR:", y_ar.shape)
