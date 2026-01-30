# 羽毛球轨迹预测项目 - 完整代码实现清单

## 项目概述

本项目实现了基于 LSTM Seq2Seq 的羽毛球轨迹预测系统，严格遵循规格书的所有固定约束。核心特点包括：

- **输入输出均为位移增量**（Δp）：网络不使用绝对位置，仅学习位移变化规律
- **固定采样窗口**：输入 20 增量步，预测 20 增量步，固定起点 s=20
- **组合损失函数**：增量 MSE + 击球点损失 + 能量耗散正则
- **完整的推理与可视化流程**：从推理到 CSV 导出、GIF 动画、3D 投影图

---

## 代码文件清单

### 1. 数据处理模块 (src/data/)

#### 1.1 `read_csv_and_convert.py`
**职责**：读取原始 CSV 并转换单位

- `read_csv_trajectory()`: 读取单条 CSV 文件，转换 mm → m，生成绝对位置和增量序列
- `load_all_trajectories()`: 批量加载所有 Take 目录下的 CSV 文件
- `validate_trajectory_length()`: 检验轨迹长度是否满足最小要求（≥41）
- `get_trajectory_stats()`: 获取轨迹集合的统计信息（长度、Δp 均值方差等）

**关键约束**：
- 坐标转换：$x = X1/1000, y = Y1/1000, z = Z1/1000$（毫米到米）
- 轨迹长度验证：$T \geq 41$（需满足 $s + 20 \leq T - 21$）

---

#### 1.2 `windowing.py`
**职责**：按固定规则切窗生成样本

- `WindowingSlicer.get_valid_indices()`: 计算有效的窗口起点 $s \in [20, T-21]$
- `WindowingSlicer.generate_samples()`: 从单条轨迹生成所有样本
- `Sample`: 数据类，存储单个样本的 X、Y、锚点 $p_s$ 等信息
- `SampleBatch.collate_samples()`: 将样本列表整理成批处理张量

**固定约束**：
- 输入窗口：$X = [\Delta p_{s-20}, ..., \Delta p_{s-1}]$（20 步）
- 输出窗口：$Y = [\Delta p_s, ..., \Delta p_{s+19}]$（20 步）
- 锚点：$p_s$（预测开始时刻的绝对位置）

---

#### 1.3 `normalize_delta.py`
**职责**：对增量进行 z-score 标准化

- `NormalizationParams`: 存储标准化参数（均值 μ、标准差 σ）的数据类
- `DeltaNormalizer.compute_normalization_params()`: 从训练集计算 μ 和 σ（逐维）
- `DeltaNormalizer.normalize()`: 标准化增量 $\tilde{\Delta p} = (\Delta p - \mu) / \sigma$
- `DeltaNormalizer.denormalize()`: 反标准化 $\Delta p = \tilde{\Delta p} \cdot \sigma + \mu$

**关键原则**：
- 标准化参数仅从训练集计算，推理时固定使用
- 网络输入输出均在标准化空间中进行
- 计算损失和还原绝对位置前需反标准化

---

#### 1.4 `split_by_file.py`
**职责**：按文件级别划分数据集，防止数据泄漏

- `FileBasedSplitter.split_trajectories()`: 按 train/val/test 比例划分轨迹（文件级别）
- `FileBasedSplitter.split_samples()`: 根据轨迹划分，对样本进行对应的划分
- `DatasetWrapper`: 数据集包装类，提供 `.get_split()` 接口访问各集合
- `save_split() / load_split()`: 持久化存储划分信息

**约束**：同一轨迹的所有样本只出现在一个集合中，确保无信息泄漏

---

### 2. 模型与损失函数 (src/models/ 和 src/losses/)

#### 2.1 `lstm_seq2seq.py`
**职责**：定义 LSTM Seq2Seq 网络

- `LSTMEncoder`: 2 层 LSTM（hidden_size=128，dropout=0.1），输入 20 步，输出隐状态 (h, c)
- `LSTMDecoder`: 2 层 LSTM + MLP 头（Linear(128→64) + ReLU + Linear(64→3)）
- `Seq2SeqModel`: 完整的 Encoder-Decoder 模型
  - `forward()`: 支持 Teacher Forcing（训练）和自回归推理两种模式
  - `_autoregressive_decode()`: 第 0 步输入零向量，后续步输入上一步预测

**固定配置**：
- 编码器：2 层 LSTM，hidden_size=128，dropout=0.1
- 解码器：2 层 LSTM，hidden_size=128，dropout=0.1
- 输出头：MLP 层 (128→64→3)
- 序列长度：输入 20，输出 20

---

#### 2.2 `delta_mse.py`
**职责**：计算增量预测 MSE 损失

- `DeltaMSELoss`: 标准 MSE 损失，$L_\Delta = \frac{1}{20} \sum_{k=0}^{19} \|\Delta \hat{p}_{s+k} - \Delta p_{s+k}\|_2^2$
- `DeltaMSELossDetailed`: 返回各维度（X、Y、Z）的单独损失，便于分析

**说明**：在标准化空间中计算 MSE，最后通过权重 λ_Δ=1.0 在总损失中调整

---

#### 2.3 `hitpoint.py`
**职责**：击球点检测与损失函数

- `HitpointDetector.detect_hit_in_trajectory()`: 检测向下穿越 z=1.5m 的位置
  - 穿越条件：$(z_i - 1.5 > 0) \land (z_{i+1} - 1.5 < 0) \land (z_{i+1} - z_i < 0)$
  - 返回最早满足条件的离散点索引（不插值）
- `HitpointLoss`: 计算击球点损失 $L_{hit} = \|\hat{x}_{hit} - x_{hit}\|_2^2$
  - 若 GT 或 Pred 未检测到击球点，则 $L_{hit} = 0$

---

#### 2.4 `energy.py`
**职责**：能量耗散正则化项

- `EnergyRegularizer`: 计算机械能 $E_j = 0.5 \|v_j\|_2^2 + g \cdot z_j$
  - 速度：$v_j = (p_{j+1} - p_j) / \Delta t$
  - 能量上升惩罚：$L_{energy} = \frac{1}{19} \sum_{j=s}^{s+18} \max(0, E_{j+1} - E_j)^2$
- `EnergyRegularizerWithGT`: 同时计算 GT 和预测的能量损失，便于对比

**固定常量**：$g=9.81$，$\Delta t = 1/120$，容忍 $\epsilon = 0$

---

#### 2.5 `total.py`
**职责**：总损失函数组合

- `TotalLoss`: 组合所有损失项
  $$L_{total} = \lambda_\Delta L_\Delta + \lambda_{hit} L_{hit} + \lambda_{energy} L_{energy}$$
- `TotalLossConfig`: 管理所有固定权重和常量
- `reconstruct_abs_position_from_delta()`: 从锚点和增量还原绝对位置

**固定权重**：$\lambda_\Delta = 1.0$，$\lambda_{hit} = 20.0$，$\lambda_{energy} = 0.1$

---

### 3. 训练与推理 (main_*.py)

#### 3.1 `main_train.py`
**职责**：训练主程序

- `Trainer` 类管理完整的训练流程：
  1. 加载数据、验证长度、生成样本、标准化
  2. 按文件级别划分 train/val/test
  3. 初始化模型、优化器、损失函数
  4. 执行训练循环和验证
  5. 保存最优 checkpoint

**配置示例**：
```python
config = {
    'data_root': '...',
    'output_dir': '...',
    'num_epochs': 50,
    'batch_size': 16,
    'learning_rate': 0.001,
    'train_ratio': 0.7,
    'val_ratio': 0.1,
    'test_ratio': 0.2,
    'seed': 42,
}
```

---

#### 3.2 `predict_best.py`
**职责**：推理模块

- `BestModelPredictor`: 加载最优 checkpoint，执行单样本或批次推理
  - `predict_single()`: 单样本推理（自回归）
  - `predict_batch()`: 批处理推理
- `InferenceEngine`: 整合推理流程
  - `predict_trajectory()`: 对单条轨迹的推理
  - `predict_all_trajectories()`: 批量推理所有轨迹

**推理流程**：
1. 提取输入窗口（原始增量）
2. 标准化输入
3. 自回归推理得到预测增量
4. 反标准化和还原绝对位置

---

### 4. 导出与可视化 (src/inference/)

#### 4.1 `export_csv.py`
**职责**：导出预测结果为 CSV 文件

- `CSVExporter.export_single_trajectory()`: 导出单条轨迹的 21 个对齐点
  - 列：Frame#, Time, X1, Y1, Z1, X_prd, Y_prd, Z_prd, PointError, HitGT_Flag, HitPred_Flag
  - PointError：三维欧式距离
  - Hit Flag：标记击球点所在行（1/0）
- `CSVExporter.export_batch_trajectories()`: 批量导出
- `CSVLoader`: 从导出的 CSV 加载数据

**文件命名规则**：
```
Take_00X_Ball_stroke_N__lstm_seq2seq_obs20_pred20_deltaOnly_m__s20__eval.csv
```

---

#### 4.2 `make_gif.py`
**职责**：生成 GIF 动画

- `GifGenerator.generate_gif_from_arrays()`: 从数组生成 GIF
  - 总共 21 帧（k=0..20）
  - 每帧显示：GT 全部（绿色空心圆）+ Pred 递增（红色叉）
  - 击球点标记（蓝/红实心圆）
- `Plot3DTrajectory.plot_trajectories()`: 绘制完整的 3D 轨迹图

**样式设定**：
- GT：绿色空心圆（α=0.6）
- Pred：红色叉（α=0.8）
- 击球点：蓝/红实心圆（较大）

---

#### 4.3 `plot_last_proj.py`
**职责**：投影图可视化

- `ProjectionPlotter`: 绘制 XY、XZ、YZ 三张投影图
  - `plot_xy_projection()`: XY 平面投影
  - `plot_xz_projection()`: XZ 平面投影
  - `plot_yz_projection()`: YZ 平面投影
- `MultiPanelProjectionPlotter.plot_multi_projection()`: 在单张图中显示三个投影

**坐标范围设定**：
- X: [-3, 3] m
- Y: [0, 20] m
- Z: [0, 3] m

---

#### 4.4 `main_export_and_viz.py`
**职责**：推理、导出与可视化的集成主程序

- `ExportAndVisualizationPipeline` 类管理完整流程：
  1. 加载数据和轨迹
  2. 初始化推理器
  3. 批量推理
  4. 导出 CSV
  5. 生成 GIF 和投影图
  6. 计算评估指标

---

### 5. 工具类与配置 (src/utils/)

#### 5.1 `metrics.py`
**职责**：评估指标计算

- `PointErrorMetric.compute_point_error()`: 计算逐点欧式距离
  $$PointError_j = \sqrt{(X_{prd} - X_1)^2 + (Y_{prd} - Y_1)^2 + (Z_{prd} - Z_1)^2}$$
- `ValidationMetric.compute_validation_metrics()`: 验证集平均 PointError（用于模型选择）
- `ErrorAnalyzer`: 时间和空间维度的错误分析

**关键用途**：验证集平均 PointError 是判断最优 checkpoint 的指标

---

#### 5.2 `paths.py`
**职责**：路径管理

- `ProjectPaths`: 中心化的路径管理
  - 数据目录：`sliced_data/`
  - 输出子目录：`checkpoints/`、`csv_eval/`、`gifs/`、`figures/3d/`、`figures/proj_xy/` 等
- `DataFileLister.list_all_trajectories()`: 列出所有轨迹 ID
- `DataFileLister.group_by_take()`: 按 Take 分组

**固定实验标签**：`lstm_seq2seq_obs20_pred20_deltaOnly_m`

---

#### 5.3 `seed.py`
**职责**：随机种子管理

- `RandomSeedManager.set_all_seeds()`: 设置 Python、NumPy、PyTorch 等的随机种子
  - 固定种子：42
  - 启用确定性模式确保可重复性
- `ExperimentSeeds`: 多种子实验支持

---

## 项目目录结构

```
badminton_predict_1_24/
  sliced_data/                 # 原始数据（只读）
    Take_005_Ball/
      Take_005_Ball_stroke_*.csv
    ...
    Take_009_Ball/
  outputs/                     # 所有输出（可写）
    checkpoints/               # 模型 checkpoint 和标准化参数
    csv_eval/                  # 导出的评估 CSV
    gifs/                      # 轨迹动画 GIF
    figures/
      3d/                      # 3D 图片
      proj_xy/                 # XY 投影
      proj_xz/                 # XZ 投影
      proj_yz/                 # YZ 投影
    logs/                      # 训练日志和数据划分信息
  src/
    data/
      read_csv_and_convert.py
      windowing.py
      normalize_delta.py
      split_by_file.py
    models/
      lstm_seq2seq.py
    losses/
      delta_mse.py
      hitpoint.py
      energy.py
      total.py
    inference/
      predict_best.py
      export_csv.py
      make_gif.py
      plot_last_proj.py
    utils/
      metrics.py
      paths.py
      seed.py
  main_train_1_25.py                # 训练入口
  main_export_and_viz.py       # 推理与可视化入口
  add_smooth_noise_to_csvs.py  # 添加高斯噪声
  calc_point_error_stats.py    # 计算轨迹的总击球点误差
  filter_bad_by_residual_and_curvature.py # 清洗不良轨迹
  plot_all_gt.py               # 画出真实轨迹
  ...
```

---

## 规格书核心约束的代码实现

### 1. 单位转换与增量定义
- **CSV 读取**（`read_csv_and_convert.py`）：mm → m 转换
- **增量序列**（`windowing.py`）：$\Delta p_t = p_{t+1} - p_t$

### 2. 固定窗口切法
- **采样点**（`windowing.py`）：s=20
- **输入窗口**：$\Delta p_{s-20}$ 到 $\Delta p_{s-1}$（共 20）
- **输出窗口**：$\Delta p_s$ 到 $\Delta p_{s+19}$（共 20）

### 3. 标准化
- **计算**（`normalize_delta.py`）：仅从训练集的 Δp 计算 μ 和 σ
- **应用**：标准化空间中的 LSTM 输入输出

### 4. 模型架构
- **Encoder**（`lstm_seq2seq.py`）：2 层 LSTM（hidden=128）
- **Decoder**：2 层 LSTM + MLP 头
- **Teacher Forcing**：训练时输入真实增量

### 5. 损失函数
- **增量 MSE**（`delta_mse.py`）：λ_Δ=1.0
- **击球点损失**（`hitpoint.py`）：λ_hit=20.0
- **能量正则**（`energy.py`）：λ_energy=0.1

### 6. 击球点检测
- **平面**（`hitpoint.py`）：z=1.5m
- **穿越条件**：向下穿越（离散点，不插值）

### 7. 导出与可视化
- **CSV 列**（`export_csv.py`）：Frame#, Time, X1, Y1, Z1, X_prd, Y_prd, Z_prd, PointError, HitGT_Flag, HitPred_Flag
- **GIF 帧数**（`make_gif.py`）：21 帧
- **投影图**（`plot_last_proj.py`）：XY、XZ、YZ

---

## 使用流程

### 步骤 1：训练
```bash
python main_train_1_25.py
```
输入：真实轨迹(sliced_data/)
输出：最佳模型与日志(outputs/checkpoint、outputs/logs)

### 步骤 2：推理与导出
```bash
python main_export_and_viz.py
```
输入：真实轨迹(sliced_data/) 、模型(outputs/checkpoint)
输出：CSV、GIF、投影图及评估指标(outputs/)

---

## 代码质量保证

1. **类型注解**：所有函数均包含参数和返回类型注解
2. **文档字符串**：详细的模块、类和函数文档
3. **错误处理**：捕获和报告异常
4. **日志输出**：关键步骤的进度显示（✓/✗）
5. **可重复性**：固定随机种子（42）
6. **单元测试**：每个模块底部包含 `if __name__ == "__main__"` 的测试代码

---

## 依赖库

- PyTorch（深度学习框架）
- NumPy（数值计算）
- Pandas（数据处理）
- Matplotlib（可视化）
- PIL（图像处理）
详细参照requirements.txt
---

## 总结

本项目实现了完整的羽毛球轨迹预测系统，严格遵循规格书的所有约束。代码结构清晰、模块化强、易于扩展。所有关键流程（数据预处理、模型训练、推理导出、可视化）都进行了充分的文档记录和实现。

## 注意事项

1.务必保证读取的sliced_data/位置与代码的位置一致；

2.Why_is_incremental_position_rather_than_absolute_position.md 是此代码的数学依据。

3.请按照requirements.txt安装依赖