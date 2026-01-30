## 数学问题定义：三维轨迹增量预测

令物体在离散时刻的三维位置为
$$
\mathbf{p}_t \in \mathbb{R}^3.
$$

定义相邻两帧的位移增量（差分）
$$
\Delta \mathbf{p}_t = \mathbf{p}_{t+1} - \mathbf{p}_t \in \mathbb{R}^3.
$$

---

## 任务（Task）

给定过去一段时间内的位移增量序列，预测未来若干步的位移增量序列；并可选地通过累加预测的位移增量来恢复未来的位置轨迹。

---

## 输入（Input）

设历史窗口长度为
$$
L.
$$

对任意时刻，输入为过去 $L$ 步的位移增量窗口
$$
\mathbf{X}_t=
\begin{pmatrix}
\Delta \mathbf{p}_{t-L}\\
\Delta \mathbf{p}_{t-L+1}\\
\vdots\\
\Delta \mathbf{p}_{t-1}
\end{pmatrix}
\in\mathbb{R}^{L\times 3}.
$$

---

## 输出（Output）

设预测步数为
$$
K.
$$

目标输出为未来 $K$ 步的位移增量序列
$$
\mathbf{Y}_t=
\begin{pmatrix}
\Delta \mathbf{p}_{t}\\
\Delta \mathbf{p}_{t+1}\\
\vdots\\
\Delta \mathbf{p}_{t+K-1}
\end{pmatrix}
\in\mathbb{R}^{K\times 3}.
$$

学习一个参数化预测器
$$
f_\theta:\mathbb{R}^{L\times 3}\rightarrow\mathbb{R}^{K\times 3},
$$
使得预测输出满足
$$
\widehat{\mathbf{Y}}_t=f_\theta(\mathbf{X}_t).
$$

---

## 损失函数（Loss）

通过最小化预测与真实位移增量之间的回归损失来学习参数
$$
\min_{\theta}\ \mathbb{E}_t\!\left[\frac{1}{K}\sum_{j=0}^{K-1}
\ell\!\left(\widehat{\Delta\mathbf{p}}_{t+j}^{(\theta)},\ \Delta\mathbf{p}_{t+j}^{\mathrm{GT}}\right)\right].
$$

其中 $$\widehat{\Delta\mathbf{p}}_{t+j}^{(\theta)}$$ 为模型（参数 $$\theta$$）预测的增量，$$\Delta\mathbf{p}_{t+j}^{\mathrm{GT}}$$ 为真实（Ground Truth）增量。




### 1) 增量 MSE
$$
L_{\Delta}=\frac{1}{K}\sum_{k=0}^{K-1}\left\|\Delta \hat{p}_{s+k}-\Delta p_{s+k}\right\|_2^2
=\frac{1}{20}\sum_{k=0}^{19}\left\|\Delta \hat{p}_{s+k}-\Delta p_{s+k}\right\|_2^2.
$$

### 2) 击球点损失
击球点为首次满足（阈值 $$z_0=1.5$$ m）：
$$
(z_i-z_0>0)\land(z_{i+1}-z_0<0)\land(z_{i+1}-z_i<0).
$$
若 GT 与 Pred 均检测到击球点，则
$$
L_{\text{hit}}=\left\|\hat{p}_{\text{hit}}-p_{\text{hit}}\right\|_2^2,
$$
否则 $$L_{\text{hit}}=0$$。

### 3) 能量上升惩罚（正则项）
$$
v_j=\frac{p_{j+1}-p_j}{\Delta t},\qquad
E_j=\frac{1}{2}\|v_j\|_2^2+g\,z_j,
$$
$$
L_{\text{energy}}=\frac{1}{K-1}\sum_{j=s}^{s+K-2}\max(0,E_{j+1}-E_j)
=\frac{1}{19}\sum_{j=s}^{s+18}\max(0,E_{j+1}-E_j).
$$
常量：$$g=9.81,\ \Delta t=\frac{1}{120}$$。

### 4) 总损失
$$
L_{\text{total}}=\lambda_{\Delta}L_{\Delta}+\lambda_{\text{hit}}L_{\text{hit}}+\lambda_{\text{energy}}L_{\text{energy}},
$$
$$
\lambda_{\Delta}=1.0,\quad \lambda_{\text{hit}}=20.0,\quad \lambda_{\text{energy}}=0.1.
$$


---

## 滚动预测流程（Rolling / Autoregressive）

首先基于输入窗口预测未来 $K$ 步位移增量
$$
\widehat{\Delta\mathbf{p}}_{t},\widehat{\Delta\mathbf{p}}_{t+1},\ldots,\widehat{\Delta\mathbf{p}}_{t+K-1}.
$$

随后将时间向前推进 $K$ 步，构造新的输入窗口：在保持窗口长度为 $L$ 的前提下，移除最早的若干历史增量，并将刚预测得到的 $K$ 步增量拼接到窗口末端，得到下一次预测所用的输入
$$
\mathbf{X}_{t+K}.
$$

重复上述过程若干次即可得到更长时域的预测序列。

---

## 位置重建

由最后一步真实绝对位置
$$
\mathbf{p}_t,
$$
可通过累加预测的位移增量恢复未来位置。对任意预测步长
$$
u\ge 1,
$$
有
$$
\widehat{\mathbf{p}}_{t+u}=\mathbf{p}_t+\sum_{j=0}^{u-1}\widehat{\Delta\mathbf{p}}_{t+j}.
$$
---

## 为什么不直接用位置做输入/输出：偏置（bias）与泛化性问题

在真实采集场景中，三维位置序列通常来自不同的动捕系统、不同相机标定与不同坐标系定义。此时观测到的位置往往带有系统性偏置（bias），例如固定的平移偏置、缓慢漂移、尺度误差或坐标系旋转等。设真实位置为
$$
\mathbf{p}_t,
$$
观测位置为
$$
\tilde{\mathbf{p}}_t.
$$
一种常见的偏置模型是
$$
\tilde{\mathbf{p}}_t = \mathbf{R}\mathbf{p}_t + \mathbf{b} + {\epsilon}_t,
$$
其中
$$
\mathbf{R}
$$
表示坐标系旋转或轴向不一致，
$$
\mathbf{b}
$$
表示常量平移偏置，
$$
{\epsilon}_t
$$
表示噪声项。

### 使用“位置作为输入、位置作为输出”的坏处

当模型以
$$
\tilde{\mathbf{p}}_{t-L},\ldots,\tilde{\mathbf{p}}_{t-1}
$$
作为输入并直接回归
$$
\tilde{\mathbf{p}}_{t},\ldots,\tilde{\mathbf{p}}_{t+K-1}
$$
时，模型会被迫同时学习两类因素：

1) 运动学规律（真正想学的）
$$
\mathbf{p}_{t+1}-\mathbf{p}_t
$$

2) 采集系统的坐标系与偏置（不想学、且跨域会变化的）
$$
\mathbf{R},\mathbf{b}
$$

在训练数据仅覆盖某一种动捕系统或某一套标定参数时，模型很容易把
$$
\mathbf{b}
$$
或
$$
\mathbf{R}
$$
当成“规律”的一部分进行拟合。这样一旦测试时换了动捕设备或换了坐标系定义（即
$$
\mathbf{b}
$$
与
$$
\mathbf{R}
$$
发生变化），输入分布就会发生域偏移，导致泛化性能显著下降。

更具体地看，当偏置为常量平移
$$
\tilde{\mathbf{p}}_t=\mathbf{p}_t+\mathbf{b}
$$
时，位置回归的绝对量级与零点位置都会随
$$
\mathbf{b}
$$
变化。模型输出的“绝对位置”会对该零点强依赖，从而在不同动捕系统之间产生系统性误差。

当偏置包含旋转
$$
\tilde{\mathbf{p}}_t=\mathbf{R}\mathbf{p}_t
$$
时，运动方向、重力方向、坐标轴含义都可能改变；如果模型直接学习绝对位置映射，则需要在函数内部隐式适配不同的
$$
\mathbf{R}
$$
，这通常需要大量覆盖多坐标系的数据才能学稳，否则跨系统性能会大幅波动。

### 使用“位移增量作为输出（并可作为输入）”的优势

采用位移增量
$$
\Delta \mathbf{p}_t=\mathbf{p}_{t+1}-\mathbf{p}_t
$$
可以显著削弱常见偏置带来的影响。以常量平移偏置为例，若
$$
\tilde{\mathbf{p}}_t=\mathbf{p}_t+\mathbf{b},
$$
则对应的观测增量满足
$$
\Delta \tilde{\mathbf{p}}_t
=
\tilde{\mathbf{p}}_{t+1}-\tilde{\mathbf{p}}_t
=
(\mathbf{p}_{t+1}+\mathbf{b})-(\mathbf{p}_t+\mathbf{b})
=
\Delta \mathbf{p}_t.
$$
也就是说，常量平移偏置在差分后会被抵消，从而使模型更专注于学习运动学本身，降低对不同动捕系统“零点定义”的依赖。

因此，在存在跨设备、跨标定、跨坐标系的数据场景中，相比直接回归绝对位置，使用位移增量建模通常具有更好的跨域鲁棒性与泛化能力；最终若需要绝对位置，可再通过累加方式重建轨迹。

---

## 为什么不直接用位置做输入/输出：仅平移偏置下的泛化性问题（本项目场景）

在本项目使用的动捕系统中，我们假设不存在坐标系旋转畸变等问题，主要误差来源是**常量平移偏置**。用数学形式表示，真实位置为
$$
\mathbf{p}_t,
$$
动捕观测位置为
$$
\tilde{\mathbf{p}}_t,
$$
两者关系为
$$
\tilde{\mathbf{p}}_t=\mathbf{p}_t+\mathbf{b},
$$
其中
$$
\mathbf{b}\in\mathbb{R}^3
$$
是由标定、原点选择或装置安装带来的固定偏移量。

### 例子：训练偏置为 b1，部署偏置为 b2

假设训练阶段使用的动捕系统偏置为
$$
\mathbf{b}_1,
$$
则训练数据满足
$$
\tilde{\mathbf{p}}^{(train)}_t=\mathbf{p}_t+\mathbf{b}_1.
$$

部署到实机时，由于动捕原点或标定变化，偏置变为
$$
\mathbf{b}_2,
$$
此时观测满足
$$
\tilde{\mathbf{p}}^{(test)}_t=\mathbf{p}_t+\mathbf{b}_2.
$$

### 直接回归绝对位置（输入位置，输出位置）的问题

若模型以绝对位置序列为输入并预测未来绝对位置，即学习映射
$$
f_\theta:\ (\tilde{\mathbf{p}}_{t-L},\ldots,\tilde{\mathbf{p}}_{t-1})\mapsto(\tilde{\mathbf{p}}_{t},\ldots,\tilde{\mathbf{p}}_{t+K-1}),
$$
那么在训练时模型接触到的输入分布被整体平移了
$$
\mathbf{b}_1,
$$
模型的输出空间同样被整体平移了
$$
\mathbf{b}_1.
$$

当部署时输入整体平移变成
$$
\mathbf{b}_2,
$$
而模型参数仍然更“习惯”训练域的零点定义，这会导致系统性偏差：即使模型把运动规律学得很好，预测出来的绝对位置也可能整体偏移一个常量量级。用最直观的方式写出来，如果模型在训练域学到的是“输出应包含训练偏置”，那么在测试域会出现近似的偏移误差
$$
{\tilde{\mathbf{p}}}^{(train)}_{t+u}-\tilde{\mathbf{p}}^{(test)}_{t+u}\approx \mathbf{b}_1-\mathbf{b}_2,\quad u=0,1,\ldots,K-1.
$$

这意味着误差下界与
$$
\|\mathbf{b}_1-\mathbf{b}_2\|
$$
同量级：只要更换动捕系统或重新标定导致偏置改变，绝对位置回归就会产生显著的系统性误差，从而**跨设备泛化性较差**。

### 回归位移增量（输入增量，输出增量）如何规避该问题

我们使用位移增量
$$
\Delta \mathbf{p}_t=\mathbf{p}_{t+1}-\mathbf{p}_t
$$
进行建模。对观测位置做同样差分，得到观测增量
$$
\Delta \tilde{\mathbf{p}}_t=\tilde{\mathbf{p}}_{t+1}-\tilde{\mathbf{p}}_t.
$$

在仅存在常量平移偏置的假设下，无论偏置是
$$
\mathbf{b}_1
$$
还是
$$
\mathbf{b}_2,
$$
都成立
$$
\Delta \tilde{\mathbf{p}}_t
=
(\mathbf{p}_{t+1}+\mathbf{b})-(\mathbf{p}_t+\mathbf{b})
=
\Delta \mathbf{p}_t.
$$

因此：

- 训练阶段
$$
\Delta \tilde{\mathbf{p}}^{(train)}_t=\Delta \mathbf{p}_t.
$$
- 部署阶段
$$
\Delta \tilde{\mathbf{p}}^{(test)}_t=\Delta \mathbf{p}_t.
$$

也就是说，平移偏置在差分后被完全抵消，训练与部署在“增量空间”看到的是同一个分布。模型学习的主要是运动学本身，而不是动捕原点位置，从而显著提升跨系统、跨标定情况下的鲁棒性与泛化能力。

若最终需要恢复绝对位置，可在给定起始位置的前提下累加预测增量进行重建：
$$
\widehat{\mathbf{p}}_{t+u}=\mathbf{p}_t+\sum_{j=0}^{u-1}\widehat{\Delta\mathbf{p}}_{t+j}.
$$
### 下步计划
设模型预测的 3D 位置增量为 $$\widehat{\Delta \mathbf{p}}_{t+k}\in\mathbb{R}^3$$，预测长度为 $$K.$$

为抑制积分漂移，即减小恢复绝对位置时的累积误差，并减小锯齿状、拐弯状真值对模型的影响，添加运动学一致性损失项：
$$
\mathcal{L}_{kin}
=
\frac{1}{K-1}\sum_{k=0}^{K-2}
\left\|
\widehat{\Delta \mathbf{p}}_{t+k+1}-
\widehat{\Delta \mathbf{p}}_{t+k}
\right\|_2^2.
$$



