Lecture 21 是将 **Lecture 20（深度生成模型原理）** 落地到自研 **Needle** 深度学习框架的工程实战课。相比此前完成的分类与序列监督学习任务（HW2 / Lec 09 / Lec 16 / Lec 18），生成对抗网络（GAN）在系统实现上首次打破了“单模型 + 单前向 + 单损失 + 单优化器”的经典范式，引入了**双网络博弈（Minimax Game）、同一计算图上的选择性梯度截断（`detach()`）、双优化器交替步进**以及**把内部训练循环抽象为可插拔损失模块（`GANLoss`）**的架构技巧。

本精学版将从底层自动微分计算图、采样张量生命周期、协方差正交不变性数学证明以及 Needle vs. PyTorch 梯度语义差异四个维度，彻底拆解这一生成式训练系统的每一行核心代码。

---

## 1. 全课程系统定位与核心瓶颈（Context & Learning Map）

在 CMU 10-414/714 的全栈知识体系中，Lecture 21 串联起了前后多个核心模块：

```text
Lecture 04/05 (Needle Autograd DAG & detach) ──┐
Lecture 07/09 (nn.Module / Adam / SoftmaxLoss) ├──> Lecture 21: Needle 中实现 GAN 端到端系统
Lecture 20    (GAN Minimax / 非饱和目标理论)    ──┘       ├─ 1. 潜空间采样与分布匹配验证
                                                        ├─ 2. 判别器/生成器计算图分叉与 detach()
                                                        └─ 3. 将对抗训练封装为 GANLoss 抽象层
```

为什么不能直接套用标准监督学习训练循环来训练生成对抗网络？因为系统层面面临三个本质冲突：

1. **双目标冲突与梯度隔离**：判别器 $D$ 需要最小化分类误差（拉近真实样本概率 $D(x) \to 1$、压低生成样本概率 $D(G(z)) \to 0$），而生成器 $G$ 需要反向欺骗判别器（拉高 $D(G(z)) \to 1$）。若直接对拼接图做反向传播，两者梯度会在 $G(z)$ 处发生目标冲突或互相污染。
2. **共享子图但参数更新分离**：更新 $D$ 时，必须用 $G(z)$ 作为输入，但**严禁**梯度流回 $G$；更新 $G$ 时，梯度**必须穿过** $D$ 的每一层反向流回 $G$，但**严禁**优化器更新 $D$ 的权重。
3. **训练循环耦合度高**：朴素写法将 `update_D` 与 `update_G` 裸露在主循环中，不仅导致每步重复执行两次 `model_G(Z)` 前向计算，也难以与现有的通用训练引擎（Trainer）对接。

---

## 2. 采样机制与二维高斯协方差的正交不变性推导

### 2.1 行向量布局下的协方差矩阵为什么是 $A^T A$？

Notebook 中通过如下代码生成真实数据集：

```python
A = np.array([[1, 2], [-0.2, 0.5]])
mu = np.array([2, 1])
num_sample = 3200
data = np.random.normal(0, 1, (num_sample, 2)) @ A + mu
```

在深度学习框架（Needle / PyTorch / NumPy）中，批量数据张量采用**行主序批量布局（Row-major Batch Layout）**，即每个样本 $z_i \in \mathbb{R}^{1 \times d}$ 是一个**行向量**，整个批次矩阵 $Z \in \mathbb{R}^{N \times d}$ 满足 $Z_{i,:} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mathbf{0}, I_d)$。

经线性层 $x = z A + \mu$（对应 `nn.Linear(2, 2)` 的前向计算 $Y = X W + b$，其中权重矩阵 $W = A \in \mathbb{R}^{2 \times 2}$）变换后，随机行向量 $x$ 的一阶矩与二阶中心矩（协方差矩阵）推导如下：

1. **均值向量（Mean）**：
   $$\mathbb{E}[x] = \mathbb{E}[z] A + \mu = \mathbf{0} \cdot A + \mu = \mu$$
2. **协方差矩阵（Covariance）**：按标准统计定义，随机向量的协方差是列向量外积 $\mathbb{E}[(x - \mu)^T (x - \mu)]$（注意此处 $x - \mu = z A$ 为 $1 \times 2$ 行向量，故 $(x-\mu)^T$ 为 $2 \times 1$ 列向量）：
   $$\Sigma = \operatorname{Cov}(x) = \mathbb{E}\big[(z A)^T (z A)\big] = A^T \mathbb{E}\big[z^T z\big] A = A^T I_2 A = A^T A$$

> **维度与转置警示**：若按传统数学教材使用列向量约定 $x = A z + \mu$，则协方差为 $A A^T$；但在神经网络的 `X @ W + b` 行向量约定中，协方差必然是 $W^T W$（即代码中的 `A.T @ A`）。如果错算 `A @ A.T`，会得到 $\begin{bmatrix} 5 & 0.8 \\ 0.8 & 0.29 \end{bmatrix}$，与真实协方差 $\begin{bmatrix} 1.04 & 1.9 \\ 1.9 & 4.25 \end{bmatrix}$ 完全不符。

### 2.2 为什么 `gA` 与 `A` 截然不同，但 `gA.T @ gA` 高度吻合？

原 Notebook 训练 2000 步后，观测到如下关键现象：

| 指标 | 真实参数（Ground Truth） | 生成器 $G$ 学到的参数 | 对比结论 |
| :--- | :--- | :--- | :--- |
| 均值向量 | $\mu = [2.000,\; 1.000]$ | $g_\mu = [2.042,\; 1.024]$ | 直接逐元素逼近 |
| 变换矩阵 | $A = \begin{bmatrix} 1.0 & 2.0 \\ -0.2 & 0.5 \end{bmatrix}$ | $g_A = \begin{bmatrix} 0.425 & -0.068 \\ -0.970 & -2.064 \end{bmatrix}$ | **逐元素完全不同** |
| 协方差矩阵 | $A^T A = \begin{bmatrix} 1.04 & 1.90 \\ 1.90 & 4.25 \end{bmatrix}$ | $g_A^T g_A = \begin{bmatrix} 1.121 & 1.972 \\ 1.972 & 4.266 \end{bmatrix}$ | **高度一致（分布等价）** |

**严格数学证明（正交群对称性 / Orthogonal Invariance）**：

标准多元高斯分布 $\mathcal{N}(\mathbf{0}, I_d)$ 的概率密度函数仅依赖于欧氏范数平方 $\|z\|_2^2$：

$$
p(z) = \frac{1}{(2\pi)^{d/2}} \exp\left(-\frac{1}{2} \|z\|_2^2\right)
$$

对任意 $d \times d$ **正交矩阵** $Q \in O(d)$（满足 $Q^T Q = Q Q^T = I_d$，几何上代表旋转或镜面反射），令 $z' = z Q$，则 $\|z'\|_2^2 = z Q Q^T z^T = \|z\|_2^2$ 且雅可比行列式 $|\det(Q)| = 1$，因此 $z'$ 与 $z$ **严格同分布**（$z' \stackrel{d}{=} z \sim \mathcal{N}(\mathbf{0}, I_d)$）。

于是，若生成器的权重矩阵满足 $g_A = Q A$，其生成的随机样本分布为：

$$
G(z) = z (Q A) + \mu = (z Q) A + \mu \stackrel{d}{=} z A + \mu = X
$$

并且其协方差矩阵精确守恒：

$$
g_A^T g_A = (Q A)^T (Q A) = A^T (Q^T Q) A = A^T I_2 A = A^T A
$$

**系统工程含义**：判别器 $D$ 只能观测数据空间中的概率分布 $p_G(x)$ 与 $p_{\text{data}}(x)$，完全不可观测潜变量 $z$ 与样本 $x$ 之间的配对关系。因此，线性 GAN 的全局最优解并非单个点，而是构成了一个与正交群 $O(2)$ 同胚的**等价流形** $\{g_A = Q A \mid Q \in O(2)\}$。这也解释了为什么隐式生成模型（GAN、Normalizing Flows、VAE）在无额外正则约束时天然存在**潜空间旋转不可辨识性（Latent Identifiability Ambiguity）**。

### 2.3 采样函数 `sample_G` 的张量与显存生命周期

观察 Notebook 中的采样函数：

```python
def sample_G(model_G, num_samples):
    Z = ndl.Tensor(np.random.normal(0, 1, (num_samples, 2)).astype("float32"))
    fake_X = model_G(Z)
    return fake_X.numpy()
```

从系统底层视角审视，这 4 行代码隐藏着三个容易忽视的细节：

1. **精度强转（`.astype("float32")`）**：`np.random.normal` 默认生成 IEEE 754 `float64`（双精度）数组；若不显式转为 `float32`，在 Needle 的 C++/CUDA 后端或 `float32` 权重矩阵乘法中会引发隐式类型不匹配或双倍带宽开销。
2. **推理期计算图冗余分配**：在 Needle 中，`ndl.Tensor(...)` 默认 `requires_grad=True`（或经 `model_G` 的可学习 `Parameter` 前向传播后，输出 `fake_X` 自动挂接了 `EWiseAdd` / `MatMul` 等 `Op` 节点与中间激活引用）。虽然此处仅有单层线性层且函数返回后局部变量 `fake_X` 被 Python GC 回收，但在深层生成网络（如 Diffusion UNet / StyleGAN）中，**采样阶段必须关闭计算图追踪**（在 Needle 中可通过逐层 `detach()` 或确保 `requires_grad=False`，在 PyTorch 中则使用 `with torch.no_grad():`），否则中间激活张量会迅速撑爆显存。
3. **设备同步与主机拷贝（`.numpy()`）**：当后端为 CUDA 时，`.numpy()` 会触发 GPU $\to$ CPU 的同步数据拷贝（Device-to-Host `cudaMemcpy`），仅应在可视化或日志落盘时调用，绝不能放在高频训练循环内部。

---

## 3. 二分类 `SoftmaxLoss` 与非饱和目标的梯度动力学推导

### 3.1 2-Class `SoftmaxLoss` $\iff$ `BCEWithLogitsLoss` 的精确等价性

判别器最后一层输出二维 logits 向量 $h(x) = [h_0(x), h_1(x)] \in \mathbb{R}^2$，其中索引 `0` 代表伪造（fake）、索引 `1` 代表真实（real）。将判别器判定样本为“真实”的概率记为 $D(x) \triangleq P(y=1 \mid x)$：

$$
D(x) = \frac{\exp(h_1(x))}{\exp(h_0(x)) + \exp(h_1(x))} = \frac{1}{1 + \exp\big(-(h_1(x) - h_0(x))\big)} = \sigma\big(\Delta h(x)\big)
$$

其中 $\Delta h(x) \triangleq h_1(x) - h_0(x)$ 是两类 logits 的差值，$\sigma(u) = \frac{1}{1 + e^{-u}}$ 为 Sigmoid 函数。同时判定为伪造的概率自然满足：

$$
1 - D(x) = \frac{\exp(h_0(x))}{\exp(h_0(x)) + \exp(h_1(x))} = \sigma\big(-\Delta h(x)\big)
$$

因此，对单个样本而言：
- 当传入标签 $y = 1$ 时，`SoftmaxLoss(h(x), 1)` $= -\log D(x) = \log(1 + e^{-\Delta h(x)})$；
- 当传入标签 $y = 0$ 时，`SoftmaxLoss(h(x), 0)` $= -\log(1 - D(x)) = \log(1 + e^{\Delta h(x)})$。

**工程优势**：Needle 在 HW2 中实现的 `SoftmaxLoss` 内部采用 **Log-Sum-Exp（减去最大值 $\max(h_0, h_1)$）** 技巧计算对数配分函数，天然具备数值稳定性，不会出现先算 `sigmoid(h)` 再取 `log(0)` 导致的 `NaN` / `-inf` 爆炸问题。其代价仅是在最后一层多出 1 个冗余输出维度（具有平移不变性 $h \mapsto h + c \cdot \mathbf{1}$）。

### 3.2 为什么必须用非饱和目标替代原始 Minimax 目标？

令判别器对伪造样本 $G(z)$ 输出的 logit 差值为 $\Delta h = h_1(G(z)) - h_0(G(z))$，从而 $D(G(z)) = \sigma(\Delta h)$。对比两种生成器损失函数关于 $\Delta h$ 的导数（这是反向传播流回生成器的核心梯度信号）：

1. **原始 Minimax 目标**：$\mathcal{L}_G^{\text{minimax}} = \log\big(1 - D(G(z))\big) = \log\big(1 - \sigma(\Delta h)\big) = -\log(1 + e^{\Delta h})$。求导得：
   $$\frac{\partial \mathcal{L}_G^{\text{minimax}}}{\partial \Delta h} = -\frac{e^{\Delta h}}{1 + e^{\Delta h}} = -\sigma(\Delta h) = -D(G(z))$$
2. **非饱和替代目标（Notebook 采用）**：$\mathcal{L}_G^{\text{NS}} = -\log D(G(z)) = -\log \sigma(\Delta h) = \log(1 + e^{-\Delta h})$。求导得：
   $$\frac{\partial \mathcal{L}_G^{\text{NS}}}{\partial \Delta h} = -\frac{e^{-\Delta h}}{1 + e^{-\Delta h}} = -\big(1 - \sigma(\Delta h)\big) = -\big(1 - D(G(z))\big)$$

将两种梯度在训练初期与收敛期对比：

| 训练阶段 | 判别器置信度 $D(G(z))$ | 原始 Minimax 梯度 $\left\|\frac{\partial \mathcal{L}_G^{\text{minimax}}}{\partial \Delta h}\right\|$ | 非饱和目标梯度 $\left\|\frac{\partial \mathcal{L}_G^{\text{NS}}}{\partial \Delta h}\right\|$ | 动力学后果 |
| :--- | :--- | :--- | :--- | :--- |
| **训练初期**（$G$ 很差，$D$ 轻松识破） | $D(G(z)) \to 0$（如 $10^{-5}$） | $\approx 10^{-5}$（**梯度消失**） | $\approx 1.0$（**强劲稳定**） | 原始目标导致 $G$ 几乎原地停滞；非饱和目标推动 $G$ 快速向真实分布移动 |
| **纳什均衡**（$G$ 逼近真实分布） | $D(G(z)) \approx 0.5$ | $0.5$ | $0.5$ | 二者拥有完全相同的驻点（Fixed Point）与梯度方向 |

这就是为何 `update_G` 中只需把假样本 `fake_Y = model_D(fake_X)` 喂给 `loss_D(fake_Y, ones)`（标签设为 `1`），即可一行代码实现数值稳定且无梯度消失的非饱和生成器更新。

---

## 4. Needle 自动微分计算图与 `detach()` 梯度分离深度剖析

理解 GAN 实现最关键的系统功底，是能够在脑中精确追踪 `update_D` 与 `update_G` 在 Needle Autograd DAG（Directed Acyclic Graph）中每条边的前向构造与反向 Adjoint 传播路径。

### 4.1 `update_D` 的计算图与 `detach()` 截断机制

```python
def update_D(X, Z, model_G, model_D, loss_D, opt_D):
    fake_X = model_G(Z).detach()
    fake_Y = model_D(fake_X)
    real_Y = model_D(X)
    assert X.shape[0] == Z.shape[0]
    batch_size = X.shape[0]
    ones = ndl.ones(batch_size, dtype="int32")
    zeros = ndl.zeros(batch_size, dtype="int32")
    loss = loss_D(real_Y, ones) + loss_D(fake_Y, zeros)
    loss.backward()
    opt_D.step()
```

回忆 HW1 中 Needle `Tensor.detach()` 的实现：`Tensor.make_const(self.realize_cached_data())`。它会创建一个**共享底层数据数组（零拷贝）、但 `op = None` 且 `inputs = []`** 的全新叶子节点 `fake_X`。由此构建的 DAG 如下：

```text
[前向建图 ──>]  与  [反向 Adjoint 传播 <══]（update_D 阶段）

  Z ──> [ model_G (W_G, b_G) ] ──> raw_fake_X     (孤立旧图：不与 loss 相连，backward 永远不会访问！)
                                       │
                                   .detach()  <── 物理断链：op=None, inputs=[]，共享底层 NDArray 数据
                                       ▼
                                    fake_X (叶子节点) ──> [ model_D (W_D, b_D) ] ──> fake_Y ──> loss_D(·, 0) ──┐
                                              ▲                     ▲                                          ├──> (+) ──> loss
                                              ╚═════ 终止于叶子 ═════╬══ 累加 ∂loss/∂W_D ═══╗                    │            ║
                                                                    ▼                     ║                    │            ║
                                    real_X (叶子节点) ──> [ model_D (W_D, b_D) ] ──> real_Y ──> loss_D(·, 1) ──┘            ║
                                                                    ▲                     ╚═════════════════════════════════╝
                                                                    └── 同一套 Parameter (W_D, b_D) 接收双分支 Adjoint 之和！
```

仔细观察图中的两个系统级要点：
1. **权重节点双分支 Adjoint 汇聚**：`model_D` 在一次前向中被调用了两次（`model_D(fake_X)` 和 `model_D(X)`），这意味着在 Needle 的反向拓扑遍历（`find_topo_sort`）中，`model_D` 的每个 `Parameter` 节点同时拥有来自 `real_Y` 分支和 `fake_Y` 分支的出边，反向传播时自动将两支路的伴随梯度相加（`sum_node_list`），精确得到 $\nabla_{W_D} \mathcal{L}_D = \nabla_{W_D}\mathcal{L}_{\text{real}} + \nabla_{W_D}\mathcal{L}_{\text{fake}}$。
2. **`detach()` 的双重价值**：
   - **计算与内存剪枝**：由于 `fake_X` 的 `inputs = []`，`loss.backward()` 的 DFS 拓扑排序完全不会进入 `model_G` 内部，省去了对生成器执行反向传播的全部算子开销，且 `raw_fake_X` 所在子图在 `detach()` 之后即可被立即释放。
   - **防止梯度污染**：避免了 `model_G` 参数的 `.grad` 被写入来自判别器目标的错误梯度。

### 4.2 `update_G` 的计算图与“借道不更新”现象

```python
def update_G(Z, model_G, model_D, loss_D, opt_G):
    fake_X = model_G(Z)
    fake_Y = model_D(fake_X)
    batch_size = Z.shape[0]
    ones = ndl.ones(batch_size, dtype="int32")
    loss = loss_D(fake_Y, ones)
    loss.backward()
    opt_G.step()
```

对应的前向与反向拓扑传播路径如下：

```text
[前向建图 ──>]  与  [反向 Adjoint 传播 <══]（update_G 阶段）

  Z ──> [ model_G (W_G, b_G) ] ──> fake_X ──> [ model_D (W_D, b_D) ] ──> fake_Y ──> loss_D(·, 1) ──> loss
                   ▲                 ▲                   ▲                                            ║
                   ╚══ 更新 W_G,b_G ══╩══ ∂loss/∂fake_X ══╩══ (也会计算 ∂loss/∂W_D，但 opt_G 忽略!) ════╝
                                                                     ▲
                                                opt_G 只持有 model_G.parameters()，不更新 W_D, b_D
```

这里存在一个**极易被初学者忽略的底层性能与语义细节**：
- 在 `update_G` 执行 `loss.backward()` 时，反向传播算法并不知道“你只打算更新 $G$”。因为 `model_D` 中的参数默认也是 `Parameter`（需要求导），Needle **仍然会顺带计算并写入 `W_D.grad` 和 `b_D.grad`**（对每个 `MatMul` 算子同时计算对输入激活的梯度 `dX` 和对权重的梯度 `dW`），只不过随后的 `opt_G.step()` 只遍历 `model_G.parameters()`，因此 `model_D` 的权重不会被改动。
- **生产级优化（冻结判别器参数求导）**：在大型图像/视频 GAN（例如判别器包含数十层残差卷积）中，进入 `update_G` 之前通常会显式遍历 `for p in model_D.parameters(): p.requires_grad = False`（并在更新完 $G$ 后恢复为 `True`）。注意：`requires_grad=False` **绝不会阻断梯度传回 `fake_X`**（只要输入 `fake_X.requires_grad == True`，反向算子依然计算 `dX = dY @ W_D^T` 传回生成器），它只是跳过了所有 `dW_D = X^T @ dY` 的权重梯度矩阵乘与显存写入，通常可为 `update_G` 的反向阶段节省 **30%–45%** 的计算量！

<div class="callout" markdown="1">
<strong>系统陷阱警示：为什么 Lecture 21 的 Needle 代码里没有写 `opt.reset_grad()` 也能收敛？</strong>

如果你把 Lecture 21 的 `update_D` / `update_G` 直接照搬到 PyTorch 中运行，模型会迅速发散甚至崩溃——因为代码里**完全没有调用 `opt_D.reset_grad()` 或 `opt_G.reset_grad()`**！

原因藏在 **Needle（HW1/HW2）与 PyTorch 自动微分引擎的底层设计差异**里：
- **Needle 的覆盖语义**：在 HW1 实现的 `compute_gradient_of_variables` 中，反向遍历结束后直接执行**赋值** `node.grad = grad`（覆盖旧值），而非累加。因此上一轮 `update_G` 残留在 `model_D` 参数上的脏梯度，会在下一轮 `update_D` 执行 `loss.backward()` 时被新梯度直接覆盖掉！
- **PyTorch 的累加语义**：PyTorch 的 `loss.backward()` 对叶子张量采用 **`param.grad += grad`（原地累加）**，以原生支持微批量梯度累积（Gradient Accumulation）。在 PyTorch 中如果忘记 `opt_D.zero_grad()` 和 `opt_G.zero_grad()`，不但历史梯度会无限叠加，更致命的是 **`update_G` 在 `model_D` 上留下的反方向对抗梯度会直接叠加进下一轮 `update_D` 的梯度里，彻底破坏判别器训练**！

**工程最佳实践**：即便在 Needle 中，也应当养成在每次 `loss.backward()` 之前显式调用 `opt_D.reset_grad()` / `opt_G.reset_grad()` 的习惯，避免框架迁移时踩入隐蔽的梯度污染深坑。
</div>

---

## 5. `GANLoss` 模块化抽象：架构解耦与计算复用剖析

将裸露的双步循环重构成 `GANLoss` 类，是本讲最精彩的软件工程设计之一。我们来逐行追踪 `GANLoss.forward` 执行时的计算图演化：

```python
# 主循环调用侧
fake_X = model_G(Z)                 # (1) 仅执行 1 次生成器前向！构建 G 计算图
loss = gan_loss.forward(fake_X, X)  # (2) 内部先更新 D，再用新 D 计算 G 的损失
loss.backward()                     # (3) 仅对 G 计算图反向传播
opt_G.step()                        # (4) 更新 G 参数
```

在 `gan_loss.forward(fake_X, X)` 内部，同一个 `fake_X` 张量经历了**两阶段计算图分叉（Two-Phase Graph Forking）**：

```text
Stage 0 (外部):   Z ──> [ model_G ] ──> fake_X (保留指向 model_G 的完整计算图边)
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 │ 分支 A: _update_D(real_X, fake_X)                │ 分支 B: forward 剩余部分
                 ▼                                                 ▼
      fake_X.detach() (截断!)                              fake_X (保持不断链!)
                 │                                                 │
        [ model_D (旧权重 W_D) ]                           [ model_D (已更新权重 W_D') ]
                 │                                                 │
         + real_X ──> [ model_D (W_D) ]                         fake_Y
                 │                                                 │
           loss_D_total                                    loss_G = loss_D(fake_Y, 1)
                 │                                                 │
       loss_D_total.backward()                              return loss_G ──> 外部 loss.backward()
       opt_D.step()  ==> W_D 就地演进为 W_D' !                                 外部 opt_G.step()
```

### 两种实现方案的工程对比

| 维度 | 显式双函数方案（`update_D` + `update_G`） | 模块化封装方案（`GANLoss`） |
| :--- | :--- | :--- |
| **每步调用 `model_G(Z)` 次数** | **2 次**（`update_D` 算一次，`update_G` 又用相同 `Z` 算一次） | **1 次**（外部算一次 `fake_X` 后被两个阶段复用，**生成器前向 FLOPs 减半**） |
| **主训练循环接口形态** | 高度定制化，暴露 `model_D`、`opt_D`、`loss_D` 等细节 | 与标准监督学习循环几乎同构（`pred = model(input); loss = criterion(pred, target)`） |
| **多损失联合组合难度** | 较高（需手工侵入循环拼接损失） | 极低：如图像修复 / Pix2Pix 可直接写 `loss = l1_loss(fake_X, X) + 0.01 * gan_loss.forward(fake_X, X)` |
| **$D:G$ 更新步数比扩展（如 $k=5$）** | 直接在主循环里对 `update_D` 套 `for _ in range(k)` | 需将采样器传入 `GANLoss` 或在 `_update_D` 中管理缓冲池（Replay Buffer） |
| **随机噪声一致性** | `update_D` 和 `update_G` 复用同一份 `Z` | 复用同一份 `fake_X`（但注意 `model_D` 权重已从 $W_D$ 更新为 $W_D'$） |

---

## 6. 训练循环细节与从 2D Toy 到真实大尺度 GAN 的工程演进

观察主训练循环中的小批量采样逻辑：

```python
def train_gan(data, batch_size, num_epochs):
    assert data.shape[0] % batch_size == 0
    for epoch in range(num_epochs):
        begin = (batch_size * epoch) % data.shape[0]
        X = data[begin: begin+batch_size, :]
```

这里有三个从教学原型迈向真实生产级生成系统时必须升级的工程要点：

1. **变量命名与实际数据遍历量**：此处 `data.shape[0] = 3200`，`batch_size = 32`，每 100 次循环才完整扫过一次数据集。因此 `num_epochs = 2000` 实质上是 **2000 个梯度更新步（steps / iterations）**，等价于 **20 个完整 Epochs**。
2. **数据打乱（Data Shuffling）**：此处合成数据 `data` 在构造时本身就是独立同分布采样，因此顺序切片等价于随机采样；但在真实图像数据集（如按类别排序的 MNIST / ImageNet）中，如果不做每个 Epoch 的随机打乱（`DataLoader(..., shuffle=True)`），判别器在连续几十个 batch 内只会看到单一类别的真实图片，会立刻诱发剧烈的**模式坍塌（Mode Collapse）**。
3. **优化器动量配置（Adam $\beta_1$）**：本讲使用了 Needle 默认的 `Adam(lr=0.01)`（通常 $\beta_1 = 0.9, \beta_2 = 0.999$）。在深层卷积 GAN（DCGAN / StyleGAN）实践中，由于对抗博弈的损失曲面随对手权重动态漂移（非平稳优化），过大的动量惯性 $\beta_1=0.9$ 容易引起双网络剧烈震荡，工程上通常将 Adam 的一阶动量调低至 $\beta_1 = 0.5$（甚至 $\beta_1 = 0.0$，如 BigGAN / StyleGAN2）并配以 TTUR（Two Time-Scale Update Rule，判别器使用略高于生成器的学习率）。

---

## 7. 深度推导与自测思考题

{% details 思考题 1：如果把 `GANLoss.forward` 中两行代码的顺序调换，在 Needle 和 PyTorch 中分别会发生什么？ %}
**问题**：假设某工程师将 `GANLoss.forward` 错误地写成如下顺序（先用当前 `model_D` 算出 `fake_Y`，再调用 `_update_D` 更新 `model_D`）：

```python
def forward_buggy(self, fake_X, real_X):
    fake_Y = self.model_D(fake_X)       # (A) 用旧权重 W_D 构建前向图
    self._update_D(real_X, fake_X)      # (B) opt_D.step() 就地修改 W_D -> W_D' !
    batch_size = real_X.shape[0]
    ones = ndl.ones(batch_size, dtype="int32")
    loss = self.loss_D(fake_Y, ones)    # (C) 后续外部调用 loss.backward()
    return loss
```

**深度解答**：

1. **数学与算法层面（梯度版本撕裂）**：前向步骤 `(A)` 中保存的激活值 `fake_Y` 以及隐层 ReLU 掩码是由**旧权重 $W_D$** 计算的；但步骤 `(B)` 执行 `opt_D.step()` 后，`model_D` 参数张量底层的内存数据已被修改为**新权重 $W_D'$**。当外部执行 `loss.backward()` 时，反向算子读取了新的 $W_D'$ 来对旧激活求导——前向与反向使用了两套不一致的权重，导致计算出的梯度既不是旧 $D$ 的真梯度，也不是新 $D'$ 的真梯度！
2. **PyTorch 中的运行结果（直接抛出 RuntimeError）**：PyTorch 对每个可微张量维护了 **In-place Version Counter（原地修改版本号）**。步骤 `(A)` 在保存 `W_D` 供反向传播使用时记录了版本号 `v`；步骤 `(B)` 的 `opt_D.step()` 原地更新了 `W_D`，使其版本号递增为 `v + 1`。当外部调用 `loss.backward()` 时，PyTorch 自动微分引擎检测到版本号不匹配，立即抛出经典报错：
   `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`。
3. **Needle 中的运行结果（静默逻辑 Bug！）**：在 HW1/HW2 版本的 Needle 中，自动微分引擎没有实现版本号校验，且 `opt_D.step()` 是直接替换 `param.data = ...`（或修改 `cached_data`）。因此代码**不会报错崩溃**，而是静默地用陈旧的 `fake_Y` 和更新后的 `W_D'` 算出错误梯度！在写 `GANLoss` 这类包含副作用（Side Effect）的前向模块时，**必须确保所有对共享权重的 `step()` 发生在构建最终返回计算图之前**。
{% enddetails %}

{% details 思考题 2：如何从 Notebook 实测的 `A` 与 `gA` 数值反推出两者之间的正交矩阵 $Q$？ %}
**问题**：原 Notebook 训练得到真实矩阵 $A = \begin{bmatrix} 1.0 & 2.0 \\ -0.2 & 0.5 \end{bmatrix}$ 与生成器权重 $g_A \approx \begin{bmatrix} 0.425 & -0.068 \\ -0.970 & -2.064 \end{bmatrix}$。请给出求解最优正交矩阵 $Q \in O(2)$ 使得 $\|Q A - g_A\|_F$ 最小的解析方法，并检验 $Q$ 是纯旋转还是含镜面反射？

**深度解答**：

1. **正交 Procrustes 问题（Orthogonal Procrustes Problem）解析解**：
   目标等价于最大化矩阵内积：
   $$\min_{Q^T Q = I} \|Q A - g_A\|_F^2 = \|A\|_F^2 + \|g_A\|_F^2 - 2\operatorname{tr}(Q A g_A^T)$$
   对矩阵 $M = g_A A^T$ 做奇异值分解（SVD）：$M = U \Sigma V^T$，则最优正交矩阵的闭式解为：
   $$Q^* = U V^T$$
2. **使用行列式快速判断旋转 vs. 反射**：
   直接计算 $\det(A)$ 与 $\det(g_A)$ 的符号（因为若 $g_A \approx Q A$，则 $\det(g_A) \approx \det(Q)\det(A)$）：
   - $\det(A) = 1.0 \times 0.5 - 2.0 \times (-0.2) = 0.5 + 0.4 = +0.90 > 0$；
   - $\det(g_A) = 0.425 \times (-2.064) - (-0.068) \times (-0.970) \approx -0.877 - 0.066 = -0.943 < 0$。
   注意 $|\det(g_A)| \approx 0.943$ 与 $|\det(A)| = 0.90$ 非常接近（面积缩放因子一致），而符号相反，意味着 $\det(Q^*) = -1$！
3. **几何结论**：生成器不仅对潜空间做了旋转，还叠加了一次**镜面反射（Reflection）**。在 $g_A \approx Q A$ 下，大约对应 $Q \approx g_A A^{-1} = \begin{bmatrix} 0.425 & -0.068 \\ -0.970 & -2.064 \end{bmatrix} \cdot \frac{1}{0.9}\begin{bmatrix} 0.5 & -2.0 \\ 0.2 & 1.0 \end{bmatrix} \approx \begin{bmatrix} 0.221 & -1.020 \\ -0.998 & -0.138 \end{bmatrix}$，可以看到两行长度均近似为 $1$ 且点积近似为 $0$（$Q Q^T \approx I_2$），完美印证了二维高斯的 $O(2)$ 正交不变性！
{% enddetails %}

{% details 思考题 3：若要将本讲的 `GANLoss` 升级为 WGAN-GP（带梯度惩罚的 Wasserstein GAN），Needle 的自动微分引擎需要满足什么核心特性？ %}
**问题**：Lecture 20 提到原始 GAN 在分布支撑集不重叠时 JS 散度恒为常数，而 **WGAN-GP** 通过在真实样本与伪造样本的随机插值点 $\hat{x} = \epsilon x + (1 - \epsilon) G(z)$ 上施加 1-Lipschitz 梯度惩罚来稳定训练：
$$\mathcal{L}_D^{\text{WGAN-GP}} = \mathbb{E}[D(G(z))] - \mathbb{E}[D(x)] + \lambda \, \mathbb{E}_{\hat{x}}\Big[\big(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1\big)^2\Big]$$
在 Needle 中实现这一损失项，需要底层 Autograd 引擎具备什么能力？与本讲的 `detach()` 有何关联？

**深度解答**：

1. **核心需求：高阶微分 / 二阶反向传播（Double Backward / Differentiable Adjoint Graph）**。
   惩罚项中包含判别器输出对输入 $\hat{x}$ 的梯度 $\nabla_{\hat{x}} D(\hat{x})$，而优化判别器权重 $W_D$ 时，又需要对整个 $\mathcal{L}_D^{\text{WGAN-GP}}$ 关于 $W_D$ 再求一次导（即求混合二阶偏导 $\frac{\partial}{\partial W_D}\big(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1\big)^2$）。
2. **与 Lecture 04 Needle 设计的完美闭环**：
   还记得 Lecture 04 中为什么强调 Needle 的 `Op.gradient(out_grad, node)` **必须使用 Needle 自身的 `Tensor` 算子（而非底层 raw `NDArray` / NumPy）来构造伴随梯度**吗？正是为了把“反向传播过程本身”也构建成一个可微的**扩展计算图（Extended Computation Graph）**！只要 `compute_gradient_of_variables` 返回的 `grad_x` 保留计算图（不调用 `.detach()`），就可以继续对其做平方、求和并再次调用 `.backward()` 把二阶梯度反传给 $W_D$。
3. **关键注意点**：
   - 构造插值点 $\hat{x} = \epsilon \cdot \text{real\_X} + (1-\epsilon) \cdot \text{fake\_X.detach()}$ 时，依然必须对 `fake_X` 调用 `.detach()`，否则梯度惩罚项的二阶导会意外穿过插值点反传回生成器 $G$；
   - 判别器最后一层去掉 Softmax/Sigmoid，改为单标量输出（Critic，`nn.Linear(10, 1)`），且一般不能在判别器中使用 `BatchNorm`（因为 BatchNorm 引入跨样本耦合，破坏了逐样本独立计算 $\nabla_{\hat{x}_i} D(\hat{x}_i)$ 的前提，通常改用 `LayerNorm`）。
{% enddetails %}
