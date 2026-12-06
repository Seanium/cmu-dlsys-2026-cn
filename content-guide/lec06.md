第 6 讲在 CMU 10-414/714 的全栈课程体系中起着**承上启下**的关键枢纽作用：第 4–5 讲已经构建了自动微分引擎（Autograd Engine），能够对任意 DAG 计算图自动求解梯度；而从第 6 讲开始，我们直面深度学习系统的核心工程命题——**拿到精确梯度之后，如何确保一个深达数十甚至上百层的非凸神经网络能够稳定启动、高效收敛，且不撑爆 GPU 显存**。本讲的数学推导与系统设计将直接转化为 **HW2** 中 Needle 框架的 `needle.init` 与 `needle.optim` 核心模块。

---

## 一、系统上下文与知识地图

训练一个深度神经网络失败，90% 以上源于以下三类底层病态，而本讲的三大模块正是针对这三类瓶颈的精确解药：

```text
+------------------------------------------------------------------------------+
|                  深度网络训练的三大底层瓶颈与本讲对应解法                         |
+------------------------------------------------------------------------------+
|  [瓶颈 1] 信号传播失稳（指数级消失 / 爆炸）                                     |
|     └──► 根因：矩阵连乘 Jacobian 奇异值偏离 1，或全零/常数初始化对称坍缩         |
|     └──► 解法：Xavier / Kaiming 方差保持初始化（精确匹配激活函数二阶矩缩放）     |
|                                                                              |
|  [瓶颈 2] 损失地形病态曲率（高条件数 κ = λ_max / λ_min）与跨层梯度尺度失配       |
|     └──► 根因：一阶 GD 受限于最陡方向步长上限 2/λ_max，平坦方向推进极慢          |
|     └──► 解法：Momentum / Nesterov（二阶惯性加速） + Adam/AdamW（对角预条件）   |
|                                                                              |
|  [瓶颈 3] 算力吞吐与显存带宽受限（Full-Batch 昂贵 + 优化器状态吃掉 HBM）         |
|     └──► 根因：全数据集梯度计算冗余；Adam 维护 FP32 主权重与双矩状态             |
|     └──► 解法：小批量随机化（SGD/Mini-batch）+ 混合精度/8-bit 优化器显存治理     |
+------------------------------------------------------------------------------+
```

---

## 二、全连接网络、广播内存视图与反向规约

Slide 5 给出了带偏置项全连接层的批处理矩阵表达：

$$Z_{i+1} = \sigma_i\left(Z_i W_i + \mathbf{1} b_i^T\right), \quad Z_i \in \mathbb{R}^{m \times d_{\text{in}}},\; W_i \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}},\; b_i \in \mathbb{R}^{d_{\text{out}}}$$

在系统底层，**为什么绝不能真正构造矩阵 $\mathbf{1} b_i^T \in \mathbb{R}^{m \times d_{\text{out}}}$？**

1. **零拷贝广播（Zero-Copy Broadcasting）**：在 NumPy、PyTorch 与 Needle（见第 13 讲 / HW3）中，张量由 `(data_ptr, shape, strides, offset)` 四元组描述。将形状为 `(1, d_out)`、步长为 `(d_out, 1)` 的偏置向量广播为 `(m, d_out)` 时，系统只需将第 0 维的步长置零：

```text
原始偏置 b_i^T:     shape = (1, 4),   strides = (4, 1)    物理内存仅占 4 × 4B = 16 Bytes
                    [ b0 | b1 | b2 | b3 ]

广播视图 broadcast: shape = (m, 4),   strides = (0, 1)    物理内存仍占 16 Bytes（零拷贝！）
                    访问元素 (row, col) 的物理地址偏移 = row * 0 + col * 1 = col
```

2. **反向传播中的广播对偶（Adjoint Reduction）**：在自动微分中，“前向广播复制了 $m$ 份”意味着偏置 $b_i$ 在计算图中有 $m$ 条出边分别贡献给批内 $m$ 个样本。根据第 4 讲的多分支伴随量累加规则，偏置的梯度必然是对批维度求**规约和（Summation）**：

$$\nabla_{b_i} \ell = \mathbf{1}^T G_{\text{pre}} = \sum_{k=1}^{m} \left(G_{i+1} \circ \sigma_i'(Z_i W_i + \mathbf{1}b_i^T)\right)_{k,:} \in \mathbb{R}^{d_{\text{out}}}$$

这也是为何在 Needle HW1/HW2 中，`BroadcastTo` 算子的反向规则恰好对应 `Summation` 算子。

---

## 三、病态曲率与二阶动力学：GD、Newton、Momentum 与 Nesterov

### 3.1 梯度下降为何振荡？——条件数 $\kappa$ 的精确谱分析

Slide 8 指出梯度下降是 $\ell_2$ 范数下的局部最速下降方向。对其做一阶泰勒展开并在半径为 $\epsilon$ 的欧氏球上最小化即可证明：

$$\min_{\|d\|_2 \le \epsilon} \left\{f(\theta_t) + \nabla f(\theta_t)^T d\right\} \implies d^* = -\epsilon \frac{\nabla f(\theta_t)}{\|\nabla f(\theta_t)\|_2}$$

当目标函数为 Slide 9 中的正定二次型 $f(\theta) = \frac{1}{2}\theta^T P \theta + q^T \theta$（$P = P^T \succ 0$，最优解 $\theta^* = -P^{-1}q$）时，令误差向量 $e_t = \theta_t - \theta^*$，并利用特征分解 $P = Q \Lambda Q^T$（特征值 $0 < \lambda_{\min} = \lambda_1 \le \dots \le \lambda_n = \lambda_{\max}$）变换到特征坐标系 $\tilde{e}_t = Q^T e_t$：

$$\tilde{e}_{t+1, i} = (1 - \alpha \lambda_i)\,\tilde{e}_{t, i} \implies \tilde{e}_{t, i} = (1 - \alpha \lambda_i)^t \tilde{e}_{0, i}$$

这一解耦公式揭示了 Slide 9 全部现象的数学根源：

- **稳定性上限**：为了不发散，必须对所有特征值满足 $|1 - \alpha \lambda_i| < 1$，因此最大允许学习率受最陡方向（最大曲率 $\lambda_{\max}$）锁死：$\alpha < \frac{2}{\lambda_{\max}}$。
- **收敛瓶颈**：当步长 $\alpha$ 接近 $\frac{2}{\lambda_{\max}}$ 时（如 Slide 9 左图 $\alpha = 0.35$），$1 - \alpha \lambda_{\max} \in (-1, 0)$，负号导致迭代点在窄谷两侧正负交替**锯齿振荡**；而一旦为了消除振荡把 $\alpha$ 调小（如右图 $\alpha = 0.1$），沿平坦方向 $\lambda_{\min}$ 的衰减因子 $1 - \alpha \lambda_{\min}$ 极其接近 $1$，收敛陷入停滞。
- **最优固定步长与收敛率**：令两极端特征值的收缩因子幅值相等，即 $1 - \alpha^* \lambda_{\min} = -(1 - \alpha^* \lambda_{\max})$，解得：

$$\alpha^*_{\text{GD}} = \frac{2}{\lambda_{\max} + \lambda_{\min}}, \qquad \rho_{\text{GD}} = \max_i |1 - \alpha^* \lambda_i| = \frac{\kappa - 1}{\kappa + 1}, \quad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$$

其中 $\kappa$ 称为 Hessian 的**条件数（Condition Number）**。当 $\kappa \gg 1$（深度网络中 $\kappa$ 常达 $10^4$ 以上）时，$\rho_{\text{GD}} \approx 1 - \frac{2}{\kappa}$，达到精度 $\varepsilon$ 所需的迭代次数为 $O(\kappa \log(1/\varepsilon))$。

### 3.2 牛顿法为何不适用于深度网络？

将 $f(\theta)$ 在 $\theta_t$ 处展开至二阶泰勒近似并令导数为零：

$$\hat{f}_t(\theta) = f(\theta_t) + g_t^T(\theta - \theta_t) + \frac{1}{2}(\theta - \theta_t)^T H_t (\theta - \theta_t) \implies \nabla \hat{f}_t(\theta_{t+1}) = 0 \implies \theta_{t+1} = \theta_t - H_t^{-1} g_t$$

在特征基下，$H_t^{-1}$ 把每个方向的梯度精确除以 $\lambda_i$，等效地将所有特征值白化为 $1$（条件数瞬间降为 $\kappa = 1$），因此二次函数一步收敛。但在深度学习系统中面临两大致命障碍（对应 Slide 11）：

1. **存储与计算灾难**：若模型有 $N = 10^9$（1B）参数，显式 Hessian 矩阵有 $N^2 = 10^{18}$ 个元素，仅 FP32 存储就需要 $4 \times 10^{18}\text{ B} = 4\text{ Exabytes}$；直接求逆更是 $O(N^3)$ 复杂度。即便用自动微分的 Hessian-Vector Product（Pearlmutter 技巧，只需一次前向+二次反向）配合共轭梯度法近似求解 $H_t^{-1} g_t$，每一步优化仍需执行数十次完整反向传播，吞吐远低于一阶方法。
2. **非凸鞍点吸引陷阱**：深度网络高维损失地形中绝大多数驻点都是**鞍点（Saddle Points）**，其 Hessian 存在负特征值 $\lambda_j < 0$。沿负曲率方向，真实下降方向应使参数远离鞍点，但牛顿更新 $-H_t^{-1} g_t = -\frac{g_{t,j}}{\lambda_j}$ 因分母为负而**反转符号**，反而将迭代点精准地“吸”向鞍点或局部极大值！

### 3.3 Momentum 的二阶动力学推导：为何能把 $\kappa$ 降为 $\sqrt{\kappa}$？

Slide 12 采用保持梯度尺度的 EMA 形式动量：

$$u_{t+1} = \beta u_t + (1 - \beta) g_t, \qquad \theta_{t+1} = \theta_t - \alpha u_{t+1}$$

（记 $\tilde{\alpha} = \alpha(1-\beta)$，则与经典的 Polyak Heavy Ball 形式 $\theta_{t+1} = \theta_t - \tilde{\alpha} g_t + \beta(\theta_t - \theta_{t-1})$ 完全等价！）

为了看清它的二阶物理动力学，消去中间变量 $u$，得到离散**二阶差分方程**（即带阻尼的谐振子方程）：

$$(\theta_{t+1} - \theta_t) - \beta(\theta_t - \theta_{t-1}) = -\tilde{\alpha} \nabla f(\theta_t)$$

在特征基下对每个特征值 $\lambda_i$，构造二维状态向量 $\begin{bmatrix} \tilde{e}_{t+1,i} \\ \tilde{e}_{t,i} \end{bmatrix}$，状态转移由 $2 \times 2$ 伴随矩阵（Companion Matrix）主导：

$$\begin{bmatrix} \tilde{e}_{t+1,i} \\ \tilde{e}_{t,i} \end{bmatrix} = \underbrace{\begin{bmatrix} 1 + \beta - \tilde{\alpha}\lambda_i & -\beta \\ 1 & 0 \end{bmatrix}}_{T(\lambda_i)} \begin{bmatrix} \tilde{e}_{t,i} \\ \tilde{e}_{t-1,i} \end{bmatrix}$$

求 $T(\lambda_i)$ 的特征方程：

$$\mu^2 - (1 + \beta - \tilde{\alpha}\lambda_i)\mu + \beta = 0$$

- **临界阻尼与复根区域**：当判别式 $\Delta = (1 + \beta - \tilde{\alpha}\lambda_i)^2 - 4\beta \le 0$ 时，两个特征值为共轭复根，其模长恒为 $|\mu_{1,2}| = \sqrt{\beta}$！
  - 这从数学上解释了 Slide 13 的核心现象：**共轭复根对应阻尼振荡（导致轨迹绕过谷底并可能出现短暂的非单调反弹），但衰减速度由 $\sqrt{\beta}$ 统一控制！**
- **最优收敛率**：令 $\lambda_{\min}$ 与 $\lambda_{\max}$ 同时落在临界阻尼边界 $(1+\beta-\tilde{\alpha}\lambda)^2 = 4\beta$ 上，联立解得：

$$\sqrt{\beta^*} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}, \qquad \tilde{\alpha}^* = \left(\frac{2}{\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}}\right)^2, \qquad \rho_{\text{HB}} = \sqrt{\beta^*} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}$$

**硬件与算法收益对比**：当条件数 $\kappa = 10^4$ 时，标准 GD 需要 $O(10^4)$ 步，而动量法仅需 $O(\sqrt{10^4}) = O(100)$ 步——**不增加任何 Hessian 计算，仅凭 $O(N)$ 的额外状态存储就实现了平方级迭代加速**。

### 3.4 动量无偏修正与 Nesterov 前瞻阻尼的机理

#### 1. 零初始化偏差的精确展开（Slide 14）

当 $u_0 = 0$ 时，将 $u_t = \beta u_{t-1} + (1-\beta) g_{t-1}$ 逐层展开（为统一记号，令第 $1$ 步梯度为 $g_1$，或按 Slide 14 记从 $t=0$ 起第 $t+1$ 次状态为 $u_{t+1}$）：

$$u_{t+1} = (1 - \beta)\sum_{k=0}^{t} \beta^{t-k} g_k$$

注意权重系数之和并非 $1$，而是一个截断几何级数：

$$(1 - \beta)\sum_{k=0}^{t} \beta^{t-k} = (1 - \beta)\cdot \frac{1 - \beta^{t+1}}{1 - \beta} = 1 - \beta^{t+1}$$

因此，若梯度的期望保持平稳（$\mathbb{E}[g_k] \approx g$），则 $\mathbb{E}[u_{t+1}] = (1 - \beta^{t+1}) g$。在初始几步（例如 $\beta = 0.9, t=0$），$1 - \beta^1 = 0.1$，动量幅度被系统性压缩了 $10$ 倍。将其除以 $(1 - \beta^{t+1})$ 即恢复严格无偏估计 $\hat{u}_{t+1} = \frac{u_{t+1}}{1 - \beta^{t+1}}$；而当 $t \to \infty$ 时 $\beta^{t+1} \to 0$，修正因子自然平滑退化为 $1$。

![Lecture 6 Slide 14：零初始化动量（左）与引入 1/(1-β^{t+1}) 无偏修正后动量（右）的轨迹与损失曲线对比。无偏修正消除了初始冷启动步长缩水，但更大的初速度也在第 4–5 步带来了轻微的惯性过冲反弹。](/assets/images/lec06_s14.png)

#### 2. Nesterov 动量为何能“提前刹车”？（Slide 15）

Nesterov 动量在预估的前瞻点 $\theta_t - \alpha u_t$ 处计算梯度：

$$u_{t+1} = \beta u_t + (1 - \beta)\nabla_\theta f(\theta_t - \alpha u_t), \qquad \theta_{t+1} = \theta_t - \alpha u_{t+1}$$

对前瞻点处的梯度做一阶泰勒展开：

$$\nabla_\theta f(\theta_t - \alpha u_t) \approx \nabla_\theta f(\theta_t) - \alpha H_t u_t$$

代入动量更新方程得到：

$$u_{t+1} \approx \beta u_t + (1 - \beta)\nabla_\theta f(\theta_t) \underbrace{- \alpha(1-\beta) H_t u_t}_{\text{隐式二阶曲率阻尼项}}$$

**物理直觉**：当速度方向 $u_t$ 指向高曲率崖壁（$H_t u_t$ 很大）时，Nesterov 的前瞻梯度自动减去一个正比于 $H_t u_t$ 的反向制动力！这使得它在即将冲过谷底前就“提前感知上坡并刹车”，彻底抹平了 Slide 15 左图标准动量的过冲与扭摆。

![Lecture 6 Slide 15：标准动量（左）与 Nesterov 动量（右）在病态二次型上的对比（α=0.35, β=0.7）。Nesterov 通过前瞻点梯度隐式引入了二阶曲率阻尼项，完全消除了谷底反弹，轨迹光滑切入极小值点。](/assets/images/lec06_s15.png)

<div class="callout" markdown="1">
<strong>工程实现技巧（如何避免 Nesterov 的两次前向/梯度评估？）：</strong>
在 PyTorch / Needle 等自动微分框架中，反向传播总是在当前参数 $\theta_t$ 处计算出梯度 $g_t = \nabla f(\theta_t)$，若真要去 $\theta_t - \alpha u_t$ 处重算一遍前向+反向，算力直接翻倍。工程上采用<strong>变量替换</strong> $\tilde{\theta}_t \triangleq \theta_t - \alpha u_t$（始终直接维护前瞻参数 $\tilde{\theta}_t$）：

$$u_{t+1} = \beta u_t + (1-\beta) \nabla f(\tilde{\theta}_t)$$
$$\tilde{\theta}_{t+1} = \tilde{\theta}_t - \alpha \left( (1+\beta) u_{t+1} - \beta u_t \right) = \tilde{\theta}_t - \alpha \left(\beta u_{t+1} + (1-\beta)\nabla f(\tilde{\theta}_t)\right)$$

只需维护一套参数与一次反向传播，即可在数学上精确等价于 Nesterov 动量！
</div>

---

## 四、Adam 偏差修正、自适应预条件与 AdamW 解耦权重衰减

### 4.1 Adam 完整更新链与双项偏差修正

记第 $t$ 步（$t = 1, 2, \dots$）的小批量梯度为 $g_t = \nabla_\theta f(\theta_{t-1})$，带完整无偏修正的 Adam 算法如下（默认超参数通常为 $\beta_1 = 0.9,\; \beta_2 = 0.999,\; \epsilon = 10^{-8}$）：

1. **一阶矩（梯度均值）更新与无偏修正**：
   $$u_t = \beta_1 u_{t-1} + (1 - \beta_1) g_t, \qquad \hat{u}_t = \frac{u_t}{1 - \beta_1^t}$$
2. **二阶原始矩（梯度平方均值）更新与无偏修正**：
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^{\odot 2}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
3. **自适应坐标缩放更新**：
   $$\theta_t = \theta_{t-1} - \alpha \frac{\hat{u}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

**为什么二阶矩的偏差修正比一阶矩更致命？**
因为 $\beta_2$ 通常高达 $0.999$！若不做无偏修正，第 $1$ 步时 $u_1 = 0.1 g_1$，而 $v_1 = 0.001 g_1^2 \implies \sqrt{v_1} \approx 0.0316 |g_1|$。此时更新步长 $\frac{u_1}{\sqrt{v_1}} \approx \frac{0.1}{0.0316}\text{sign}(g_1) \approx \mathbf{3.16\,\text{sign}(g_1)}$——不仅没有缩小，反而被**错误放大了 $3.16$ 倍**，在训练第 $1$ 步极易引发梯度震荡或参数飞出合理区间。加入双项无偏修正后，第 $1$ 步 $\hat{u}_1 = g_1,\; \hat{v}_1 = g_1^2$，步幅严格归一化为 $\alpha \cdot \text{sign}(g_1)$（尺度不变性！）。

### 4.2 几何本质：对角预条件器与信号-噪声比（SNR）

忽略 $\epsilon$ 时，Adam 的单步更新可写成矩阵预条件形式：

$$\theta_t = \theta_{t-1} - \alpha D_t^{-1} \hat{u}_t, \qquad D_t = \text{diag}\left(\sqrt{\hat{v}_t}\right)$$

这带来三大深度网络极其渴求的工程性质：

- **梯度尺度不变性（Scale Invariance）**：若将某一层的损失或梯度整体乘以常数 $c > 0$，分子 $\hat{u}_t$ 放大 $c$ 倍，分母 $\sqrt{\hat{v}_t}$ 也放大 $c$ 倍，更新步长保持不变！这完美解决了不同层类型（Embedding、Attention、LayerNorm、FFN）梯度跨越多个数量级的问题。
- **隐式信任域（Trust Region）与信噪比自适应**：注意 $\hat{u}_t \approx \mathbb{E}[g]$，而 $\hat{v}_t \approx \mathbb{E}[g^2] = (\mathbb{E}[g])^2 + \text{Var}(g)$。因此：
  $$\left|\frac{\hat{u}_t}{\sqrt{\hat{v}_t}}\right| \approx \frac{|\mathbb{E}[g]|}{\sqrt{(\mathbb{E}[g])^2 + \text{Var}(g)}} \le 1$$
  - 当某参数方向梯度方向一致、噪声极小时（高 SNR），比值趋近 $1$，迈出满幅步长 $\alpha$；
  - 当某参数方向梯度正负剧烈抖动、方差很大时（低 SNR），比值自动趋近 $0$，自动减速刹车！
- **与经验 Fisher 矩阵的联系**：$v_t$ 是经验 Fisher 信息矩阵（Empirical Fisher $\mathbb{E}[g g^T]$）对角元素的指数移动平均，因此 Adam 可视作极低开销的**对角拟自然梯度 / 对角预条件方法**。

### 4.3 工程必考：Adam + L2 正则化 vs. AdamW 解耦权重衰减

在原生 SGD 中，向损失函数添加 $L_2$ 正则项 $\frac{\lambda}{2}\|\theta\|_2^2$（梯度变为 $g_t + \lambda \theta_{t-1}$）与直接对权重做指数衰减 $\theta_t = (1 - \alpha \lambda)\theta_{t-1} - \alpha g_t$ **数学上完全等价**。

**但在 Adam 中，二者绝不等价！**（Loshchilov & Hutter, ICLR 2019 *Decoupled Weight Decay Regularization*）：

| 机制 | 更新公式 | 底层缺陷 / 工程表现 |
| :--- | :--- | :--- |
| **Adam + L2 正则化**（耦合） | $\tilde{g}_t = g_t + \lambda \theta_{t-1}$<br>用 $\tilde{g}_t$ 计算 $\hat{u}_t, \hat{v}_t$<br>$\theta_t = \theta_{t-1} - \alpha \frac{\hat{u}_t}{\sqrt{\hat{v}_t}+\epsilon}$ | $\lambda \theta_{t-1}$ 既混入了二阶矩 $\hat{v}_t$，又在更新时被 $\sqrt{\hat{v}_t}$ 除掉！导致**历史梯度大的权重衰减极弱**，而梯度小的权重衰减过强，且最优 $\lambda$ 与学习率 $\alpha$ 强耦合，泛化性明显受损 |
| **AdamW**（解耦权重衰减） | 仅用原始任务梯度 $g_t$ 计算 $\hat{u}_t, \hat{v}_t$<br>$\theta_t = (1 - \alpha \lambda)\theta_{t-1} - \alpha \frac{\hat{u}_t}{\sqrt{\hat{v}_t}+\epsilon}$ | 所有参数以完全一致的相对速率 $\alpha \lambda$ 衰减，不受梯度尺度 $\sqrt{\hat{v}_t}$ 扭曲；权重衰减超参数与自适应梯度更新彻底解耦，是当今几乎所有 LLM（GPT/LLaMA/DeepSeek 等）的默认标配 |

<div class="callout" markdown="1">
<strong>LLM 工程最佳实践：</strong>使用 AdamW 时，通常对 <strong>Bias 向量、LayerNorm / RMSNorm 的增益参数（$\gamma, \beta$）</strong> 显式设置 <code>weight_decay = 0.0</code>，仅对二维及以上的线性投影/卷积权重矩阵施加权重衰减，避免扭曲归一化层的特征尺度与偏置中心。
</div>

### 4.4 小批量 SGD 的统计方差与 GPU 算术强度权衡

回顾 Slide 19 展示的同等计算预算对比：全批量 GD 耗费 $1$ 个 epoch 算力仅走 $1$ 步，而小批量 SGD 在相同算力下可更新 $m/|B|$ 步。

![Lecture 6 Slide 19：全批量梯度下降（左，α=0.35）与小批量 SGD（右，α=0.1）在同等算力预算下的收敛对比（红圈标示相同计算量位置）。虽然小批量梯度存在随机噪声，但单位算力内的参数更新频次提升数十倍，实际收敛效率远超全批量更新。](/assets/images/lec06_s19.png)

从统计与硬件双重视角看，批大小 $|B|$ 的选取处于一个精确的平衡点（Critical Batch Size）：

- **统计视角**：假设单样本梯度协方差为 $\Sigma$，小批量平均梯度 $\hat{g}_B$ 是无偏估计，且方差按批大小线性下降：
  $$\mathbb{E}[\hat{g}_B] = \nabla f(\theta), \qquad \text{Cov}(\hat{g}_B) = \frac{1}{|B|}\Sigma$$
  当 $|B|$ 远小于临界批大小（梯度噪声远大于真实梯度信号）时，增大 $|B|$ 可线性增大可用学习率（Linear Scaling Rule：$\alpha \propto |B|$）而不损失样本效率；但超过临界批大小后，真实梯度已被准确估计，继续增大 $|B|$ 只是白白浪费算力（每步收益递减）。
- **硬件视角（Roofline 模型）**：GPU 的 Tensor Core 执行矩阵乘 $Z_i W_i$ 时，将权重矩阵 $W_i$ 从 HBM 读入片上 SRAM 所需的带宽成本是固定的。批大小 $|B|$ 越大，同一份权重被复用的次数越多，算术强度（FLOPs/Byte）近似正比于 $|B|$。因此 $|B|$ 不能小到让 GPU 退化为 Memory-Bound（通常单卡微批次至少需保证矩阵乘维度达到 Tensor Core 饱和阈值，如 $64\text{–}256$ 以上；单卡放不下时则使用梯度累积 Gradient Accumulation）。

---

## 五、优化器显存占用账本（Optimizer Memory Footprints）

在现代大模型训练中，**限制模型规模的往往不是参数本身，而是优化器状态！** 设模型总参数量为 $\Psi$（例如 7B 模型 $\Psi = 7 \times 10^9$），下表精确核算常见优化器在 **FP32 全精度训练** 与 **FP16/BF16 混合精度训练（Mixed Precision with FP32 Master Weights）** 下的静态显存账本（不含激活值与通信缓冲区）：

| 优化器方案 | 训练精度模式 | 权重（Model） | 梯度（Grad） | FP32 主权重（Master） | 一阶矩 $u$ | 二阶矩 $v$ | 总字节 / 参数 | 7B 模型静态显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SGD（无动量）** | FP32 | 4 B | 4 B | — | — | — | **8 B** | 56 GB |
| **SGD + Momentum** | FP32 | 4 B | 4 B | — | 4 B | — | **12 B** | 84 GB |
| **Adam / AdamW** | FP32 | 4 B | 4 B | — | 4 B | 4 B | **16 B** | 112 GB |
| **SGD + Momentum** | BF16/FP16 混合精度 | 2 B | 2 B | 4 B | 4 B | — | **12 B** | 84 GB |
| **Adam / AdamW** | BF16/FP16 混合精度 | 2 B | 2 B | 4 B | 4 B | 4 B | **16 B** | **112 GB** |
| **8-bit AdamW**（Dettmers et al.） | BF16/FP16 混合精度 | 2 B | 2 B | 4 B | 1 B | 1 B | **10 B** | **70 GB** |

> 注：部分分布式框架（如 PyTorch FSDP / DeepSpeed ZeRO）在梯度累加时为防下溢会保留 FP32 梯度（$4\text{ B}$），此时混合精度 AdamW 静态占用会进一步升至 $2 + 4 + 4 + 4 + 4 = 18\text{ B}$ / 参数（7B 模型达 $126\text{ GB}$）。

混合精度 AdamW 显存占用可视化（每参数 $16\text{ Bytes}$ 拆解）：

```text
|<--- 2B --->|<--- 2B --->|<------- 4B ------->|<------- 4B ------->|<------- 4B ------->|
+------------+------------+--------------------+--------------------+--------------------+
| BF16 权重  | BF16 梯度  |    FP32 Master     |   FP32 一阶矩 u    |   FP32 二阶矩 v    |
|  (12.5%)   |  (12.5%)   |   主权重 (25.0%)   |      (25.0%)       |      (25.0%)       |
+------------+------------+--------------------+--------------------+--------------------+
|<====== 模型计算份 ======>|<=================== 优化器独占状态：75% (12B/param) ==========>|
```

**关键系统洞见**：

1. **为何混合精度仍需 FP32 Master Weights？**：当学习率 $\alpha \approx 10^{-4}$、参数量级 $w \approx 10^{-1}$ 时，单步更新量 $\Delta w \approx 10^{-5}$。在 BF16（尾数仅 $7$ 位，机器精度 $\approx 7.8 \times 10^{-3}$）或 FP16（尾数 $10$ 位）下直接执行 $w + \Delta w$ 会发生严重的**舍入吞没（Swamping）**，导致微小更新全部归零！因此必须在 FP32 主权重上累加更新，再转换回 BF16/FP16 执行下一轮前向/反向。
2. **8-bit 优化器（本讲讲师 Tim Dettmers 的代表作）**：既然优化器状态占了静态显存的 $75\%$，Dettmers 等人（ICLR 2022）提出 **分块动态树量化（Block-wise Dynamic Quantization）**，将一阶矩 $u$ 与二阶矩 $v$ 压缩至 8-bit 存储，并在片上寄存器反量化计算，几乎无损地将 Adam 状态显存削减 $75\%$（$8\text{ B} \to 2\text{ B}$）。
3. **优化器 `step()` 是典型的 Memory-Bound 算子**：每个参数仅需约 $10\text{–}15$ 次标量浮点运算，却要从 HBM 读入 `grad, master_w, u, v` 并写回 `master_w, u, v, bf16_w`（共约 $26\text{–}30\text{ Bytes}$ 访存），算术强度 $< 0.5\text{ FLOP/Byte}$。因此现代框架广泛采用 **Multi-Tensor Fused AdamW Kernel**，将上百个参数张量合并在单次 CUDA Kernel Launch 内完成，消除 Launch 延迟并打满 HBM 带宽。

---

## 六、权重初始化：从对称坍缩到 Xavier / Kaiming 精确推导

### 6.1 为什么不能全零初始化，也不能设为相同非零常数？

Slide 22 证明了全零初始化 $W_i = 0$ 会让反向传播公式 $G_i = (G_{i+1} \circ \sigma_i'(Z_i W_i)) W_i^T$ 彻底归零。

进一步思考：如果把所有权重初始化为相同的**非零常数** $W_{i, jk} = c \ne 0$ 呢？

- 前向传播时，同一层所有隐藏神经元接收到的加权和完全相同，因而输出完全相同：$z_{i+1, 1} = z_{i+1, 2} = \dots = z_{i+1, n}$；
- 反向传播时，所有神经元的梯度也严格相等；
- 无论训练多少步，该层所有 $n$ 个神经元都将保持**完全对称、恒同演化**，整层权重矩阵的秩永久坍缩为 $1$，网络退化为每层只有 $1$ 个神经元的极窄网络！

因此，随机初始化的第一个使命是**打破对称性（Symmetry Breaking）**，而第二个更精细的使命则是**保持信号与梯度在深层网络中的方差恒定（Variance Preservation）**。

### 6.2 Xavier / Glorot 初始化推导（线性 / Tanh / Sigmoid 激活）

考虑一个不含偏置（或偏置初始化为 $0$）的线性层 $y = W^T x$，其中 $x \in \mathbb{R}^{n_{\text{in}}}$，$y \in \mathbb{R}^{n_{\text{out}}}$，$W \in \mathbb{R}^{n_{\text{in}} \times n_{\text{out}}}$。假设 $x$ 各分量独立同分布且零均值（$\mathbb{E}[x_j] = 0$），$W$ 各元素独立同分布且零均值（$\mathbb{E}[W_{jk}] = 0$），且 $W$ 与 $x$ 相互独立。

对于输出的第 $k$ 个分量 $y_k = \sum_{j=1}^{n_{\text{in}}} W_{jk} x_j$：

1. **前向方差传播**：
   $$\text{Var}(y_k) = \sum_{j=1}^{n_{\text{in}}} \text{Var}(W_{jk} x_j) = \sum_{j=1}^{n_{\text{in}}} \text{Var}(W_{jk})\,\text{Var}(x_j) = n_{\text{in}} \cdot \text{Var}(W) \cdot \text{Var}(x)$$
   为保证前向激活方差在逐层传播中不衰减也不爆炸（$\text{Var}(y_k) = \text{Var}(x)$），需满足：
   $$\text{Var}(W) = \frac{1}{n_{\text{in}}}$$

2. **反向梯度方差传播**：
   同理，反向传播误差信号 $g_x = W g_y$（其中 $g_x = \nabla_x \ell \in \mathbb{R}^{n_{\text{in}}},\; g_y = \nabla_y \ell \in \mathbb{R}^{n_{\text{out}}}$），其第 $j$ 个分量为 $g_{x,j} = \sum_{k=1}^{n_{\text{out}}} W_{jk} g_{y,k}$。假设零均值独立，有：
   $$\text{Var}(g_{x,j}) = n_{\text{out}} \cdot \text{Var}(W) \cdot \text{Var}(g_y)$$
   为保证反向梯度方差恒定（$\text{Var}(g_{x,j}) = \text{Var}(g_y)$），需满足：
   $$\text{Var}(W) = \frac{1}{n_{\text{out}}}$$

3. **调和折中（Glorot & Bengio, AISTATS 2010）**：
   当 $n_{\text{in}} \ne n_{\text{out}}$ 时，无法同时满足上述两个条件，Xavier 取两者的调和平均作为折中：
   $$\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$
   - **Xavier 正态（Normal）**：$W_{jk} \sim \mathcal{N}\left(0,\; \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$；
   - **Xavier 均匀（Uniform）**：利用均匀分布 $U(-a, a)$ 的方差公式 $\text{Var}(U(-a,a)) = \frac{(2a)^2}{12} = \frac{a^2}{3}$，令 $\frac{a^2}{3} = \frac{2}{n_{\text{in}} + n_{\text{out}}}$，立即解得边界：
     $$a = \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \qquad W_{jk} \sim U(-a, a)$$
   （若激活函数存在额外增益系数 $\text{gain}$，如 $\tanh$ 在非饱和区斜率衰减经验值 $\text{gain}=5/3$，则对标准差乘以 $\text{gain}$。）

### 6.3 Kaiming / He 初始化精确推导（ReLU 与 LeakyReLU）

当激活函数变为非对称的 $\text{ReLU}(u) = \max(0, u)$ 时，必须**格外小心一个常见推导误区**：经过 ReLU 后的输入 $x_l = \text{ReLU}(y_{l-1})$ 是非负的，其均值 $\mathbb{E}[x_l] > 0$，不再满足零均值假设！

正确的推导必须直接使用**二阶原点矩（Second Moment）**（He et al., ICCV 2015）：

1. 设第 $l$ 层预激活值 $y_l = W_l^T x_l$，其中 $W_l$ 各元素独立同分布、零均值且对称分布（$\mathbb{E}[W_l]=0$），并与 $x_l$ 独立。由于 $\mathbb{E}[W_{l,jk}] = 0$，我们仍有 $\mathbb{E}[y_{l,k}] = 0$，且任意独立变量 $W, x$ 满足：
   $$\text{Var}(W x) = \mathbb{E}[W^2 x^2] - (\mathbb{E}[W]\mathbb{E}[x])^2 = \mathbb{E}[W^2]\,\mathbb{E}[x^2] = \text{Var}(W)\,\mathbb{E}[x^2]$$
   因此第 $l$ 层预激活的方差精确等于：
   $$\text{Var}(y_l) = n_{\text{in}} \cdot \text{Var}(W_l) \cdot \mathbb{E}[x_l^2]$$

2. 现在计算 $x_l = \text{ReLU}(y_{l-1})$ 的二阶矩 $\mathbb{E}[x_l^2]$。因为上一层 $W_{l-1}$ 对称零均值且偏置 $b_{l-1} = 0$，预激活 $y_{l-1}$ 的概率密度函数关于 $0$ 对称（$p(y) = p(-y)$），于是：
   $$\mathbb{E}[x_l^2] = \int_{-\infty}^{+\infty} \max(0, y)^2 p(y)\,dy = \int_{0}^{+\infty} y^2 p(y)\,dy = \frac{1}{2}\int_{-\infty}^{+\infty} y^2 p(y)\,dy = \frac{1}{2}\mathbb{E}[y_{l-1}^2] = \frac{1}{2}\text{Var}(y_{l-1})$$

3. 将第 2 步代入第 1 步，得到相邻两层预激活方差的精确递推关系：
   $$\text{Var}(y_l) = \frac{1}{2}\, n_{\text{in}}\, \text{Var}(W_l)\, \text{Var}(y_{l-1})$$
   令跨层放大系数等于 $1$，即得 **Kaiming（He）初始化公式**：
   - **Kaiming 正态（fan_in 模式）**：
     $$\text{Var}(W_l) = \frac{2}{n_{\text{in}}} \implies W_l \sim \mathcal{N}\left(0,\; \frac{2}{n_{\text{in}}}\right)$$
   - **Kaiming 均匀（fan_in 模式）**：令 $\frac{a^2}{3} = \frac{2}{n_{\text{in}}}$，解得：
     $$a = \sqrt{\frac{6}{n_{\text{in}}}}, \qquad W_l \sim U\left(-\sqrt{\frac{6}{n_{\text{in}}}},\; \sqrt{\frac{6}{n_{\text{in}}}}\right)$$
   - **推广至 LeakyReLU（负半轴斜率 $\alpha$）**：负半轴贡献 $\frac{1}{2}\alpha^2 \text{Var}(y_{l-1})$，总二阶矩为 $\mathbb{E}[x_l^2] = \frac{1+\alpha^2}{2}\text{Var}(y_{l-1})$，故：
     $$\text{Var}(W_l) = \frac{2}{(1 + \alpha^2) n_{\text{in}}}$$
   （当反向传播采用 `fan_out` 模式时，将上述公式中的 $n_{\text{in}}$ 替换为 $n_{\text{out}}$ 即可；对于等宽网络两者完全一致，对于变宽网络 $L$ 层连乘时，仅在首尾层产生一个与深度 $L$ 无关的常数因子 $n_L/n_1$，不会引起指数级爆炸或消失。）

### 6.4 深度剖析 Slide 24：为什么前向曲线倾斜，而梯度曲线却是水平的？

仔细观察 Slide 24 的两幅子图（50 层、每层 $n = 100$ 的 ReLU MLP）：

![Lecture 6 Slide 24：50 层 ReLU 网络在三种初始化方差（σ²=1/n, 2/n, 3/n）下的前向激活范数（左）与反向权重梯度范数（右）。注意左图呈对数线性斜坡，而右图的三条梯度范数曲线跨越全部 50 层竟然几乎完全水平！](/assets/images/lec06_s24.png)

设权重方差 $\sigma^2 = \frac{c}{n}$（其中 $c \in \{1, 2, 3\}$），每经过一层 ReLU+线性变换，激活方差乘以因子 $\gamma = \frac{c}{2}$，因此激活范数 $\|Z_l\|$ 乘以 $\sqrt{\gamma} = \sqrt{c/2}$：

- **左图（前向激活范数）**：第 $l$ 层的激活范数满足 $\|Z_l\| \propto \left(\frac{c}{2}\right)^{l/2}$。
  - $c = 1 \implies \left(\frac{1}{2}\right)^{l/2}$：每 $20$ 层缩小 $2^{10} \approx 10^3$ 倍，到第 $50$ 层衰减约 $2^{-25} \approx 3 \times 10^{-8}$ 倍（受首层输入与截断影响，对数坐标上呈一条精确的下倾直线！）。
  - $c = 2 \implies 1^{l/2} = 1$：全程保持水平！
  - $c = 3 \implies \left(\frac{3}{2}\right)^{l/2}$：到第 $50$ 层放大 $(1.5)^{25} \approx 2.5 \times 10^4$ 倍，对数坐标上呈一条上扬直线！
- **右图（反向权重梯度范数为何几乎水平？）**：
  - 反向传播从顶层第 $L$ 层损失出发（对于 Cross-Entropy / Softmax 损失，当 logits 极小或饱和时，顶层误差 $\|G_{L+1}\|$ 处于 $O(1)$ 量级）；
  - 误差信号 $G_{l+1}$ 从第 $L+1$ 层反向穿越 $(L - l)$ 层传到第 $l+1$ 层，每层同样按 $\sqrt{c/2}$ 缩放，故 $\|G_{l+1}\| \propto \left(\frac{c}{2}\right)^{(L-l)/2}$；
  - 而第 $l$ 层的**权重梯度**是前向激活与反向误差的外积：$\nabla_{W_l} \ell = Z_l^T G_{l+1}$！两者的尺度相乘：
    $$\|\nabla_{W_l} \ell\| \sim \|Z_l\| \cdot \|G_{l+1}\| \propto \left(\frac{c}{2}\right)^{l/2} \cdot \left(\frac{c}{2}\right)^{(L-l)/2} = \left(\frac{c}{2}\right)^{L/2}$$
  - **层号 $l$ 在指数中奇迹般地完全抵消了！** 这就是为什么 Slide 24 右图中无论 $c=1$（稳定在 $\sim 10^{-8}$）还是 $c=3$（稳定在 $\sim 10^4$），所有 50 层的权重梯度范数几乎都落在同一条水平线上！

### 6.5 从 NTK 视角理解 Slide 23（“权重不会移动那么远”）

Slide 23 强调：深度网络训练收敛后的权重，离它自身的初始点远比离另一组初始化的收敛点更近。这与现代深度学习理论中的 **神经正切核（Neural Tangent Kernel, NTK / Lazy Training）** 高度吻合：

当网络宽度 $n$ 很大且采用合理缩放初始化时，在损失降至零的整个训练过程中，单个权重的变化量满足 $\|\Delta W_i\|_F / \|W_i^{(0)}\|_F = O(1/\sqrt{n}) \ll 1$。网络在参数空间中仅在初始点 $\theta_0$ 的极小邻域内移动，其函数演化近似由初始点处的雅可比切空间（一阶泰勒展开）主导：

$$h_\theta(x) \approx h_{\theta_0}(x) + \nabla_\theta h_{\theta_0}(x)^T (\theta - \theta_0)$$

由此可见，初始化不仅决定“第一步能不能算得出梯度”，更深刻地划定了模型在函数空间中的局部几何先验与可达解集。

---

## 七、Needle 工程实现范式与常见 Bug 陷阱（衔接 HW2）

在即将到来的 HW2 中，你将在 Needle 框架中亲手实现 `init` 与 `optim` 模块。下面给出核心接口的工程参考结构与必须避开的三大经典陷阱：

```python
import numpy as np
import needle as ndl

# --- 1. Kaiming Normal 初始化 (needle/init/init_initializers.py) ---
def kaiming_normal(fan_in, fan_out, nonlinearity="relu", **kwargs):
    assert nonlinearity == "relu", "Only relu supported currently"
    gain = np.sqrt(2.0)
    std = gain / np.sqrt(fan_in)
    return ndl.init.randn(fan_in, fan_out, mean=0.0, std=std, **kwargs)

# --- 2. 带无偏修正的 Adam 优化器 (needle/optim.py) ---
class Adam(Optimizer):
    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        super().__init__(params)
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {}  # 一阶矩 u_t（按参数对象 id 映射）
        self.v = {}  # 二阶矩 v_t

    def step(self):
        self.t += 1
        for p in self.params:
            if p.grad is None:
                continue
            # [陷阱 1] 必须使用 .data 脱离计算图，严禁直接对 Tensor p 做算术运算！
            # 注：HW2 中遵循 PyTorch Adam 传统将 L2 weight_decay 并入梯度；
            # 若实现 AdamW，则应改为对 p.data 单独乘以 (1 - lr * weight_decay)。
            grad = p.grad.data + self.weight_decay * p.data

            m_prev = self.m.get(p, 0)
            v_prev = self.v.get(p, 0)
            m_t = self.beta1 * m_prev + (1.0 - self.beta1) * grad
            v_t = self.beta2 * v_prev + (1.0 - self.beta2) * (grad ** 2)
            self.m[p], self.v[p] = m_t, v_t

            # [陷阱 2] 切勿把无偏修正后的 m_hat / v_hat 覆写回 self.m[p] / self.v[p]！
            m_hat = m_t / (1.0 - self.beta1 ** self.t)
            v_hat = v_t / (1.0 - self.beta2 ** self.t)

            # [陷阱 3] 保持参数 dtype（如 float32），防止 Python float64 隐式升精度
            update = self.lr * m_hat / (v_hat ** 0.5 + self.eps)
            p.data = p.data - update
```

<div class="callout" markdown="1">
<strong>HW2 三大高频致命 Bug 检查清单：</strong>
<ol>
<li><strong>计算图内存泄漏（Graph Leak / OOM）</strong>：在 <code>Optimizer.step()</code> 中如果直接写 <code>p = p - lr * p.grad</code> 而不取 <code>.data</code>，自动微分引擎会把第 $t$ 步的参数节点与第 $t-1$ 步的整个前向/反向图永久连接起来，训练几十个 batch 就会爆内存且速度指数级变慢！</li>
<li><strong>覆写 EMA 状态导致无偏修正爆炸</strong>：<code>self.m[p]</code> 和 <code>self.v[p]</code> 必须保存<strong>修正前</strong>的 $u_t, v_t$，仅在计算当前步更新量时临时除以 $1 - \beta^t$。如果把 <code>m_hat</code> 存回 <code>self.m[p]</code>，递推关系会被彻底破坏。</li>
<li><strong>数据类型隐式升级（float32 $\to$ float64）</strong>：Python 默认浮点数是 64 位，若在标量与 <code>NDArray</code> 混合运算时未强制转换类型，会导致参数与优化器状态悄悄膨胀为 <code>float64</code>，触发 Needle 单元测试的 <code>dtype</code> 断言失败。</li>
</ol>
</div>

---

## 八、深度推导与自测思考题

{% details 思考题 1：为什么 Slide 25 中 ReLU 层的方差推导不能直接套用 Var(xw) = Var(x)Var(w)？请给出严格修正。 %}
**题目分析**：
对于两个相互独立的随机变量 $x$ 和 $w$，乘积的方差通用公式为：
$$\text{Var}(xw) = \mathbb{E}[x^2 w^2] - (\mathbb{E}[xw])^2 = \mathbb{E}[x^2]\mathbb{E}[w^2] - (\mathbb{E}[x])^2(\mathbb{E}[w])^2$$
改写为均值与方差形式：
$$\text{Var}(xw) = \text{Var}(x)\text{Var}(w) + (\mathbb{E}[x])^2\text{Var}(w) + (\mathbb{E}[w])^2\text{Var}(x)$$

**常见错误与严格修正**：
1. 当 $x$ 经过 ReLU 输出（$x = \text{ReLU}(y)$，其中 $y \sim \mathcal{N}(0, 1)$）时，$x$ 的均值不再为零，而是 $\mathbb{E}[x] = \frac{1}{\sqrt{2\pi}} \approx 0.3989 > 0$，其方差也不是 $\frac{1}{2}$，而是：
   $$\text{Var}(x) = \mathbb{E}[x^2] - (\mathbb{E}[x])^2 = \frac{1}{2} - \frac{1}{2\pi} \approx 0.3408$$
2. 如果错误地套用 $\text{Var}(xw) = \text{Var}(x)\text{Var}(w)$，就会误算出需要 $\text{Var}(w) = \frac{1}{0.3408 n} \approx \frac{2.93}{n}$——这是**错误**的！
3. 之所以最终精确答案依然是 $\text{Var}(w) = \frac{2}{n}$，是因为权重满足零均值 $\mathbb{E}[w] = 0$，因此通用公式中的第三项 $(\mathbb{E}[w])^2\text{Var}(x) = 0$，前两项合并为：
   $$\text{Var}(xw) = \left(\text{Var}(x) + (\mathbb{E}[x])^2\right)\text{Var}(w) = \mathbb{E}[x^2]\,\text{Var}(w) = \frac{1}{2}\text{Var}(y)\,\text{Var}(w)$$
   由此严格保证 $\text{Var}(y_{\text{next}}) = n \cdot \frac{1}{2}\text{Var}(y)\,\text{Var}(w) = \text{Var}(y) \iff \text{Var}(w) = \frac{2}{n}$。
{% enddetails %}

{% details 思考题 2：在梯度裁剪或大权重衰减下，Adam + L2 与 AdamW 的行为差异如何定量刻画？ %}
**解析推导**：
考虑网络中的两个参数 $\theta_A$（位于浅层，历史梯度均方根 $\sqrt{\hat{v}_A} = 10^{-3}$）与 $\theta_B$（位于输出层，历史梯度均方根 $\sqrt{\hat{v}_B} = 10^{-1}$），两者均采用学习率 $\alpha$ 与相同的超参数 $\lambda$。

1. **在耦合 Adam + L2 中**：
   梯度项中包含 $+\lambda \theta$，经一阶矩平滑后在更新公式中大致贡献衰减项 $-\frac{\alpha \lambda}{\sqrt{\hat{v}_i} + \epsilon}\theta_i$：
   - 对参数 $\theta_A$：有效衰减率约为 $\frac{\alpha \lambda}{10^{-3}} = 1000\,\alpha \lambda$（被极端放大）；
   - 对参数 $\theta_B$：有效衰减率约为 $\frac{\alpha \lambda}{10^{-1}} = 10\,\alpha \lambda$（相差 $100$ 倍！）。
   此外，若采用余弦学习率衰减（Cosine LR Schedule）调整 $\alpha(t)$，L2 项同时进入 $\hat{v}_t$ 后会使分母与 $\lambda$ 产生非线性纠缠，难以独立控制正则化强度。

2. **在解耦 AdamW 中**：
   更新式为 $\theta_{i, t} = (1 - \alpha \lambda)\theta_{i, t-1} - \alpha \frac{\hat{u}_{i,t}}{\sqrt{\hat{v}_{i,t}}+\epsilon}$。
   - 无论 $\theta_A$ 还是 $\theta_B$，每一步的权重收缩因子严格统一为 $(1 - \alpha \lambda)$；
   - 权重衰减的半衰期仅取决于 $\alpha \lambda$（若希望跨总训练步数保持一致的等效权重衰减强度，通常设定 $\lambda_{\text{norm}} = \lambda \sqrt{\frac{b}{B T}}$），彻底消除了跨层梯度尺度对正则化强度的扭曲。
{% enddetails %}

{% details 思考题 3：7B 参数模型在单张 80GB H100（HBM3 带宽 3.35 TB/s）上执行一次 Fused AdamW step() 需要多少显存与多少时间？ %}
**定量核算**：
设 $\Psi = 7 \times 10^9$ 参数，采用 BF16 混合精度训练：

1. **静态显存需求**：
   - 标准混合精度 AdamW：$16\Psi = 16 \times 7 \times 10^9 \text{ B} = 112\text{ GB}$（已超过单张 80GB H100 显存上限，因此单卡无法全参数训练 7B 模型，必须借助 ZeRO/FSDP 切分优化器状态、CPU Offload 或 8-bit 优化器）。
   - 若改用 8-bit AdamW：$10\Psi = 70\text{ GB}$（仅静态状态已占 70 GB，仍几乎不留空间给激活值，实际训练通常结合 LoRA 或多卡 ZeRO-3）。

2. **单步 Fused AdamW `step()` 的 HBM 访存耗时下界**（假设使用多卡切分后总聚合带宽或以单卡等效带宽 3.35 TB/s 估算 7B 全量访存）：
   - 每个参数需要**读取**：BF16 梯度（2B）+ FP32 Master 权重（4B）+ FP32 $u$（4B）+ FP32 $v$（4B）= **14 Bytes**；
   - 每个参数需要**写回**：FP32 Master 权重（4B）+ FP32 $u$（4B）+ FP32 $v$（4B）+ 新 BF16 权重（2B）= **14 Bytes**；
   - 总 HBM 读写流量：$28 \times 7 \times 10^9 \text{ B} = 196\text{ GB}$；
   - 在 3.35 TB/s 峰值带宽下，理论下界耗时为：
     $$T_{\text{step}} \ge \frac{196\text{ GB}}{3350\text{ GB/s}} \approx 58.5\text{ ms}$$
   - 而计算量仅约 $12 \times 7 \times 10^9 = 84\text{ GFLOPs}$，在 H100 FP32 算力（67 TFLOPS）下计算耗时仅 $1.25\text{ ms}$——可见优化器更新的算术强度低至 $12/28 \approx 0.43\text{ FLOP/Byte}$，是彻头彻尾的 **Memory-Bound 算子**，这也是为何 8-bit 优化器不仅省显存，还能显著减少 HBM 读写流量从而加速 `step()`。
{% enddetails %}
