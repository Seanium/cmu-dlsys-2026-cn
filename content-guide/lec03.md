本精学指南面向 CMU 10-414 / 10-714 第三讲（**“Manual” Neural Networks / Backpropagation**），旨在打通**矩阵微积分推导**、**两层 ReLU MLP 反向传播实现**与**向量-雅可比积（VJP）系统复杂度分析**三大关口。本讲是全课程从“手工写死模型梯度（Lec 02 / HW0）”迈向“通用自动微分引擎（Lec 04–05 / HW1）”的承上启下枢纽。

## 一、系统栈定位与学习路线图

在深度学习系统全栈中，Lecture 3 解决的核心问题是：**当假设函数从单层线性映射升级为多层非线性复合函数时，如何用与前向计算同阶的时空复杂度求出全部参数梯度，并将其抽象为可复用的模块化局部算子（VJP）。**

```text
  Lecture 02 (线性 Softmax)          Lecture 03 (本讲: 手动 MLP & Backprop)         Lecture 04–05 (Autograd)
 ┌─────────────────────────┐        ┌───────────────────────────────────────┐      ┌─────────────────────────┐
 │ h(X) = X W              │        │ h(X) = σ(X W₁) W₂ → L 层 MLP          │      │ 任意 DAG 计算图          │
 │ 单步解析梯度:            │  ───▶  │ 链式法则 + 前向激活缓存               │ ───▶ │ 反向拓扑序自动调度 VJP   │
 │ ∇_W ℓ = Xᵀ(S - I_y)     │        │ 显式 Jacobian → 局部 VJP 抽象         │      │ 支持分支汇聚与高阶导数   │
 └─────────────────────────┘        └───────────────────┬───────────────────┘      └─────────────────────────┘
                                                        │ 直接落地编码
                                                        ▼
                                    ┌───────────────────────────────────────┐
                                    │ HW0: nn_epoch (两层 ReLU MLP 实战)     │
                                    │ 矩阵 GEMM + ReLU 掩码 + 数值稳定 Softmax│
                                    └───────────────────────────────────────┘
```

<div class="callout" markdown="1">
**本讲四大工程主线**
1. **表达力跃迁**：从线性决策边界的凸集局限出发，理解为何必须引入逐元素非线性 $\sigma(\cdot)$，以及 1D 万能逼近定理背后的分段线性插值构造。
2. **矩阵反向传播严密化**：彻底掌握两层及 $L$ 层 MLP 的矩阵递推梯度，消除“预激活约定”与“后激活约定”之间的符号混淆。
3. **维度检查与防错体系**：掌握矩阵梯度维度配对的 4 条黄金法则，识别“方阵陷阱”，建立用有限差分验证梯度的工程习惯。
4. **从显式 Jacobian 到 VJP**：通过精确的显存与 FLOPs 核算，看清为何绝不能显式构造高维 Jacobian 矩阵，而是必须以 VJP 形式将反向传播规约为标准 GEMM 运算。
</div>

---

## 二、线性边界的几何瓶颈、非线性特征与深度网络的表达力

### 2.1 为什么线性分类器无法划分同心分布？

在线性多分类器 $h_\theta(x) = \theta^T x$（其中 $\theta = [\theta_1, \dots, \theta_k] \in \mathbb{R}^{n \times k}$）中，输入 $x \in \mathbb{R}^n$ 被判为类别 $j$ 当且仅当：

$$
\theta_j^T x \ge \theta_r^T x \iff (\theta_j - \theta_r)^T x \ge 0, \qquad \forall r \in \{1, \dots, k\} \setminus \{j\}
$$

每一个不等式 $(\theta_j - \theta_r)^T x \ge 0$ 定义了 $\mathbb{R}^n$ 中的一个**闭半空间（half-space）**，而类别 $j$ 的决策区域 $\mathcal{R}_j$ 是 $k-1$ 个半空间的交集——在几何上必然是一个**凸多面体锥（convex polyhedral cone）**（加入偏置项 $b \in \mathbb{R}^k$ 后是一般凸多面体）。

![Lecture 3 Slide 4：线性假设类将二维特征空间分割为 k 个凸多面体区域，任意两类之间仅由单一超平面分隔](/assets/images/lec03_s04.png)

由此立即得出线性假设类的结构性瓶颈：**若某类样本分布在非凸区域（例如包围另一类样本的环形区域）中，任何线性分类器都无法将其正确分隔。**

![Lecture 3 Slide 5：同心圆分布的三类样本中，中层蓝色圆点与外层橙色星形所在区域均非凸集，必须通过非线性特征映射 φ(x) 在高维空间中线性化](/assets/images/lec03_s05.png)

例如对图中二维同心分布，若手工构造映射 $\phi(x_1, x_2) = (x_1, x_2, x_1^2 + x_2^2)^T \in \mathbb{R}^3$，则按半径 $r^2 = x_1^2 + x_2^2$ 即可用平行于 $(x_1, x_2)$ 平面的水平超平面将三类完美分离。

### 2.2 线性层直接堆叠的坍缩与低秩陷阱

若试图让网络自动学习特征映射 $\phi(x)$，但错误地令 $\phi(x) = W_1^T x$（不含非线性激活），则两层叠加的结果满足矩阵结合律：

$$
h_\theta(x) = W_2^T (W_1^T x) = (W_1 W_2)^T x = \tilde{W}^T x, \qquad \tilde{W} = W_1 W_2 \in \mathbb{R}^{n \times k}
$$

这不仅**不会增加任何非线性表达能力**，从线性代数视角看还可能带来副作用：

$$
\operatorname{rank}(\tilde{W}) \le \min(n, d, k)
$$

当隐藏层宽度 $d < \min(n, k)$ 时，多层纯线性网络甚至是一个**严格弱于单层线性分类器的低秩线性瓶颈**。唯有在两层线性变换之间插入逐元素非线性 $\sigma(\cdot)$，才能打破结合律，将线性空间折叠成复杂的非线性流形。

### 2.3 1D 万能逼近定理的精确代数构造

Slide 11–12 给出了单隐藏层 ReLU 网络逼近任意光滑 1D 函数 $f: [a, b] \to \mathbb{R}$ 的直观证明。下面将其背后的精确代数构造展开：

1. 在闭区间 $\mathcal{D} = [a, b]$ 上取均匀网格点 $a = x^{(0)} < x^{(1)} < \dots < x^{(d)} = b$，步长 $\Delta = (b - a)/d$，记对应函数值 $y_j = f(x^{(j)})$。
2. 记第 $j$ 段折线的目标斜率为 $s_j = \frac{y_{j+1} - y_j}{x^{(j+1)} - x^{(j)}}$（$j = 0, \dots, d-1$）。
3. 利用移位 ReLU 基函数 $r_j(x) = \max\{0,\; x - x^{(j)}\}$：它在 $x \le x^{(j)}$ 上恒为 $0$，在 $x > x^{(j)}$ 上斜率为 $+1$。构造：
   $$
   \hat{f}(x) = y_0 + s_0 (x - x^{(0)}) + \sum_{j=1}^{d-1} (s_j - s_{j-1}) \max\!\left\{0,\; x - x^{(j)}\right\}
   $$
   （其中常数项 $y_0$ 与首段线 $s_0(x - x^{(0)})$ 在 $x \ge x^{(0)}$ 上可同样由一个偏置化的 ReLU 神经元吸收，从而写成讲义形式 $\hat{f}(x) = \sum_{i=1}^d \pm \max\{0, w_i x + b_i\}$。）

```text
  区间 [x⁽⁰⁾, x⁽¹⁾] : 斜率 = s₀
  区间 [x⁽¹⁾, x⁽²⁾] : 斜率 = s₀ + (s₁ - s₀) = s₁          ◀── 在 x⁽¹⁾ 处激活第 1 个 ReLU 折点
  区间 [x⁽²⁾, x⁽³⁾] : 斜率 = s₁ + (s₂ - s₁) = s₂          ◀── 在 x⁽²⁾ 处激活第 2 个 ReLU 折点
  ...
```

若 $f$ 在 $[a, b]$ 上二阶连续可微且 $|f''(x)| \le M$，由分段线性插值误差界定理，最大逼近误差满足：

$$
\max_{x \in [a, b]} \left| f(x) - \hat{f}(x) \right| \le \frac{M}{8} \Delta^2 = \frac{M (b - a)^2}{8 d^2}
$$

因此只要取隐藏宽度 $d \ge \frac{b-a}{2}\sqrt{\frac{M}{2\epsilon}}$，就能保证一致误差不超过 $\epsilon$。但在高维输入空间 $\mathbb{R}^n$ 中，单隐藏层网格逼近所需神经元数量会随维度呈指数爆炸 $O(\epsilon^{-n/2})$（维度灾难），这也是实践中转向深层组合结构的重要背景之一。

### 2.4 深度的真实工程价值（Slide 14 深度解读）

![Lecture 3 Slide 14：剥离“类脑隐喻”与“纯理论电路效率”的过度包装后，固定参数量下更优的经验表现才是深层架构的立足之本](/assets/images/lec03_s14.png)

讲义在 Slide 14 保持了极高的工程诚实度：
- **拒绝类脑迷信**：反向传播要求权重对称转置传输（weight transport）与精确浮点链式缓存，在生物突触上并不存在对应机制；工程上设计网络架构应遵循梯度流稳定性、归纳偏置与硬件并行度，而非牵强附会神经科学。
- **区分“可表达（expressible）”与“可学习（learnable）”**：布尔电路复杂度理论确实能证明深层阈值电路在表示 $n$ 位奇偶校验函数（Parity / XOR）时比浅层网络少指数级节点，但使用 SGD 训练标准 MLP 时，奇偶校验函数因梯度在均匀输入分布下与目标几乎正交而难以学出。
- **固定参数预算的经验优势**：在图像、语音与自然语言等具有层次化组合结构的真实数据分布上，将同等参数量分配给多层结构（如 $L$ 层中等宽度）比堆成极宽的 2 层网络在泛化误差与特征复用效率上显著更优。

---

## 三、两层 ReLU MLP 的矩阵形式反向传播完整推导

### 3.1 消除最大混淆源：预激活约定 vs 后激活约定

在阅读不同资料（Lecture 3 讲义、HW0 代码与标准深度学习教材）时，学生最容易被 $G_i$ 的定义下标搞混。实际上，业界并行存在**两种完全等价的记号约定**，区别仅在于 $G_i$ 定义在**激活函数之前（pre-activation）**还是**激活函数之后（post-activation）**：

| 对比维度 | 约定 A：预激活约定（教材与工程代码常用） | 约定 B：后激活约定（Lecture 3 Slides 13, 19–21） |
| :--- | :--- | :--- |
| **前向定义** | $A_0 = X,\; Z_i = A_{i-1} W_i,\; A_i = \sigma_i(Z_i)$ | $Z_1 = X,\; Z_{i+1} = \sigma_i(Z_i W_i)$ |
| **中间梯度定义** | $G_i \triangleq \nabla_{Z_i} \ell$（对第 $i$ 层**线性输出/预激活**的梯度） | $G_i \triangleq \nabla_{Z_i} \ell$（对第 $i$ 层**输入激活**的梯度） |
| **反向递推公式** | $G_i = \left(G_{i+1} W_{i+1}^T\right) \odot \sigma_i'(Z_i)$ | $G_i = \left(G_{i+1} \odot \sigma_i'(Z_i W_i)\right) W_i^T$ |
| **权重梯度公式** | $\nabla_{W_i} \ell = A_{i-1}^T G_i$ | $\nabla_{W_i} \ell = Z_i^T \left(G_{i+1} \odot \sigma_i'(Z_i W_i)\right)$ |
| **计算特征** | 先做上游线性反传 $G_{i+1} W_{i+1}^T$，再乘本层激活导数 $\sigma_i'(Z_i)$ | 先乘本层激活导数 $\sigma_i'(Z_i W_i)$，再做本层线性反传 $W_i^T$ |

**两种约定的严格等价证明**：记约定 B 中的中间预激活量为 $U_i \triangleq Z_i W_i$，则约定 A 中的预激活梯度正是 $\tilde{G}_i \triangleq G_{i+1}^{\text{(B)}} \odot \sigma_i'(U_i)$。代入约定 B 的递推式 $G_i^{\text{(B)}} = \tilde{G}_i W_i^T$，向前推进一层立即得到：

$$
\tilde{G}_{i-1} = G_i^{\text{(B)}} \odot \sigma_{i-1}'(U_{i-1}) = \left(\tilde{G}_i W_i^T\right) \odot \sigma_{i-1}'(U_{i-1})
$$

这与约定 A 的递推公式 $G_i = (G_{i+1} W_{i+1}^T) \odot \sigma'(Z_i)$ **完全一致**！二者只是把“相邻两层之间的激活函数与线性层”打包分组的边界移动了半步：

```text
  输入 X ──[ ×W₁ ]──▶ Z₁ ──[ σ₁ ]──▶ A₁ ──[ ×W₂ ]──▶ Z₂ ──[ Softmax + CE ]──▶ ℓ
                     ▲               ▲               ▲
  约定 A (预激活):    G₁ = ∂ℓ/∂Z₁                     G₂ = ∂ℓ/∂Z₂ = S - I_y
                     └─ G₁ = (G₂ W₂ᵀ) ⊙ σ₁'(Z₁) ◀───┘
  约定 B (后激活):  Z₁=X             Z₂=A₁           Z₃=Z₂ (取 σ₂=id)
                   G₁=∂ℓ/∂Z₁        G₂=∂ℓ/∂Z₂       G₃=∂ℓ/∂Z₃ = S - I_y
                   └─ (G₂⊙σ₁')W₁ᵀ ◀─┴─ (G₃⊙1)W₂ᵀ ◀──┘
```

### 3.2 两层 ReLU MLP 的逐分量（Index Notation）严密推导

为了彻底告别“靠感觉猜转置”，我们采用**约定 A（预激活约定）**，写出包含批平均因子 $\frac{1}{m}$ 的完整两层 ReLU MLP（即 HW0 中 `nn_epoch` 的精确数学模型），并用分量求导一步步推导出最终矩阵公式。

#### 前向计算（Forward Pass）

给定小批量输入 $X \in \mathbb{R}^{m \times n}$、标签 $y \in \{0, \dots, k-1\}^m$、权重 $W_1 \in \mathbb{R}^{n \times d}$ 和 $W_2 \in \mathbb{R}^{d \times k}$：

1. **第一层线性变换（预激活）**：
   $$
   Z_1 = X W_1 \in \mathbb{R}^{m \times d}, \qquad (Z_1)_{pa} = \sum_{c=1}^{n} X_{pc} (W_1)_{ca}
   $$
2. **隐藏层 ReLU 激活**：
   $$
   A_1 = \sigma(Z_1) = \max(0, Z_1) \in \mathbb{R}^{m \times d}, \qquad (A_1)_{pa} = \max\!\left(0,\, (Z_1)_{pa}\right)
   $$
3. **第二层线性变换（输出 Logits）**：
   $$
   Z_2 = A_1 W_2 \in \mathbb{R}^{m \times k}, \qquad (Z_2)_{pb} = \sum_{a=1}^{d} (A_1)_{pa} (W_2)_{ab}
   $$
4. **批平均交叉熵损失**：
   $$
   \ell = \frac{1}{m} \sum_{p=1}^{m} \left( \log \sum_{r=1}^{k} \exp\!\big((Z_2)_{pr}\big) - (Z_2)_{p, y^{(p)}} \right)
   $$

#### 反向推导（Backward Pass，逐分量展开）

**第 1 步：输出层预激活梯度 $G_2 = \nabla_{Z_2} \ell \in \mathbb{R}^{m \times k}$**

由 Lecture 2 推导的 Softmax 交叉熵导数，对第 $p$ 个样本的第 $b$ 个类别 logit 求偏导：

$$
(G_2)_{pb} = \frac{\partial \ell}{\partial (Z_2)_{pb}} = \frac{1}{m} \left( \frac{\exp((Z_2)_{pb})}{\sum_{r=1}^k \exp((Z_2)_{pr})} - \mathbb{I}(b = y^{(p)}) \right) = \frac{1}{m} \left( S_{pb} - (I_y)_{pb} \right)
$$

写成矩阵形式：

$$
G_2 = \frac{1}{m} (S - I_y) \in \mathbb{R}^{m \times k}
$$

**第 2 步：第二层权重梯度 $\nabla_{W_2} \ell \in \mathbb{R}^{d \times k}$**

注意到 $(W_2)_{ab}$ 仅通过所有样本 $p \in \{1,\dots,m\}$ 的 $(Z_2)_{pb} = \sum_{a'} (A_1)_{pa'} (W_2)_{a'b}$ 影响标量损失 $\ell$（不影响其他列 $b' \ne b$）。由多变量链式法则：

$$
\left(\nabla_{W_2} \ell\right)_{ab} = \frac{\partial \ell}{\partial (W_2)_{ab}} = \sum_{p=1}^{m} \frac{\partial \ell}{\partial (Z_2)_{pb}} \cdot \frac{\partial (Z_2)_{pb}}{\partial (W_2)_{ab}} = \sum_{p=1}^{m} (G_2)_{pb} (A_1)_{pa} = \sum_{p=1}^{m} (A_1^T)_{ap} (G_2)_{pb}
$$

严格还原为矩阵乘法：

$$
\nabla_{W_2} \ell = A_1^T G_2 = \frac{1}{m} \operatorname{ReLU}(X W_1)^T (S - I_y) \in \mathbb{R}^{d \times k}
$$

**第 3 步：隐藏层激活梯度 $\nabla_{A_1} \ell \in \mathbb{R}^{m \times d}$**

元素 $(A_1)_{pa}$ 仅属于第 $p$ 个样本，它通过第 $p$ 行的全部 $k$ 个输出 logits $(Z_2)_{p1}, \dots, (Z_2)_{pk}$ 影响损失 $\ell$：

$$
\frac{\partial \ell}{\partial (A_1)_{pa}} = \sum_{b=1}^{k} \frac{\partial \ell}{\partial (Z_2)_{pb}} \cdot \frac{\partial (Z_2)_{pb}}{\partial (A_1)_{pa}} = \sum_{b=1}^{k} (G_2)_{pb} (W_2)_{ab} = \sum_{b=1}^{k} (G_2)_{pb} (W_2^T)_{ba}
$$

写成矩阵形式：

$$
\nabla_{A_1} \ell = G_2 W_2^T \in \mathbb{R}^{m \times d}
$$

**第 4 步：第一层预激活梯度 $G_1 = \nabla_{Z_1} \ell \in \mathbb{R}^{m \times d}$**

因为 $A_1 = \sigma(Z_1)$ 是**逐元素**映射，$(Z_1)_{pa}$ 仅影响 $(A_1)_{pa}$，不存在跨元素耦合：

$$
(G_1)_{pa} = \frac{\partial \ell}{\partial (Z_1)_{pa}} = \frac{\partial \ell}{\partial (A_1)_{pa}} \cdot \frac{\partial (A_1)_{pa}}{\partial (Z_1)_{pa}} = (G_2 W_2^T)_{pa} \cdot \sigma'\!\big((Z_1)_{pa}\big)
$$

写成矩阵形式，即得到核心递推式：

$$
G_1 = (G_2 W_2^T) \odot \sigma'(Z_1) \in \mathbb{R}^{m \times d}
$$

对于 ReLU 激活函数 $\sigma(u) = \max(0, u)$，其导数（在不可微点 $u=0$ 处采用深度学习框架标准次梯度约定 $\sigma'(0) = 0$）为指示函数：

$$
\sigma'(u) = \mathbb{I}(u > 0) = \begin{cases} 1, & u > 0 \\ 0, & u \le 0 \end{cases}
$$

因此：

$$
G_1 = (G_2 W_2^T) \odot \mathbb{I}(Z_1 > 0) = \frac{1}{m} \big((S - I_y) W_2^T\big) \odot \mathbb{I}(X W_1 > 0)
$$

**第 5 步：第一层权重梯度 $\nabla_{W_1} \ell \in \mathbb{R}^{n \times d}$**

与第 2 步结构完全对称，$(W_1)_{ca}$ 通过全部样本 $p \in \{1, \dots, m\}$ 的 $(Z_1)_{pa} = \sum_{c'} X_{pc'} (W_1)_{c'a}$ 影响损失：

$$
\left(\nabla_{W_1} \ell\right)_{ca} = \frac{\partial \ell}{\partial (W_1)_{ca}} = \sum_{p=1}^{m} (G_1)_{pa} X_{pc} = \sum_{p=1}^{m} (X^T)_{cp} (G_1)_{pa}
$$

写成矩阵形式：

$$
\nabla_{W_1} \ell = X^T G_1 = \frac{1}{m} X^T \Big( \big((S - I_y) W_2^T\big) \odot \mathbb{I}(X W_1 > 0) \Big) \in \mathbb{R}^{n \times d}
$$

### 3.3 工程实现的关键细节与 NumPy 参照代码

在实际落地（如 HW0 的 `nn_epoch`）时，有三个极易踩坑的细节需要特别注意：

1. **批平均系数 $\frac{1}{m}$ 的位置**：讲义推导省略了 $\frac{1}{m}$（对应批损失之和）；若目标是批平均损失 $\frac{1}{m}\sum_{p=1}^m \ell_{\text{ce}}$，**只需在初始化 $G_2 = \frac{1}{m}(S - I_y)$ 时除一次 $m$**，后续 $G_1, \nabla_{W_2}\ell, \nabla_{W_1}\ell$ 均自动携带 $\frac{1}{m}$ 因子，切忌重复除以 $m$。
2. **ReLU 激活缓存复用（省一半显存）**：对于任意实数 $z$，恒有 $\mathbb{I}(z > 0) \equiv \mathbb{I}(\max(0, z) > 0)$。因此前向传播时只需缓存后激活 $A_1 = \operatorname{ReLU}(X W_1)$，**无需额外保存预激活 $Z_1 = X W_1$**，反向直接用 `(A1 > 0)` 即可生成完全等价的掩码！
3. **数值稳定的 Softmax**：计算 $S$ 前务必逐行减去最大值 $\max_b (Z_2)_{pb}$，避免 $\exp(\cdot)$ 上溢为 `inf / inf = NaN`。

```python
import numpy as np

def two_layer_relu_mlp_step(X, y, W1, W2, lr):
    """
    两层无偏置 ReLU MLP 的单步小批量 SGD（完全对应 Lecture 3 与 HW0 数学形式）
    X : (m, n),  y : (m,) int64 in [0, k-1]
    W1: (n, d),  W2: (d, k)
    """
    m = X.shape[0]

    # 1. Forward pass（仅缓存 A1，无需单独缓存 Z1）
    A1 = np.maximum(0.0, X @ W1)              # (m, d) = ReLU(X W1)
    Z2 = A1 @ W2                              # (m, k) logits

    # 2. Numerically stable Softmax
    Z2_shifted = Z2 - np.max(Z2, axis=1, keepdims=True)
    exp_Z2 = np.exp(Z2_shifted)
    S = exp_Z2 / np.sum(exp_Z2, axis=1, keepdims=True)  # (m, k)

    # 3. Backward pass（按预激活约定展开，含 1/m 批平均）
    G2 = S.copy()                             # (m, k)
    G2[np.arange(m), y] -= 1.0                # 原地完成 S - I_y，避免分配 one-hot 矩阵
    G2 /= m                                   # G2 = (1/m)(S - I_y)

    grad_W2 = A1.T @ G2                       # (d, m) @ (m, k) -> (d, k)

    G1 = (G2 @ W2.T) * (A1 > 0)               # ((m, k) @ (k, d)) ⊙ (m, d) -> (m, d)
    grad_W1 = X.T @ G1                        # (n, m) @ (m, d) -> (n, d)

    # 4. SGD in-place update
    W1 -= lr * grad_W1
    W2 -= lr * grad_W2
    return W1, W2
```

---

## 四、矩阵梯度维度检查黄金法则（Dimension-Checking Rules）

在手推复杂矩阵梯度（乃至自己写自定义 CUDA/C++ 反向算子）时，**维度检查是最快、最廉价的第一道防线**。下表总结了两层 MLP 反向流中每一步的张量形状流转：

| 物理量 | 表达式 | 输入张量维度 | 输出维度 | 合法性校验依据 |
| :--- | :--- | :--- | :--- | :--- |
| $G_2$ | $\frac{1}{m}(S - I_y)$ | $(m, k) - (m, k)$ | $(m, k)$ | 必与 $Z_2 \in \mathbb{R}^{m \times k}$ 同形 |
| $\nabla_{W_2} \ell$ | $A_1^T G_2$ | $(d, m) \times (m, k)$ | $(d, k)$ | 消去批维 $m$，与 $W_2 \in \mathbb{R}^{d \times k}$ 同形 |
| $\nabla_{A_1} \ell$ | $G_2 W_2^T$ | $(m, k) \times (k, d)$ | $(m, d)$ | 消去输出维 $k$，与 $A_1 \in \mathbb{R}^{m \times d}$ 同形 |
| $G_1$ | $(G_2 W_2^T) \odot \mathbb{I}(Z_1 > 0)$ | $(m, d) \odot (m, d)$ | $(m, d)$ | Hadamard 积两项同形，与 $Z_1 \in \mathbb{R}^{m \times d}$ 同形 |
| $\nabla_{W_1} \ell$ | $X^T G_1$ | $(n, m) \times (m, d)$ | $(n, d)$ | 消去批维 $m$，与 $W_1 \in \mathbb{R}^{n \times d}$ 同形 |

### 四条系统化检查法则

1. **法则 1（标量损失同形律）**：若最终目标 $\ell \in \mathbb{R}$ 为标量，则对任意张量 $T \in \mathbb{R}^{d_1 \times \dots \times d_r}$，其梯度 $\nabla_T \ell$ **必须与 $T$ 具有完全相同的形状** $(d_1, \dots, d_r)$。任何维数错位都意味着公式必错。
2. **法则 2（矩阵乘法转置配对律）**：对于前向矩阵乘 $C = A B$（$A \in \mathbb{R}^{p \times q},\; B \in \mathbb{R}^{q \times r},\; C \in \mathbb{R}^{p \times r}$）与上游梯度 $G_C = \nabla_C \ell \in \mathbb{R}^{p \times r}$，反向梯度必然把**另一输入矩阵转置后放到同侧或异侧以消去共享维**：
   - 求 $\nabla_A \ell \in \mathbb{R}^{p \times q}$：$G_C$ 在左（保留行维 $p$），$B^T$ 在右（消去 $r$、还原列维 $q$）$\implies \nabla_A \ell = G_C B^T$。
   - 求 $\nabla_B \ell \in \mathbb{R}^{q \times r}$：$A^T$ 在左（还原行维 $q$、消去 $p$），$G_C$ 在右（保留列维 $r$）$\implies \nabla_B \ell = A^T G_C$。
   ```text
     前向:   A (p×q)  ·  B (q×r)  =  C (p×r)
     反传 A: G_C (p×r) · Bᵀ (r×q) = ∇_A ℓ (p×q)    [右乘 Bᵀ，消去 r]
     反传 B: Aᵀ (q×p) · G_C (p×r) = ∇_B ℓ (q×r)    [左乘 Aᵀ，消去 p]
   ```
3. **法则 3（批维 $m$ 守恒与归约律）**：所有**激活梯度**（$G_i, \nabla_{A_i}\ell$）都必须保留批维度 $m$（因为每个样本拥有独立的激活轨迹）；所有**共享参数梯度**（$\nabla_{W_i}\ell, \nabla_{b_i}\ell$）都必须通过矩阵内积或求和将批维度 $m$ 归约掉（因为全批次样本共享同一份权重，梯度沿样本轴累加）。
4. **法则 4（警惕“方阵陷阱” + 有限差分数值验收）**：
   - **方阵陷阱（Square-Matrix Trap）**：若 $W \in \mathbb{R}^{d \times d}$ 是方阵且批大小恰好满足 $m = d$，那么 $G_C W$ 与 $G_C W^T$ 乃至 $W^T G_C$ 的维度**全都是 $(d, d)$**，维度检查将彻底失灵！
   - **工程解决方案**：推导时**永远假设所有维度互不相同**（例如令 $m=7, n=5, d=11, k=3$ 的互异质数）；编写单元测试时，使用**中心有限差分（Central Finite Difference）**对随机测试点做数值梯度校验（`gradcheck`）：
     $$
     \left(\nabla_{W_i} \ell\right)_{ab}^{\text{num}} = \frac{\ell(W_i + \varepsilon E_{ab}) - \ell(W_i - \varepsilon E_{ab})}{2\varepsilon} + O(\varepsilon^2)
     $$
     在 FP64 精度下取 $\varepsilon = 10^{-5}$，解析梯度与数值梯度的相对误差应低于 $10^{-7}$。

---

## 五、显式 Jacobian vs 向量-雅可比积（VJP）的时空复杂度对比

Lecture 3 的压轴洞见（Slide 22）指出：多层网络反向传播的每一步，本质上都不是先算出完整的雅可比矩阵再相乘，而是直接计算**向量-雅可比积（Vector-Jacobian Product, VJP）**。

![Lecture 3 Slide 22：将上游累积梯度 G_{i+1} 与第 i 层局部导数结合的向量-雅可比积（VJP）视图，是从手写全连接反传通向通用自动微分引擎的钥匙](/assets/images/lec03_s22.png)

### 5.1 为什么绝不能显式构造 Jacobian 矩阵？

考虑深度网络中任意一个线性层 $Y = Z W$，其中 $Z \in \mathbb{R}^{m \times n_i}$，$W \in \mathbb{R}^{n_i \times n_{i+1}}$，$Y \in \mathbb{R}^{m \times n_{i+1}}$。若严格按照多元微积分的“向量化”定义，将矩阵按列展平为向量 $\operatorname{vec}(Z) \in \mathbb{R}^{m n_i}$ 和 $\operatorname{vec}(Y) \in \mathbb{R}^{m n_{i+1}}$，利用克罗内克积（Kronecker product）恒等式 $\operatorname{vec}(Z W) = (W^T \otimes I_m)\operatorname{vec}(Z)$，该层的**显式 Jacobian 矩阵**为：

$$
J_{Y, Z} \triangleq \frac{\partial \operatorname{vec}(Y)}{\partial \operatorname{vec}(Z)} = W^T \otimes I_m \in \mathbb{R}^{(m n_{i+1}) \times (m n_i)}
$$

$$
J_{Y, W} \triangleq \frac{\partial \operatorname{vec}(Y)}{\partial \operatorname{vec}(W)} = I_{n_{i+1}} \otimes Z \in \mathbb{R}^{(m n_{i+1}) \times (n_i n_{i+1})}
$$

请注意这两个 Jacobian 矩阵的惊人稀疏性与庞大尺寸：
- $J_{Y, Z}$ 是包含 $m n_{i+1} \times m n_i = m^2 n_i n_{i+1}$ 个元素的巨型矩阵，其中**非零元素仅占 $1/m$**（因为不同样本之间互不耦合，每行仅在对应样本块上有 $n_i$ 个非零项），其余 $(1 - 1/m)$ 全是 $0$！
- 同理，$J_{Y, W}$ 包含 $m n_i n_{i+1}^2$ 个元素，其中非零元素仅占 $1/n_{i+1}$！

#### 代入现代大模型/神经网络真实规模算一笔硬账

设一个常见隐藏层尺寸：**批大小 $m = 128$，输入宽度 $n_i = 4096$，输出宽度 $n_{i+1} = 4096$，采用 FP32（每元素 4 字节）**：

| 指标 | 显式构造 Jacobian（$J_{Y, Z}$） | 向量-雅可比积 VJP（$G_Z = G_Y W^T$） | 差距倍数 |
| :--- | :--- | :--- | :--- |
| **所需显存（单层）** | $(128 \times 4096)^2 \times 4\text{ B} \approx \mathbf{1.10\text{ TB}}$ | 仅存 $Z, W, G_Y$（各 $2\text{ MB}$–$64\text{ MB}$，无 Jacobian） | **$> 17,000\times$** |
| **单层反向计算量（FLOPs）** | $2 m^2 n_i n_{i+1} \approx \mathbf{5.50 \times 10^{11}}$ | $2 m n_i n_{i+1} \approx \mathbf{4.29 \times 10^{9}}$ | **$m = 128\times$** |
| **参数梯度 $\nabla_W \ell$ 显存** | $J_{Y, W}$ 需 $128 \times 4096^3 \times 4\text{ B} \approx \mathbf{35.2\text{ TB}}$ | 直接算 $Z^T G_Y$，仅需 $64\text{ MB}$ 输出缓冲 | **$> 500,000\times$** |
| **硬件执行形态** | 严重受限的巨型稀疏矩阵乘 / 直接 OOM | 高度优化的稠密矩阵乘（GEMM / Tensor Core） | 算力打满 |

不仅如此，对于链式复合的多层网络 $Z_1 \to Z_2 \to \dots \to Z_{L+1} \to \ell \in \mathbb{R}$，矩阵连乘的**括号结合顺序（Associativity Order）**彻底决定了全局计算复杂度：

- **反向模式 / VJP（从左向右结合）**：
  $$
  \left(\left(\left(\underbrace{\frac{\partial \ell}{\partial Z_{L+1}}}_{1 \times D_{L+1}} \cdot \underbrace{J_L}_{D_{L+1} \times D_L}\right) \cdot J_{L-1}\right) \cdots J_1\right)
  $$
  每一步的左侧操作数始终保持为一维行向量（对应矩阵形状的 $G_i$），绝不膨胀成二维矩阵！因此**求全部 $P$ 个参数的梯度，总计算量仅约为前向传播的 $2\text{–}3\times$（与参数数量 $P$ 无关）**。
- **前向模式 / JVP（从右向左结合）**：
  每次只能沿单个输入参数方向 $e_j \in \mathbb{R}^P$ 传播方向导数 $J_L \cdots (J_1 e_j)$。若要集齐全部 $P$ 个参数的偏导数，必须执行 $P$ 趟前向传播，复杂度高达 $O(P \cdot C_{\text{fwd}})$。对于 $P = 10^9$ 的现代神经网络，这在物理上完全不可行。

| 微分范式 | 适用映射 $f: \mathbb{R}^P \to \mathbb{R}^Q$ | 求完整梯度/雅可比的时间复杂度 | 峰值激活显存 | 典型场景 |
| :--- | :--- | :--- | :--- | :--- |
| **显式 Jacobian** | 仅限极小维度 | $O\!\left(\sum_i D_{i+1} D_i D_{i-1}\right)$ | 极高（二次方爆炸） | 仅用于理论教学或极小张量 |
| **前向模式（JVP）** | 输入极少、输出极多（$P \ll Q$） | $O(P \cdot C_{\text{fwd}})$ | $O(1)$（无需缓存前向激活） | 敏感度分析、雅可比-向量积 |
| **反向模式（VJP / Backprop）** | 输入极多、标量输出（$P \gg Q = 1$） | **$O(Q \cdot C_{\text{fwd}}) = O(C_{\text{fwd}})$** | **$O(L \cdot m \cdot d)$（需缓存各层激活）** | **所有神经网络训练的核心** |

### 5.2 反向传播的真正代价：前向激活缓存（Activation Memory）

Slide 21 总结“反向传播 = 链式法则 + 中间结果的智能缓存”。从深度学习系统（DLSys）的硬件视角看，这句看似轻描淡写的话直接决定了大模型训练的**显存墙（Memory Wall）**：

```text
  时间 ──▶  Forward:   Z₁ ──▶ Z₂ ──▶ Z₃ ──▶ ··· ──▶ Z_L ──▶ Z_{L+1} ──▶ ℓ
                        │      │      │               │       │
  显存驻留              │      │      │               │       ▼
  (Lifetime):           │      │      │               │     G_{L+1}
                        │      │      │               ▼       │
                        │      │      │              G_L ◀────┘ (消费 Z_L 后可释放 Z_L)
                        │      │      ▼               │
                        │      │     ···             ···
                        │      ▼
                        │     G₂ ◀── (消费 Z₂ 后释放 Z₂)
                        ▼
                       G₁ ◀── (消费 Z₁ 后释放 Z₁)
```

- **LIFO（后进先出）生命周期**：前向最早算出的 $Z_1, Z_2$ 必须在显存中一直驻留到反向传播的最后时刻才能释放，峰值激活显存随网络深度 $L$ 和批大小 $m$ 线性增长。
- **远期伏笔（Lecture 19）**：当 $L$ 极大（如百层 Transformer）且批大小/序列长度很大时，缓存所有 $Z_i$ 会撑爆 GPU HBM。届时我们将引入 **Activation Checkpointing（重计算 / 以算换存）**——只缓存每隔 $\sqrt{L}$ 层的检查点激活，反向需要时临时重算中间激活，将显存复杂度从 $O(L)$ 降至 $O(\sqrt{L})$。

---

## 六、深度推导与自测思考题

{% details 思考题 1：逐分量严密证明一般矩阵乘法的 VJP，并解释为什么“方阵维度陷阱”下不能靠维度猜转置 %}

**题目**：设前向计算包含矩阵乘法 $C = A B$，其中 $A \in \mathbb{R}^{p \times q}$、$B \in \mathbb{R}^{q \times r}$、$C \in \mathbb{R}^{p \times r}$，且标量损失 $\ell$ 对 $C$ 的梯度 $G_C = \nabla_C \ell \in \mathbb{R}^{p \times r}$ 已知。
1. 请严格使用分量求导（Index Notation）证明 $\nabla_A \ell = G_C B^T$ 与 $\nabla_B \ell = A^T G_C$。
2. 当 $p = q = r = d$（全方阵情形）时，表达式 $G_C B$、$G_C B^T$、$B G_C$、$B^T G_C$ 维度全部都是 $d \times d$。如何不依赖维度、通过最小反例快速排除错误转置？

**完整解答**：

1. **逐分量推导**：
   前向矩阵乘法写成显式求和：
   $$
   C_{ij} = \sum_{s=1}^{q} A_{is} B_{sj}, \qquad i \in \{1,\dots,p\},\; j \in \{1,\dots,r\}
   $$
   对 $A_{uv}$ 求偏导时，注意 $A_{uv}$ 仅出现在行指标 $i = u$ 的所有 $C_{uj}$（$j = 1, \dots, r$）中，且 $\frac{\partial C_{uj}}{\partial A_{uv}} = B_{vj}$：
   $$
   (\nabla_A \ell)_{uv} = \frac{\partial \ell}{\partial A_{uv}} = \sum_{j=1}^{r} \frac{\partial \ell}{\partial C_{uj}} \frac{\partial C_{uj}}{\partial A_{uv}} = \sum_{j=1}^{r} (G_C)_{uj} B_{vj} = \sum_{j=1}^{r} (G_C)_{uj} (B^T)_{jv} = (G_C B^T)_{uv}
   $$
   同理，对 $B_{vw}$ 求偏导时，$B_{vw}$ 仅出现在列指标 $j = w$ 的所有 $C_{iw}$（$i = 1, \dots, p$）中，且 $\frac{\partial C_{iw}}{\partial B_{vw}} = A_{iv}$：
   $$
   (\nabla_B \ell)_{vw} = \frac{\partial \ell}{\partial B_{vw}} = \sum_{i=1}^{p} \frac{\partial \ell}{\partial C_{iw}} \frac{\partial C_{iw}}{\partial B_{vw}} = \sum_{i=1}^{p} A_{iv} (G_C)_{iw} = \sum_{i=1}^{p} (A^T)_{vi} (G_C)_{iw} = (A^T G_C)_{vw}
   $$
   证毕。

2. **打破方阵陷阱的工程技巧**：
   - **方法 A（非对称尺寸虚拟测试）**：即使实际网络层是方阵（如 $4096 \times 4096$），推导与单测时强制令 $p=2, q=3, r=5$，即可瞬间区分 $G_C B^T$（唯一合法形状 $2 \times 3$）与其他三种非法组合。
   - **方法 B（矩阵迹微分法 Trace Trick）**：利用标量损失的一阶微分 $d\ell = \operatorname{tr}(G_C^T dC)$：
     $$
     d\ell = \operatorname{tr}\!\big(G_C^T (dA \cdot B + A \cdot dB)\big) = \operatorname{tr}\!\big((B G_C^T)\, dA\big) + \operatorname{tr}\!\big((G_C^T A)\, dB\big)
     $$
     由 $d\ell = \operatorname{tr}((\nabla_A \ell)^T dA) + \operatorname{tr}((\nabla_B \ell)^T dB)$ 立即读出：
     $$
     (\nabla_A \ell)^T = B G_C^T \implies \nabla_A \ell = G_C B^T, \qquad (\nabla_B \ell)^T = G_C^T A \implies \nabla_B \ell = A^T G_C
     $$
     迹微分法完全不依赖维度不相等，在方阵情形下依然 100% 唯一且严谨。
{% enddetails %}

{% details 思考题 2：在两层 ReLU MLP 中加入偏置项 b₁, b₂ 与 L₂ 权重衰减后的完整反向传播公式 %}

**题目**：考虑更贴近真实训练的带偏置、带 $L_2$ 正则化（Weight Decay）的两层 ReLU MLP：
$$
Z_1 = X W_1 + \mathbf{1}_m b_1^T, \qquad A_1 = \operatorname{ReLU}(Z_1), \qquad Z_2 = A_1 W_2 + \mathbf{1}_m b_2^T
$$
其中 $b_1 \in \mathbb{R}^d$、$b_2 \in \mathbb{R}^k$，$\mathbf{1}_m \in \mathbb{R}^m$ 为全 $1$ 列向量（即按行广播加法），总损失为：
$$
\mathcal{L} = \frac{1}{m} \sum_{p=1}^{m} \ell_{\text{ce}}(Z_{2, p,:},\, y^{(p)}) + \frac{\lambda}{2} \left( \|W_1\|_F^2 + \|W_2\|_F^2 \right)
$$
试推导 $\nabla_{W_2}\mathcal{L},\; \nabla_{b_2}\mathcal{L},\; \nabla_{W_1}\mathcal{L},\; \nabla_{b_1}\mathcal{L}$，并说明**广播（Broadcast）操作的 VJP 本质是什么**。

**完整解答**：

1. **交叉熵部分梯度与前文一致**：
   $$
   G_2 = \nabla_{Z_2}\mathcal{L} = \frac{1}{m}(S - I_y) \in \mathbb{R}^{m \times k}
   $$
2. **偏置项梯度（广播的 VJP = 沿广播轴求和）**：
   对于 $Z_2 = A_1 W_2 + \mathbf{1}_m b_2^T$，第 $b$ 个偏置分量 $(b_2)_b$ 被复制（广播）到全部 $m$ 个样本的第 $b$ 列，因此：
   $$
   (\nabla_{b_2}\mathcal{L})_b = \sum_{p=1}^{m} \frac{\partial \mathcal{L}}{\partial (Z_2)_{pb}} \cdot \underbrace{\frac{\partial (Z_2)_{pb}}{\partial (b_2)_b}}_{1} = \sum_{p=1}^{m} (G_2)_{pb} \implies \nabla_{b_2}\mathcal{L} = G_2^T \mathbf{1}_m = \sum_{p=1}^{m} (G_2)_{p,:} \in \mathbb{R}^k
   $$
   同理，先算出 $G_1 = (G_2 W_2^T) \odot \mathbb{I}(Z_1 > 0) \in \mathbb{R}^{m \times d}$，立即有：
   $$
   \nabla_{b_1}\mathcal{L} = G_1^T \mathbf{1}_m = \sum_{p=1}^{m} (G_1)_{p,:} \in \mathbb{R}^d
   $$
   **系统抽象结论**：前向的 `broadcast_to`（将 1 份数据复制到 $m$ 个位置）与反向的 `summation`（将 $m$ 个位置的上游梯度汇聚累加回 1 份）互为对偶操作——这是 Lecture 4–5 与 HW1 中实现 `BroadcastTo.gradient()` 的直接数学依据。
3. **带 $L_2$ 正则化的权重梯度**：
   由于 $\nabla_{W_i}\left(\frac{\lambda}{2}\|W_i\|_F^2\right) = \nabla_{W_i}\left(\frac{\lambda}{2}\sum_{a,b} (W_i)_{ab}^2\right) = \lambda W_i$，由梯度线性叠加性（多分支汇合）：
   $$
   \nabla_{W_2}\mathcal{L} = A_1^T G_2 + \lambda W_2, \qquad \nabla_{W_1}\mathcal{L} = X^T G_1 + \lambda W_1
   $$
   （通常不对偏置 $b_1, b_2$ 施加 $L_2$ 权重衰减，以免人为拉偏模型输出均值。）
{% enddetails %}

{% details 思考题 3：深度学习系统算力与显存核算——为什么反向传播的 FLOPs 约等于前向的 2 倍？ %}

**题目**：考虑一个 $L$ 层等宽 MLP，每层隐藏维度均为 $d$（输入、输出也近似取 $d$），批大小为 $m$，忽略逐元素激活函数的 $O(md)$ 开销（远小于 GEMM 的 $O(md^2)$）。
1. 精确核算单层在前向与反向过程中分别执行了多少次矩阵乘加运算（FLOPs，1 次乘加 = 2 FLOPs），并解释为什么训练一步的总 FLOPs 约是纯推理（前向）的 $3\times$。
2. 比较激活函数为 ReLU 与 Sigmoid 时，前向激活缓存的最小显存需求有何区别？

**完整解答**：

1. **单层 GEMM 计算量核算**：
   - **前向传播（1 次 GEMM）**：计算 $Z_i = A_{i-1} W_i$，形状 $(m, d) \times (d, d) \to (m, d)$：
     $$
     \text{FLOPs}_{\text{fwd}} = 2 m d^2
     $$
   - **反向传播（2 次 GEMM）**：
     - 激活梯度（反传至上一层）：$\nabla_{A_{i-1}}\ell = G_i W_i^T$，形状 $(m, d) \times (d, d) \to (m, d)$，耗时 **$2 m d^2$ FLOPs**；
     - 权重梯度（更新本层参数）：$\nabla_{W_i}\ell = A_{i-1}^T G_i$，形状 $(d, m) \times (m, d) \to (d, d)$，耗时 **$2 m d^2$ FLOPs**。
     - 反向合计：$\text{FLOPs}_{\text{bwd}} = 4 m d^2 = \mathbf{2 \times \text{FLOPs}_{\text{fwd}}}$。
   - **单步训练总计**（除第一层无需计算对输入图像 $X$ 的激活梯度 $\nabla_X \ell$ 略省 1 次 GEMM 外）：
     $$
     \text{FLOPs}_{\text{train}} = \text{FLOPs}_{\text{fwd}} + \text{FLOPs}_{\text{bwd}} \approx \mathbf{6 L m d^2 = 3 \times \text{FLOPs}_{\text{fwd}}}
     $$
   （这也是 LLM Scaling Laws 中经典估算公式 $C \approx 6 N D$ 的直接来源：每个参数对每个 token 在前向做 2 FLOPs，反向激活梯度 2 FLOPs + 权重梯度 2 FLOPs，合计 $6$ FLOPs！）

2. **ReLU vs Sigmoid 的缓存显存分析**：
   - **ReLU**：$\sigma'(z) = \mathbb{I}(z > 0) = \mathbb{I}(a > 0)$，只需缓存 $A_i \in \mathbb{R}^{m \times d}$（FP32 占 $4md$ 字节），因为 $A_i$ 既要用于计算下一层的权重梯度 $\nabla_{W_{i+1}}\ell = A_i^T G_{i+1}$，又能直接生成掩码 `A_i > 0`（若某层激活不再被下游权重梯度引用，甚至只需缓存 1-bit 布尔掩码，节省 $32\times$ 显存）。
   - **Sigmoid**：$\sigma(z) = \frac{1}{1 + e^{-z}}$ 同样满足一个优美恒等式 $\sigma'(z) = \sigma(z)(1 - \sigma(z)) = a(1 - a)$！因此它也**只需缓存后激活 $A_i$** 而不必同时缓存 $Z_i$。
   - **反例（如 GELU / SiLU）**：其导数无法仅由后激活 $a$ 廉价反解，反向传播时往往需要缓存预激活 $Z_i$（并需为下一层线性权重梯度保存或重算 $A_i$），这也是现代 GPU 推理/训练框架热衷于将 `Linear + Activation` 做**算子融合（Kernel Fusion）**并精细规划激活缓存的重要原因。
{% enddetails %}
