如果说 Lecture 01 描绘了从算法、系统到硬件的深度学习框架全景，那么 Lecture 02 则完成了**第一次全栈落地**：以最经典的线性分类模型 **Softmax 回归** 为载体，将“假设类、损失函数、优化方法”三大机器学习抽象，精准翻译为现代深度学习系统底层最核心的三大工程原语——**批量矩阵乘（Batched GEMM）**、**数值稳定规约（Log-Sum-Exp）** 与 **小批量随机梯度更新（Minibatch SGD）**。

本精学指南将在完整覆盖本讲 26 页讲义全部知识点的基础上，补齐幻灯片中略去的**矩阵微积分三种严格证明**、**IEEE-754 浮点溢出边界与 Log-Sum-Exp 稳定化推导**、**学习率震荡的谱半径分析**，以及 **Minibatch SGD 的统计方差与硬件算术强度权衡**，帮助你无缝衔接 HW0（NumPy / C++ 扩展）与后续的反向传播和自动微分引擎。

---

## 一、课程定位与全栈学习地图

在深度学习系统架构中，Softmax 回归虽仅含单层线性映射，但它已经完整跑通了“数据排布 $\to$ 前向算子 $\to$ 数值稳定损失 $\to$ 解析梯度 $\to$ 参数更新”的训练闭环：

```text
[机器学习抽象层]                  [数学与矩阵表示]                    [底层系统与硬件执行层 (HW0 / Needle)]
1. 假设类 (Hypothesis)    --->   H = X @ Θ  (B×n · n×k -> B×k)  --->  BLAS-3 GEMM / Cache 分块与权重复用
2. 损失函数 (Loss)        --->   ℓ_ce = -H_y + log Σ exp(H_j)    --->  Log-Sum-Exp 数值稳定规约 (防 FP32/FP16 溢出)
3. 优化方法 (Optimizer)   --->   Θ := Θ - (α/B) X^T (Z - I_y)    --->  反向 GEMM + In-place 参数更新 + Batch 吞吐权衡
```

![Slide 11：监督学习作为数据驱动编程的流程示意图——训练数据经由机器学习算法自动参数化为映射模型 h](/assets/images/lec02_s11.png)

> **符号统一说明**：Lecture 02 幻灯片中使用小写 $\theta \in \mathbb{R}^{n \times k}$ 表示线性分类器的权重矩阵；在矩阵微积分文献与本精学指南推导中，为与向量区分，下文也会交替使用大写 $\Theta \in \mathbb{R}^{n \times k}$。二者指代完全相同的 $n \times k$ 参数矩阵。

<div class="callout" markdown="1">
**系统工程前置检查（mugrade 与 HW0 对应关系）**

Lecture 02 前半段介绍的 `mugrade` 评测体系直接对应 HW0 的 6 个核心模块：其中 `softmax_loss` 考察 **Log-Sum-Exp 数值稳定性与向量化索引**，`softmax_regression_epoch` 考察 **NumPy 批量矩阵梯度与 SGD 循环**，`softmax_regression_epoch_cpp` 考察 **C++ 行主序（Row-Major）裸指针下的手动矩阵乘与梯度计算**。本讲的每一条公式都将直接映射为 HW0 中的具体代码行。
</div>

---

## 二、矩阵批量表示与硬件算术强度：为什么必须写 $X\Theta$？

Slide 16 指出将单样本运算 $h_\Theta(x) = \Theta^T x$ 改写为矩阵批量形式 $H = X\Theta$（其中 $X \in \mathbb{R}^{B \times n}$，$\Theta \in \mathbb{R}^{n \times k}$）既“更简洁”，更是“写高效代码的唯一正确方式”。其根本原因不在数学美观，而在**现代 CPU/GPU 内存层级下的算术强度（Arithmetic Intensity, AI）差异**。

### 2.1 行主序内存布局与张量维度对齐

在 C/C++ 与 NumPy 默认的 **C-order（Row-Major，行主序）** 内存布局下，将样本按行堆叠为 $X \in \mathbb{R}^{B \times n}$ 意味着单个样本 $x^{(b)}$ 的 $n$ 个特征在物理内存中**连续存放**；同时权重 $\Theta \in \mathbb{R}^{n \times k}$ 的第 $p$ 行存放特征 $p$ 对应全部 $k$ 个类别的权重：

```text
输入矩阵 X ∈ R^{B×n} (行主序)              权重矩阵 Θ ∈ R^{n×k} (行主序)           输出 Logits H = XΘ ∈ R^{B×k}
┌───────────────────────┐                ┌─────────────┐                        ┌─────────────┐
│ x^(1)_0  x^(1)_1 ...  │ ── 连续存储     │ θ_{0,0} ... │                        │ h^(1)_0 ... │
│ x^(2)_0  x^(2)_1 ...  │                │ θ_{1,0} ... │                        │ h^(2)_0 ... │
│          ...          │       ×        │     ...     │           =            │     ...     │
│ x^(B)_0  x^(B)_1 ...  │                │ θ_{n-1,0}.. │                        │ h^(B)_0 ... │
└───────────────────────┘                └─────────────┘                        └─────────────┘
  元素 X[b, p] 偏移: b*n + p               元素 Θ[p, c] 偏移: p*k + c              元素 H[b, c] = Σ_p X[b,p] Θ[p,c]
```

### 2.2 单样本 GEMV vs. 批量 GEMM 的 Roofline 算术强度分析

假设所有张量均采用 `float32`（4 字节/元素），对比处理 $B$ 个样本时的两种执行模式：

- **单样本循环（$B=1$，BLAS-2 GEMV）**：每次计算 $\Theta^T x^{(i)}$ 需执行 $2nk$ 次浮点乘加（FLOPs），同时至少需从主存读取 $X$ 的 $n$ 个元素、权重 $\Theta$ 的 $nk$ 个元素并写回 $k$ 个输出元素，总访存量为 $4(n + nk + k)$ 字节。其算术强度为：

$$\mathrm{AI}_{\mathrm{GEMV}} = \frac{2nk}{4(n + nk + k)} < \frac{2nk}{4nk} = 0.5 \text{ FLOPs/Byte}$$

  每搬运 1 字节权重数据仅做半次浮点运算，程序被死死卡在**内存带宽墙（Memory-Bound）**上，绝大多数 SIMD 算术单元处于空转状态。

- **批量矩阵乘（批量大小 $B$，BLAS-3 GEMM）**：计算 $H = X\Theta$ 的总计算量为 $2Bnk$ FLOPs，而在理想缓存复用下只需从主存读取一次 $X$（$Bn$ 元素）、一次 $\Theta$（$nk$ 元素）并写回 $H$（$Bk$ 元素），总访存量为 $4(Bn + nk + Bk)$ 字节：

$$\mathrm{AI}_{\mathrm{GEMM}}(B) = \frac{2Bnk}{4(Bn + nk + Bk)} = \frac{1}{2\left(\dfrac{1}{k} + \dfrac{1}{B} + \dfrac{1}{n}\right)} \text{ FLOPs/Byte}$$

| 执行模式 | BLAS 级别 | 权重 $\Theta$ 访存复用次数 | MNIST ($n=784, k=10$) 算术强度 | 硬件瓶颈特征 |
| :--- | :--- | :--- | :--- | :--- |
| 逐样本计算 ($B=1$) | BLAS-2 (GEMV) | $1\times$ | $0.450 \text{ FLOPs/Byte}$ | 严重 Memory-Bound |
| 小批量 ($B=10$) | BLAS-3 (GEMM) | $10\times$ | $2.484 \text{ FLOPs/Byte}$ | 带宽压力下降 $5.5\times$ |
| 小批量 ($B=100$) | BLAS-3 (GEMM) | $100\times$ | $4.493 \text{ FLOPs/Byte}$ | 逼近 $k/2 = 5.0$ 的渐近上界 |

随着 $B$ 增大，权重矩阵 $\Theta$ 在片上 L1/L2 Cache 中被重复利用 $B$ 次，算术强度跃升近一个数量级（对于类别数 $k$ 更大的任务如 ImageNet $k=1000$ 或 LLM 词表 $k=32000$，提升幅度可达数百倍）。这就是矩阵批量表示在深度学习系统中的硬件底层动因。

---

## 三、损失函数几何与 Log-Sum-Exp 数值稳定性深度剖析

### 3.1 为什么 0-1 分类误差不可优化，而交叉熵可以？

0-1 分类误差 $\ell_{\mathrm{err}}(h(x), y) = \mathbf{1}\{\arg\max_i h_i(x) \neq y\}$ 是一个**分段常值阶跃函数**：
1. 在决策超平面 $\{x : h_i(x) = h_j(x)\}$ 之外的任意点，微小扰动 $\delta \Theta$ 不改变 $\arg\max$，因此 $\nabla_\Theta \ell_{\mathrm{err}} \equiv 0$；
2. 在决策超平面上函数发生跳变，导数不存在。

Softmax 交叉熵损失 $\ell_{\mathrm{ce}}(h, y) = -h_y + \log \sum_{j=1}^k \exp(h_j)$ 兼具三项优良性质：
- **光滑凸替代上界**：它是关于 logit 向量 $h$（进而关于线性参数 $\Theta$）的无限次可微凸函数（详见文末自测推导 1），保证全局最优解存在且局部极小即全局极小。
- **概率与信息论解释**：令真实分布为 one-hot 分布 $p = e_y$，预测分布为 $z = \mathrm{softmax}(h)$，则交叉熵等价于 KL 散度与负对数似然（NLL）：

$$D_{\mathrm{KL}}(e_y \,\|\, z) = \sum_{j=1}^k (e_y)_j \log \frac{(e_y)_j}{z_j} = -\log z_y = \ell_{\mathrm{ce}}(h, y)$$

- **非负性与紧致下界**：由于 $\sum_{j=1}^k \exp(h_j) > \exp(h_y)$，必有 $\log \sum_{j=1}^k \exp(h_j) > h_y$，从而 $\ell_{\mathrm{ce}}(h, y) > 0$；仅当 $h_y - \max_{j \neq y} h_j \to +\infty$ 时损失趋近于 $0$。

### 3.2 浮点溢出危机：为什么朴素实现 $\exp(h_j)$ 必然崩坏？

若直接按讲义公式 $\ell_{\mathrm{ce}}(h, y) = -h_y + \log \sum_{j=1}^k \exp(h_j)$ 编写代码，在真实浮点数硬件上会迅速遭遇 **上溢（Overflow）** 与 **下溢（Underflow）**：

| 浮点格式 | 最大有限正数 $F_{\max}$ | 指数上溢阈值 $\ln(F_{\max})$ | 触发后果 |
| :--- | :--- | :--- | :--- |
| **IEEE-754 FP64** | $1.7977 \times 10^{308}$ | $\approx 709.78$ | $\exp(710) = \texttt{inf} \implies \log(\texttt{inf}) = \texttt{inf}$；$\texttt{inf}/\texttt{inf} = \texttt{NaN}$ |
| **IEEE-754 FP32** | $3.4028 \times 10^{38}$ | $\approx 88.72$ | $\exp(89) = \texttt{inf}$，训练初期大权重或大输入即瞬间崩溃 |
| **IEEE-754 FP16** | $65{,}504$ | $\approx 11.09$ | $\exp(12) = \texttt{inf}$，混合精度训练中几乎**第一步就会溢出** |

反之，若某样本所有 logits 均落入深负区间（例如 FP32 下全部 $h_j \le -105$），所有 $\exp(h_j)$ 都会下溢为精确的 `0.0`，导致分母求和为 `0.0`：
- 概率计算出现 `0.0 / 0.0 = NaN`；
- 损失计算出现 `log(0.0) = -inf`。

### 3.3 Log-Sum-Exp（LSE）平移不变性严格证明

解决上下溢的黄金法则是利用指数函数的**平移不变性（Shift Invariance）**。对于任意实常数 $c \in \mathbb{R}$：

$$\begin{aligned}
\log \sum_{j=1}^k \exp(h_j)
&= \log \left( \exp(c) \cdot \sum_{j=1}^k \exp(h_j - c) \right) \\
&= c + \log \sum_{j=1}^k \exp(h_j - c)
\end{aligned}$$

同理，对于 Softmax 概率分布的任意分量 $z_i$，分子分母同乘 $\exp(-c)$：

$$z_i = \frac{\exp(h_i)}{\sum_{j=1}^k \exp(h_j)} = \frac{\exp(-c)\exp(h_i)}{\exp(-c)\sum_{j=1}^k \exp(h_j)} = \frac{\exp(h_i - c)}{\sum_{j=1}^k \exp(h_j - c)}$$

**关键选取**：对每个样本独立取 $c = \max_{1 \le j \le k} h_j$。此时移位后的每个分量满足：

$$h_j - c \le 0 \quad (\forall j), \qquad \text{且至少存在一个 } j^* \text{ 使得 } h_{j^*} - c = 0$$

由此立即获得**双重数学保证**：
1. **彻底消除上溢**：对所有 $j$，均有 $0 < \exp(h_j - c) \le \exp(0) = 1$，绝不会超过 $1$，任何精度（FP64/FP32/FP16/BF16）下永不溢出。
2. **彻底消除分母下溢**：因为至少有一项等于 $\exp(0) = 1$，求和项严格有界：

$$1 \le \sum_{j=1}^k \exp(h_j - c) \le k \implies 0 \le \log \sum_{j=1}^k \exp(h_j - c) \le \log k$$

   分母永远 $\ge 1$，绝不会出现 `0/0` 或 `log(0)`！

<div class="callout" markdown="1">
**高频工程陷阱：为什么永远不要写 `-np.log(softmax(H))`？**

即便 `softmax(H)` 内部已经减去了最大值 $c$，当真实类别 $y$ 的 logit 远小于最大 logit（例如 $h_y - c = -100$，FP32 下）时，概率值 $z_y = \frac{\exp(-100)}{\sum_j \exp(h_j - c)}$ 仍会下溢为 `0.0`，随后外层再取 `-np.log(0.0)` 就会产出 `inf`！

正确的做法是采用**融合公式（Fused Log-Softmax / Cross-Entropy）**，直接在线性域计算 $-(h_y - c)$：
$$\ell_{\mathrm{ce}}(h, y) = -(h_y - c) + \log \sum_{j=1}^k \exp(h_j - c)$$
即便 $h_y - c = -100$，该式也精确返回 $+100 + \log\sum \exp(h_j - c) \approx 100.0$，完全没有 `log(0)` 风险。
</div>

向量化 NumPy 数值稳定实现（对应 HW0 `softmax_loss`）：

```python
import numpy as np

def softmax_loss_stable(Z: np.ndarray, y: np.ndarray) -> float:
    """
    Z: (B, k) logits 矩阵 (即 H = X @ Theta)
    y: (B,) 整数类别标签，取值 0..k-1
    返回: 该批量上的平均交叉熵损失
    """
    B = Z.shape[0]
    c = np.max(Z, axis=1, keepdims=True)                 # (B, 1) 每行最大值
    Z_shifted = Z - c                                    # (B, k) 所有元素 <= 0
    lse = c.squeeze(axis=1) + np.log(np.sum(np.exp(Z_shifted), axis=1))  # (B,)
    # 或者等价写为: lse_minus_hy = -Z_shifted[np.arange(B), y] + np.log(np.sum(np.exp(Z_shifted), axis=1))
    hy = Z[np.arange(B), y]                              # (B,) 抽取每个样本真实类别的 logit
    return float(np.mean(lse - hy))
```

---

## 四、矩阵微积分完整推导：$\nabla_\Theta \ell_{\mathrm{ce}}(X\Theta, y) = X^T (Z - I_y)$

Slide 24–25 幽默地展示了“正规路线（Approach #1）”与“维度对齐速算法（Approach #2）”。在深度系统工程中，你应当既能用 Approach #2 快速心算，又能用 Approach #1 严格推导任意复杂算子（如 Attention、LayerNorm、Conv2D）的反向传播规则。下面完整展开这一经典推导。

![Slide 25：基于链式法则与维度匹配的 Softmax 回归梯度推导——单样本外积形式与矩阵批量形式](/assets/images/lec02_s25.png)

### 4.1 第一步：Logit 梯度 $\nabla_h \ell_{\mathrm{ce}}(h, y) = z - e_y$ 与雅可比抵消

对单个样本的 logit 向量 $h \in \mathbb{R}^k$，考察损失函数 $\ell_{\mathrm{ce}}(h, y) = -h_y + \log \sum_{j=1}^k \exp(h_j)$ 对第 $i$ 个分量的偏导数：

$$\frac{\partial \ell_{\mathrm{ce}}(h, y)}{\partial h_i} = -\frac{\partial h_y}{\partial h_i} + \frac{1}{\sum_{j=1}^k \exp(h_j)} \cdot \frac{\partial}{\partial h_i}\left(\sum_{j=1}^k \exp(h_j)\right)$$

因为 $\frac{\partial h_y}{\partial h_i} = \mathbf{1}\{i = y\} = \delta_{iy}$，且求和中仅 $j = i$ 项依赖 $h_i$（其导数为 $\exp(h_i)$），故：

$$\frac{\partial \ell_{\mathrm{ce}}(h, y)}{\partial h_i} = -\mathbf{1}\{i = y\} + \frac{\exp(h_i)}{\sum_{j=1}^k \exp(h_j)} = z_i - (e_y)_i$$

写为向量形式即得：

$$\nabla_h \ell_{\mathrm{ce}}(h, y) = z - e_y \in \mathbb{R}^k$$

**工程洞察（为什么框架普遍提供融合算子 `CrossEntropyLoss`）**：如果不将 Softmax 与 NLL 融合，单独对 $z = \mathrm{softmax}(h)$ 求雅可比矩阵 $J_h(z) \in \mathbb{R}^{k \times k}$，其元素为：

$$\frac{\partial z_j}{\partial h_i} = z_j (\delta_{ij} - z_i) \iff J_h(z) = \mathrm{diag}(z) - z z^T$$

而 NLL 对概率 $z$ 的梯度为 $\frac{\partial (-\log z_y)}{\partial z_j} = -\frac{\delta_{jy}}{z_y}$（在 $z_y \to 0$ 时会数值爆炸！）。将二者通过链式法则相乘：

$$\left(\nabla_h \ell_{\mathrm{ce}}\right)_i = \sum_{j=1}^k \left(-\frac{\delta_{jy}}{z_y}\right) \cdot z_j (\delta_{ij} - z_i) = -\frac{1}{z_y} \cdot z_y (\delta_{iy} - z_i) = z_i - \delta_{iy}$$

分母中极其危险的 $\frac{1}{z_y}$ 与分子中的 $z_y$ **精确抵消**！融合求导既省去了 $O(k^2)$ 的雅可比矩阵构造开销，又彻底避免了除零奇点。

### 4.2 第二步（Approach #1）：批量矩阵梯度的三种严格证明

定义批量输入 $X \in \mathbb{R}^{B \times n}$，权重矩阵 $\Theta \in \mathbb{R}^{n \times k}$，线性输出（logits）矩阵 $H = X\Theta \in \mathbb{R}^{B \times k}$，行级 Softmax 概率矩阵 $Z = \mathrm{softmax}(H) \in \mathbb{R}^{B \times k}$，以及 one-hot 标签矩阵 $I_y \in \{0, 1\}^{B \times k}$（满足 $(I_y)_{b,j} = \mathbf{1}\{j = y^{(b)}\}$）。

记批量**总损失**为标量函数：

$$L(\Theta) = \sum_{b=1}^B \ell_{\mathrm{ce}}\big(H_{b,:}, y^{(b)}\big)$$

由 4.1 节可知，总损失对整个 logits 矩阵 $H$ 的梯度矩阵 $G_H \equiv \nabla_H L \in \mathbb{R}^{B \times k}$ 逐行给出为：

$$\frac{\partial L}{\partial H_{b,j}} = \frac{\partial \ell_{\mathrm{ce}}(H_{b,:}, y^{(b)})}{\partial H_{b,j}} = Z_{b,j} - (I_y)_{b,j} \iff \nabla_H L = Z - I_y$$

下面用三种等价的严格数学方法求 $\nabla_\Theta L \in \mathbb{R}^{n \times k}$：

#### 证明方法 A：分量索引展开法（Index / Einstein Notation，最零歧义）

考察参数矩阵的第 $(r, c)$ 个标量元素 $\Theta_{r,c}$（其中 $1 \le r \le n,\; 1 \le c \le k$）。因为 $H_{b,j} = \sum_{p=1}^n X_{b,p} \Theta_{p,j}$，其对 $\Theta_{r,c}$ 的偏导仅在 $j = c$ 且 $p = r$ 时非零：

$$\frac{\partial H_{b,j}}{\partial \Theta_{r,c}} = X_{b,r} \cdot \delta_{jc}$$

套用多元标量链式法则，对 $H$ 的所有 $B \times k$ 个元素求和：

$$\begin{aligned}
\left(\nabla_\Theta L\right)_{r,c} = \frac{\partial L}{\partial \Theta_{r,c}}
&= \sum_{b=1}^B \sum_{j=1}^k \frac{\partial L}{\partial H_{b,j}} \frac{\partial H_{b,j}}{\partial \Theta_{r,c}} \\
&= \sum_{b=1}^B \sum_{j=1}^k \big(Z_{b,j} - (I_y)_{b,j}\big) \cdot X_{b,r} \delta_{jc} \\
&= \sum_{b=1}^B X_{b,r} \big(Z_{b,c} - (I_y)_{b,c}\big) \\
&= \sum_{b=1}^B (X^T)_{r,b} (Z - I_y)_{b,c} \\
&= \Big(X^T (Z - I_y)\Big)_{r,c}
\end{aligned}$$

对所有 $(r, c)$ 成立，证毕：

$$\nabla_\Theta L(\Theta) = X^T (Z - I_y) \in \mathbb{R}^{n \times k}$$

#### 证明方法 B：矩阵微分与迹内积法（Trace / Differential Calculus，直通 VJP 自动微分）

对于标量函数 $L(\Theta)$，其一阶全微分 $dL$ 与梯度 $\nabla_\Theta L$ 由 Frobenius 内积唯一确定：

$$dL = \langle \nabla_\Theta L, \, d\Theta \rangle_F = \mathrm{tr}\!\Big( (\nabla_\Theta L)^T \, d\Theta \Big)$$

另一方面，从中间变量 $H = X\Theta$ 出发，取微分得 $dH = X \, d\Theta$（因为 $X$ 为常量），代入 $dL = \mathrm{tr}\!\big((\nabla_H L)^T \, dH\big)$：

$$\begin{aligned}
dL &= \mathrm{tr}\!\Big( (Z - I_y)^T \, (X \, d\Theta) \Big) \\
&= \mathrm{tr}\!\Big( \big(X^T (Z - I_y)\big)^T \, d\Theta \Big)
\end{aligned}$$

比较系数，立即读出：

$$\nabla_\Theta L = X^T (Z - I_y)$$

> **与 Lecture 03–04 的衔接**：若顺手求对输入 $X$ 的梯度（在多层网络反向传播中即为传给上一层的上游梯度），只需令 $dH = (dX) \Theta$，利用迹的循环不变性 $\mathrm{tr}(AB) = \mathrm{tr}(BA)$：
> $$dL = \mathrm{tr}\!\big((Z - I_y)^T (dX) \Theta\big) = \mathrm{tr}\!\big(\Theta (Z - I_y)^T \, dX\big) = \mathrm{tr}\!\Big(\big((Z - I_y)\Theta^T\big)^T dX\Big)$$
> 立刻得到 $\nabla_X L = (Z - I_y)\Theta^T \in \mathbb{R}^{B \times n}$！这就是矩阵乘法算子 `MatMul` 的完整反向传播规则（VJP）。

#### 证明方法 C：向量化与克罗内克积法（Vectorization & Kronecker Product，对应 Slide 24 Approach #1）

按列堆叠算子 $\mathrm{vec}(\cdot)$ 满足恒等式 $\mathrm{vec}(ABC) = (C^T \otimes A)\,\mathrm{vec}(B)$。取 $A = X, B = \Theta, C = I_k$：

$$\mathrm{vec}(H) = \mathrm{vec}(X \Theta I_k) = (I_k \otimes X)\,\mathrm{vec}(\Theta)$$

因此 $\mathrm{vec}(H)$ 对 $\mathrm{vec}(\Theta)$ 的雅可比矩阵为 $J = I_k \otimes X \in \mathbb{R}^{(Bk) \times (nk)}$。由向量链式法则：

$$\begin{aligned}
\mathrm{vec}(\nabla_\Theta L) &= J^T \, \mathrm{vec}(\nabla_H L) \\
&= (I_k \otimes X)^T \, \mathrm{vec}(Z - I_y) \\
&= (I_k \otimes X^T) \, \mathrm{vec}(Z - I_y) \\
&= \mathrm{vec}\!\big(X^T (Z - I_y) I_k\big) = \mathrm{vec}\!\big(X^T (Z - I_y)\big)
\end{aligned}$$

还原矩阵形状，同样得到 $\nabla_\Theta L = X^T (Z - I_y)$。三种严格路径殊途同归，且当 $B = 1$ 时（$X = x^T \in \mathbb{R}^{1 \times n}$，$Z - I_y = (z - e_y)^T \in \mathbb{R}^{1 \times k}$），公式自然退化为 Slide 25 的单样本外积形式 $x (z - e_y)^T$。

### 4.3 批量平均因子 $\frac{1}{B}$ 与中心差分数值梯度检验

**1. 总损失 vs. 平均损失的归一化因子**：
务必注意上述 $X^T(Z - I_y)$ 是对批量**总损失** $\sum_{b=1}^B \ell_{\mathrm{ce}}$ 的梯度；而 Slide 19 & 22 定义的目标函数是**平均损失** $\bar{L}(\Theta) = \frac{1}{B}\sum_{b=1}^B \ell_{\mathrm{ce}}$，其梯度必须除以实际批量大小 $B$：

$$\nabla_\Theta \bar{L}(\Theta) = \frac{1}{B} X^T (Z - I_y)$$

若在代码中遗漏 $\frac{1}{B}$，等价于将学习率隐式放大了 $B$ 倍（如 $B=100$ 时学习率放大 $100\times$），极易引发梯度爆炸与震荡发散。

**2. 数值梯度检验（Numerical Gradient Check，Slide 24 Approach #2 的安全网）**：
无论用哪种方式推导出解析梯度，在编写自定义算子或 C++/CUDA 内核时，必须使用**中心有限差分（Centered Finite Difference）**在 `float64` 精度下做单元测试。由泰勒展开：

$$f(\Theta + \epsilon E_{r,c}) = f(\Theta) + \epsilon \frac{\partial f}{\partial \Theta_{r,c}} + \frac{\epsilon^2}{2}\frac{\partial^2 f}{\partial \Theta_{r,c}^2} + \frac{\epsilon^3}{6}\frac{\partial^3 f}{\partial \Theta_{r,c}^3} + O(\epsilon^4)$$

$$f(\Theta - \epsilon E_{r,c}) = f(\Theta) - \epsilon \frac{\partial f}{\partial \Theta_{r,c}} + \frac{\epsilon^2}{2}\frac{\partial^2 f}{\partial \Theta_{r,c}^2} - \frac{\epsilon^3}{6}\frac{\partial^3 f}{\partial \Theta_{r,c}^3} + O(\epsilon^4)$$

两式相减消去所有偶数阶误差项，得到截断误差为 $O(\epsilon^2)$（远优于前向差分 $O(\epsilon)$）的梯度估计：

$$\left(\nabla_\Theta^{\mathrm{num}} f(\Theta)\right)_{r,c} = \frac{f(\Theta + \epsilon E_{r,c}) - f(\Theta - \epsilon E_{r,c})}{2\epsilon} + O(\epsilon^2)$$

在 IEEE-754 `float64` 下（机器精度 $\varepsilon_{\mathrm{mach}} \approx 2.2 \times 10^{-16}$），为平衡截断误差 $O(\epsilon^2)$ 与相减舍入误差 $O(\varepsilon_{\mathrm{mach}} / \epsilon)$，理论最优步长为 $\epsilon^* \sim \varepsilon_{\mathrm{mach}}^{1/3} \approx 6 \times 10^{-6}$（工程中常取 $\epsilon = 10^{-5}$），解析梯度与数值梯度的相对误差应低于 $10^{-7}$。

---

## 五、梯度下降几何、条件数与小批量 SGD 系统权衡

### 5.1 梯度方向几何与学习率震荡的谱半径解析

![Slide 20：矩阵梯度的定义与二维参数空间中梯度垂直于等高线并指向局部最速上升方向的几何示意](/assets/images/lec02_s20.png)

![Slide 21：梯度下降迭代更新规则与三种学习率（α = 0.05、0.2、0.42）在椭圆等高线上的收敛轨迹对比](/assets/images/lec02_s21.png)

为什么 Slide 21 中 $\alpha = 0.05$ 平缓缓慢、$\alpha = 0.2$ 迅速收敛，而 $\alpha = 0.42$ 却在峡谷两侧剧烈“之字形”震荡？我们可以用局部二阶泰勒展开（二次型模型）给出精确的定量解释。

考虑极小值点 $\theta^*$ 附近的凸二次目标函数（设 Hessian 矩阵 $H \succ 0$ 具有特征值 $0 < \lambda_{\min} = \lambda_1 \le \dots \le \lambda_d = \lambda_{\max}$）：

$$f(\theta) = \frac{1}{2}(\theta - \theta^*)^T H (\theta - \theta^*), \qquad \nabla f(\theta) = H(\theta - \theta^*)$$

代入梯度下降迭代 $\theta^{(t+1)} = \theta^{(t)} - \alpha \nabla f(\theta^{(t)})$，在 $H$ 的正交特征基下记误差分量为 $\tilde{e}_i^{(t)}$，各特征方向完全解耦：

$$\tilde{e}_i^{(t+1)} = (1 - \alpha \lambda_i)\,\tilde{e}_i^{(t)} \implies \tilde{e}_i^{(t)} = (1 - \alpha \lambda_i)^t \,\tilde{e}_i^{(0)}$$

由此得出决定收敛形态的**三个临界区间**（以最大特征值 $\lambda_{\max}$ 即最陡峭峡谷方向为基准）：

| 学习率区间 | 最大特征方向衰减因子 $1 - \alpha \lambda_{\max}$ | 迭代轨迹行为 | 对应 Slide 21 情形 |
| :--- | :--- | :--- | :--- |
| $0 < \alpha \le \dfrac{1}{\lambda_{\max}}$ | $0 \le 1 - \alpha \lambda_{\max} < 1$ | **单调无震荡收敛**；若 $\alpha$ 过小，平坦方向（$\lambda_{\min}$）衰减因子 $1 - \alpha \lambda_{\min} \approx 1$，极度缓慢 | $\alpha = 0.05$（偏保守），$\alpha = 0.2$（接近最优） |
| $\dfrac{1}{\lambda_{\max}} < \alpha < \dfrac{2}{\lambda_{\max}}$ | $-1 < 1 - \alpha \lambda_{\max} < 0$ | **交错变号震荡收敛**（zig-zag）；每次跨过陡峭谷底，幅值缓慢衰减 | $\alpha = 0.42$（剧烈来回震荡） |
| $\alpha \ge \dfrac{2}{\lambda_{\max}}$ | $|1 - \alpha \lambda_{\max}| \ge 1$ | **发散爆炸**（Loss $\to \infty$） | 超过稳定边界 |

设条件数 $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$。可证明最优固定步长为 $\alpha^* = \frac{2}{\lambda_{\max} + \lambda_{\min}}$，此时最坏情况下的单步收敛因子为 $\frac{\kappa - 1}{\kappa + 1}$。当特征尺度差异巨大（$\kappa \gg 1$，等高线呈细长椭圆）时，纯梯度下降被迫受限于陡峭方向的稳定上界，导致在平坦方向寸步难行——这也是后续 Lecture 06 引入动量（Momentum）、Adam 与特征归一化的核心动机。

### 5.2 小批量随机梯度下降（Minibatch SGD）的统计与硬件权衡

令全数据集经验风险为 $J(\Theta) = \frac{1}{m}\sum_{i=1}^m \ell_i(\Theta)$，从 $\{1, \dots, m\}$ 中均匀采样大小为 $B$ 的小批量 $\mathcal{B}$，构造小批量梯度估计：

$$\hat{g}_B(\Theta) = \frac{1}{B} \sum_{i \in \mathcal{B}} \nabla_\Theta \ell_i(\Theta)$$

其统计性质为：
1. **无偏性（Unbiasedness）**：$\mathbb{E}[\hat{g}_B(\Theta)] = \nabla_\Theta J(\Theta)$。
2. **方差缩减（Variance Reduction）**：若单样本梯度协方差迹为 $\sigma^2 = \frac{1}{m}\sum_{i=1}^m \|\nabla \ell_i - \nabla J\|_F^2$，则有放回采样时方差按 $1/B$ 衰减，无放回分片采样（Epoch 遍历）时具有有限总体修正因子：

$$\mathrm{Var}\big(\hat{g}_B\big) = \frac{\sigma^2}{B} \quad (\text{有放回}), \qquad \mathrm{Var}\big(\hat{g}_B\big) = \frac{m - B}{m - 1} \cdot \frac{\sigma^2}{B} \quad (\text{无放回})$$

在实际深度学习系统中，批量大小 $B$ 的选择本质上是**统计效率（每 Epoch 更新次数 & 梯度噪声）**与**硬件吞吐（GEMM 算术强度 & SIMD/Warp 利用率）**的联合帕累托权衡：

| 优化策略 | 批量大小 $B$ | 每 Epoch 参数更新次数 | 梯度估计方差 | 硬件 GEMM 利用率 | 核心优缺点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **全批量 GD** | $B = m$ | $1$ 次 | $0$（精确梯度） | 极高（但显存可能放不下） | 步数太少，收敛所需总计算量（Epochs）极大 |
| **纯随机 SGD** | $B = 1$ | $m$ 次 | $\sigma^2$（极高噪声） | 极低（GEMV，Memory-Bound） | 硬件算力严重浪费，震荡剧烈难以稳定收敛 |
| **小批量 SGD** | $B \in [32, 256]$ | $\lceil m / B \rceil$ 次 | $\approx \sigma^2 / B$ | 高（BLAS-3 GEMM，Cache 复用） | **现代 DL 标准范式**：兼顾快速收敛与硬件高吞吐 |

---

## 六、HW0 工程落地：NumPy 与 C++ Softmax 回归核心实现剖析

在 HW0 中，你需要先后用 **NumPy** 和 **纯 C++（无 BLAS 库，裸 `float*` 指针）** 实现 Softmax 回归的单轮训练（`softmax_regression_epoch` 与 `softmax_regression_epoch_cpp`）。

### 6.1 NumPy 向量化实现参考框架

```python
import numpy as np

def softmax_regression_epoch(X: np.ndarray, y: np.ndarray, theta: np.ndarray,
                             lr: float = 0.1, batch: int = 100) -> None:
    """
    执行单轮 (one epoch) Softmax 回归小批量 SGD，原地更新 theta。
    X: (m, n) float32 输入矩阵
    y: (m,)   uint8/int 类别标签 (0..k-1)
    theta: (n, k) float32 参数矩阵（原地修改！）
    """
    m = X.shape[0]
    k = theta.shape[1]
    for start in range(0, m, batch):
        X_b = X[start : start + batch]              # (B_cur, n)
        y_b = y[start : start + batch]              # (B_cur,)
        B_cur = X_b.shape[0]                        # 关键：使用实际 batch 大小，兼容尾批！

        # 1. 前向 GEMM: H = X_b @ theta -> (B_cur, k)
        H = X_b @ theta

        # 2. 数值稳定行级 Softmax: Z = softmax(H) -> (B_cur, k)
        H_shifted = H - np.max(H, axis=1, keepdims=True)
        exp_H = np.exp(H_shifted)
        Z = exp_H / np.sum(exp_H, axis=1, keepdims=True)

        # 3. 构造 (Z - I_y): 原地减 1，避免额外分配 (B_cur, k) one-hot 矩阵！
        Z[np.arange(B_cur), y_b] -= 1.0

        # 4. 反向 GEMM 并原地更新参数: theta -= (lr / B_cur) * X_b^T @ (Z - I_y)
        grad = (X_b.T @ Z) / B_cur
        theta -= lr * grad
```

### 6.2 C++ 裸指针实现内存寻址要点（衔接 `softmax_regression_epoch_cpp`）

在 C++ 实现中，所有二维矩阵按行主序平铺为一维数组（`X[i * n + p]`、`theta[p * k + c]`、`Z[i * k + c]`）。单个小批量（长度 `B_cur`）的核心执行分为三步：

1. **前向矩阵乘 + 行内融合 Softmax**：对批次中第 `i` 个样本（$0 \le i < B_{\mathrm{cur}}$），先计算该行全部 $k$ 个 logits $h_c = \sum_{p=0}^{n-1} X[(s + i) \cdot n + p] \cdot \theta[p \cdot k + c]$；同步记录行最大值 `max_h`；再对该行计算 `exp(h_c - max_h)` 与行和 `sum_exp` 并归一化写入 `Z[i * k + c]`；最后将 `Z[i * k + y[s + i]] -= 1.0f`。
2. **梯度矩阵乘与原地更新**：计算 $\Delta \theta[p \cdot k + c] = \sum_{i=0}^{B_{\mathrm{cur}}-1} X[(s+i)\cdot n + p] \cdot Z[i \cdot k + c]$，并执行 $\theta[p \cdot k + c] \mathrel{-}= \frac{\text{lr}}{B_{\mathrm{cur}}} \Delta\theta[p \cdot k + c]$。
   - **Cache 友好循环次序提示**：在 C++ 裸三重循环计算 `X_b.T @ Z` 时，将内层循环放在类别维 `c`（即 `for i -> for p -> for c`），可使 `Z[i * k + c]` 与 `grad[p * k + c]` 均按步长 1 连续访存，便于编译器自动开启 SIMD 向量化，比 `for p -> for c -> for i` 快数倍！

<div class="callout" markdown="1">
**HW0 四大高频 Bug 排查清单**

1. **尾批（Tail Batch）归一化错误**：当样本总数 `m` 不能被 `batch` 整除时，最后一个小批量的真实大小 `B_cur = min(batch, m - start)` 小于 `batch`。若梯度仍除以固定的 `batch` 而非 `B_cur`，会导致尾批更新幅值偏小、无法通过严苛的数值测试。
2. **非原地更新参数**：HW0 接口要求**原地修改（in-place）**传入的 `theta` 数组（`theta -= ...`）。若写成 `theta = theta - ...`，仅重新绑定了函数局部变量，调用方持有的权重矩阵保持全零不变。
3. **遗漏 `keepdims=True` 导致静默广播错误**：`H - np.max(H, axis=1)` 在 `B == k` 的正方形批量上不会报维度错，而是错误地按**列**广播减法！必须始终显式写 `keepdims=True`。
4. **单精度与双精度混合问题**：MNIST 像素读入为 `uint8` 后必须转换为 `float32` 并除以 `255.0` 归一化到 $[0, 1]$；若保留 `[0, 255]` 原始尺度，logits 在几步内即迅速突破 FP32 指数上溢阈值 $88.72$。
</div>

---

## 七、深度推导与自测思考题

{% details 深度推导 1：证明 Softmax 回归的目标函数关于参数 $\Theta$ 是全局凸函数 %}
**题目**：证明单个样本的 Softmax 交叉熵损失 $\ell_{\mathrm{ce}}(h, y) = -h_y + \log \sum_{j=1}^k \exp(h_j)$ 关于 logit 向量 $h \in \mathbb{R}^k$ 是凸函数，并由此推出整个 Softmax 回归的平均损失 $J(\Theta) = \frac{1}{m}\sum_{i=1}^m \ell_{\mathrm{ce}}(\Theta^T x^{(i)}, y^{(i)})$ 关于参数矩阵 $\Theta \in \mathbb{R}^{n \times k}$ 是全局凸函数。

**完整解答**：

**第一步：求 $\ell_{\mathrm{ce}}(h, y)$ 对 $h$ 的 Hessian 矩阵**。
由正文已知一阶梯度为 $\frac{\partial \ell_{\mathrm{ce}}}{\partial h_i} = z_i - \mathbf{1}\{i=y\}$，其中 $z_i = \frac{\exp(h_i)}{\sum_r \exp(h_r)}$。再对 $h_j$ 求偏导：
- 当 $i = j$ 时：
  $$\frac{\partial^2 \ell_{\mathrm{ce}}}{\partial h_i^2} = \frac{\partial z_i}{\partial h_i} = \frac{\exp(h_i)\left(\sum_r \exp(h_r)\right) - \exp(h_i)^2}{\left(\sum_r \exp(h_r)\right)^2} = z_i - z_i^2$$
- 当 $i \neq j$ 时：
  $$\frac{\partial^2 \ell_{\mathrm{ce}}}{\partial h_i \partial h_j} = \frac{\partial z_i}{\partial h_j} = -\frac{\exp(h_i)\exp(h_j)}{\left(\sum_r \exp(h_r)\right)^2} = -z_i z_j$$

合并写为矩阵形式，即得 Hessian 矩阵：

$$\nabla_h^2 \ell_{\mathrm{ce}}(h, y) = \mathrm{diag}(z) - z z^T$$

**第二步：证明 $\mathrm{diag}(z) - z z^T \succeq 0$（半正定）**。
对任意向量 $v \in \mathbb{R}^k$，计算二次型：

$$v^T \big(\mathrm{diag}(z) - z z^T\big) v = \sum_{i=1}^k z_i v_i^2 - \left(\sum_{i=1}^k z_i v_i\right)^2$$

因为 $z_i > 0$ 且 $\sum_{i=1}^k z_i = 1$，可将 $z$ 视为离散概率分布，令随机变量 $V$ 以概率 $z_i$ 取值 $v_i$，则上式恰好是随机变量 $V$ 的**方差**：

$$v^T \big(\mathrm{diag}(z) - z z^T\big) v = \mathbb{E}_z[V^2] - \big(\mathbb{E}_z[V]\big)^2 = \mathrm{Var}_z(V) \ge 0$$

（亦可用柯西-施瓦茨不等式：$(\sum_i \sqrt{z_i} \cdot \sqrt{z_i} v_i)^2 \le (\sum_i z_i)(\sum_i z_i v_i^2) = \sum_i z_i v_i^2$ 直接证得。）

因此 $\nabla_h^2 \ell_{\mathrm{ce}} \succeq 0$，$\ell_{\mathrm{ce}}(h, y)$ 关于 $h$ 是凸函数。

**第三步：复合线性映射与非负加权保凸**。
- 映射 $\Theta \mapsto \Theta^T x^{(i)}$ 关于 $\Theta$ 是线性的；凸函数与仿射映射的复合仍是凸函数，故每个样本的损失 $\ell_{\mathrm{ce}}(\Theta^T x^{(i)}, y^{(i)})$ 关于 $\Theta$ 均为凸函数。
- 凸函数的非负线性组合仍是凸函数，故平均损失 $J(\Theta) = \frac{1}{m}\sum_{i=1}^m \ell_{\mathrm{ce}}(\Theta^T x^{(i)}, y^{(i)})$ 关于 $\Theta$ 是**全局凸函数**。

**推论**：Softmax 回归不存在坏的局部极小值（注意：由于平移不变性 $h \mapsto h + c\mathbf{1}$，若不加权重衰减正则化，最优解不唯一，但所有最优解目标值相同；加入 $L_2$ 正则化 $\frac{\lambda}{2}\|\Theta\|_F^2$ 后则变为**严格强凸**，拥有唯一全局最优解）。
{% enddetails %}

{% details 深度推导 2：MNIST Softmax 回归单步的 FLOPs、内存占用与算术强度定量核算 %}
**题目**：在 MNIST 数据集上（$n = 784,\; k = 10,\; m = 60{,}000$），采用 `float32` 精度与小批量大小 $B = 100$ 执行一轮（1 Epoch）Softmax 回归训练。
1. 计算单个 minibatch 步骤中前向 GEMM、Softmax/减一、反向 GEMM 与权重更新各自的精确 FLOPs 占比。
2. 计算整个 Epoch 的总浮点计算量，并解释为何在普通笔记本 CPU 上运行数个 Epoch 仅需数秒。

**完整解答**：

**1. 单个 Minibatch（$B = 100, n = 784, k = 10$）的 FLOPs 账本**：
- **前向 GEMM**（$H = X_b \Theta$，形状 $(100 \times 784) \cdot (784 \times 10)$）：
  $$2 B n k = 2 \times 100 \times 784 \times 10 = 1{,}568{,}000 \text{ FLOPs} \approx 1.57 \text{ MFLOPs}$$
- **数值稳定行级 Softmax 与 $Z - I_y$**（形状 $100 \times 10$）：
  每个元素约需减最大值、求 `exp`、累加求和、归一化除法（以及真实类减 1），总计约 $5 B k = 5 \times 100 \times 10 = 5{,}000 \text{ FLOPs}$。
- **反向 GEMM**（$G = X_b^T (Z - I_y)$，形状 $(784 \times 100) \cdot (100 \times 10)$）：
  $$2 n B k = 2 \times 784 \times 100 \times 10 = 1{,}568{,}000 \text{ FLOPs} \approx 1.57 \text{ MFLOPs}$$
- **梯度缩放与原地参数更新**（$\Theta \mathrel{-}= (\alpha / B) G$，形状 $784 \times 10$）：
  $$2 n k = 2 \times 784 \times 10 = 15{,}680 \text{ FLOPs}$$

**关键结论**：前向与反向两次 GEMM 合计占单步总计算量的 **99.3%**（$3.136 \text{ MFLOPs} / 3.157 \text{ MFLOPs}$），Softmax 与参数更新仅占 **0.7%**！这就是深度学习系统优化始终把 GEMM 置于绝对核心的原因。

**2. 单 Epoch 总计算量与硬件吞吐估算**：
- 每 Epoch 包含 $m / B = 60{,}000 / 100 = 600$ 个 minibatch。
- 单 Epoch 总计算量 $= 600 \times 3.157 \text{ MFLOPs} \approx 1.89 \text{ GFLOPs}$。
- 权重矩阵 $\Theta$ 的总大小仅为 $784 \times 10 \times 4\text{ B} \approx 31.4 \text{ KB}$，**完全常驻现代 CPU 的 L1/L2 Cache 中**；单批数据 $X_b$ 为 $100 \times 784 \times 4\text{ B} \approx 313.6 \text{ KB}$，同样轻松装入 L2 Cache。
- 现代笔记本 CPU 调用 OpenBLAS/Accelerate 的 AVX2/NEON GEMM 可轻松达到 $50 \sim 200 \text{ GFLOP/s}$ 有效吞吐，因此 1 个 Epoch 仅需约 $10 \sim 40\text{ ms}$，10 个 Epoch 在 1 秒内即可收敛到 $< 8\%$ 错误率（Slide 26 实测结论）。
{% enddetails %}

{% details 自测思考题 3：为线性假设函数引入显式偏置项 $b \in \mathbb{R}^k$ 的批量梯度推导 %}
**题目**：Slide 15 中的线性假设函数 $h_\Theta(x) = \Theta^T x$ 省略了偏置项（bias）。在现代深度学习框架的 `Linear` 层中，通常显式写成批量形式：
$$H = X\Theta + \mathbf{1}_B b^T \in \mathbb{R}^{B \times k}$$
其中 $\mathbf{1}_B \in \mathbb{R}^{B \times 1}$ 为全 $1$ 列向量，$b \in \mathbb{R}^k$ 为列向量偏置。
1. 请用矩阵微分（Trace 内积）方法严格推导批量平均交叉熵损失 $\bar{L}(\Theta, b)$ 对偏置 $b$ 的梯度 $\nabla_b \bar{L} \in \mathbb{R}^k$。
2. 证明：引入显式偏置 $b$ 在数学上等价于在 $X$ 右侧拼接一列全 $1$ 向量 $\tilde{X} = [X, \mathbf{1}_B] \in \mathbb{R}^{B \times (n+1)}$ 并将权重扩展为 $\tilde{\Theta} = \begin{bmatrix} \Theta \\ b^T \end{bmatrix} \in \mathbb{R}^{(n+1) \times k}$；但在**工程实现**（如 Weight Decay 正则化与显存拷贝）上，二者为何不等价？

**完整解答**：

**1. 矩阵微分推导 $\nabla_b \bar{L}$**：
已知 $\nabla_H \bar{L} = \frac{1}{B}(Z - I_y) \in \mathbb{R}^{B \times k}$。固定 $\Theta$，仅对 $b$ 取微分得 $dH = \mathbf{1}_B (db)^T$。代入一阶微分迹表达：

$$\begin{aligned}
d\bar{L} &= \mathrm{tr}\!\Big( (\nabla_H \bar{L})^T \, dH \Big) \\
&= \mathrm{tr}\!\Big( \frac{1}{B}(Z - I_y)^T \, \mathbf{1}_B (db)^T \Big) \\
&= \mathrm{tr}\!\Big( \Big(\frac{1}{B}(Z - I_y)^T \mathbf{1}_B\Big) \, (db)^T \Big) \\
&= \Big(\frac{1}{B}(Z - I_y)^T \mathbf{1}_B\Big)^T db
\end{aligned}$$

（最后一步使用了标量转置不变性 $\mathrm{tr}(u v^T) = v^T u = u^T v$）。由此直接读出偏置梯度：

$$\nabla_b \bar{L} = \frac{1}{B}(Z - I_y)^T \mathbf{1}_B = \frac{1}{B} \sum_{i=1}^B \big(z^{(i)} - e_{y^{(i)}}\big) \in \mathbb{R}^k$$

在 NumPy 中即一行沿样本维的均值归约：`grad_b = np.mean(Z - I_y, axis=0)`。

**2. 数学等价性与工程非等价性**：
- **数学等价**：$\tilde{X}\tilde{\Theta} = X\Theta + \mathbf{1}_B b^T$，且 $\nabla_{\tilde{\Theta}} \bar{L} = \frac{1}{B}\tilde{X}^T(Z - I_y) = \frac{1}{B}\begin{bmatrix} X^T (Z - I_y) \\ \mathbf{1}_B^T (Z - I_y) \end{bmatrix} = \begin{bmatrix} \nabla_\Theta \bar{L} \\ (\nabla_b \bar{L})^T \end{bmatrix}$，二者前向与梯度完全一致。
- **工程非等价（为何所有主流框架都单独存储 `weight` 与 `bias`）**：
  1. **零拷贝与内存对齐**：拼接全 $1$ 列会强制对整个输入特征张量 $X$ 做一次额外的 $O(Bn)$ 显存分配与拷贝，并破坏原本对齐的通道宽度（如 $n = 768 \to 769$ 会严重破坏 SIMD / Tensor Core 的 8/16 字节对齐！）。
  2. **正则化策略解耦**：现代训练中权重衰减（Weight Decay / $L_2$ 正则）**只应用于权重矩阵 $\Theta$，而不应用于偏置 $b$**（惩罚偏置会导致系统性预测偏移且无助于控制模型复杂度）。分离存储使得优化器可按参数组精细控制正则项。
{% enddetails %}
