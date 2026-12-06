在深度学习系统全栈中，Lecture 08 是从“**能跑通反向传播**（L04–L05）”迈向“**能稳定训练超深层现代网络**（ResNet / Transformer / LLM）”的关键分水岭。本精学版在完整保留第 8 讲全部 4 张核心幻灯片图示与讲义脉络的基础上，从**数值线性代数、硬件访存与 Needle 框架实现（衔接 L09 与 HW2）**三个维度，重点展开三大核心工程机制的完整推导：**（1）BatchNorm / LayerNorm / RMSNorm 的归约轴向与训练/推理统计量分离**；**（2）残差跳连（Residual Skip Connection）的梯度高速公路与 Pre-Norm / Post-Norm 对比**；**（3）Inverted Dropout 的期望保持、方差变化与方差偏移（Variance Shift）分析**。

---

## 一、系统全局定位：L08 解决的核心瓶颈

在前两讲中，我们已经建立了自动微分引擎（L04–L05）、初始化与优化器（L06）以及 `Module / Parameter` 分层抽象（L07）。但当网络深度从 2 层推进到 50 层甚至上百层时，纯靠初始化与优化器仍面临三大不可回避的系统瓶颈：

1. **深度尺度的指数漂移**：初始化方差哪怕偏离临界值（如 ReLU 的 $2/n$）一小步，前向激活与反向梯度就会在多层矩阵连乘后指数级爆炸或消失，且即使成功收敛，初始化留下的尺度差异也不会被 SGD 自动抹平。
2. **激活饱和与梯度阻断**：对于 Sigmoid 等饱和非线性，或深层非残差链路，雅可比矩阵连乘会导致浅层权重几乎接收不到有效梯度信号。
3. **过参数化与特征饱和**：大模型虽具备零训练误差的拟合能力，但早期主导特征一旦占满隐藏层容量（协同适应 / 特征饱和），网络便难以学习次优细粒度特征，从而损害泛化。

<div class="callout" markdown="1">
**本讲学习地图（衔接 HW2 Needle `nn` 实现）**
- **稳定激活与梯度尺度** $\longrightarrow$ `BatchNorm1d` / `LayerNorm1d` / `RMSNorm`（归一化层）+ `Residual`（残差跳连）
- **打破特征饱和与提升泛化** $\longrightarrow$ `weight_decay`（$\ell_2$ 正则化 vs AdamW 解耦衰减）+ `Dropout`（Inverted Dropout）
- **系统级交互认知** $\longrightarrow$ 归一化如何通过尺度不变性重塑有效学习率，以及 BatchNorm 从 ICS 到 Edge of Stability（$2/\eta$）的科学认知演进
</div>

---

## 二、初始化尺度持久化与饱和非线性：定量推导

### 2.1 为什么 50 层网络对初始化方差如此敏感？（Slide 5–6 展开）

考虑一个 $L = 50$ 层、每层宽度为 $n$、无偏置的深度 ReLU 全连接网络：

$$
z_i = \text{ReLU}(h_i), \qquad h_i = W_i z_{i-1}, \qquad (W_i)_{jk} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}\!\left(0, \frac{c}{n}\right)
$$

根据 Kaiming 初始化的方差递推推导（假设各层输入与权重独立，且前激活 $h_i$ 关于 $0$ 对称，因此 ReLU 截断掉一半能量，使 $\mathbb{E}[z_i^2] = \frac{1}{2}\mathbb{E}[h_i^2]$）：

$$
\operatorname{Var}(h_i) = n \cdot \operatorname{Var}(W_i) \cdot \mathbb{E}[z_{i-1}^2] = n \cdot \frac{c}{n} \cdot \frac{1}{2}\operatorname{Var}(h_{i-1}) = \left(\frac{c}{2}\right)\operatorname{Var}(h_{i-1})
$$

逐层递推至第 $L$ 层：

$$
\operatorname{Var}(h_L) = \left(\frac{c}{2}\right)^L \operatorname{Var}(h_0), \qquad \|h_L\|_2 \approx \left(\sqrt{\frac{c}{2}}\right)^L \|h_0\|_2
$$

将 Slide 5 中的三种取值代入 $L = 50$，即可精确解释图中的数值现象：

| 初始化方差 $\sigma^2 = c/n$ | 单层方差增益 $c/2$ | 第 50 层方差倍数 $(c/2)^{50}$ | 第 50 层范数倍数 $(\sqrt{c/2})^{50}$ | Vanilla SGD 训练结局 |
| :--- | :---: | :---: | :---: | :--- |
| $\sigma^2 = 3/n$（绿色） | $1.5$ | $1.5^{50} \approx 6.38 \times 10^8$ | $\approx 2.53 \times 10^4$ | 前向/梯度指数爆炸 $\implies$ `NaN` |
| $\sigma^2 = 2/n$（橙色） | $1.0$ | $1.0^{50} = 1.0$ | $= 1.0$ | 激活与梯度范数跨层平稳 $\implies$ 正常收敛 |
| $\sigma^2 = 1/n$（蓝色） | $0.5$ | $0.5^{50} \approx 8.88 \times 10^{-16}$ | $\approx 2.98 \times 10^{-8}$ | 梯度塌缩至 $10^{-8}$ $\implies$ 毫无进展 |

![Lecture 8 Slide 5：在 50 层 ReLU 网络中，不同初始化方差（1/n、2/n、3/n）导致的各层激活范数与梯度范数对比](/assets/images/lec08_s05.png)

**为何即便收敛后尺度依然“持久化”（Slide 6）？**
对于 ReLU 等正齐次函数（$\text{ReLU}(\alpha x) = \alpha\,\text{ReLU}(x),\; \forall \alpha > 0$），设网络在 MNIST 上只需微小的权重扰动 $\Delta W_i$ 即可达到 5% 误差（过参数化神经网络在 NTK / 懒惰训练附近仅需极小的相对权重位移 $\|\Delta W_i\|_F / \|W_i^{(0)}\|_F \ll 1$）。因此，训练结束时的权重方差 $\operatorname{Var}(W_i^{(T)}) \approx \operatorname{Var}(W_i^{(0)}) + \operatorname{Var}(\Delta W_i)$ 几乎完全保留了初始化时的 $1.7/n$、$2.0/n$、$2.3/n$ 三个台阶。

### 2.2 饱和非线性（Logistic Sigmoid）的梯度衰减上限（Slide 9）

对于 Logistic Sigmoid $\sigma(x) = \frac{1}{1+e^{-x}}$，其导数为 $\sigma'(x) = \sigma(x)(1-\sigma(x))$：
- 由均值不等式 $\sigma(x)(1-\sigma(x)) \le \left(\frac{\sigma(x) + 1 - \sigma(x)}{2}\right)^2 = \frac{1}{4}$，在 $x = 0$ 处达到全局最大值 **$0.25$**；
- 当进入饱和区 $|x| > 4$ 时，$\sigma'(4) \approx 0.0177$，$\sigma'(8) \approx 0.000335$；
- 即便每层都恰好落在响应区中心 $x = 0$，经过 $L$ 层连乘后，Sigmoid 导数本身也会引入高达 $0.25^L = 4^{-L}$ 的衰减因子（$L = 20$ 时即衰减至 $10^{-12}$）。

这直接引出了本讲的第一个架构解法：**在网络内部显式插入归一化层，把每一层激活值的一阶与二阶统计量强行锁定在可控区间内。**

---

## 三、深度剖析 I：BatchNorm vs LayerNorm vs RMSNorm 与训练/推理统计量分离

### 3.1 矩阵与高维张量的归约轴向（Axes）全景

在 2D 全连接层的批处理矩阵 $\hat{Z} \in \mathbb{R}^{N \times C}$（$N$ 为批量大小 Batch Size，$C$ 为特征维度 Channels/Hidden Dim）上，LayerNorm 与 BatchNorm 呈现出完全正交的归约方向：

![Lecture 8 Slide 8：批处理激活矩阵上的 Layer Normalization（按行归一化）与 Batch Normalization（按列归一化）方向示意图](/assets/images/lec08_s08.png)

![Lecture 8 Slide 12：Batch Normalization 的矩阵前向形式与按行（LayerNorm）vs 按列（BatchNorm）归一化对比](/assets/images/lec08_s12.png)

将这一矩阵直觉推广到深度学习系统的三大真实张量布局——**MLP 2D `(N, C)`**、**Transformer 3D `(N, L, D)`**、**CNN 4D `(N, C, H, W)`**——各种归一化算子的差异本质上**仅仅在于求均值/方差时沿哪些轴（Axes）做归约（Reduction）**：

```text
张量布局对比：归约维度 [●] 表示共同计算统计量的元素集合

1. 2D MLP 张量 (N, C)                 2. 3D Transformer 张量 (N, L, D)
      C (特征维)                            D (隐藏维 d_model)
   +-------------+                       +---------------------+
 N | ● ● ● ● ● ● | <- LayerNorm /       /|                     |
   |             |    RMSNorm (沿 C)   L |  单样本单个 Token    |
   |   ●         |                     | |  ● ● ● ● ● ● ● ● ●  | <- LayerNorm / RMSNorm
   |   ●  <- BatchNorm (沿 N)          N |  (每个 (n,l) 独立    |    仅沿最后一维 D 归约
   |   ●         |                       |   在 D 维上归一化)   |    完全不依赖 N 与序列长 L!
   +-------------+                       +---------------------+

3. 4D CNN 特征图 (N, C, H, W)
   - BatchNorm2d  : 沿 (N, H, W) 归约  -> 每个通道 c 独立统计 (形状 C)
   - LayerNorm    : 沿 (C, H, W) 归约  -> 每个样本 n 独立统计 (形状 N)
   - InstanceNorm : 沿 (H, W)    归约  -> 每个 (n, c) 独立统计 (形状 N×C)
   - GroupNorm(G) : 沿 (C/G,H,W) 归约  -> 每个 (n, g) 独立统计 (形状 N×G，与 Batch Size 无关)
```

### 3.2 BatchNorm、LayerNorm 与 RMSNorm 精确数学公式对比

设输入激活为 $x$，可学习仿射缩放参数为 $\gamma$（初始化为 $1$）、平移参数为 $\beta$（初始化为 $0$），数值稳定常数为 $\epsilon$（通常取 $10^{-5}$ 或 $10^{-6}$）：

#### 1. Batch Normalization（BatchNorm1d，输入 $X \in \mathbb{R}^{N \times C}$）

沿批量轴 $N$ 对每个特征通道 $j \in \{1,\dots,C\}$ 计算统计量：

$$
\mu_{B, j} = \frac{1}{N}\sum_{i=1}^{N} X_{i,j}, \qquad \sigma_{B, j}^2 = \frac{1}{N}\sum_{i=1}^{N}\left(X_{i,j} - \mu_{B, j}\right)^2
$$

$$
\hat{X}_{i,j} = \frac{X_{i,j} - \mu_{B, j}}{\sqrt{\sigma_{B, j}^2 + \epsilon}}, \qquad Y_{i,j} = \gamma_j \hat{X}_{i,j} + \beta_j
$$

#### 2. Layer Normalization（LayerNorm，输入 $X \in \mathbb{R}^{\dots \times D}$）

沿特征轴 $D$ 对每个样本（或每个 Token 向量 $x \in \mathbb{R}^D$）独立计算统计量：

$$
\mu = \frac{1}{D}\sum_{j=1}^{D} x_j, \qquad \sigma^2 = \frac{1}{D}\sum_{j=1}^{D}(x_j - \mu)^2
$$

$$
y_j = \gamma_j \cdot \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_j
$$

#### 3. Root Mean Square Normalization（RMSNorm，Zhang & Sennrich 2019；LLaMA / Qwen / DeepSeek 标配）

研究发现 LayerNorm 的核心收益来自**重缩放不变性（re-scaling invariance）**而非**重中心化不变性（re-centering invariance，即减去均值 $\mu$）**。RMSNorm 直接舍弃均值中心化与偏置项 $\beta$，仅用均方根（Root Mean Square）做缩放：

$$
\operatorname{RMS}(x) = \sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \epsilon}, \qquad y_j = \gamma_j \cdot \frac{x_j}{\operatorname{RMS}(x)}
$$

从**硬件系统与 GPU Kernel 访存**视角看，RMSNorm 成为现代 LLM 绝对主流的原因极其硬核：
- **减少归约同步与 HBM 访存**：传统两遍（two-pass）LayerNorm 需先读一遍 $x$ 算 $\mu$，再读一遍算 $\sigma^2$（即使使用 Welford 单遍融合核，仍需维护均值与中心化平方和两个归约状态并广播减法）；RMSNorm 只需计算单个标量平方和 $\sum x_j^2$，少一次归约变量、少一半参数存储（去掉 $\beta$），在大词表/长序列 Transformer 的 Memory-Bound 归一化算子中可带来 **7%–40% 的归一化核函数加速**。
- **反向传播更简短**：梯度公式中不再包含均值偏导项，算子融合（Kernel Fusion）寄存器压力更小。

#### 全维度横向对比总表

| 特性维度 | BatchNorm | LayerNorm | RMSNorm |
| :--- | :--- | :--- | :--- |
| **归约轴向（2D / 3D / 4D）** | `N` / `(N, L)` / `(N, H, W)` | `C` / `D` / `(C, H, W)` | `C` / `D` |
| **统计量依赖 Batch Size？** | **是**（小 Batch 噪声极大） | **否**（单样本/单 Token 独立） | **否**（单样本/单 Token 独立） |
| **训练与推理行为一致？** | **不一致**（需维护 Running Stats） | **完全一致** | **完全一致** |
| **可学习参数** | $\gamma, \beta \in \mathbb{R}^C$ | $\gamma, \beta \in \mathbb{R}^D$ | 仅 $\gamma \in \mathbb{R}^D$（无 $\beta$） |
| **保留样本间绝对范数？** | 保留同一 Batch 内相对幅值差异 | 抹除单样本范数（对纯 FCN 偏弱） | 抹除单样本范数（方向投影至半径 $\sqrt{D}$ 超球面） |
| **变长序列 / 自回归解码适配** | 极差（不同时间步统计量漂移且受 Padding 污染） | 极佳 | 极佳且算子开销最低 |
| **典型主力架构** | CNN（ResNet / ConvNet） | BERT / GPT-2 / ViT | LLaMA / Mistral / Qwen / DeepSeek |

---

### 3.3 BatchNorm 的训练/推理统计量分离（Running-Stats Split）与算子融合

这是工程实现（以及 HW2 Needle `BatchNorm1d`）中最容易踩坑的部分。由于 BatchNorm 在训练时依赖当前批次，必须将 `train()` 与 `eval()` 模式彻底解耦：

#### 1. 训练模式（`training = True`）的两步操作

1. **使用当前小批量统计量做前向归一化**（注意：为了与反向传播链式法则自洽，归一化分母使用的是**有偏样本方差** $\sigma_B^2 = \frac{1}{N}\sum_{i=1}^N (x_i - \mu_B)^2$）：
   $$
   \hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta
   $$
2. **脱离计算图更新滑动平均统计量（EMA，Exponential Moving Average）**：
   设动量系数为 $m_{\text{ema}}$（在 PyTorch 与 Needle 中默认 `momentum = 0.1` 表示**新观测值的权重**，切勿与 SGD 的 `momentum = 0.9` 混淆！）：
   $$
   \hat{\mu}_{\text{run}} \leftarrow (1 - m_{\text{ema}})\,\hat{\mu}_{\text{run}} + m_{\text{ema}}\,\mu_B
   $$
   $$
   \hat{\sigma}_{\text{run}}^2 \leftarrow (1 - m_{\text{ema}})\,\hat{\sigma}_{\text{run}}^2 + m_{\text{ema}}\,\underbrace{\left(\frac{N}{N - 1}\sigma_B^2\right)}_{\text{Bessel 无偏估计（PyTorch 标准）}}
   $$
   *(注：CMU HW2 Needle 单元测试中 `running_var` 往往直接使用有偏 $\sigma_B^2$ 更新以简化自动测试对齐，具体实现时需核对题目 docstring；但在 PyTorch 生产实现中，更新 `running_var` 使用无偏估计 $\frac{N}{N-1}\sigma_B^2$，前向归一化使用有偏 $\sigma_B^2$。)*

#### 2. 推理模式（`training = False`）：冻结统计量与 Conv+BN 算子折叠

推理时不再计算当前输入的均值与方差，也不更新滑动统计量，直接使用训练期冻结的 $\hat{\mu}_{\text{run}}$ 与 $\hat{\sigma}_{\text{run}}^2$：

$$
y_j = \gamma_j \cdot \frac{x_j - \hat{\mu}_{\text{run}, j}}{\sqrt{\hat{\sigma}_{\text{run}, j}^2 + \epsilon}} + \beta_j
$$

**关键推理系统优化：Linear / Conv + BatchNorm Folding（零开销折叠）**
注意到推理时的 BatchNorm 对每个通道只是一个固定的**逐元素仿射变换**！如果其紧跟在线性层或卷积层 $x = W u + b$ 之后，则：

$$
y = \frac{\gamma}{\sqrt{\hat{\sigma}_{\text{run}}^2 + \epsilon}}\,(W u + b - \hat{\mu}_{\text{run}}) + \beta = W_{\text{fold}}\,u + b_{\text{fold}}
$$

其中折叠后的等价权重与偏置在部署导出（如 ONNX / TensorRT / TVM）时即可离线预计算：

$$
W_{\text{fold}} = \operatorname{diag}\!\left(\frac{\gamma}{\sqrt{\hat{\sigma}_{\text{run}}^2 + \epsilon}}\right) W, \qquad b_{\text{fold}} = \frac{\gamma}{\sqrt{\hat{\sigma}_{\text{run}}^2 + \epsilon}}\odot (b - \hat{\mu}_{\text{run}}) + \beta
$$

这意味着在推理引擎中，**BatchNorm 层可以被彻底消除，实现 0 FLOPs、0 额外显存读写的完全免费推理！**（而 LayerNorm / RMSNorm 依赖动态计算的每个 Token 统计量，无法折叠进线性权重。）

#### 3. 尺度不变性与梯度缩放推导（归一化与 Weight Decay 的隐秘交互）

设归一化算子 $\operatorname{Norm}(\cdot)$ 作用于线性层输出 $h = W x$。将权重矩阵整体缩放任意正标量 $c > 0$（即 $W' = c W$），则均值扩大 $c$ 倍、标准差扩大 $c$ 倍（忽略极小量 $\epsilon$）：

$$
\operatorname{Norm}(c W x) = \frac{c W x - c \mu}{c \sigma} = \operatorname{Norm}(W x)
$$

对该恒等式两边关于 $W$ 求梯度（链式法则），令 $g(W) = \mathcal{L}(\operatorname{Norm}(Wx))$，有 $g(cW) = g(W)$，两边对 $W$ 求导得 $c \nabla g(cW) = \nabla g(W)$，即：

$$
\nabla_{cW}\,\mathcal{L} = \frac{1}{c}\,\nabla_W\,\mathcal{L}
$$

这一简洁公式揭示了深度学习中最重要的交互机制之一：
- **梯度自动反比于权重范数**：权重范数 $\|W\|$ 越大，梯度反而越小，从而天然抑制权重爆炸。
- **Weight Decay 在带 BN/LN 网络中的真实作用**：由于函数本身对权重尺度 $c$ 不变，Weight Decay 缩小 $\|W\|$ 并不会“降低函数复杂度”，而是直接**增大了有效学习率（Effective Learning Rate）** $\eta_{\text{eff}} \propto \frac{\eta}{\|W\|^2}$！当训练中施加适当 Weight Decay 抑制 $\|W\|$ 无限漂移增长时，实际是在防止有效学习率随训练后期不断衰减到零。

#### 4. Needle 风格工程参考实现（含内存泄漏避坑标注）

```python
class BatchNorm1d(Module):
    def __init__(self, dim, eps=1e-5, momentum=0.1, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        # 可学习仿射参数：gamma 初始化为 1，beta 初始化为 0
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        # 非参数状态缓冲区（不可求导，不加入 optimizer.params）
        self.running_mean = init.zeros(dim, device=device, dtype=dtype)
        self.running_var = init.ones(dim, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, features = x.shape  # x: (N, C)
        w = self.weight.reshape((1, features)).broadcast_to(x.shape)
        b = self.bias.reshape((1, features)).broadcast_to(x.shape)

        if self.training:
            # 1. 沿 batch 轴 (axis=0) 计算均值与有偏方差，形状 (C,)
            mean = (x.sum(axes=(0,)) / batch_size)
            mean_bc = mean.reshape((1, features)).broadcast_to(x.shape)
            diff = x - mean_bc
            var = ((diff ** 2).sum(axes=(0,)) / batch_size)
            var_bc = var.reshape((1, features)).broadcast_to(x.shape)

            # 2. 关键避坑：必须使用 .data 脱离计算图更新滑动统计量！
            #    否则每个 step 的计算图都会被 running_mean 永久引用导致 OOM！
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.data
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var.data

            x_hat = diff / ((var_bc + self.eps) ** 0.5)
        else:
            # 推理模式：冻结使用 running_mean 与 running_var，无跨样本依赖
            rm_bc = self.running_mean.reshape((1, features)).broadcast_to(x.shape)
            rv_bc = self.running_var.reshape((1, features)).broadcast_to(x.shape)
            x_hat = (x - rm_bc) / ((rv_bc + self.eps) ** 0.5)

        return w * x_hat + b


class LayerNorm1d(Module):
    def __init__(self, dim, eps=1e-5, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        # 沿最后一维特征轴 (axis=1) 计算，每个样本独立，train/eval 行为完全一致
        batch_size, features = x.shape
        mean = (x.sum(axes=(1,)) / features).reshape((batch_size, 1)).broadcast_to(x.shape)
        diff = x - mean
        var = ((diff ** 2).sum(axes=(1,)) / features).reshape((batch_size, 1)).broadcast_to(x.shape)
        x_hat = diff / ((var + self.eps) ** 0.5)
        w = self.weight.reshape((1, features)).broadcast_to(x.shape)
        b = self.bias.reshape((1, features)).broadcast_to(x.shape)
        return w * x_hat + b


class RMSNorm(Module):
    def __init__(self, dim, eps=1e-6, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))  # 无 bias

    def forward(self, x: Tensor) -> Tensor:
        batch_size, features = x.shape
        # 省去均值计算与减法，单遍平方归约
        ms = ((x ** 2).sum(axes=(1,)) / features).reshape((batch_size, 1)).broadcast_to(x.shape)
        x_hat = x / ((ms + self.eps) ** 0.5)
        w = self.weight.reshape((1, features)).broadcast_to(x.shape)
        return w * x_hat
```

---

## 四、深度剖析 II：残差跳连（Residual Skip Connection）的梯度流数学推导

正如 Slide 31 所预告，归一化层常常与**残差连接（Residual Connection，He et al., 2016）**强强联合。理解残差连接如何从根本上改写深度网络的反向传播动力学，是设计 100+ 层 CNN 与 Transformer 的核心内功。

### 4.1 链式连乘灾难 vs 恒等映射梯度高速公路

对比普通直连深层网络与残差网络的层间递推关系：

- **普通直连网络**：$z_{k+1} = \mathcal{F}_k(z_k, W_k)$。从第 $L$ 层反传到第 $\ell$ 层的梯度由 $(L - \ell)$ 个雅可比矩阵**连乘**决定：
  $$
  \frac{\partial \mathcal{L}}{\partial z_\ell} = \frac{\partial \mathcal{L}}{\partial z_L} \prod_{k=\ell}^{L-1} \frac{\partial \mathcal{F}_k(z_k, W_k)}{\partial z_k}
  $$
  只要这些雅可比矩阵的平均最大奇异值略小于 $1$ 或略大于 $1$，乘积便随深度 $L - \ell$ 呈指数级消失或爆炸。

- **残差网络（Identity Skip Connection）**：
  $$
  z_{k+1} = z_k + \mathcal{F}_k(z_k, W_k)
  $$
  将前向递推从 $\ell$ 展开到任意更深层 $L$，得到**加法累积形式**：
  $$
  z_L = z_\ell + \sum_{k=\ell}^{L-1} \mathcal{F}_k(z_k, W_k)
  $$
  对 $z_\ell$ 应用多元链式法则求梯度：
  $$
  \frac{\partial \mathcal{L}}{\partial z_\ell} = \frac{\partial \mathcal{L}}{\partial z_L}\cdot\frac{\partial z_L}{\partial z_\ell} = \underbrace{\frac{\partial \mathcal{L}}{\partial z_L}}_{\text{恒等直通项（Identity Highway）}} + \frac{\partial \mathcal{L}}{\partial z_L}\cdot\frac{\partial}{\partial z_\ell}\sum_{k=\ell}^{L-1}\mathcal{F}_k(z_k, W_k)
  $$

这一公式的工程威力体现在三点：
1. **无衰减梯度直通**：无论网络多深（哪怕 $L = 1000$），顶层损失梯度 $\frac{\partial \mathcal{L}}{\partial z_L}$ 都可以通过加法中的恒等项 $I$ **原封不动地直达任意浅层 $z_\ell$**。即使所有残差分支权重初始化接近于 $0$（$\frac{\partial \mathcal{F}_k}{\partial z_k} \approx 0$），浅层梯度依然完全不会消失！
2. **展开为 $2^{L-\ell}$ 条多路径集成**：逐层展开乘积 $\prod_{k=\ell}^{L-1}\left(I + J_k\right) = I + \sum_k J_k + \sum_{j<k} J_k J_j + \dots$ 可知，残差网络在反向传播时等价于同时沿着长度从 $0$ 到 $L-\ell$ 的指数级数量短路径传输梯度，有效深度显著低于名义深度。
3. **前向方差从指数增长降为线性增长**：假设各残差分支近似独立且与主干不相关，每经过一层，方差按**加法**累积 $\operatorname{Var}(z_{k+1}) = \operatorname{Var}(z_k) + \operatorname{Var}(\mathcal{F}_k(z_k))$。若每层分支方差为 $1$，经过 $L$ 层后方差为 $O(L)$ 而非 $O(2^L)$；更进一步，在 GPT-2 / LLaMA 等现代大模型中，将每个残差分支末尾投影权重按 $\frac{1}{\sqrt{2L}}$ 缩放，可使所有 $L$ 层累加后的总方差严格保持为 $O(1)$！

### 4.2 归一化与残差连接的耦合：Post-Norm vs Pre-Norm

归一化层究竟应该放在残差加法**外面**还是**里面**？这直接决定了深层 Transformer 能否在不精细调参的情况下稳定收敛：

```text
   Post-Norm (原始 Transformer 2017)               Pre-Norm (GPT-2 / LLaMA / 现代 LLM 标配)

           x_l                                             x_l
            |                                               |
            +-----------------+                             +------------------+
            |                 |                             |                  |
            |          [ Sublayer(x_l) ]                    |         [ LayerNorm/RMSNorm ]
            |                 |                             |                  |
            +-------(+)-------+                             |           [ Sublayer(·) ]
                     |                                      |                  |
           [ LayerNorm(·) ]  <-- 阻断恒等主干！             +--------(+)-------+  <-- 梯度直通无阻！
                     |                                                |
                  x_{l+1}                                          x_{l+1}

   反向传播经过 L 层 Post-Norm：                   反向传播经过 L 层 Pre-Norm：
   dL/dx_l = dL/dx_L · ∏_k J_{LN_k} (I + J_{F_k})  dL/dx_l = dL/dx_L · (I + ∑_k dF_k(LN(x_k))/dx_l)
   每次加法后都被 J_{LN} 乘以 1/σ_k 衰减！          主干始终是纯净的恒等矩阵 I，仅在末尾加一层 Final Norm！
```

- **Post-Norm 的陷阱**：每一次残差汇聚后都强行经过 LayerNorm，由于第 $k$ 层残差相加使方差放大，LayerNorm 的雅可比矩阵会引入缩放因子 $O(1/\sqrt{1+\alpha})$，在深层连乘后使浅层梯度与深层梯度量级严重失衡，**极度依赖 Learning Rate Warmup**，否则训练初期即发散。
- **Pre-Norm 的优势**：将归一化移至残差分支内部，主干路径从输入 Embedding 直通最终 Loss 没有任何非线性或归一化阻断，梯度流极其平滑，即使省去 Warmup 也能稳定训练超深层模型（缺点是极深层分支表示能力略有“范数膨胀”趋势，通常在输出头前补一层 Final RMSNorm 收口）。

---

## 五、深度剖析 III：特征演化、Weight Decay 解耦与 Inverted Dropout 方差分析

### 5.1 分布式表征与双向分辨率梯度（Slides 16–20）

结合 Slide 16–20 的特征网络演化图，我们可以用以下信息流框架理解神经网络内部为何会发生“竞争”与“饱和”：

```text
高输入分辨率 (像素/局部纹理)  ======>  中层共享子特征  ======>  低输入分辨率 (语义抽象)
   [Inputs]  --->  (Layer 1)  --->  (Layer 2..k)  --->  (Layer L)  --->  [Logits / Loss]
低误差分辨率 (梯度已被多层混合) <=====  中层梯度分流   <======  高误差分辨率 (单类别强监督)
```

1. **早期贪婪拟合**：靠近输出层的神经元收到高分辨率类别误差信号，会率先抢占若干初始路径把简单类别（如 Cat、Dog、Car、Rug）粗略分开。
2. **特征竞争与饱和**：一旦这些初始路径使训练损失大幅下降，梯度幅值迅速变小；处于饱和状态的旧特征占据了大部分神经元容量，网络缺乏动力去开辟新的精细路径来区分困难边界样本。
3. **显式正则化的真正系统作用**：无论 Weight Decay 还是 Dropout，在特征演化视角下都是在**人为打破特征饱和**——前者通过持续衰减让冗余弱特征自动退出，后者通过随机断路强迫网络建立多条冗余替代通路。

### 5.2 $\ell_2$ 正则化 vs AdamW 解耦权重衰减（Slides 22, 25 拓展）

在 Vanilla SGD 中，向损失函数添加 $\frac{\lambda}{2}\|W\|_2^2$ 惩罚项与直接按比例衰减权重完全等价：

$$
W_{t+1} = (1 - \alpha\lambda) W_t - \alpha \nabla_W \ell(W_t)
$$

但在现代自适应优化器 **Adam** 中，两者**不再等价**！
- **$\ell_2$ 正则化（传统 Adam）**：把 $\lambda W_t$ 混入梯度 $g_t = \nabla_W \ell + \lambda W_t$，随后被自适应二阶矩 $\sqrt{\hat{v}_t}$ 除掉：
  $$
  W_{t+1} = W_t - \alpha \frac{\hat{m}_t(\nabla\ell + \lambda W_t)}{\sqrt{\hat{v}_t} + \epsilon}
  $$
  结果：梯度历史幅值大的权重反而受到**更弱**的权重衰减，完全违背正则化初衷。
- **解耦权重衰减（AdamW，Loshchilov & Hutter 2019）**：将权重收缩从自适应梯度归一化中剥离：
  $$
  W_{t+1} = (1 - \alpha\lambda) W_t - \alpha \frac{\hat{m}_t(\nabla\ell)}{\sqrt{\hat{v}_t} + \epsilon}
  $$
  这也是现代大模型（LLM）训练几乎清一色采用 **AdamW**（且不对 LayerNorm/RMSNorm 的 $\gamma$ 和所有 `bias` 施加 Weight Decay）的根本数学原因。

### 5.3 Inverted Dropout：期望严格保持 vs 方差放大效应（Slide 26–29 展开）

设某一层激活向量为 $\hat{z} \in \mathbb{R}^d$，丢弃概率为 $p \in [0, 1)$，保留概率为 $q = 1 - p$。引入相互独立的伯努利掩码随机变量 $m_j \stackrel{\text{i.i.d.}}{\sim} \operatorname{Bernoulli}(1 - p)$，即 $\mathbb{P}(m_j = 1) = 1 - p$，$\mathbb{P}(m_j = 0) = p$。

#### 1. 原始 Dropout vs Inverted Dropout

| 实现方案 | 训练阶段（`training = True`） | 推理阶段（`training = False`） | 工程缺点 / 优势 |
| :--- | :--- | :--- | :--- |
| **原始 Dropout** | $z_j = m_j \hat{z}_j$ | $z_j = (1 - p)\hat{z}_j$ | 推理代码必须保留 Dropout 层并知道训练时的 $p$，且多出一次乘标量访存 |
| **Inverted Dropout**（现代标准） | $z_j = \dfrac{m_j}{1 - p}\hat{z}_j$ | $z_j = \hat{z}_j$（恒等映射 / 直接移除） | **推理阶段零计算开销、零代码耦合**，训练时即自动对齐尺度 |

#### 2. 期望保持（First-Moment Preservation）的严格证明

给定激活值 $\hat{z}_j$，计算 Inverted Dropout 输出的条件期望：

$$
\mathbb{E}[z_j \mid \hat{z}_j] = (1 - p)\cdot\frac{\hat{z}_j}{1 - p} + p \cdot 0 = \hat{z}_j
$$

由全期望公式，无条件期望严格守恒 $\mathbb{E}[z_j] = \mathbb{E}[\hat{z}_j]$。更进一步，对于下一层任意线性变换 $y = w^T z = \sum_{j=1}^d w_j z_j$：

$$
\mathbb{E}[y \mid \hat{z}] = \sum_{j=1}^{d} w_j \,\mathbb{E}[z_j \mid \hat{z}_j] = \sum_{j=1}^{d} w_j \hat{z}_j = w^T \hat{z}
$$

因此，Inverted Dropout **在训练期与推理期之间严格保持了每一层激活与下一层前激活的一阶矩（期望尺度）完全一致**，避免切换 `eval()` 时出现激活整体跳变。

#### 3. 方差分析（Second-Moment Analysis）与 Dropout–BatchNorm 方差偏移陷阱

然而，保持期望并不意味着二阶矩（方差）也完全不变！我们来严格推导 Inverted Dropout 输出的二阶矩与方差：

$$
\mathbb{E}\!\left[z_j^2 \mid \hat{z}_j\right] = (1 - p)\cdot\left(\frac{\hat{z}_j}{1 - p}\right)^2 + p \cdot 0 = \frac{1}{1 - p}\,\hat{z}_j^2
$$

由此得到条件方差（Dropout 注入的随机噪声方差）：

$$
\operatorname{Var}(z_j \mid \hat{z}_j) = \mathbb{E}[z_j^2 \mid \hat{z}_j] - \left(\mathbb{E}[z_j \mid \hat{z}_j]\right)^2 = \left(\frac{1}{1 - p} - 1\right)\hat{z}_j^2 = \frac{p}{1 - p}\,\hat{z}_j^2
$$

再利用全方差公式 $\operatorname{Var}(z_j) = \mathbb{E}[\operatorname{Var}(z_j \mid \hat{z}_j)] + \operatorname{Var}(\mathbb{E}[z_j \mid \hat{z}_j])$，记 $\mu = \mathbb{E}[\hat{z}_j]$、$v = \operatorname{Var}(\hat{z}_j)$：

$$
\operatorname{Var}(z_j) = \frac{p}{1 - p}\left(v + \mu^2\right) + v = \frac{1}{1 - p}\,v + \frac{p}{1 - p}\,\mu^2
$$

当激活零均值（$\mu = 0$）时，对比三种情形的二阶方差变化极其清晰：
- **未缩放的训练期原始 Dropout**：$\operatorname{Var}(m_j \hat{z}_j) = (1 - p) v$（方差缩小 $1-p$ 倍，且期望也缩小 $1-p$ 倍）；
- **Inverted Dropout（训练期）**：$\operatorname{Var}(z_j) = \dfrac{1}{1 - p}\,v$（以 $p = 0.5$ 为例，**方差放大为推理期的 2 倍！**）；
- **Inverted Dropout（推理期）**：$\operatorname{Var}(z_j) = v$（恢复真实激活方差）。

<div class="callout" markdown="1">
**高频工程陷阱：为什么绝对不要把 Dropout 直接放在 BatchNorm 前面？（Variance Shift，Li et al., CVPR 2019）**
假设架构写成 `Linear -> ReLU -> Dropout(p=0.5) -> BatchNorm`。
- **训练时**：BatchNorm 记录的 `running_var` 统计的是经过 Inverted Dropout 后的激活方差 $\frac{1}{1-p}(v + p\mu^2) \approx 2v$；
- **推理时**：Dropout 关闭，送入 BatchNorm 的真实激活方差瞬间骤降为 $v$，但 BatchNorm 仍然用训练期记录的 $2v$ 做分母除数！结果测试期激活被系统性压缩 $\sqrt{1-p} \approx 0.707$ 倍，导致验证集精度异常暴跌！

**标准工业界最佳实践**：
1. 若同时使用 BN 与 Dropout，务必把 **Dropout 放在所有 BN 层之后**（或仅放在分类头全连接层之前，如 ResNet 架构）；
2. 在现代大规模 LLM 预训练（如 LLaMA / Qwen 在数万亿 Token 上做单遍训练）中，由于数据本身几乎不重复、过拟合风险极低，**Dropout 通常设为 $p = 0$**（仅在数据量小的 SFT 微调阶段重新开启轻量级 Dropout）。
</div>

#### 4. Needle `Dropout` 工程实现

```python
class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p  # 丢弃概率 p (注意：不是保留概率!)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            # 推理阶段（或 p=0）零开销直通，无需任何缩放
            return x
        # 生成伯努利掩码：以概率 (1 - p) 取 1，以概率 p 取 0
        mask = init.randb(*x.shape, p=1.0 - self.p, device=x.device, dtype=x.dtype)
        # Inverted Dropout：训练期除以 (1 - p) 保持期望不变
        return (x * mask) / (1.0 - self.p)
```

---

## 六、系统级交互与 BatchNorm 的科学演进复盘（Slides 30–36）

本讲最后四页幻灯片呈现了深度学习系统研究中极为宝贵的**科学怀疑精神**：一个在工程上极其有效的组件，其最初的理论解释往往并不正确。

| 历史阶段与代表文献 | 核心假说 | 关键实证 / 理论发现 | 对系统工程的启示 |
| :--- | :--- | :--- | :--- |
| **第一阶段（2015）**<br>Ioffe & Szegedy (ICML 2015) | **减少内部协变量偏移（ICS）** | 提出层输入分布变化拖慢训练，BN 固定每层均值/方差以稳定输入分布 | 发明了现代深度学习最具影响力的架构模块之一 |
| **质疑转折（2017）**<br>Ali Rahimi (NeurIPS 2017) | **缺乏严格定义与对照实验** | 尖锐指出领域把未经证伪的口号当定理，呼吁严谨实证科学 | 警惕直觉叙事替代受控消融实验 |
| **第二阶段（2018）**<br>Santurkar et al. (NeurIPS 2018) | **优化地形更平滑（Smoothness）** | 故意在 BN 后注入随机噪声人为制造 ICS，BN 依然有效；认为 BN 降低了梯度 Lipschitz 常数 | 揭示了 BN 的优化增益主要在梯度几何而非分布静止 |
| **第三阶段（2021）**<br>Cohen et al. (CMU, ICLR 2021) | **稳定性边缘（Edge of Stability）** | 证明全批量 GD 下无论有无 BN，Hessian 最大特征值（Sharpness）均自发攀升并悬停在 $2/\eta$ 附近 | **BN 并未沿轨迹降低绝对平滑度，而是允许网络在更大步长 $\eta$ 下保持稳定训练** |

![Lecture 8 Slide 35：Cohen et al. (ICLR 2021) 论文附录 K.1 节选——在 Edge of Stability 框架下对 BatchNorm 平滑性假说的重新检验](/assets/images/lec08_s35.png)

---

## 七、深度推导与工程自测题

{% details 深度推导 1：手推 LayerNorm / BatchNorm 的反向传播梯度公式（为什么梯度会产生跨维耦合？） %}
设对长度为 $M$ 的向量 $x \in \mathbb{R}^M$（对 BatchNorm 而言 $M = N$ 沿批次轴，对 LayerNorm 而言 $M = D$ 沿特征轴）执行标准化：

$$
\mu = \frac{1}{M}\sum_{i=1}^M x_i, \qquad \sigma^2 = \frac{1}{M}\sum_{i=1}^M (x_i - \mu)^2, \qquad \hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}
$$

已知上游传回的梯度 $\bar{\hat{x}}_i = \frac{\partial \mathcal{L}}{\partial \hat{x}_i}$（经过仿射层反传即为 $\bar{\hat{x}}_i = \gamma \cdot \frac{\partial \mathcal{L}}{\partial y_i}$），求输入梯度 $\bar{x}_i = \frac{\partial \mathcal{L}}{\partial x_i}$。

**逐步推导**：
1. 令 $s = (\sigma^2 + \epsilon)^{-1/2}$，则 $\hat{x}_i = (x_i - \mu) s$。对每个 $x_i$，它通过三条路径影响损失：直接项 $(x_i - \mu)$、通过 $\mu$ 影响所有 $\hat{x}_k$、通过 $\sigma^2$ 影响所有 $\hat{x}_k$。
2. 先对 $\sigma^2$ 求伴随量：
   $$
   \frac{\partial \mathcal{L}}{\partial \sigma^2} = \sum_{k=1}^M \bar{\hat{x}}_k (x_k - \mu)\left(-\frac{1}{2} s^3\right) = -\frac{s^2}{2}\sum_{k=1}^M \bar{\hat{x}}_k \hat{x}_k
   $$
3. 再对 $\mu$ 求伴随量（注意到 $\frac{\partial \sigma^2}{\partial \mu} = -\frac{2}{M}\sum_{k=1}^M (x_k - \mu) = 0$，极度简化！）：
   $$
   \frac{\partial \mathcal{L}}{\partial \mu} = \sum_{k=1}^M \bar{\hat{x}}_k (-s) = -s\sum_{k=1}^M \bar{\hat{x}}_k
   $$
4. 合并三条路径对 $x_i$ 的贡献：
   $$
   \bar{x}_i = \bar{\hat{x}}_i s + \frac{\partial \mathcal{L}}{\partial \sigma^2}\cdot\frac{2(x_i - \mu)}{M} + \frac{\partial \mathcal{L}}{\partial \mu}\cdot\frac{1}{M}
   $$
   代入化简，得到极其优雅的几何投影形式：
   $$
   \bar{x}_i = \frac{1}{\sqrt{\sigma^2 + \epsilon}}\left[\bar{\hat{x}}_i - \underbrace{\frac{1}{M}\sum_{k=1}^M \bar{\hat{x}}_k}_{\text{减去梯度均值}} - \hat{x}_i \cdot \underbrace{\frac{1}{M}\sum_{k=1}^M \bar{\hat{x}}_k \hat{x}_k}_{\text{减去沿 }\hat{x}\text{ 方向的投影}}\right]
   $$

**几何与硬件直觉**：
- 括号内的操作等价于把上游梯度向量 $\bar{\hat{x}}$ **正交投影**到同时垂直于全 $1$ 向量 $\mathbf{1}$ 与单位化激活向量 $\hat{x}$ 的子空间上！这正是尺度不变性（$\hat{x}^T \bar{x} = 0$，即梯度始终正交于权重径向方向）的代数体现。
- 对于 **RMSNorm**（无 $\mu$ 项），上式直接省去中间的“减去梯度均值”项，只需计算一次内积归约 $\frac{1}{D}\sum \bar{\hat{x}}_k \hat{x}_k$，反向 Kernel 同样大幅提速。
{% enddetails %}

{% details 工程自测题 2：在分布式数据并行（DDP）训练大分辨率目标检测模型时，每张 GPU 上 Batch Size 只能设为 2，为什么 BatchNorm 会崩塌？有哪些系统级解决方案？ %}
**问题诊断**：
当单卡微批量大小 $N = 2$ 时，沿批量轴估计的均值 $\mu_B$ 与方差 $\sigma_B^2$ 的统计方差极大（噪声严重），造成：
1. 训练期的归一化激活剧烈抖动，梯度方向噪声失控；
2. 滑动统计量 `running_var` 严重偏离真实总体分布，验证精度大幅下降。

**三种标准系统级解法**：
1. **SyncBatchNorm（跨卡同步批归一化）**：在前向传播中利用 NCCL `AllReduce` 跨所有 $K$ 张 GPU 汇总 $\sum x$ 与 $\sum x^2$，计算出全局大批量 $K \cdot N$ 上的精确均值与方差，并在反向传播同步归约梯度。代价是每经过一层 BN 都会引入一次跨 GPU 通信屏障（同步延迟）。
2. **替换为 GroupNorm（Wu & He, ECCV 2018）或 LayerNorm**：将归约轴从跨样本的 `N` 改为单样本内部的通道分组 `(C/G, H, W)`，彻底消除对 Batch Size 的依赖，即使 $N = 1$ 也能保持恒定精度，且**零跨卡同步开销**。
3. **冻结预训练 BN（FrozenBN）**：在下游目标检测微调（如 Faster R-CNN）中，直接锁定 Backbone 在 ImageNet 上预训练好的 `running_mean` / `running_var`（强制设为 `eval()` 模式），把 BN 退化为固定仿射层并可折叠加速。
{% enddetails %}

{% details 工程自测题 3：HW2 Needle 实现 `BatchNorm1d` 与 `Dropout` 时的 4 个经典 Bug 排查清单 %}
在 CMU 10-414/714 HW2 实现 `needle.nn` 模块时，以下 4 类错误占据了 90% 以上的测试失败案例：

1. **Bug 1：`running_mean` / `running_var` 忘记 `.data` 分离导致内存暴涨**
   - 错误写法：`self.running_mean = (1 - m) * self.running_mean + m * mean`（其中 `mean` 是带计算图历史的 `Tensor`）。
   - 后果：第 $t$ 步的 `running_mean` 会把第 $1 \sim t$ 步的所有中间激活图全部串联在内存中无法 GC 回收，几个 epoch 后直接 OOM。
   - 修复：始终使用 `mean.data` 与 `var.data`（或在无梯度上下文中更新）。

2. **Bug 2：Broadcast 形状维度对齐错误**
   - `x` 形状为 `(N, C)`，沿 `axis=0` 求和后得到形状 `(C,)`；沿 `axis=1` 求和后得到形状 `(N,)`。
   - 在 Needle 中，不能把 `(N,)` 直接 `broadcast_to((N, C))`（NumPy/Needle 右对齐广播会尝试把 `N` 对齐到 `C` 而报错！）。必须先显式 `.reshape((N, 1))` 再 `.broadcast_to(x.shape)`。

3. **Bug 3：测试时忘记调用 `model.eval()`**
   - 若评估阶段模型仍处于 `self.training = True`，`BatchNorm1d` 会继续用测试集小批量覆盖 `running_mean` 且产生批间耦合，同时 `Dropout` 会继续随机清零激活导致测试精度随机波动且显著偏低。

4. **Bug 4：`Dropout` 混淆丢弃概率 `p` 与保留概率 `1 - p`**
   - PyTorch 与 Needle 的 `Dropout(p)` 参数 `p` 均指**置零概率（probability of zeroing）**。
   - 因此伯努利采样 `init.randb(*x.shape, p=1 - self.p)` 中传入的是保留概率 `1 - p`，且缩放分母为 `1 - p`（不是 `p`）。当 `p = 0.0` 时应直接返回 `x`，防止除零或无谓随机采样开销。
{% enddetails %}
