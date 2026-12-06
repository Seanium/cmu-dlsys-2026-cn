Lecture 17 是 CMU 10-414 / 10-714 从经典序列模型（RNN/LSTM）迈向现代大语言模型（LLM）基础设施的关键枢纽。如果说传统讲义只把 Transformer 拆解为“公式堆砌”，那么 Tim Dettmers 在本讲中则用**系统与机理双重视角**打通了四个层次：从序列建模范式的复杂度权衡，到自注意力与多头机制的矩阵/硬件本质，再到大规模模型涌现的 **$6\sigma$ 离群特征通道** 如何决定量化（LLM.int8()）与长上下文流式推理（Attention Sinks）的底层成败。

本精学指南保留全部 4 张核心讲义原图，并对讲义高度浓缩的五大工程核心进行完整展开：**① $1/\sqrt{d_k}$ 方差保持与 Softmax 梯度消失证明；② Multi-Head Attention 四维张量变形与 FLOPs/显存账本；③ 因果掩码的数值稳定性与 GPU 稠密 GEMM 真相；④ Sinusoidal 位置编码与 RoPE 旋转位置编码的代数推导；⑤ 自回归 KV Cache 的 Prefill vs Decode Roofline 复杂度剖析**。

---

## 1. 系统定位与序列建模范式全景

在深度学习系统栈中，序列建模架构的核心矛盾在于三个指标的“不可能三角”：**任意两点间最短计算路径长度**（决定长程梯度回传能力）、**训练期并行度**（决定能否打满 GPU Tensor Cores）与**推理期单步状态开销**（决定长文本延迟与显存）。

| 架构范式 | 任意两位置路径长度 | 单层计算复杂度（序列长 $T$，维度 $d$） | 训练期时间步并行度 | 推理期每步状态显存 | 核心系统瓶颈 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **RNN / LSTM**（隐状态范式） | $O(T)$ | $O(T d^2)$ | $O(1)$（强串行） | $O(d)$（定长紧凑） | 串行训练无法饱和 GPU；长路径梯度消失/爆炸 |
| **因果 CNN / TCN**（直接预测） | $O(T / k)$ 或 $O(\log_k T)$（膨胀） | $O(k T d^2)$ | $O(T)$（完全并行） | $O(k L d)$（滑动缓存） | 局部感受野受限；池化破坏密集预测；空洞卷积丢失细节 |
| **Transformer**（自注意力） | **$O(1)$** | $O(T^2 d + T d^2)$ | **$O(T)$（完全并行）** | **$O(L T d)$（KV Cache）** | 注意力矩阵随 $T$ 呈二次增长；长上下文 Decode 受 HBM 带宽墙限制 |

<div class="callout" markdown="1">
**架构演进的本质洞见**：RNN 牺牲了训练并行度与梯度路径长度来换取 $O(1)$ 推理状态；Transformer 则反其道而行之——用显存中线性增长的 **KV Cache** 换取了 $O(1)$ 的任意词元直接交互路径与 $O(T)$ 的完全并行训练，这恰好完美契合了现代 GPU 算力远高于通信/串行控制流吞吐的硬件趋势。
</div>

---

## 2. Scaled Dot-Product Attention：$1/\sqrt{d_k}$ 方差证明与复杂度剖析

![Lecture 17 Slide 13：自注意力算子的行级 Softmax 结构、T×T 权重矩阵及三大核心性质](/assets/images/lec17_s13.png)

### 2.1 记号统一与置换等变性证明

本讲幻灯片将自注意力写作 $\operatorname{SelfAttention}(K, Q, V) = \operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}}\right)V$，而在标准论文（Vaswani et al., 2017）及主流代码库（PyTorch / Needle）中，通常将查询矩阵放在左侧：

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V, \qquad Q \in \mathbb{R}^{T \times d_k},\; K \in \mathbb{R}^{T \times d_k},\; V \in \mathbb{R}^{T \times d_v}
$$

由于 $\operatorname{softmax}$ 均**按行施加**，第 $i$ 行的输出为：

$$
o_i = \sum_{j=1}^{T} p_{ij} v_j, \qquad p_{ij} = \frac{\exp\!\left(q_i^\top k_j / \sqrt{d_k}\right)}{\sum_{m=1}^{T} \exp\!\left(q_i^\top k_m / \sqrt{d_k}\right)}
$$

**置换等变性（Permutation Equivariance）严格验证**：设 $P \in \{0, 1\}^{T \times T}$ 为任意置换矩阵（满足正交性 $P^\top P = P P^\top = I$，且行置换与按行施加的 $\operatorname{softmax}$ 可交换，即 $\operatorname{softmax}(PA P^\top) = P\operatorname{softmax}(A)P^\top$）。将输入行置换为 $PQ, PK, PV$：

$$
\operatorname{Attention}(PQ, PK, PV)
= \operatorname{softmax}\!\left(\frac{P Q K^\top P^\top}{\sqrt{d_k}}\right) P V
= P \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) P^\top P V
= P \cdot \operatorname{Attention}(Q, K, V)
$$

可见纯自注意力把输入视为**无序集合（Set）**而非有序序列——这正是必须引入位置编码的根本代数原因。

### 2.2 为什么必须除以 $\sqrt{d_k}$？方差与梯度消失完整证明

设查询向量 $q \in \mathbb{R}^{d_k}$ 与键向量 $k \in \mathbb{R}^{d_k}$ 的各个分量均为独立同分布（i.i.d.）随机变量，满足零均值与单位方差（经初始化或 LayerNorm 后近似成立）：

$$
\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0, \qquad \operatorname{Var}(q_r) = \operatorname{Var}(k_r) = 1, \qquad r = 1, \dots, d_k
$$

**第一步：计算未缩放点积 $s = q^\top k = \sum_{r=1}^{d_k} q_r k_r$ 的期望与方差。**

由分量独立性：

$$
\mathbb{E}[s] = \sum_{r=1}^{d_k} \mathbb{E}[q_r k_r] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\mathbb{E}[k_r] = 0
$$

对于每一项乘积 $q_r k_r$，其方差为：

$$
\operatorname{Var}(q_r k_r) = \mathbb{E}\!\left[(q_r k_r)^2\right] - \left(\mathbb{E}[q_r k_r]\right)^2 = \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] - 0 = \operatorname{Var}(q_r)\operatorname{Var}(k_r) = 1
$$

由于各项 $q_r k_r$ 相互独立，方差直接累加：

$$
\operatorname{Var}(q^\top k) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = d_k \quad \Longrightarrow \quad \operatorname{Std}(q^\top k) = \sqrt{d_k}
$$

**第二步：分析方差放大对 Softmax 雅可比矩阵（梯度流）的灾难性影响。**

记某一行注意力分数向量为 $z \in \mathbb{R}^T$，输出概率分布为 $p = \operatorname{softmax}(z)$。对 $p_i$ 关于 $z_j$ 求偏导，可得 Softmax 的雅可比矩阵元素：

$$
\frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j) =
\begin{cases}
p_i(1 - p_i), & i = j \\
-p_i p_j, & i \neq j
\end{cases}
$$

当不除以 $\sqrt{d_k}$ 时，分数标准差随 $\sqrt{d_k}$ 膨胀（例如 $d_k = 128$ 时 $\sqrt{d_k} \approx 11.3$；若做单头 $d_k = 1024$，则 $\sqrt{d_k} = 32$）。经过指数放大 $\exp(z_j)$ 后，最大值 $z_{\max}$ 会压倒性地主宰分母，导致分布 $p$ 塌缩为近似 **one-hot 向量**：

$$
p_{j^*} \to 1, \qquad p_{j \neq j^*} \to 0
$$

代入雅可比公式立得：
- 对角元 $p_{j^*}(1 - p_{j^*}) \to 1 \cdot 0 = 0$，其余 $p_i(1 - p_i) \to 0$；
- 非对角元 $-p_i p_j \to 0$。

整个雅可比矩阵趋近于**零矩阵**，反向传播至 $Q$ 和 $K$ 的梯度几乎彻底消失，网络陷入 Softmax 饱和区无法训练！

**第三步：引入缩放因子 $1/\sqrt{d_k}$ 恢复单位方差。**

$$
\operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right) = \frac{1}{d_k} \operatorname{Var}(q^\top k) = \frac{d_k}{d_k} = 1
$$

无论头维度 $d_k$ 取 64、128 还是 256，缩放后的 logits 始终保持 $O(1)$ 标准差，使 Softmax 稳定工作在梯度最活跃的区域。

### 2.3 FLOPs 与显存复杂度精确拆解

Slide 13 中提到自注意力代价为 $O(T^2 + Td)$ 且难以消去二次项。在系统性能建模中，必须严格区分**计算量（FLOPs）**与**峰值激活显存（Memory）**：

1. **计算量（FLOPs）**：
   - 计算 $S = Q K^\top$（$(T \times d_k) \times (d_k \times T)$）：$2 T^2 d_k$ FLOPs；
   - 按行 Softmax：$O(T^2)$ FLOPs；
   - 计算 $O = P V$（$(T \times T) \times (T \times d_v)$）：$2 T^2 d_v$ FLOPs。
   - **总计算复杂度**：$O(T^2 d)$（加上 $Q, K, V, O$ 线性投影的 $O(T d^2)$，完整层为 $O(T^2 d + T d^2)$）。
2. **显存占用（标准非融合实现）**：
   - 存储输入 $Q, K, V$：$O(T d)$；
   - 显式实例化并保存前向注意力矩阵 $P \in \mathbb{R}^{T \times T}$（供反向传播使用）：$O(T^2)$。
   - **总空间复杂度**：$O(T^2 + T d)$。
3. **为何不能通过矩阵结合律降阶？**
   若没有非线性 $\operatorname{softmax}$，纯线性注意力 $(Q K^\top) V$ 可改写为 $Q (K^\top V)$：先算 $K^\top V \in \mathbb{R}^{d \times d}$（耗时 $O(T d^2)$），再左乘 $Q$（耗时 $O(T d^2)$），复杂度立即从 $O(T^2 d)$ 降至关于 $T$ 线性的 $O(T d^2)$！但一旦插入逐元素的 $\operatorname{softmax}(\cdot)$，乘法结合律彻底失效，必须物化 $T \times T$ 交互分数（这也是 FlashAttention 通过在线 Softmax 分块重计算、将显存从 $O(T^2)$ 压回 $O(T)$ 而保持精确数学等价的出发点）。

---

## 3. Multi-Head Attention（MHA）张量变形与硬件布局

Slide 12 借由 AlexNet 的**分组卷积（Grouped Convolution）**指出：将通道拆分为多个独立组，可以避免特征混叠，促使不同子空间自发演化为正交的特征检测器（例如边缘/频率检测器 vs 颜色检测器）。在 Transformer 中，这正是 **Multi-Head Attention（MHA）** 的设计动机。

### 3.1 四维张量变形全流程（Tensor Shape Walkthrough）

设批次大小为 $B$，序列长度为 $T$，模型隐藏维为 $d_{\text{model}}$，注意力头数为 $H$，单头维度 $d_k = d_{\text{model}} / H$。多头自注意力的完整张量变换流如下：

```text
输入 X: (B, T, d_model)
   │
   ├── 线性投影 (W_Q, W_K, W_V ∈ R^{d_model × d_model}) ── 融合为一次大 GEMM 效率最高
   ▼
Q, K, V: (B, T, d_model)
   │
   ├── view / reshape 拆出头维度 H (零拷贝，仅改 shape/strides)
   ▼
(B, T, H, d_k)
   │
   ├── transpose(1, 2) 交换 T 与 H，使 (T, d_k) 成为最内层矩阵维度供 Batched GEMM 调用
   ▼
Q, K, V: (B, H, T, d_k)       ◄── 注意：此时内存已非连续 (is_compact() == False)！
   │
   ├── Batched MatMul: Q @ K^T / sqrt(d_k)   [B×H 个独立的 (T, d_k) × (d_k, T) GEMM]
   ▼
Scores: (B, H, T, T)
   │
   ├── + Causal Mask (0 / -∞) ──► row-wise Softmax(dim=-1)
   ▼
Probs P: (B, H, T, T)
   │
   ├── Batched MatMul: P @ V                 [B×H 个独立的 (T, T) × (T, d_k) GEMM]
   ▼
Head Out: (B, H, T, d_k)
   │
   ├── transpose(1, 2) ──► (B, T, H, d_k)
   ├── contiguous() / compact()  ◄── 关键硬件同步点：必须重排内存才能安全 reshape！
   ├── reshape(B, T, d_model)    ◄── 等价于 Concat(head_1, ..., head_H)
   ▼
Concat Out: (B, T, d_model)
   │
   ├── 输出投影 W_O ∈ R^{d_model × d_model} ── 跨头信息融合
   ▼
Output Y: (B, T, d_model)
```

### 3.2 多头拆分会增加计算量吗？（FLOPs vs 显存账本）

这是一个高频面试与系统设计误区——**将单头拆分为 $H$ 个头几乎不改变矩阵乘法 FLOPs，但会使注意力矩阵显存暴增 $H$ 倍！**

- **四次线性投影（$W_Q, W_K, W_V, W_O$）**：形状均为 $(B T, d_{\text{model}}) \times (d_{\text{model}}, d_{\text{model}})$，总计：
  $$
  \text{FLOPs}_{\text{proj}} = 4 \times 2 B T d_{\text{model}}^2 = 8 B T d_{\text{model}}^2 \quad (\text{与头数 } H \text{ 无关})
  $$
- **注意力两次 Batched GEMM（$Q K^\top$ 与 $P V$）**：共 $H$ 个头，每个头执行两次 $(T, d_k) \times (d_k, T)$ 或 $(T, T) \times (T, d_k)$：
  $$
  \text{FLOPs}_{\text{attn}} = H \times 2 \times (2 B T^2 d_k) = 4 B T^2 (H d_k) = 4 B T^2 d_{\text{model}} \quad (\text{与头数 } H \text{ 无关!})
  $$
- **注意力概率矩阵显存与 Softmax 开销**：每个头都必须独立维护一张 $T \times T$ 矩阵，总元素数从 $B T^2$ 变为 **$B H T^2$**（增大 **$H$ 倍**）！例如 Llama-3-8B 有 $H = 32$ 个头，在 $T = 8192$、FP16 下单层注意力矩阵高达 $32 \times 8192^2 \times 2 \approx 4.29\text{ GB}$/样本，这也是长序列训练必须使用 FlashAttention 的直接诱因。

### 3.3 工程实现参考与 Stride 陷阱提示

下面给出与 Needle / PyTorch 语义完全对齐的多头自注意力实现，特别标注了与 HW3 `NDArray` 底层步长视图相关的内存连续性细节：

```python
import math
import torch
import torch.nn as nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.H = num_heads
        self.d_k = d_model // num_heads
        # 将 Q, K, V 投影融合为单次 (d_model -> 3*d_model) GEMM，提高算术强度并减少 Kernel Launch
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, T, D = x.shape
        # 1. 融合 QKV 投影: (B, T, 3*D) -> (B, T, 3, H, d_k)
        qkv = self.qkv_proj(x).reshape(B, T, 3, self.H, self.d_k)
        # 2. 交换维度得到 (3, B, H, T, d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 各自形状: (B, H, T, d_k)

        # 3. Scaled Dot-Product: (B, H, T, d_k) @ (B, H, d_k, T) -> (B, H, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 4. 因果掩码: 严格上三角置为 -inf
        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))

        # 5. 行级数值稳定 Softmax + 加权聚合 V
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)  # (B, H, T, d_k)

        # 6. 关键陷阱：transpose 后步长非紧凑，必须 contiguous() 才能安全 view 合并 H 与 d_k
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)
```

### 3.4 Transformer Block 的演进（从 Slide 14 到现代 LLM）

Slide 14 展示的是 2017 年原版 **Post-LN** 结构，并特别指出“归一化与残差连接的位置在实践中经常调整”。现代大模型（LLaMA / Qwen / DeepSeek 等）的系统演进对照如下：

| 组件 | 原始 Transformer（Slide 14） | 现代自回归 LLM（LLaMA-3 等） | 工程改进动机 |
| :--- | :--- | :--- | :--- |
| **归一化位置** | **Post-LN**：$\text{LN}(x + F(x))$ | **Pre-LN**：$x + F(\text{Norm}(x))$ | 保持一条无归一化阻挡的纯恒等残差主干，深层训练梯度稳定，不再强依赖脆弱的 Learning Rate Warmup |
| **归一化算子** | LayerNorm（需减均值再除标准差） | **RMSNorm**（仅按均方根缩放） | 省去均值计算与一次归约访存，在 GPU 上快约 10%–20%，且精度无损 |
| **FFN 激活函数** | $\operatorname{ReLU}(x W_1) W_2$（中间维 $4d$） | **SwiGLU**：$(\operatorname{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}) W_{\text{down}}$（中间维 $\frac{8}{3}d$） | 门控机制提升表达力，总参数量保持与 $4d$ 传统 FFN 相当 |
| **注意力结构** | 标准 MHA（$H_q = H_{kv}$） | **GQA**（Grouped-Query Attention，$H_q > H_{kv}$） | 大幅压缩 Decode 阶段 KV Cache 显存与 HBM 带宽占用 |

---

## 4. 因果掩码的数值陷阱与 GPU 硬件执行真相

![Lecture 17 Slide 17：通过上三角无穷大掩码矩阵 M 阻断未来时间步的非因果信息泄漏](/assets/images/lec17_s17.png)

### 4.1 数值稳定性与全掩码行 `NaN` 陷阱

在硬件实现中，带掩码的行级 Softmax 必须结合 Log-Sum-Exp 技巧（减去当前行最大值 $m_i = \max_j \tilde{s}_{ij}$）以防止 $\exp(\cdot)$ 上溢：

$$
\tilde{s}_{ij} = \frac{q_i^\top k_j}{\sqrt{d_k}} - M_{ij}, \qquad p_{ij} = \frac{\exp(\tilde{s}_{ij} - m_i)}{\sum_{l=1}^{T} \exp(\tilde{s}_{il} - m_i)}
$$

工程实现中必须警惕两个边界条件：
1. **FP16 下的大负数溢出**：若采用加性掩码 `-1e9` 而非 `-inf`，在 IEEE 754 FP16（最大值仅 $65504$）中 `-1e9` 会直接下溢变成 `-inf`；因此推荐直接使用 `float("-inf")` 或 `torch.finfo(scores.dtype).min`。
2. **全掩码行引发 NaN 陷阱**：纯因果掩码保证第 $i$ 行至少有对角元 $(i, i)$ 未被掩码（$i \ge 1$），因此 $m_i$ 有限；但在带 **Padding Mask** 或自定义稀疏掩码的场景下，若某一行全部被填为 $-\infty$，则 $m_i = -\infty$，导致 $\tilde{s}_{ij} - m_i = (-\infty) - (-\infty) = \text{NaN}$，污染反向传播！安全做法是对全掩码行在 Softmax 后执行 `torch.nan_to_num(probs, 0.0)` 或保证至少一个位置有效。

### 4.2 解读 Slide 17：为什么“算完整个 $T \times T$ 再掩码”反而更快？

直观上看，因果掩码丢弃了上三角近一半的计算量，似乎应当只算下三角。但 Slide 17 给出了反直觉的底层系统真相：**在朴素实现中，完整算出稠密 $T \times T$ 矩阵再掩码通常远快于只算下三角。**

原因根植于 GPU Tensor Core 与 cuBLAS 的执行模型：
- **规则分块与 Tensor Core 利用率**：GPU 矩阵乘法以固定尺寸的瓦片（Tile，如 $128 \times 128$）分配给 Thread Block，并在 Warp 内部调用 `mma.sync` 指令（如 $16 \times 8 \times 16$）。稠密 GEMM 能保证每个 SM 的指令流完全一致、无分支发散（Warp Divergence）、全局访存完全合并（Coalesced）。
- **不规则三角循环的代价**：如果在标量或逐行级别跳过 $j > i$，不同行长度不一（从 $1$ 到 $T$），导致 Thread Block 间负载严重不均（Tail Effect）且无法直接复用高度调优的 cuBLAS 内核。
- **下一讲预告（FlashAttention 的两全之策）**：只有当你手写**融合分块核函数（Fused Tiled Kernel）**时，才能在 **Tile 粒度**（而非单个元素粒度）做因果剪枝——对于完全落在对角线右上方的 $B_r \times B_c$ 瓦片直接 `continue` 跳过（零分支发散、零访存），仅对跨对角线的瓦片做元素级掩码，从而既保留 Tensor Core 峰值吞吐，又真实拿回近 **$2\times$ 加速**！

---

## 5. 位置编码深度演进：Sinusoidal 绝对编码 vs RoPE 旋转位置编码

### 5.1 Sinusoidal 绝对位置编码（Slide 16）与线性平移性质

Slide 16 展示了正弦位置编码。在原始 Transformer 中，每个位置 $p \in \{0, 1, \dots, T-1\}$ 的 $d$ 维编码由成对的 $\sin/\cos$ 构成，角频率按几何（对数）级数衰减：

$$
\text{PE}_{(p, 2i)} = \sin(\omega_i p), \qquad \text{PE}_{(p, 2i+1)} = \cos(\omega_i p), \qquad \omega_i = 10000^{-2i/d}
$$

**核心数学性质推导（为何选择 $\sin/\cos$ 成对出现）**：利用三角和角公式，对于任意固定相对位移 $k$，位置 $p + k$ 的编码恰好是位置 $p$ 编码的一个**与 $p$ 无关的二维正交旋转矩阵**作用结果：

$$
\begin{bmatrix} \sin(\omega_i (p + k)) \\ \cos(\omega_i (p + k)) \end{bmatrix}
=
\begin{bmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{bmatrix}
\begin{bmatrix} \sin(\omega_i p) \\ \cos(\omega_i p) \end{bmatrix}
$$

然而，**加性绝对位置编码（$h_p = x_p + \text{PE}_p$）存在致命弱点**：当 $h_m, h_n$ 分别经过可学习投影矩阵 $W_Q, W_K$ 后，注意力点积展开为四项：

$$
(x_m + \text{PE}_m)^\top W_Q W_K^\top (x_n + \text{PE}_n)
= \underbrace{x_m^\top W_Q W_K^\top x_n}_{\text{内容-内容}}
+ \underbrace{x_m^\top W_Q W_K^\top \text{PE}_n + \text{PE}_m^\top W_Q W_K^\top x_n}_{\text{内容-绝对位置交叉项}}
+ \underbrace{\text{PE}_m^\top W_Q W_K^\top \text{PE}_n}_{\text{位置-位置}}
$$

中间的 $W_Q W_K^\top$ 破坏了上述正交旋转的纯相对性，且位置信息在经过多层残差与 LayerNorm 后会逐渐稀释；一旦推理序列长度超过训练长度，模型外推性能急剧下降。

### 5.2 RoPE（旋转位置编码）完整推导

为了在点积注意力中**严格且无损地编码相对位置 $(n - m)$**，现代几乎所有开源 LLM（LLaMA、Qwen、Mistral、DeepSeek）均采用 **RoPE（Rotary Position Embedding，Su et al., 2021）**。

**核心思想**：不再把位置向量加到输入 $x$ 上，而是将 $d_k$ 维查询向量 $q_m$ 和键向量 $k_n$ 两两配对为 $d_k / 2$ 个二维子平面（或复数），在位置 $m$ 处直接施加块对角二维旋转矩阵 $R_{\Theta, m} \in \mathbb{R}^{d_k \times d_k}$：

$$
R_{\Theta, m} =
\begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d_k/2} & -\sin m\theta_{d_k/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d_k/2} & \cos m\theta_{d_k/2}
\end{pmatrix}
$$

其中 $\theta_i = 10000^{-2(i-1)/d_k}$（在长上下文模型如 LLaMA-3 中基底增大至 $500000$）。

**相对位置不变性严格证明**：对任意单个 $2 \times 2$ 旋转子块 $R(\alpha)$，其满足旋转群的正交性与可加性：

$$
R(\alpha)^\top = R(-\alpha), \qquad R(\alpha)^\top R(\beta) = R(\beta - \alpha)
$$

展开任意一块矩阵乘法验证：

$$
\begin{pmatrix} \cos m\theta & \sin m\theta \\ -\sin m\theta & \cos m\theta \end{pmatrix}
\begin{pmatrix} \cos n\theta & -\sin n\theta \\ \sin n\theta & \cos n\theta \end{pmatrix}
=
\begin{pmatrix} \cos(n-m)\theta & -\sin(n-m)\theta \\ \sin(n-m)\theta & \cos(n-m)\theta \end{pmatrix}
$$

因此，旋转后的查询向量 $\tilde{q}_m = R_{\Theta, m} q_m$ 与旋转后的键向量 $\tilde{k}_n = R_{\Theta, n} k_n$ 的内积为：

$$
\tilde{q}_m^\top \tilde{k}_n = (R_{\Theta, m} q_m)^\top (R_{\Theta, n} k_n) = q_m^\top \left(R_{\Theta, m}^\top R_{\Theta, n}\right) k_n = q_m^\top R_{\Theta, n - m} k_n
$$

**工程实现的 $O(d_k)$ 技巧**：实际计算中绝不能构造稀疏的 $d_k \times d_k$ 矩阵做乘法，而是直接利用逐元素乘法在 $O(d_k)$ 内完成：

$$
R_{\Theta, m} q =
\begin{pmatrix} q_1 \\ q_2 \\ q_3 \\ q_4 \\ \vdots \end{pmatrix} \odot \begin{pmatrix} \cos m\theta_1 \\ \cos m\theta_1 \\ \cos m\theta_2 \\ \cos m\theta_2 \\ \vdots \end{pmatrix}
+
\begin{pmatrix} -q_2 \\ q_1 \\ -q_4 \\ q_3 \\ \vdots \end{pmatrix} \odot \begin{pmatrix} \sin m\theta_1 \\ \sin m\theta_1 \\ \sin m\theta_2 \\ \sin m\theta_2 \\ \vdots \end{pmatrix}
$$

### 5.3 主流位置编码机制对比

| 位置编码方案 | 注入位置 | 相对位置表达方式 | 长度外推能力 | 推理 KV Cache 兼容性 |
| :--- | :--- | :--- | :--- | :--- |
| **Sinusoidal 绝对编码**（Slide 16） | 加在输入 Embedding 上 | 隐式（被 $W_Q W_K^\top$ 破坏） | 较弱 | 兼容（已融进输入） |
| **可学习绝对编码**（GPT-2 / BERT） | 加在输入 Embedding 上 | 无显式相对结构 | 无法超过 $T_{\max}$ | 兼容 |
| **ALiBi**（Press et al.） | 加在 $QK^\top$ 逻辑值上的线性距离惩罚 $-m\|i-j\|$ | 显式单调衰减偏置 | 极强 | 兼容（无需改动 K/V） |
| **RoPE**（LLaMA / Qwen / DeepSeek） | 乘法旋转作用于每层 $Q, K$（不作用于 $V$） | **精确依赖 $(n - m)$ 的复数/正交旋转** | 结合 NTK / YaRN 缩放后极强 | **完美兼容**：只需缓存旋转后的 $\tilde{k}_n$ |

---

## 6. 自回归推理系统深度剖析：KV Cache 与 Roofline 瓶颈

Slide 15 与 Slide 17 展示了 Transformer 在训练时如何并行处理全部 $T$ 个时间步；但在**自回归文本生成（Autoregressive Generation）**阶段，模型必须一次生成一个 Token：$y_t \sim P(\cdot \mid x_{1:t-1})$。此时系统性能特征会发生剧烈反转。

### 6.1 为什么必须使用 KV Cache？

假设当前已生成 $t - 1$ 个 Token，需要生成第 $t$ 个 Token。由于因果掩码的存在，历史位置 $1, \dots, t - 1$ 的隐藏状态 $h_1, \dots, h_{t-1}$ 及其对应的键向量 $k_1, \dots, k_{t-1}$、值向量 $v_1, \dots, v_{t-1}$ **绝不会受到新 Token $x_t$ 的影响**！

- **无 KV Cache**：每生成 1 个新 Token，都要把长度 $t$ 的完整序列重新前向计算一遍。单步复杂度 $O(t^2 d + t d^2)$，生成 $T$ 个 Token 的总复杂度高达 **$O(T^3 d + T^2 d^2)$**！
- **有 KV Cache**：将每层已算出的 $K_{1:t-1}, V_{1:t-1} \in \mathbb{R}^{(t-1) \times d}$ 缓存在 GPU HBM 中；生成第 $t$ 步时，只需对**单个新 Token $x_t$** 计算 $q_t, k_t, v_t \in \mathbb{R}^{1 \times d}$，将 $(k_t, v_t)$ 追加到 Cache 末尾，再执行向量-矩阵乘法（GEMV）：

```text
Decode 第 t 步 (仅输入 1 个新 Token x_t，形状 B × 1 × d_model):

x_t (1×d) ──► W_Q ──► q_t (1×d) ──────────────────────┐
          ├── W_K ──► k_t (1×d) ──► Append ──► K_cache (t×d) ──► q_t · K_cache^T (1×t)
          └── W_V ──► v_t (1×d) ──► Append ──► V_cache (t×d) ──► Softmax · V_cache (1×d)
                                                    ▲
                                     [历史 1..t-1 零重复计算！]
```

由此，单步 Decode 的注意力计算量降至 $O(t d)$，线性层计算量降至 $O(d^2)$；生成全部 $T$ 个 Token 的总复杂度从 $O(T^3 d)$ 骤降至 **$O(T^2 d + T d^2)$**。

### 6.2 Prefill vs Decode：Roofline 算术强度定量对比

在大模型推理引擎（如 vLLM、SGLang、TensorRT-LLM）中，一次请求严格划分为两个物理瓶颈截然相反的阶段：

1. **Prefill（预填充阶段）**：一次性并行处理长度为 $T$ 的 Prompt（批量大小 $B$）。所有线性层都是大矩阵乘法 GEMM：$(B T, d) \times (d, d)$。在 FP16（2 字节/元素）下，读取权重 $W \in \mathbb{R}^{d \times d}$ 需 $2 d^2$ 字节，执行 $2 B T d^2$ FLOPs，算术强度为：
   $$
   \text{AI}_{\text{prefill-linear}} \approx \frac{2 B T d^2}{2 d^2 + 4 B T d} \approx B T \quad (\text{当 } B T \ll d \text{ 时})
   $$
   只要 $B T \ge 300$（例如单条 512 Token Prompt），算术强度即远超 NVIDIA H100 的 Roofline 拐点（$989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295\text{ FLOP/Byte}$），进入**计算密集型（Compute-Bound）**区间，Tensor Core 接近满载。

2. **Decode（逐词元解码阶段）**：每步每个请求仅输入 $1$ 个 Token，所有线性层退化为小批量 GEMV：$(B, d) \times (d, d)$，同时注意力层退化为读取全部 KV Cache 的 GEMV：
   - **线性层算术强度**（FP16）：
     $$
     \text{AI}_{\text{decode-linear}} \approx \frac{2 B d^2}{2 d^2} = B \text{ FLOP/Byte}
     $$
     当 $B = 1$ 时 $\text{AI} = 1$，GPU 算力利用率不足 **0.4%**！
   - **注意力层算术强度（FP16，GQA 分组比 $g = H_q / H_{kv}$）**：每读取 1 组 $K, V$ 缓存（$2 \cdot t d_k \cdot 2 = 4 t d_k$ 字节），可供 $g$ 个查询头共享计算 $q_t K^\top$ 与 $p V$（共 $g \cdot 4 t d_k$ FLOPs），因此：
     $$
     \text{AI}_{\text{decode-attn}} \approx \frac{4 g t d_k}{4 t d_k} = g = \frac{H_q}{H_{kv}} \text{ FLOP/Byte}
     $$
     对于标准 **MHA**（$g = 1$），无论 Batch Size $B$ 多大，**不同请求的 KV Cache 无法共享**，因此注意力 Decode 的算术强度永远被死锁在 **1 FLOP/Byte**，处于极端的 **显存带宽受限（Memory-Bandwidth Bound）**状态！而采用 **GQA**（例如 $g = 8$）不仅将 KV Cache 显存缩小 $8\times$，还直接把注意力 Decode 的算术强度提升 $8\times$！

### 6.3 KV Cache 显存容量精确公式

对于层数为 $L$、批次大小为 $B$、上下文长度为 $T$、KV 头数为 $H_{kv}$、单头维度为 $d_k$、精度字节数为 $b$（FP16/BF16 取 $b = 2$，FP8/INT8 取 $b = 1$）的 Transformer，总 KV Cache 显存为：

$$
\text{Mem}_{\text{KV}} = \underbrace{2}_{K \text{ 和 } V} \times L \times B \times T \times H_{kv} \times d_k \times b \quad (\text{Bytes})
$$

<div class="callout" markdown="1">
**工程数字感（Llama-3-8B vs Llama-2-7B，FP16，$T = 8192$，$B = 32$）**：
- **Llama-2-7B（MHA，$L=32, H_{kv}=32, d_k=128$）**：单个 Token 占 $2 \times 32 \times 32 \times 128 \times 2 = 512\text{ KB}$；在 $T=8192, B=32$ 下 KV Cache 高达 **$128\text{ GB}$**——远超模型权重本身（$14\text{ GB}$），直接 OOM 单张 80GB H100！
- **Llama-3-8B（GQA，$L=32, H_{kv}=8, d_k=128$）**：单个 Token 降至 $128\text{ KB}$；同等 $T=8192, B=32$ 下仅占 **$32\text{ GB}$**，轻松容纳于单卡并实现 $4\times$ 吞吐跃升。
</div>

---

## 7. 涌现 $6\sigma$ 离群特征、Attention Sinks 与 ViT Registers 的系统机理

本讲后半段（Slides 18–40）是 Tim Dettmers 最具深度的研究洞见：为什么超过 ~6.7B 参数的 Transformer 会自发产生极端激活离群值，且这一现象竟同时主宰了**模型量化、流式长上下文推理与视觉特征洁净度**？

![Lecture 17 Slide 18：离群特征跨层暂存信息——串联 LLM.int8() 涌现相变曲线、ViT 无 Register 时的背景伪影与 StreamingLLM 的 Attention Sink 机制](/assets/images/lec17_s18.png)

### 7.1 $6\sigma$ 离群通道为何在 ~6.7B 发生相变？（Slides 19–40）

![Lecture 17 Slide 40：固定隐藏维度上的全层 6σ 离群通道使任意网络层均可通过单跳强连接高效写入或擦除信息](/assets/images/lec17_s40.png)

对比 Slides 19–33（350M $\to$ 1.3B $\to$ 2.7B $\to$ 6.7B $\to$ 13B）与 Slides 34–40 可以发现一条清晰的动力学逻辑：

1. **深度残差流中的“信息擦除”需求**：在 Transformer 的残差流 $x^{(l+1)} = x^{(l)} + \text{Attn}(x^{(l)}) + \text{FFN}(\cdot)$ 中，信息默认是不断累加的。若深层需要彻底抵消或重写前层写入的某个特征，必须产生足够大且方向相反的更新向量。
2. **小模型 vs 大模型的电路效率**：在 350M–2.7B 模型中，网络容量尚不足以专门“牺牲”若干固定隐藏维度作为全局总线，只能依赖零散不稳定的多跳折线电路（Slides 34–38），鲁棒性极差。一旦模型规模越过 ~6.7B（对应 Slide 18 右上图中 C4 Perplexity $\approx 13\text{--}14$ 的陡峭相变线），模型自发将极少数（$< 0.1\%$）固定隐藏维度专职化为**贯穿全部 100% 网络层的 $6\sigma$ 高幅值总线**（Slides 29–33）。此后，**任意一层都能通过单跳（1-hop）强连接**直接向该总线读写暂存信息或一键擦除目标神经元（Slide 40）。

### 7.2 为什么 $6\sigma$ 离群值会摧毁常规 INT8 量化？（LLM.int8() 数学剖析）

考虑对称 INT8 量化：将一行激活向量 $x \in \mathbb{R}^d$ 映射到整数 $[-127, 127]$：

$$
s = \frac{\max_{j} |x_j|}{127}, \qquad \hat{x}_j = \operatorname{round}\!\left(\frac{x_j}{s}\right), \qquad \text{dequant}(\hat{x}_j) = s \cdot \hat{x}_j
$$

- **正常情况**（无离群值，$|x_j| \le 3$）：步长 $s \approx 3 / 127 \approx 0.024$，量化误差极小。
- **存在单个 $6\sigma$ 离群通道**（例如某维 $|x_{j^*}| = 60$，其余 99.9% 维度 $|x_j| \le 2$）：整行缩放因子瞬间膨胀 $20\times$ 至 $s = 60 / 127 \approx 0.472$！此时所有正常激活值的有效表示精度被压缩到仅剩 $\pm 4$ 个离散整数档位（不足 3 bit），大量信息直接被舍入为 `0`，引发模型困惑度彻底崩溃！
- **LLM.int8() 的混合精度矩阵分解解法**：由于离群值严格聚集在极少数固定的列索引集合 $\mathcal{O}$（$|\mathcal{O}| \ll d$），可将矩阵乘法无损拆分为两项：
  $$
  X W = \underbrace{X_{:, \mathcal{O}} W_{\mathcal{O}, :}}_{\text{不足 } 0.1\% \text{ 列，保持 FP16 精确计算}} + \underbrace{\operatorname{dequant}\!\left(\operatorname{quant}_{\text{INT8}}(X_{:, \bar{\mathcal{O}}}) \cdot \operatorname{quant}_{\text{INT8}}(W_{\bar{\mathcal{O}}, :})\right)}_{\text{超过 } 99.9\% \text{ 列，高速 INT8 GEMM}}
  $$

### 7.3 Attention Sinks 与 ViT Registers：Softmax 概率单纯形约束的必然产物

将视角从“特征通道轴（Channel Axis）”切换到“词元序列轴（Token Axis）”，同样的机制催生了 **Attention Sinks** 与 **ViT Registers**：

- **根本代数约束**：Softmax 强制每一行注意力权重满足概率单纯形约束 $\sum_{j=1}^{t} p_{ij} = 1$ 且 $p_{ij} \ge 0$。当某个注意力头在当前步**不需要聚合任何语义信息**（希望执行“空操作 / No-op”）时，它无法把所有权重都设为 0，只能把多余的概率质量全部倾倒到一个“垃圾桶 Token”上。
- **LLM 中的表现（StreamingLLM）**：在因果掩码下，序列开头的最初几个 Token（如 `<BOS>`）对**所有后续位置始终可见**，因此被全网自发选作全局 Attention Sink。在滑动窗口流式推理中，只要永久保留开头 4 个 Sink Token 搭配最近 $L$ 个窗口 Token，即使丢弃数百万中间历史 Token，模型困惑度仍稳如磐石。
- **ViT 中的表现（Registers）**：在无因果掩码的图像 Patch 序列中，ViT 自发挑选毫无语义的纯色背景 Patch 充当高范数草稿本/汇聚点（Slide 18 中下图）。显式追加几个无图像输入的可学习 **Register Tokens**，就相当于为模型分配了合法的片上寄存器，背景伪影随即消失。

---

## 8. 超越时间序列：跨模态迁移的工程三问（Slide 42）

将 Transformer 推广至图像（ViT）或图结构（Graph Transformer）时，所有架构设计都收敛为 Slide 42 提出的三个核心系统工程问题：

| 核心工程问题 | Vision Transformer (ViT) 解法 | Graph Transformer 解法 |
| :--- | :--- | :--- |
| **1. 如何控制序列长度 $T$ 使 $O(T^2)$ 可行？** | 将 $H \times W$ 图像切分为 $P \times P$ Patch（如 $224 \times 224$ 按 $16 \times 16$ 切分，使 $T$ 从 $50176$ 锐减至 **$196$**） | 以节点（或子图/超节点）作为 Token；超大图采用局部邻域采样或层次化池化 |
| **2. 如何构造位置编码？** | 2D 正弦编码、2D RoPE 或可学习 2D Patch 嵌入 | 拉普拉斯特征向量（Laplacian Eigenvectors）、随机游走位置编码（RWPE）或节点度编码 |
| **3. 如何构造掩码矩阵 $M$？** | 全双向可见（全 0 掩码），或 Swin Transformer 中的局部窗口掩码 | 邻接矩阵掩码，或在注意力分数上叠加基于**最短路径距离（SPD）**的结构偏置矩阵 |

---

## 9. 深度推导与系统自测题

{% details 自测题 1：量化验证未缩放点积（$d_k = 1024$）导致的 Softmax 梯度消失 %}
**题目**：设单头注意力维度 $d_k = 1024$，序列长度 $T = 4$。假设查询向量 $q$ 与键向量 $k_1, k_2, k_3, k_4$ 各分量独立同分布于 $\mathcal{N}(0, 1)$。
1. 计算未缩放分数 $z_j = q^\top k_j$ 的标准差；若某次采样恰好得到 $z = [32, 0, -16, -32]$，估算 $\operatorname{softmax}(z)$ 的输出向量 $p$ 以及最大元素处的对角梯度 $\frac{\partial p_1}{\partial z_1}$。
2. 若按 $1/\sqrt{d_k}$ 缩放，重新计算 $\tilde{z} = z / \sqrt{d_k}$ 对应的概率分布 $\tilde{p}$ 与对角梯度 $\frac{\partial \tilde{p}_1}{\partial \tilde{z}_1}$，对比二者梯度数量级差异。

**解答**：
1. 由第 2.2 节证明，$\operatorname{Var}(q^\top k_j) = d_k = 1024$，因此标准差 $\sigma = \sqrt{1024} = 32$。
   对于 $z = [32, 0, -16, -32]$，先减去最大值 $32$ 得 $[0, -32, -48, -64]$：
   - $e^{-32} \approx 1.27 \times 10^{-14}$，$e^{-48} \approx 1.43 \times 10^{-21}$，$e^{-64} \approx 1.60 \times 10^{-28}$。
   - 因此 $p_1 = \frac{1}{1 + 1.27 \times 10^{-14} + \cdots} \approx 1 - 1.27 \times 10^{-14}$，$p_2 \approx 1.27 \times 10^{-14}$。
   - 对角梯度：
     $$
     \frac{\partial p_1}{\partial z_1} = p_1 (1 - p_1) \approx 1.27 \times 10^{-14}
     $$
   在 FP16（最小正规数约 $6.1 \times 10^{-5}$）甚至 FP32 累加中，这一梯度实际上已彻底下溢为零！
2. 除以 $\sqrt{1024} = 32$ 后，$\tilde{z} = [1.0,\; 0.0,\; -0.5,\; -1.0]$：
   - 指数值：$e^{1} \approx 2.7183$，$e^{0} = 1$，$e^{-0.5} \approx 0.6065$，$e^{-1} \approx 0.3679$，总和 $Z \approx 4.6927$。
   - 概率分布：$\tilde{p} \approx [0.5793,\; 0.2131,\; 0.1292,\; 0.0784]$。
   - 对角梯度：
     $$
     \frac{\partial \tilde{p}_1}{\partial \tilde{z}_1} = \tilde{p}_1(1 - \tilde{p}_1) \approx 0.5793 \times 0.4207 \approx 0.2437
     $$
   **结论**：缩放因子 $1/\sqrt{d_k}$ 将梯度从 $10^{-14}$ 量级拉回健康的 $0.24$（相差超过 **13 个数量级**），直接决定深层注意力网络能否收敛。
{% enddetails %}

{% details 自测题 2：H100 上的 Llama-3-70B 自回归 Decode 延迟与 KV Cache 容量核算 %}
**题目**：考虑 **Llama-3-70B**（$L = 80$ 层，$d_{\text{model}} = 8192$，$H_q = 64$，$H_{kv} = 8$，$d_k = 128$，参数量 $P \approx 70 \times 10^9$），在 **BF16（$b = 2$ 字节）** 精度下部署于 2 张互联 H100（合计可用 HBM 带宽按 $2 \times 3.35 = 6.70\text{ TB/s}$，合计显存 $160\text{ GB}$）。
1. 模型权重本身占用多少显存？若支持单请求上下文长度 $T = 32768$，该请求的 KV Cache 占多少显存？若改回标准 MHA（$H_{kv} = 64$）会占多少显存？
2. 当批大小 $B = 1$、当前上下文 $T = 32768$ 时，忽略通信开销，单步 Decode 的**理论下界延迟（TPOT, Time Per Output Token）**是多少毫秒？瓶颈在计算还是显存带宽？

**解答**：
1. **显存核算**：
   - 模型权重（BF16）：$70 \times 10^9 \times 2\text{ B} = 140\text{ GB}$（单张 80GB H100 放不下，需 2 卡张量并行）。
   - GQA（$H_{kv} = 8$）单 Token KV Cache：
     $$
     2 \times L \times H_{kv} \times d_k \times b = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ B} = 320\text{ KB/token}
     $$
     在 $T = 32768$ 时：
     $$
     \text{Mem}_{\text{KV, GQA}} = 320\text{ KB} \times 32768 = 10\text{ GiB} \approx 10.74\text{ GB}
     $$
     总显存 $140 + 10.74 \approx 150.7\text{ GB} < 160\text{ GB}$，双卡可容纳！
   - 若为标准 MHA（$H_{kv} = 64$），单 Token 达 $2.5\text{ MB}$，32K 上下文 KV Cache 暴涨至 **$80\text{ GiB} \approx 85.9\text{ GB}$**，总需求达 $226\text{ GB}$，双卡直接 OOM！
2. **单步 Decode 理论延迟下界（Bandwidth-Bound）**：
   - $B = 1$ 时每步必须完整读取 $140\text{ GB}$ 权重 + $10.74\text{ GB}$ KV Cache，总 HBM 读取量 $M \approx 150.74\text{ GB}$。
   - 计算量约为 $2 P + 4 L T H_q d_k \approx 140\text{ GFLOP} + 85.9\text{ GFLOP} \approx 226\text{ GFLOP}$；算术强度 $\text{AI} = 226 / 150.74 \approx 1.5\text{ FLOP/Byte} \ll 295$，**极端受限于显存带宽**。
   - 理论单步延迟下界：
     $$
     t_{\text{TPOT}} \ge \frac{150.74\text{ GB}}{6.70\text{ TB/s}} = \frac{150.74}{6700}\text{ s} \approx 22.5\text{ ms/token} \quad (\text{约 } 44.4\text{ tokens/s})
     $$
   （这也是为何推理系统广泛结合 **INT4/FP8 权重量化**与 **FP8 KV Cache 量化**来直接按比例压缩 HBM 流量并提速 Decode！）
{% enddetails %}

{% details 自测题 3：Multi-Head Attention 常见静音 Bug 诊断与 RoPE 复数验证 %}
**题目**：
1. 某同学在编写 MHA 时漏掉了 `transpose(1, 2)`，直接将投影后的 `q` 从 `(B, T, H * d_k)` 写成了 `q.view(B, H, T, d_k)`，且程序**没有报任何维度错误**正常运行。请问发生了什么静音 Bug？它为什么会彻底毁掉模型？
2. 用复数乘法验证 RoPE 的相对位置不变性：设二维子空间中 $q_m$ 对应复数 $z_q = q_{m,1} + i q_{m,2}$，$k_n$ 对应复数 $z_k = k_{n,1} + i k_{n,2}$，施加旋转因子 $e^{i m\theta}$ 与 $e^{i n\theta}$ 后，证明 $\operatorname{Re}\!\left[(z_q e^{i m\theta})^* (z_k e^{i n\theta})\right]$ 仅依赖于 $(n - m)$。

**解答**：
1. **静音 Bug 剖析（Shape 对得上，语义全错！）**：
   - 在行主序内存中，`(B, T, H * d_k)` 的布局是“先按时间步 $t$ 排列，每个时间步内部紧邻存放 $H$ 个头的向量”。
   - 若直接 `view(B, H, T, d_k)` 而不先 `view(B, T, H, d_k).transpose(1, 2)`，张量会把**不同时间步的向量切碎并错误拼装进同一个头**（例如第 0 个头实际读取的是前 $T/H$ 个时间步的混合切片，第 1 个头读取接下来的 $T/H$ 个时间步），彻底破坏了时间步对齐与因果掩码的对应关系！
   - **自查铁律**：拆头必须严格执行 `view(B, T, H, d_k) -> transpose(1, 2)`；合并头必须严格执行 `transpose(1, 2) -> contiguous() -> view(B, T, H * d_k)`。
2. **RoPE 复数证明**：
   对于两个二维实向量 $a = (a_1, a_2)$ 与 $b = (b_1, b_2)$，其标准实内积恰好等于对应复数的厄米内积实部 $\operatorname{Re}(z_a^* z_b) = a_1 b_1 + a_2 b_2$。
   施加旋转后 $\tilde{z}_q = z_q e^{i m\theta}$，$\tilde{z}_k = z_k e^{i n\theta}$：
   $$
   \operatorname{Re}\!\left[\tilde{z}_q^* \tilde{z}_k\right]
   = \operatorname{Re}\!\left[(z_q e^{i m\theta})^* (z_k e^{i n\theta})\right]
   = \operatorname{Re}\!\left[z_q^* e^{-i m\theta} z_k e^{i n\theta}\right]
   = \operatorname{Re}\!\left[z_q^* z_k \, e^{i (n - m)\theta}\right]
   $$
   展开实部即得 $(q_{m,1} k_{n,1} + q_{m,2} k_{n,2})\cos((n-m)\theta) + (q_{m,2} k_{n,1} - q_{m,1} k_{n,2})\sin((n-m)\theta)$，严格仅依赖相对距离 $(n - m)$，且旋转不改变向量欧几里得范数（$|\tilde{z}_q| = |z_q|$），天然保持了第 2.2 节推导的方差稳定性！
{% enddetails %}
