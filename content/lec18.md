本讲（Lecture 18，Fall 2026，主讲：Tim Dettmers 与 Tianqi Chen，Carnegie Mellon University，授课日期：10/29）聚焦于 **Transformer 架构的系统级代码实现与底层硬件优化**。课程由两部分组成：第一部分通过讲义幻灯片（`L18_pdf.pdf`，共 11 页）逐页解析 Transformer 模块结构、使用 `einsum` 与 `einops` 编写多头自注意力、NVIDIA Blackwell Ultra GPU 与流式多处理器（SM）的硬件架构及存储层次延迟，以及 **FlashAttention** 的分块矩阵乘融合与 **Online Softmax** 推导；第二部分通过现场编程 Notebook（`L18_ipynb.ipynb`）从零用 NumPy 逐步构建单头自注意力、基于批量矩阵乘法（Batch Matrix Multiply）的小批量注意力、多头注意力以及完整 Transformer Block，并与 PyTorch 官方模块逐一数值对齐，最后从系统性能视角审视“高效 Transformer（Efficient Transformers）”的稀疏化与低秩化路线。

---

## 第一部分：讲义幻灯片精讲（`L18_pdf.pdf`）

### Slide 01 · 课程标题：Transformers 的系统实现

![Slide 01：Deep Learning Systems: Algorithms and Implementation — Transformers implementation](/assets/slides/lec18/slide-01.jpg)

- **课程名称**：*Deep Learning Systems: Algorithms and Implementation*（深度学习系统：算法与实现）
- **本讲主题**：*Transformers implementation*（Transformers 的实现）
- **主讲教师**：Tim Dettmers (this time) and Tianqi Chen, Carnegie Mellon University（Tim Dettmers 本讲主讲，与陈天奇共同授课，卡内基梅隆大学）

本讲从算法表达与底层硬件执行两个维度展开，既讨论如何用简洁、无维度歧义的代码构造 Transformer，也解释现代 GPU 存储层次为何成为自注意力算子的性能瓶颈，以及 FlashAttention 如何从数学与硬件协同视角打破这一瓶颈。

---

### Slide 02 · Transformer 模块（Transformer Block）

![Slide 02：Transformer block 数学定义与计算流图](/assets/slides/lec18/slide-02.jpg)

幻灯片标题为 **Transformer block**，给出标准 Transformer 模块的精确递推定义与结构流图：

> 更详细地说，Transformer 模块具有如下形式（*In more detail, the Transformer block has the following form:*）：

$$\tilde{Z} := \mathrm{SelfAttention}(Z^{(i)}W_K, Z^{(i)}W_Q, Z^{(i)}W_V)$$

$$= \mathrm{softmax}\left(\frac{Z^{(i)} W_K W_V^T Z^{(i)^T}}{d^{1/2}}\right) Z^{(i)} W_V$$

$$\tilde{Z} := \mathrm{LayerNorm}(Z^{(i)} + \tilde{Z})$$

$$Z^{(i+1)} := \mathrm{LayerNorm}(\mathrm{ReLU}(\tilde{Z}W_1)W_2 + \tilde{Z})$$

*(注：幻灯片第二行公式分子中印刷的 $W_V^T$ 为排版笔误，与第一行参数列表对应，Query 投影转置应为 $W_Q^T$，即 $\mathrm{softmax}\left(\frac{Z^{(i)} W_K W_Q^T Z^{(i)^T}}{d^{1/2}}\right) Z^{(i)} W_V$。)*

- **作者总结与架构演进说明**：*"A bit complex, but really just self-attention, followed by a linear layer + ReLU, with residual connections and normalization thrown in somewhat arbitrarily (and precisely where these go are often adjusted)"*——表面上看公式有些复杂，但本质上只是“自注意力层 + 两层线性层与 ReLU 激活”，并在其中颇为灵活地穿插了残差连接（Residual Connections）与层归一化（Normalization）；在实际应用中，残差连接和归一化层的精确放置位置经常会被调整（例如后续演化出 Pre-LN 与 Post-LN 等变体）。
- **右侧计算流图解析（自底向上）**：
  1. `Input`（输入 $Z^{(i)}$）兵分两路：一路进入虚线框内的 `Self-attention` 模块，分别线性投影生成 `Q`、`K`、`V`；`Q` 与 `K` 经 `Multiply`（点积与缩放）、`Softmax` 得到注意力权重，再与 `V` 经 `Multiply` 加权输出。
  2. 注意力输出与来自 `Input` 的残差分支汇合后进入 `Normalize`（层归一化，对应 Post-LN 结构）。
  3. 随后进入两层前馈网络 `Feed Forward`（线性层 + ReLU + 线性层），并再次与残差旁路相加，最后经 `Normalize` 得到输出 `Output`（即 $Z^{(i+1)}$）。

---

### Slide 03 · 使用 `einsum` 与 `einops` 编写自注意力

![Slide 03：Self-attention with einsum and einops 代码实现](/assets/slides/lec18/slide-03.jpg)

幻灯片标题为 **Self-attention with einsum and einops**，展示如何结合爱因斯坦求和约定（`einsum`）与声明式维度重排原语（`einops.rearrange`）写出高可读性、无维度歧义的多头自注意力代码：

```python
def self_attention(x, W_qkv, W_o, n_heads):
    # b=batch, s=sequence, h=hidden
    b, s, h = x.shape
    # d=head_dim
    d = h // n_heads
    # o=output
    qkv = einsum('b s h, h o -> b s o', x, W_qkv)
    # kvq axis is labeled in [q|k|v] layout, so unpacking yields q, k, v in that order
    q, k, v = rearrange(qkv, 'b s (kvq heads d) -> kvq b heads s d', kvq=3, heads=n_heads)
    scores = einsum('b heads s d, b heads z d -> b heads s z', q, k) / d**0.5
    attn = scores.softmax(dim=-1)
    out = einsum('b heads s z, b heads z d -> b heads s d', attn, v)
    out = rearrange(out, 'b heads s d -> b s (heads d)')
    out = einsum('b s h, h o -> b s o', out, W_o)
    return out
```

- **语义化维度命名**：`b` 为批大小（batch），`s` 与 `z` 均为序列长度（sequence，分别标记 Query 与 Key/Value 的时间步位置），`h` 为隐藏层总维度（hidden），`d` 为单个注意力头的维度（head_dim = `h // n_heads`），`o` 为线性投影输出维度（output）。
- **单次合并投影与显式拆包**：输入 `x` 与合并权重 `W_qkv` 相乘得到 `qkv` 后，`rearrange` 直接沿着最后一维按照 `(kvq heads d)` 拆分并提升 `kvq` 至最前维，解包出形状均为 `(b, heads, s, d)` 的 `q`、`k`、`v`（按 `[q|k|v]` 布局顺序）。
- **批量缩并与多头重组**：`einsum('b heads s d, b heads z d -> b heads s z', q, k)` 自动在批量维 `(b, heads)` 上执行对 `d` 的内积缩并，省去繁琐的 `transpose`/`swapaxes`；沿 `z` 维计算 `softmax` 后与 `v` 缩并得到 `(b, heads, s, d)`，再通过 `rearrange` 拼接回 `(b, s, h)` 并乘以输出投影矩阵 `W_o`。

---

### Slide 04 · NVIDIA Blackwell Ultra GPU 芯片架构概览

![Slide 04：NVIDIA Blackwell Ultra GPU 系统架构图](/assets/slides/lec18/slide-04.jpg)

幻灯片展示 **NVIDIA Blackwell Ultra GPU** 的完整芯片级硬件架构与互联带宽规格，为后续分析计算与访存瓶颈提供物理背景：

- **主机与多卡高速互联**：
  - 顶部左侧：`x16 PCIe Gen 6`，提供 `256 GB/s CPU Host Interface`（CPU 主机接口）。
  - 顶部中央：`High Bandwidth Interface`，高达 `10TB/s Die-to-Die`（裸片间高带宽互联，对应图中双裸片之间的 `NV-HBI` 总线）。
  - 左侧接口：`NVLink v5`，提供 `1,800 GB/s to NVLink Switch`（面向 NVLink 交换机的片外高速互联）。
  - 右侧接口：`NVLink-C2C`，提供 `900GB/s Coherent CPU-GPU Interface`（一致性 CPU-GPU 直连接口）。
- **算力单元与片内组织**：
  - 顶部右侧：`160 SMs per GPU: 640 Tensor Cores*, 15 PetaFLOPS Dense NVFP4`（每颗 GPU 集成 160 个流式多处理器 SM、640 个张量核心，稠密 NVFP4 算力达 15 PetaFLOPS）。
  - 芯片内部包含 8 个图形处理集群 `GRAPHICS PROCESSOR CLUSTER (GPC)`、集中分布的 `L2 CACHE`、支持多实例虚拟化的 `GIGATHREAD ENGINE WITH MIG CONTROL`（GigaThread 调度引擎），以及 `NVDEC` 视频解码单元；底部左侧标注支持 `Confidential Computing: TEE-I/O Capable`（TEE-I/O 机密计算）。
- **片外高带宽显存（HBM3E）**：
  - 底部右侧：`288GB HBM3E Memory* (12-Hi Stacks, Up to 8 TB/s)`，由位于芯片上下两侧的多组 `HBM CTRL`（HBM 控制器）驱动。
- **系统洞察**：15 PetaFLOPS 的峰值算力与 8 TB/s 的 HBM 显存带宽之间存在接近 2000:1 的算力带宽比（Arithmetic Intensity 要求极高），这意味着任何将大型中间张量反复写回 HBM 的算子都会受限于显存带宽（Memory-Bound）。

---

### Slide 05 · 流式多处理器（SM）与存储层次延迟

![Slide 05：Streaming Multiprocessor (SM) 结构图与各级存储访问延迟](/assets/slides/lec18/slide-05.jpg)

要理解为何标准自注意力在现代 GPU 上会受到严重的显存带宽瓶颈制约（Memory-Bound），必须先明确 **Streaming Multiprocessor（SM）** 的内部微架构及片上、片外存储层次的访存延迟数量级差异。

- **左侧 Blackwell SM 微架构图解析**：
  - 顶部为共享的 `L1 Instruction Cache`（L1 指令缓存）。
  - 核心计算区划分为 **4 个对称子分区**，每个子分区配备：`L0 Instruction Cache`（L0 指令缓存）、`Warp Scheduler (32 thread/clk)`（线程束调度器）、`Dispatch Unit (32 thread/clk)`（分派单元）、`Register File (16,384 x 32-bit)`（64 KB 寄存器文件）、`64KB Tensor Memory (TMEM)`（专用于张量计算的片上存储）、`CUDA CORES`、`TENSOR CORES (5TH GEN)`（第 5 代张量核心）、`LD/ST`（访存单元）与 `SFU`（特殊函数单元，执行指数等超越函数）。
  - 底部为跨子分区共享的 `Tensor Memory Accelerator (TMA)`（张量内存加速器，负责高吞吐异步分块搬运）、`256 KB L1 Data Cache / Shared Memory`（256 KB 统一 L1 数据缓存与片上共享内存）以及 4 个 `Tex` 纹理单元。
- **右侧存储层次与访存延迟（Latency）**：

| 存储层级（Memory Hierarchy） | 典型访存延迟（Latency） | 硬件角色说明 |
| :--- | :--- | :--- |
| **HBM / global memory**（高带宽显存 / 全局显存） | **~700 cycles** | 片外大容量显存，延迟比寄存器高出近三个数量级 |
| **L2 cache / shared memory**（L2 缓存层级） | **~200 to ~400 cycles** | 多 SM 共享片上二级缓存（幻灯片标注区间约 200–400 周期） |
| **L1 cache / shared memory**（L1 缓存 / 片上共享内存） | **~25 cycles** | SM 片上高速 SRAM，支持线程块内协作复用分块数据 |
| **Registers / tensor cores**（寄存器 / 张量核心） | **1 cycle** | 线程私有最高速存储与矩阵乘加计算单元 |

正因为 HBM 全局显存访问延迟（~700 cycles）远高于片上 SRAM（~25 cycles）与寄存器（1 cycle），将巨大的 $T \times T$ 中间注意力矩阵反复写回 HBM 再读出是标准注意力实现的主要性能瓶颈。

---

### Slide 06 · FlashAttention（一）：$Q$ 与 $K$ 的分块矩阵乘法

![Slide 06：FlashAttention 中 Q 与 K 的分块矩阵乘法示意](/assets/slides/lec18/slide-06.jpg)

幻灯片标题为 **FlashAttention**，首先从第一阶段 $Q$ 与 $K$ 的**分块矩阵乘法（Tiled GEMM）**切入：

- **图示组件对应关系**：
  - 左侧绿色矩阵 `Q` 对应 `Matrix A (MxK) Active Row`（当前活跃行分块），内部深绿色块 `A(k)` 沿红色箭头方向 `Loop K` 推进；
  - 上方橙色矩阵 `K` 对应 `Matrix B (KxN) Active Col`（当前活跃列分块），内部深橙色块 `B(k)` 沿红色箭头方向 `Loop K` 同步推进；
  - 右下角蓝色矩阵对应 `Matrix C (MxN) Target Tile`（目标输出分块 `C Tile`，即 $Q K^T$ 注意力得分矩阵中的对应子块）。
- **硬件映射含义**：通过将大矩阵拆分为适配 SM 片上 L1/Shared Memory（~25 cycles）与寄存器容量的子块（Tile），每次仅沿着缩并维 `Loop K` 加载少量 `Q` 和 `K` 分块即可在片上累加计算出目标 `C Tile`，避免重复读取 HBM。

---

### Slide 07 · FlashAttention（二）：串联 $V$ 矩阵的分块输出累加

![Slide 07：FlashAttention 将 QK 分块结果直接乘以 V 的融合数据流](/assets/slides/lec18/slide-07.jpg)

进一步引入值矩阵 `V`，展示 **FlashAttention** 如何将两次连续矩阵乘法（$Q K^T$ 与 $\mathrm{softmax}(\cdot) V$）在片上融合：

- **融合数据流解析**：
  - 左侧蓝色矩阵 `Q` 与上方蓝色矩阵 `K` 产出的注意力分数分块 `C Tile`，不再写回 HBM（~700 cycles），而是**直接留在片上高速存储中**，转化为下一级矩阵乘法的左矩阵 `Matrix A (MxK) Active Row` 中的当前分块 `A(k)`；
  - 随后沿着 `Loop K`（Key/Value 序列维度）同步流式加载上方橙色值矩阵 `V`（`Matrix B (KxN) Active Col`）的对应分块 `B(k)`；
  - 两者直接相乘并累加到右下角最终输出矩阵的 `Target Tile`（`C Tile`）上。
- **核心挑战**：在这两次矩阵乘法的连接处存在一个按行计算的 `softmax` 归一化步骤——若不处理好跨分块的归一化依赖，就无法直接对输出 `C Tile` 进行单遍流式累加。

---

### Slide 08 · FlashAttention（三）：引入 Softmax 归一化分母 `Sum Z`

![Slide 08：FlashAttention 引入 Softmax 归一化分母 Sum Z](/assets/slides/lec18/slide-08.jpg)

在保持左侧分块融合数据流的同时，幻灯片右侧引入了 `Sum Z`，正式写出 Softmax 的归一化形式：

$$\mathrm{softmax}(x)_i = \frac{e^{x_i}}{Z}, \qquad Z = \sum_{j=1}^{N} e^{x_j}.$$

- **融合障碍的数学本质**：Softmax 对第 $i$ 个元素输出的结果不仅取决于当前分块中的分子 $e^{x_i}$，还取决于整行所有 $N$ 个元素的指数和（归一化分母 $Z = \sum_{j=1}^{N} e^{x_j}$）。只有当 `Loop K` 扫描完一整行的全部分块后，最终准确的全局分母 $Z$ 才能确定。

---

### Slide 09 · FlashAttention（四）：Simple Softmax

![Slide 09：FlashAttention 中的 Simple Softmax 分母累加形式](/assets/slides/lec18/slide-09.jpg)

幻灯片在右侧进一步列出 **Simple softmax**（朴素 Softmax）的分母计算形式：

$$Z = \sum_{j} e^{x_j}$$

- **含义与缺陷**：如果仅考虑累加形式，Simple Softmax 的分母 $Z$ 可以通过逐块求指数再相加完成，看似可以直接嵌入 `Loop K` 循环；但直接计算 $e^{x_j}$ 在大输入值下会迅速发生**浮点数上溢（Overflow）**，导致结果变为 `inf` 或 `NaN`，在半精度（FP16/BF16）训练与推理中完全不可用。

---

### Slide 10 · FlashAttention（五）：Stable Softmax

![Slide 10：FlashAttention 中引入最大值平移的 Stable Softmax](/assets/slides/lec18/slide-10.jpg)

为了保证数值稳定性，幻灯片右侧接着给出工业界标准的 **Stable softmax**（数值稳定 Softmax）：

$$m = \max_{j} x_j, \qquad Z = \sum_{j} e^{x_j - m},$$

- **数值稳定机制**：先找出整行的最大值 $m = \max_j x_j$，再将所有元素减去 $m$ 后取指数。由于 $x_j - m \le 0$，因此 $e^{x_j - m} \in (0, 1]$，彻底杜绝了指数上溢风险。
- **与单遍分块的矛盾**：按照常规两遍扫描方式，必须先遍历完整行求得全局最大值 $m$，再进行第二遍遍历计算 $Z$ 与加权和——这看似迫使我们必须先在 HBM 中物化（Materialize）完整的 $T \times T$ 注意力分数矩阵，重新引入高昂的 HBM 读写开销。

---

### Slide 11 · FlashAttention（六）：Online Softmax 递推公式

![Slide 11：FlashAttention 核心推导 —— Online Softmax 重标定递推](/assets/slides/lec18/slide-11.jpg)

幻灯片最终给出破解两遍扫描困境的核心数学工具——**Online softmax**（在线 Softmax）：

$$\underbrace{Z_k^{[m_k]}}_{\text{new } Z,\;\text{new unit}} = \underbrace{Z_{k-1}^{[m_{k-1}]} \cdot e^{m_{k-1} - m_k}}_{\text{old } Z \text{ converted to the new unit}} + \underbrace{e^{x_k - m_k}}_{\text{new term, already in the new unit}}.$$

- **公式逐项拆解**：
  - 记第 $k$ 步（或第 $k$ 个分块）时的当前局部最大值为 $m_k = \max(m_{k-1}, x_k)$；
  - $\underbrace{Z_k^{[m_k]}}_{\text{new } Z,\;\text{new unit}}$：以最新最大值 $m_k$ 作为“新基准单位”计算得到的累积归一化分母；
  - $\underbrace{Z_{k-1}^{[m_{k-1}]} \cdot e^{m_{k-1} - m_k}}_{\text{old } Z \text{ converted to the new unit}}$：将在旧最大值 $m_{k-1}$ 基准下累加得到的部分分母 $Z_{k-1}^{[m_{k-1}]}$，乘以重标定因子 $e^{m_{k-1} - m_k} \le 1$，无损换算到新基准 $m_k$ 下；
  - $\underbrace{e^{x_k - m_k}}_{\text{new term, already in the new unit}}$：当前新项直接以新基准 $m_k$ 计算的指数贡献。
- **对 FlashAttention 的决定性意义**：利用这一精确递推（Rescaling）恒等式，算法无需预先知道整行的全局最大值，即可在单遍 `Loop K` 分块扫描中动态修正分母 $Z$ 并同步按相同比例缩放已累加的输出 `C Tile`。最终，两次矩阵乘与 Softmax 归一化被完整融合在 SM 的片上高速内存与寄存器（1–25 cycles）中完成，彻底消除 $T \times T$ 中间矩阵的 HBM 读写开销。

---

## 第二部分：现场实现 Notebook（`L18_ipynb.ipynb`）

> 官方参考脚本链接：[`https://dlsyscourse.org/lectures/./scripts/transformers.py`](https://dlsyscourse.org/lectures/./scripts/transformers.py)

本 Notebook 将带你逐步剖析自注意力（Self-Attention）与 Transformer 网络的内部实现细节。与循环神经网络（RNN）类似（但与卷积网络不同），Transformer 的实现在底层几乎没有本质上全新的算子——它很大程度上只是对你已在自动微分框架中实现过的基础原语的组合应用。不过，若要实现高效的 Transformer，仍有一个方面需要对我们此前讨论过的内容做轻微推广：**批量版本的矩阵乘法（Batch Matrix Multiply）**。无论是支持小批量（Minibatch）版本的注意力，还是工业界普遍使用的“多头（Multihead）”版本注意力，都离不开批量矩阵乘法。此外，我们还将简要探讨几种提升 Transformer 效率的方法。

---

## 实现自注意力（Implementing Self-Attention）

让我们先从最基础的自注意力实现开始。本质上，它只是实现如下基本公式：

$$Y = \mathrm{softmax}\left(\frac{KQ^T}{\sqrt{d}}\right)V$$

然而按照惯例，工程上通常直接以原始输入 $X$ 为参数来实现自注意力层，而不是将 $K$、$Q$、$V$ 作为已投影好的独立输入传入（即把线性投影层包含在自注意力模块内部，而不是拆到外部单独声明）。此外，通常还会附带一个输出投影权重矩阵 $W_o$（尽管从纯线性代数角度看它理论上可与 $W_V$ 等合并），对整个注意力机制的输出再施加一层线性变换。也就是说，完整的自注意力操作定义为：

$$Y = \left(\mathrm{softmax}\left(\frac{X W_K W_Q^T X^T}{\sqrt{d}}\right) X W_V \right) W_o.$$

我们也可以为每个线性投影加上偏置项（Bias），但这里暂不引入——除了输出投影层外，在 $K/Q/V$ 投影中加偏置在实际中并不常见，且只会增加实现复杂度。

下面来看具体代码实现。

```python
import numpy as np
import torch
import torch.nn as nn
```

```python
def softmax(Z):
    Z = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return Z / Z.sum(axis=-1, keepdims=True)
    
def self_attention(X, mask, W_KQV, W_out):
    K,Q,V = np.split(X@W_KQV, 3, axis=-1)
    attn = softmax(K@Q.swapaxes(-1,-2) / np.sqrt(X.shape[-1]) + mask)
    return attn@V@W_out, attn
```

我们可以将上述实现与 PyTorch 官方的自注意力层 `nn.MultiheadAttention` 进行对比验证（稍后我们会详细讲解“多头”的含义）。请注意：默认情况下（主要是为了与 RNN 及其他序列模型的接口保持一致），`nn.MultiheadAttention` 层*同样*期望输入张量采用 $(T, N, d)$ 布局（即批量维度 $N$ 位于第二维）。但与 RNN 不同，这种维度顺序对自注意力与 Transformer 并不合理：我们在计算自注意力时是跨越所有时间步“并行”执行的，而非像 RNN 那样按时间步顺序串行推进。因此，我们显式传入 `batch_first=True` 参数，使输入采用更自然的 $(N, T, d)$ 维度顺序。

```python
T = 5
M = torch.triu(-float("inf")*torch.ones(T,T),1)
```

```python
T, d = 100, 64
attn = nn.MultiheadAttention(d, 1, bias=False, batch_first=True)
M = torch.triu(-float("inf")*torch.ones(T,T),1)
X = torch.randn(1,T,d)
Y_, A_ = attn(X,X,X, attn_mask=M)
```

```python
Y, A = self_attention(X[0].numpy(), M.numpy(), 
                      attn.in_proj_weight.detach().numpy().T,
                      attn.out_proj.weight.detach().numpy().T)

```

```python
print(np.linalg.norm(A - A_[0].detach().numpy()))
print(np.linalg.norm(Y - Y_[0].detach().numpy()))
```

运行上述误差校验后，注意力矩阵误差 $\|A - A'_0\|_F$ 与输出误差 $\|Y - Y'_0\|_F$ 均处于浮点舍入误差量级（约 $10^{-7}$），证明我们的手工 NumPy 实现与 PyTorch 单头自注意力严格等价。

---

## 基于批量矩阵乘法的小批量处理（Minibatching with Batch Matrix Multiply）

当我们从单个样本扩展到小批量（Minibatch）样本时，自注意力会浮现出一个额外的微妙问题。回想一下，对于小批量中的**每一个样本**，我们都必须计算一次矩阵乘积，例如 $KQ^T$ 项。因此，为了并行处理小批量中的所有样本，我们需要针对批量中的每个样本各自独立执行一次矩阵乘法——这一运算被称为**批量矩阵乘法（Batch Matrix Multiply）**。

乍一看，这似乎没什么新鲜的。诚然，对于多层感知机（MLP），我们可以把整个批量的前向方程合并成一次矩阵乘法；但在卷积神经网络（经过 `im2col` 变换之后）或 RNN 中，难道我们之前不需要批量矩阵乘法吗？

答案其实是否定的——在此之前，我们**从未真正需要过**批量矩阵乘法功能。此前遇到的所有场景本质上都是将一个“批量”张量乘以**同一个共享权重矩阵** $W$。例如在卷积神经网络中，单样本形式为：

$$y = \mathrm{im2col}(x) W$$

在小批量情形下，第 $i$ 个样本满足：

$$y^{(i)} = \mathrm{im2col}\left(x^{(i)}\right) W.$$

这一运算完全可以通过“普通”二维矩阵乘法来完成，只需把多个样本的矩阵在左侧沿行方向纵向堆叠即可：

$$\begin{bmatrix}
y^{(1)} \\ y^{(2)} \\ \vdots \\ y^{(N)}
\end{bmatrix}
= 
\begin{bmatrix}
\mathrm{im2col}\left(x^{(1)}\right) \\
\mathrm{im2col}\left(x^{(2)}\right) \\
\vdots \\
\mathrm{im2col}\left(x^{(N)}\right) \\
\end{bmatrix}
W.$$

这依然只是一次标准的二维矩阵乘法，因此完全可以用你迄今为止搭建的框架（其中矩阵乘法仅作用于 2 维 `NDArray`）来实现。

幸运的是，NumPy 的 `@` 运算符对于维度大于 2（且批量维度兼容）的多维数组，*已经原生支持*批量矩阵乘法。

```python
# illustration of batch matmul
B = np.random.randn(10,3,5,4)
C = np.random.randn(10,3,4,3)
(B@C).shape
```

（上述代码输出 `(10, 3, 5, 3)`，即对前两个批量维度 `(10, 3)` 上的共 30 对 `(5, 4)` 与 `(4, 3)` 矩阵各自独立执行矩阵乘法。）

让我们看看它在自注意力层中的表现。事实上，由于我们在前面的实现中审慎地使用了 `axis=-1` 和 `swapaxes(-1, -2)` 这类相对末尾维度的索引写法，我们的 `self_attention` 函数无需任何修改即可**完全原样**工作在小批量输入上。

```python
N = 10
M = torch.triu(-float("inf")*torch.ones(T,T),1)
X = torch.randn(N,T,d)
Y_, A_ = attn(X,X,X, attn_mask=M)
```

```python
Y, A = self_attention(X.numpy(), M.numpy(),
                      attn.in_proj_weight.detach().numpy().T, 
                      attn.out_proj.weight.detach().numpy().T)
```

```python
print(np.linalg.norm(A - A_.detach().numpy()))
print(np.linalg.norm(Y - Y_.detach().numpy()))
```

---

## 多头注意力（Multihead Attention）

实际工程中的注意力机制几乎全部采用**多头注意力（Multihead Attention）**。它的核心思想非常直观：在 $K$、$Q$、$V$ 的不同特征子集（子空间）上并行运行多组独立的自注意力机制，然后将各组输出拼接在一起。形式化地，我们将 $K$（以及同理对 $Q$ 和 $V$）沿特征维划分为 $\mathrm{heads}$ 份：

$$K = \begin{bmatrix} K_1 & K_2 & \cdots & K_{\mathrm{heads}} \end{bmatrix}$$

接着对每个头 $i \in \{1, \dots, \mathrm{heads}\}$ 分别计算缩放点积自注意力输出：

$$Y_i = \mathrm{softmax}\left(\frac{K_i Q_i^T}{\sqrt{d/\mathrm{heads}}}\right)V_i$$

最后将所有头的输出沿特征维拼接，并乘以输出投影矩阵 $W_o$ 得到最终输出：

$$Y = \begin{bmatrix} Y_1 & Y_2 & \cdots & Y_{\mathrm{heads}} \end{bmatrix} W_o.$$

多头注意力的优势在于：如果直接对高维隐藏状态（即 $d$ 很大）施加单一自注意力层，会造成隐藏层中大量信息的浪费。回想一下，单头注意力矩阵中的每个权重项都取决于标量内积 $k_t^T q_s$。当 $k_t$ 与 $q_s$ 维度很高时，它们之间丰富的“内部结构”最终都会被压缩为单一一个标量加权系数。通过将特征维拆分为多个子空间并计算多组不同的注意力矩阵，每一组分别对 $V$ 的不同维度切片进行加权聚合，我们就能避免这种信息坍缩问题，并在实践中取得显著更优的模型性能。不过需要注意，注意力头数（`heads`）与隐藏维度 $d$ 之间的“最佳”权衡目前在很大程度上仍属于经验启发式选择。

```python
def multihead_attention(X, mask, heads, W_KQV, W_out):
    N,T,d = X.shape
    K,Q,V = np.split(X@W_KQV, 3, axis=-1)
    K,Q,V = [a.reshape(N,T,heads,d//heads).swapaxes(1,2) for a in (K,Q,V)]
    
    attn = softmax(K@Q.swapaxes(-1,-2) / np.sqrt(d//heads) + mask)
    return (attn@V).swapaxes(1,2).reshape(N,T,d) @ W_out, attn
```

下面将其与 4 头 PyTorch `nn.MultiheadAttention` 进行数值比对：

```python
heads = 4
attn = nn.MultiheadAttention(d, heads, bias=False, batch_first=True)
Y_, A_ = attn(X,X,X, attn_mask=M)
```

```python
Y, A = multihead_attention(X.numpy(), M.numpy(), 4,
                           attn.in_proj_weight.detach().numpy().T, 
                           attn.out_proj.weight.detach().numpy().T)
```

```python
A_.shape
```

```python
A.shape
```

（这里 `A_.shape` 为 `(10, 100, 100)`，而 `A.shape` 为 `(10, 4, 100, 100)`，因为 PyTorch 的 `nn.MultiheadAttention` 默认开启 `average_attn_weights=True`，返回跨所有注意力头取平均后的权重矩阵，因此校验注意力权重时需取 `A.mean(1)`。）

```python
print(np.linalg.norm(Y - Y_.detach().numpy()))
print(np.linalg.norm(A.mean(1) - A_.detach().numpy()))
```

---

## 完整 Transformer 模块（Transformer Block）

最后，我们将上述全部组件组装成一个完整的 Transformer 模块（Transformer Block）。一个标准的 Transformer 模块本质上就是：一层多头自注意力层，配合残差连接（Residual Layer）与层归一化（Layer Norm）；随后接一个两层前馈神经网络（Feedforward Network），再配合第二组残差连接与层归一化。我们仅需寥寥几行代码即可完成实现。请注意：在“真实”生产实现中，层归一化（LayerNorm）等组件还包含可学习的缩放（Scale）与偏置（Bias）参数，以赋予模型更强的表达能力；而我们这里展示的无仿射参数版本仅在模型初始化状态（$\gamma=1, \beta=0$）下与 PyTorch 模块输出完全一致。

```python
def layer_norm(Z, eps):
    return (Z - Z.mean(axis=-1, keepdims=True)) / np.sqrt(Z.var(axis=-1, keepdims=True) + eps)
    
def relu(Z):
    return np.maximum(Z,0)

def transformer(X, mask, heads, W_KQV, W_out, W_ff1, W_ff2, eps):
    Z = layer_norm(multihead_attention(X, mask, heads, W_KQV, W_out)[0] + X, eps)
    return layer_norm(Z + relu(Z@W_ff1)@W_ff2, eps)
```

下面与 PyTorch 的 `nn.TransformerEncoderLayer` 进行数值一致性验证（将两层线性层的偏置清零，关闭 Dropout，并设置 `batch_first=True`）：

```python
trans = nn.TransformerEncoderLayer(d, heads, dim_feedforward=128, dropout=0.0, batch_first=True)
trans.linear1.bias.data.zero_()
trans.linear2.bias.data.zero_();
Y_ = trans(X, M)
```

```python
Y = transformer(X.numpy(), M.numpy(), heads,
                trans.self_attn.in_proj_weight.detach().numpy().T, 
                trans.self_attn.out_proj.weight.detach().numpy().T,
                trans.linear1.weight.detach().numpy().T,
                trans.linear2.weight.detach().numpy().T,
                trans.norm1.eps)

```

```python
print(np.linalg.norm(Y - Y_.detach().numpy()))
```

---

## 关于“高效 Transformer”的思考（The Question for "Efficient Transformers"）

自 Transformer 架构问世以来，学界与工业界涌现了数不胜数的所谓“高效（Efficient）”变体。正如我们所见，标准 Transformer 的核心缺陷在于必须显式构造 $T \times T$ 的注意力矩阵并将其与 $V$ 相乘，这一过程的时间复杂度为 $O(T^2 d)$：

$$\mathrm{softmax}\left(\frac{KQ^T}{\sqrt{d}}\right)V$$

当序列长度 $T$ 远大于隐藏维度 $d$（例如超长文本或长序列建模场景）时，这一平方级开销就会变得极为昂贵。

总体而言，加速注意力机制主要有两条经典思路：尝试用**稀疏性（Sparsity）**或**低秩（Low Rank）**结构来近似表示注意力矩阵

$$A = \mathrm{softmax}\left(\frac{KQ^T}{\sqrt{d}}\right).$$

在一般情况下，该矩阵既非稀疏也非低秩。但我们可以直接人为规定只计算注意力权重矩阵中的一个子集，从而减少需要执行的内积次数——这正是所谓“稀疏注意力（Sparse Attention）”层的基础（类似方法已被多次提出，例如 [Generating Long Sequences with Sparse Transformers (arXiv:1904.10509)](https://arxiv.org/abs/1904.10509) 便是其中代表）。另一种思路是尝试利用几何性质自动推断某种硬稀疏结构，例如借助三角不等式或其他度量界（因为本质上我们在计算不同时间步的 $x$ 之间的某种相似度度量）。

另一条路线则是尝试以**低秩（Low Rank）**形式表示 $A$。为了理解这种做法的吸引力，不妨考虑完全去掉 Softmax、退化为如下线性形式的“注意力”层：

$$\left(\frac{KQ^T}{\sqrt{d}}\right)V$$

在这种情况下，如果 $T \gg d$，我们可以利用矩阵乘法的结合律改变计算顺序，改为先算右侧的 $Q^T V$ 再左乘 $K$，即 $K(Q^T V)$。如此一来，计算复杂度从 $O(T^2 d)$ 骤降至 $O(T d^2)$，在长序列下可能小上几个数量级。事实上，确有不少论文直接主张采用这种线性核化注意力，或者尝试寻找真实注意力权重的低秩分解近似以达到类似效果。

在面对所有这些“高效”替代方案时（如果你一直关注 Transformer 文献，想必已经见过*铺天盖地*的同类论文），最需要牢记的系统原则是：**在同等模型性能水平下，结合真实硬件上的实际执行速度，它们究竟是否真的更高效？** 根据当前对整个领域的最佳工程认知可以归结为两点：（1）对于需要极长历史上下文的模型，**显式稀疏自注意力**在实践中确实具有一定价值；（2）绝大多数依赖低秩结构或自动推断稀疏结构的“高效 Transformer”机制，在真实硬件执行中相比传统标准注意力并未带来实质性的整体收益。
