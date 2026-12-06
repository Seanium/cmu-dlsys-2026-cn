本讲（CMU 10-414 / 10-714 Fall 2026，Lecture 18，主讲：Tim Dettmers、Tianqi Chen）承接 [第 17 讲](../lec17/) 的注意力机制理论，聚焦 **Transformer 的工程实现与 GPU 硬件协同优化**。内容涵盖两部分：讲义幻灯片依次解析 Transformer 模块的数学表达、基于 `einsum` 与 `einops` 的多头自注意力实现、NVIDIA Blackwell Ultra GPU 与流式多处理器（SM）的存储层次延迟，以及 **FlashAttention** 的分块算子融合与 **Online Softmax** 推导；实战 Notebook（`L18_ipynb.ipynb`）则用纯 NumPy 从零实现单头自注意力、基于批量矩阵乘法（Batch Matrix Multiply）的小批量注意力、多头注意力及完整 Transformer Block，与 PyTorch 官方模块逐项数值对齐，最后从实际执行速度出发评估稀疏与低秩等“高效 Transformer”路线。

---

## 一、Transformer 模块与张量表达（Slides 01–03）

### Slide 01 · 课程标题：Transformers 的系统实现

![Slide 01：Deep Learning Systems: Algorithms and Implementation — Transformers implementation](/assets/slides/lec18/slide-01.jpg)

- **课程名称**：*Deep Learning Systems: Algorithms and Implementation*（深度学习系统：算法与实现）
- **本讲主题**：*Transformers implementation*（Transformers 的实现）
- **授课教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen，Carnegie Mellon University（卡内基梅隆大学）
- **页码**：1

本讲从高层张量编程抽象与底层 GPU 存储层次两条主线切入，说明如何写出简洁且无维度歧义的 Transformer 代码，并解释 FlashAttention 如何通过分块融合与在线归一化突破显存带宽瓶颈。

### Slide 02 · Transformer 模块的定义与计算流图

![Slide 02：Transformer block 数学定义与计算流图](/assets/slides/lec18/slide-02.jpg)

幻灯片标题为 **Transformer block**（Transformer 模块），右侧给出对应计算流图，左侧给出详细数学形式与架构评述：

> 更详细地说，Transformer 模块具有如下形式（*In more detail, the Transformer block has the following form:*）：

$$
\tilde{Z} := \mathrm{SelfAttention}\!\left(Z^{(i)}W_K,\; Z^{(i)}W_Q,\; Z^{(i)}W_V\right)
$$

$$
= \mathrm{softmax}\!\left(\frac{Z^{(i)} W_K W_V^T Z^{(i)^T}}{d^{1/2}}\right) Z^{(i)} W_V
$$

$$
\tilde{Z} := \mathrm{LayerNorm}\!\left(Z^{(i)} + \tilde{Z}\right)
$$

$$
Z^{(i+1)} := \mathrm{LayerNorm}\!\left(\mathrm{ReLU}\!\left(\tilde{Z}W_1\right)W_2 + \tilde{Z}\right)
$$

> **勘误注**：原幻灯片第二行公式分子中印刷的 $W_V^T$ 属于排版笔误；对照第一行的输入参数 $(Z^{(i)}W_K, Z^{(i)}W_Q, Z^{(i)}W_V)$，此处应为 Query 投影矩阵的转置 $W_Q^T$，即 $\mathrm{softmax}\!\left(\frac{Z^{(i)} W_K W_Q^T Z^{(i)^T}}{d^{1/2}}\right) Z^{(i)} W_V$。

- **底部评述翻译**：*“A bit complex, but really just self-attention, followed by a linear layer + ReLU, with residual connections and normalization thrown in somewhat arbitrarily (and precisely where these go are often adjusted)”*——表面上公式略显繁琐，但本质上就是“自注意力层，接两层线性层与 ReLU 激活”，并在其中颇为灵活地穿插了残差连接（Residual Connections）与归一化（Normalization），而且在实际模型设计中，这两者的精确安放位置经常会被调整（例如经典 Post-LN 与现代大语言模型普遍采用的 Pre-LN 变体）。
- **右侧计算流图解析（自底向上）**：
  1. `Input`（输入 $Z^{(i)}$）兵分两路：左侧引出一条残差旁路，主路径进入虚线框 `Self-attention`。
  2. 在 `Self-attention` 内部，输入分别经过线性投影得到 `Q`、`K`、`V`；`Q` 与 `K` 先经 `Multiply`（点积并按 $d^{1/2}$ 缩放）和 `Softmax` 生成注意力权重矩阵，再与 `V` 共同进入上方 `Multiply` 完成加权聚合。
  3. 离开 `Self-attention` 后，主输出与来自 `Input` 的残差分支汇合，送入第一个 `Normalize`（层归一化，输出 $\tilde{Z}$）。
  4. 随后再次分出一条左侧残差旁路，主路径进入 `Feed Forward`（两层前馈网络 $\mathrm{ReLU}(\tilde{Z}W_1)W_2$），两者相加后经第二个 `Normalize` 得到最终 `Output`（即 $Z^{(i+1)}$）。

### Slide 03 · 使用 `einsum` 与 `einops` 实现多头自注意力

![Slide 03：Self-attention with einsum and einops 代码实现](/assets/slides/lec18/slide-03.jpg)

幻灯片标题为 **Self-attention with einsum and einops**（使用 `einsum` 与 `einops` 编写自注意力），展示了如何用爱因斯坦求和约定（`einsum`）和声明式张量重排原语（`einops.rearrange`）写出紧凑、自解释的多头自注意力代码：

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

- **代码逐行解析**：
  1. **语义化维度命名**：`b` 表示批大小（batch），`s` 与 `z` 均表示序列长度（sequence，用不同字母区分 Query 位置 `s` 与 Key/Value 位置 `z`），`h` 表示总隐藏维度（hidden），`d = h // n_heads` 表示单头维度（head_dim），`o` 表示线性层输出维度（output）。
  2. **合并 QKV 投影与显式解包**：`x` 通过单次矩阵乘 `W_qkv`（形状 `(h, 3 * h)`）一次性生成拼接张量 `qkv`，减少核函数启动次数；随后 `rearrange` 将最后一维按 `(kvq heads d)` 拆分并把 `kvq=3` 提升到第 0 维，按 `[q|k|v]` 布局直接解包出形状均为 `(b, heads, s, d)` 的 `q`、`k`、`v`。
  3. **多头批量缩并**：`einsum('b heads s d, b heads z d -> b heads s z', q, k)` 自动在批量维 `(b, heads)` 上沿 `d` 维执行内积，无需手动 `transpose`/`swapaxes`，除以 `d**0.5` 后沿最后一维 `z` 做 `softmax`。
  4. **值聚合与输出投影**：`attn` 与 `v` 沿 `z` 维缩并得到 `(b, heads, s, d)`，再经 `rearrange` 合并回 `(b, s, h)`，最后乘以输出权重矩阵 `W_o` 返回结果。

---

## 二、现代 GPU 架构与存储层次瓶颈（Slides 04–05）

### Slide 04 · NVIDIA Blackwell Ultra GPU 芯片架构

![Slide 04：NVIDIA Blackwell Ultra GPU 系统架构图](/assets/slides/lec18/slide-04.jpg)

幻灯片标题为 **NVIDIA Blackwell Ultra GPU**，展示了新一代数据中心 GPU 的双裸片封装架构与全链路带宽规格，为后续分析自注意力的访存瓶颈奠定硬件背景：

- **主机、片间与多卡互联接口**：
  - **左上角**：`x16 PCIe Gen 6`，提供 `256 GB/s CPU Host Interface`（连接片内 `PCIE GEN 6` 控制器，面向主机 CPU 接口）。
  - **正上方**：`High Bandwidth Interface`，提供 `10TB/s Die-to-Die`（片内中央对称排布的两条 `NV-HBI` 裸片间高带宽互联总线，将左右两颗硅片无缝桥接为单一逻辑 GPU）。
  - **左侧**：`NVLink v5`，提供 `1,800 GB/s to NVLink Switch`（连接 `NV LINK` 物理层，面向多卡交换网络）。
  - **右侧**：`NVLink-C2C`，提供 `900GB/s Coherent CPU-GPU Interface`（连接 `NV LINK C2C` 模块，提供内存一致性 CPU-GPU 直连）。
  - **左下角**：`Confidential Computing: TEE-I/O Capable`（支持 TEE-I/O 硬件级机密计算）。
- **片内计算集群与控制引擎**：
  - **右上角**：`160 SMs per GPU: 640 Tensor Cores*, 15 PetaFLOPS Dense NVFP4`（单颗 GPU 集成 160 个流式多处理器 SM、640 个张量核心，稠密 NVFP4 峰值算力高达 15 PetaFLOPS）。
  - **双裸片对称布局**：全片共包含 **8 个图形处理集群** `GRAPHICS PROCESSOR CLUSTER (GPC)`（每颗裸片上下各 2 个）、**4 组片上二级缓存** `L2 CACHE`（每颗裸片 2 组，夹于 GPC 之间）、**2 套调度引擎** `GIGATHREAD ENGINE WITH MIG CONTROL`（支持多实例 GPU 切分）以及 **2 个视频解码器** `NVDEC`。
- **片外高带宽显存（HBM3E）**：
  - **右下角**：`288GB HBM3E Memory* (12-Hi Stacks, Up to 8 TB/s)`（12 层堆叠 HBM3E，总容量 288 GB、峰值带宽最高 8 TB/s），由芯片上下边缘共 8 组 `HBM CTRL`（HBM 内存控制器）驱动。
- **核心硬件矛盾**：15 PetaFLOPS（NVFP4）峰值算力与 8 TB/s HBM 带宽的比值高达约 **1,875 FLOPs/Byte**。算力增长速度远超显存带宽增长，任何频繁将大规模中间矩阵（如 $T \times T$ 注意力矩阵）写回 HBM 再读回的算子，都会严重受限于显存带宽（Memory-Bound），导致张量核心大量空转。

### Slide 05 · 流式多处理器（SM）微架构与各级访存延迟

![Slide 05：Streaming Multiprocessor (SM) 结构图与各级存储访问延迟](/assets/slides/lec18/slide-05.jpg)

幻灯片标题为 **Streaming Multiprocessor (SM)**，左侧拆解单颗 Blackwell SM 的内部微架构，右侧给出 GPU 存储层次从片外到寄存器级的访问延迟数量级：

- **左侧 SM 微架构图解析（自顶向下）**：
  - **顶部共享缓存**：`L1 Instruction Cache`（一级指令缓存）。
  - **4 个对称处理子分区（2×2 阵列）**，每个子分区包含：
    - `L0 Instruction Cache`（零级指令缓存）
    - `Warp Scheduler (32 thread/clk)`（线程束调度器，每周期发射 32 线程）与 `Dispatch Unit (32 thread/clk)`（指令分派单元）
    - `Register File (16,384 x 32-bit)`（单分区 64 KB 寄存器文件，全 SM 共 256 KB）
    - `64KB Tensor Memory (TMEM)`（Blackwell 新增的专用张量片上存储，全 SM 共 256 KB）
    - 并列排布的 `CUDA CORES` 与 `TENSOR CORES (5TH GEN)`（第 5 代张量核心）
    - 底部一排共 8 个 `LD/ST`（加载/存储单元）与 1 个 `SFU`（特殊函数单元，负责计算指数 `exp` 等超越函数）
  - **底部共享数据通道**：
    - `Tensor Memory Accelerator (TMA)`（张量内存加速器，硬件加速多维分块异步搬运）
    - `256 KB L1 Data Cache / Shared Memory`（统一的 256 KB L1 数据缓存与片上共享内存）
    - 4 个 `Tex`（纹理单元）
- **右侧存储层次与访存延迟原文对照**：

| 幻灯片原文层级 | 典型访存延迟 | 中文说明与硬件角色 |
| :--- | :--- | :--- |
| **HBM / global memory** | **~700 cycles** | 高带宽片外显存 / 全局内存；容量最大，但延迟比寄存器高出近三个数量级 |
| **L2 cache / shared memory** | **~200 to ~400 cycles** | 二级缓存（跨全部 SM 共享的片上缓存；注：硬件上各 SM 私有 Shared Memory 位于下方 ~25 周期的片上 SRAM 层级） |
| **L1 cache / shared memory** | **~25 cycles** | SM 片上 L1 数据缓存与共享内存（高速 SRAM），支持线程块内协作复用分块 |
| **Registers / tensor cores** | **1 cycle** | 线程私有寄存器与张量核心，单周期访问，是最高吞吐计算所在层级 |

正是 **~700 cycles（HBM）** 与 **~25 cycles（SRAM）/ 1 cycle（寄存器）** 之间数十到数百倍的延迟鸿沟，决定了高性能注意力实现必须尽量把中间计算留在 SM 片上，避免往返 HBM。

---

## 三、FlashAttention 与 Online Softmax 推导（Slides 06–11）

以下六页幻灯片以逐步递进的动画形式，完整呈现 **FlashAttention** 如何通过**分块矩阵乘融合**与 **Online Softmax** 消除 $T \times T$ 注意力矩阵的 HBM 读写。

### Slide 06 · FlashAttention：$Q$ 与 $K$ 的分块矩阵乘法

![Slide 06：FlashAttention 中 Q 与 K 的分块矩阵乘法示意](/assets/slides/lec18/slide-06.jpg)

幻灯片标题为 **FlashAttention**，首先展示第一阶段 $Q$ 与 $K$ 的**分块矩阵乘法**（Tiled GEMM）：

- **图示元素对应**：
  - **左下绿色网格 `Q`**：标注为 `Matrix A (MxK) Active Row`（当前活跃行带）。深绿色子块 `A(k)` 沿红色箭头 `Loop K` 从左向右依次滑过该行带。
  - **上方橙色网格 `K`**：标注为 `Matrix B (KxN) Active Col`（当前活跃列带）。深橙色子块 `B(k)` 沿红色箭头 `Loop K` 从上向下同步滑过该列带。
  - **右下蓝色网格（输出 $QK^T$）**：标注为 `Matrix C (MxN) Target Tile`（目标输出分块），深蓝色子块 `C Tile` 位于活跃行与活跃列的交点（由两条虚线对齐标出）。
- **分块收益**：每次仅将少量适配片上 L1/Shared Memory（~25 cycles）与寄存器（1 cycle）的 `A(k)` 和 `B(k)` 块读入 SM，沿缩并维度 `Loop K` 逐步累加得到目标 `C Tile`，显著减少对 HBM（~700 cycles）的重复访存。

### Slide 07 · FlashAttention：片上融合串联 $V$ 的分块累加

![Slide 07：FlashAttention 将 QK 分块结果直接乘以 V 的融合数据流](/assets/slides/lec18/slide-07.jpg)

在 Slide 06 的基础上引入值矩阵 `V`，展示 **FlashAttention** 的核心系统思想——**将两次连续矩阵乘法在片上融合，不再把中间注意力矩阵写回 HBM**：

- **五组网格的融合数据流**：
  - **最左侧蓝色网格 `Q`** 与 **中上方蓝色网格 `K`**：各自高亮当前参与计算的分块（图中沿用蓝色子块标示），两者相乘在片上即时生成注意力分数块。
  - **中下方绿色网格**：此刻代表刚刚在片上算出的中间注意力矩阵，直接充当第二级矩阵乘法的左矩阵 `Matrix A (MxK) Active Row`；随着 `Loop K`（此时沿 Key/Value 序列维度推进），当前分块 `A(k)` 无需落盘 HBM，直接保留在 SM 片上 SRAM/寄存器中。
  - **右上方橙色网格 `V`**：充当第二级矩阵乘法的右矩阵 `Matrix B (KxN) Active Col`，沿 `Loop K` 同步流式加载对应的 Value 子块 `B(k)`。
  - **右下方蓝色网格**：代表最终注意力输出矩阵 `Matrix C (MxN) Target Tile`，每个分块乘积 `A(k) @ B(k)` 直接累加到目标 `C Tile` 上。
- **关键难题**：两级矩阵乘法之间还夹着按整行计算的 `softmax` 归一化；如果不解决跨分块的 Softmax 依赖，就无法在不物化整行分数的前提下直接完成单遍累加。

### Slide 08 · FlashAttention：引入 Softmax 归一化分母 `Sum Z`

![Slide 08：FlashAttention 引入 Softmax 归一化分母 Sum Z](/assets/slides/lec18/slide-08.jpg)

左侧保留完整的五网格片上融合数据流，右侧新增第一行推导 **Sum Z**，明确点出 Softmax 的全局归一化依赖：

$$
\mathrm{softmax}(x)_i = \frac{e^{x_i}}{Z}, \qquad Z = \sum_{j=1}^{N} e^{x_j}.
$$

- **融合障碍的本质**：Softmax 的每个输出分量不仅依赖当前元素 $x_i$，还依赖整行所有 $N$ 个元素构成的归一化分母 $Z = \sum_{j=1}^N e^{x_j}$。在沿 `Loop K` 分块流式扫描的过程中，尚未遍历到后续分块时，整行的真实分母 $Z$ 还是未知的。

### Slide 09 · FlashAttention：Simple Softmax 的分母形式

![Slide 09：FlashAttention 中的 Simple Softmax 分母累加形式](/assets/slides/lec18/slide-09.jpg)

左侧融合示意图与右侧第一行 **Sum Z**（$\mathrm{softmax}(x)_i = \frac{e^{x_i}}{Z},\; Z = \sum_{j=1}^{N} e^{x_j}$）保持不变，右侧新增第二行 **Simple softmax**（朴素 Softmax）：

$$
Z = \sum_{j} e^{x_j}
$$

- **直觉与致命缺陷**：如果只看求和结构，朴素 Softmax 的分母 $Z$ 似乎天然支持流式逐项累加（边扫描分块边把 $e^{x_j}$ 加进 $Z$，最后再统一除以 $Z$）。但在实际浮点运算中（尤其是 FP16 / BF16 半精度），直接计算 $e^{x_j}$ 在 $x_j$ 较大时会立刻发生**数值上溢（Overflow）**，产生 `inf` 或 `NaN`，因此 Simple Softmax 在工程上不可用。

### Slide 10 · FlashAttention：Stable Softmax 与数值稳定性

![Slide 10：FlashAttention 中引入最大值平移的 Stable Softmax](/assets/slides/lec18/slide-10.jpg)

左侧融合示意图与右侧前两行（**Sum Z**、**Simple softmax**）保持不变，右侧新增第三行 **Stable softmax**（数值稳定 Softmax）：

$$
m = \max_{j} x_j, \qquad Z = \sum_{j} e^{x_j - m},
$$

- **数值稳定原理**：先求整行最大值 $m = \max_j x_j$，再对每个元素减去 $m$ 后取指数。因为 $x_j - m \le 0$，所以 $e^{x_j - m} \in (0, 1]$，彻底消除上溢风险，且分子分母同乘 $e^{-m}$ 保持数学结果严格不变。
- **与单遍融合的矛盾**：标准 Stable Softmax 需要**两遍扫描**整行——第一遍求全局最大值 $m$，第二遍才能用 $m$ 计算 $e^{x_j - m}$、分母 $Z$ 以及与 $V$ 的加权和。若按传统做法先算完完整 $QK^T$ 存回 HBM 再做两遍扫描，就会破坏 Slide 07 的片上融合目标。

### Slide 11 · FlashAttention：Online Softmax 在线重标定递推

![Slide 11：FlashAttention 核心推导 —— Online Softmax 重标定递推](/assets/slides/lec18/slide-11.jpg)

左侧融合示意图与右侧前三行（**Sum Z**、**Simple softmax**、**Stable softmax**）保持不变，右侧底部给出破局的核心公式 **Online softmax**（在线 Softmax）：

$$
\underbrace{Z_k^{[m_k]}}_{\text{new } Z,\;\text{new unit}} = \underbrace{Z_{k-1}^{[m_{k-1}]} \cdot e^{m_{k-1} - m_k}}_{\text{old } Z \text{ converted to the new unit}} + \underbrace{e^{x_k - m_k}}_{\text{new term, already in the new unit}}.
$$

- **公式逐项翻译与含义**：
  - 维护截至第 $k$ 步（或第 $k$ 个分块）的当前局部最大值 $m_k = \max(m_{k-1}, x_k)$；
  - $\underbrace{Z_k^{[m_k]}}_{\text{new } Z,\;\text{new unit}}$（**新的 $Z$，采用新基准单位**）：以更新后的最大值 $m_k$ 为基准的累积归一化分母；
  - $\underbrace{Z_{k-1}^{[m_{k-1}]} \cdot e^{m_{k-1} - m_k}}_{\text{old } Z \text{ converted to the new unit}}$（**将旧的 $Z$ 换算到新基准单位**）：把此前在旧最大值 $m_{k-1}$ 基准下累计的分母乘以重标定因子 $e^{m_{k-1} - m_k} \le 1$，无损对齐到新基准 $m_k$；
  - $\underbrace{e^{x_k - m_k}}_{\text{new term, already in the new unit}}$（**新加入的项，已处于新基准单位下**）：当前元素直接减去最新最大值 $m_k$ 后取指数并累加。
- **单遍融合闭环**：由于注意力输出累加器（分子 $\sum_j e^{x_j - m_k} v_j$）与分母 $Z_k^{[m_k]}$ 具有完全相同的指数平移基准，每当新分块更新局部最大值 $m_k$ 时，只需同步将片上寄存的旧输出累加块 `C Tile` 与旧分母 $Z_{k-1}$ 一同乘以 $e^{m_{k-1} - m_k}$ 再加上当前分块贡献，最后在 `Loop K` 结束时除以最终 $Z$ 即可。由此，FlashAttention 在**严格等价于标准精确注意力**的前提下，将 $QK^T$、Stable Softmax 与 $\times V$ 完全融合于 SM 片上 SRAM 与寄存器中单遍完成，把 HBM 显存占用从 $O(T^2)$ 降至 $O(T)$ 并大幅减少 HBM 读写流量。

---

## 四、实战 Notebook 精讲：从零实现 Transformer（`L18_ipynb.ipynb`）

本 Notebook 将逐步拆解自注意力与 Transformer 网络的内部代码实现。与循环神经网络（RNN）类似（但与卷积网络不同），Transformer 的底层实现几乎没有本质上全新的算子——很大程度上只是对自动微分框架中已有基础原语的组合调用。不过，若要写出高效的 Transformer，仍有一项此前讨论过的基础运算需要轻微推广：**批量矩阵乘法**（Batch Matrix Multiply）。无论是支持小批量（Minibatch）输入，还是工业界标配的多头（Multihead）注意力，都依赖这一运算。文末还将简要评述几种旨在提升 Transformer 效率的近似方法。

### 1. 实现自注意力（Implementing Self-Attention）

先从最基础的自注意力实现出发。本质上，它只需计算如下核心方程：

$$
Y = \mathrm{softmax}\!\left(\frac{KQ^T}{\sqrt{d}}\right)V
$$

但按工程惯例，自注意力层通常直接接收原始输入 $X$，而把线性投影矩阵 $W_K, W_Q, W_V$ 封装在层内部（而不是在外部单独建线性层再传入 $K, Q, V$）。同时，通常还会附带一个输出投影矩阵 $W_o$（尽管从线性代数角度看它理论上可并入前面投影中），对整个注意力模块的输出再做一次线性变换。完整操作写作：

$$
Y = \left(\mathrm{softmax}\!\left(\frac{X W_K W_Q^T X^T}{\sqrt{d}}\right) X W_V \right) W_o.
$$

也可以为这些线性投影加入偏置项（Bias），但除了输出投影层外，在 $K/Q/V$ 投影中使用偏置在实际架构中并不常见，只会徒增代码复杂度，这里暂不引入。

导入依赖并实现数值稳定 `softmax` 与 `self_attention`：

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

> **实现细节注**：Notebook 采用 $KQ^T$ 的记法（对应 `K@Q.swapaxes(-1,-2)`）。在 PyTorch `nn.MultiheadAttention` 中，`in_proj_weight` 的内部切片顺序实际为 `[W_Q; W_K; W_V]`；当对同一个输入 $X$ 做自注意力（`attn(X, X, X)`）时，`np.split` 拆出的第一块 `K` 恰好拿到 PyTorch 的 `W_Q`、第二块 `Q` 恰好拿到 PyTorch 的 `W_K`，因此 `K @ Q.swapaxes(-1, -2)` 在数值上与 PyTorch 内部的 $Q_{\text{pt}} K_{\text{pt}}^T$ 严格一致。

接下来将该实现与 PyTorch 官方的 `nn.MultiheadAttention` 进行数值比对（下一节会详细解释“多头”概念）。注意：默认情况下（主要为与 RNN 及其他序列模型接口保持历史一致），`nn.MultiheadAttention` 期望输入形状为 $(T, N, d)$（即把批维放在第二维）。但与按时间步串行推进的 RNN 不同，这种布局对自注意力与 Transformer 并不合理——自注意力在所有时间步上是“并行”计算的。因此这里传入 `batch_first=True`，使用更自然的 $(N, T, d)$ 维度顺序。

先构造一个 $T=5$ 的因果掩码（上三角填充 $-\infty$，禁止当前时间步关注未来位置）：

```python
T = 5
M = torch.triu(-float("inf")*torch.ones(T,T),1)
```

输出结果：

```text
tensor([[0., -inf, -inf, -inf, -inf],
        [0., 0., -inf, -inf, -inf],
        [0., 0., 0., -inf, -inf],
        [0., 0., 0., 0., -inf],
        [0., 0., 0., 0., 0.]])
```

在 $T=100, d=64$、单头无偏置条件下对比 PyTorch 与手写 NumPy 实现：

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

输出结果：

```text
1.8741974e-07
1.3277154e-06
```

注意力权重矩阵与输出张量的 Frobenius 范数误差均处于 FP32 浮点舍入误差量级（$10^{-7}$ 到 $10^{-6}$），验证两者数值等价。

### 2. 基于批量矩阵乘法的小批量处理（Minibatching with Batch Matrix Multiply）

从单个样本扩展到小批量（Minibatch）时，自注意力引入了一个新细节：对于小批量中的**每一个样本**，都必须各自计算一次矩阵乘积（例如 $KQ^T$）。为了并行处理整个小批量，我们需要针对批量内的每个样本分别执行独立的矩阵乘法——这正是**批量矩阵乘法**（Batch Matrix Multiply）。

乍看之下似乎并无新意：诚然，MLP 可以把整个小批量的计算合并成一次矩阵乘法，但卷积神经网络（经 `im2col` 展开后）或 RNN 难道之前没用到批量矩阵乘法吗？

答案是**没有**——在此之前从未真正需要过批量矩阵乘法。此前所有场景本质上都是把一个“批量”张量右乘**同一个共享权重矩阵** $W$。以卷积网络为例，单样本形式为：

$$
y = \mathrm{im2col}(x) W
$$

小批量中第 $i$ 个样本为：

$$
y^{(i)} = \mathrm{im2col}\!\left(x^{(i)}\right) W.
$$

这一运算只需把多个样本的矩阵沿行方向纵向堆叠在左侧，就能化归为一次“普通”的二维矩阵乘法：

$$
\begin{bmatrix}
y^{(1)} \\ y^{(2)} \\ \vdots \\ y^{(N)}
\end{bmatrix}
=
\begin{bmatrix}
\mathrm{im2col}\!\left(x^{(1)}\right) \\
\mathrm{im2col}\!\left(x^{(2)}\right) \\
\vdots \\
\mathrm{im2col}\!\left(x^{(N)}\right) \\
\end{bmatrix}
W.
$$

这依然是标准二维矩阵乘，完全可以用仅支持二维 `NDArray` 矩阵乘法的框架完成；而在自注意力中，左矩阵 $K^{(i)}$ 与右矩阵 $Q^{(i)^T}$ 都随样本 $i$ 变化，无法通过纵向堆叠消去批维。

好在 NumPy 的 `@` 运算符对于维度大于 2（且前导批量维一致）的多维数组，已经原生支持批量矩阵乘法：

```python
# illustration of batch matmul
B = np.random.randn(10,3,5,4)
C = np.random.randn(10,3,4,3)
(B@C).shape
```

输出结果：

```text
(10, 3, 5, 3)
```

再检验前面写好的 `self_attention` 函数：由于实现中审慎采用了 `axis=-1` 和 `swapaxes(-1, -2)` 这类相对末尾维度的索引写法，该函数**无需修改任何一行代码**就能直接处理小批量输入：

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

输出结果：

```text
5.5253105e-07
3.97839e-06
```

### 3. 多头注意力（Multihead Attention）

实际应用中的注意力层普遍采用**多头注意力**（Multihead Attention），其本质是在 $K, Q, V$ 的不同特征子集上并行运行多组独立的自注意力，最后再拼接在一起。形式化地，沿特征维将 $K$（以及同理对 $Q$ 和 $V$）切分为 $\mathrm{heads}$ 份：

$$
K = \begin{bmatrix} K_1 & K_2 & \cdots & K_{\mathrm{heads}} \end{bmatrix}
$$

对每个头 $i \in \{1, \dots, \mathrm{heads}\}$ 分别计算缩放点积注意力输出：

$$
Y_i = \mathrm{softmax}\!\left(\frac{K_i Q_i^T}{\sqrt{d/\mathrm{heads}}}\right) V_i
$$

最后将各头输出横向拼接并乘以输出投影矩阵 $W_o$：

$$
Y = \begin{bmatrix} Y_1 & Y_2 & \cdots & Y_{\mathrm{heads}} \end{bmatrix} W_o.
$$

多头注意力的优势在于：直接对高维隐藏状态（即 $d$ 很大）施加单个自注意力头，会浪费隐藏层中蕴含的大量结构信息。单头注意力矩阵中的每个权重都来自标量内积 $k_t^T q_s$——若 $k_t$ 与 $q_s$ 维度很高，丰富的内部结构最终会被压缩成唯一一个标量加权系数。拆分为多头并计算多张不同的注意力矩阵，让每个头分别对 $V$ 的对应特征切片加权，可以避免这种信息损失，在实践中稳定带来更好的性能。不过，注意力头数 `heads` 与隐藏维度 $d$ 之间的“最佳”配比目前仍高度依赖经验启发式调参。

借助批量矩阵乘法，将 `(N, T, d)` 重排为 `(N, heads, T, d // heads)` 即可把多头维度并入批量维并行计算：

```python
def multihead_attention(X, mask, heads, W_KQV, W_out):
    N,T,d = X.shape
    K,Q,V = np.split(X@W_KQV, 3, axis=-1)
    K,Q,V = [a.reshape(N,T,heads,d//heads).swapaxes(1,2) for a in (K,Q,V)]
    
    attn = softmax(K@Q.swapaxes(-1,-2) / np.sqrt(d//heads) + mask)
    return (attn@V).swapaxes(1,2).reshape(N,T,d) @ W_out, attn
```

与 PyTorch 的 4 头 `nn.MultiheadAttention` 对比验证：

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

查看两者返回的注意力权重张量形状：

```python
A_.shape
```

输出结果：

```text
torch.Size([10, 100, 100])
```

```python
A.shape
```

输出结果：

```text
(10, 4, 100, 100)
```

由于 PyTorch `nn.MultiheadAttention` 默认开启 `average_attn_weights=True`，返回的 `A_` 是跨 4 个头取平均后的 `(N, T, T)` 矩阵，因此比对注意力权重时对 `A` 沿头维度求均值 `A.mean(1)`：

```python
print(np.linalg.norm(Y - Y_.detach().numpy()))
print(np.linalg.norm(A.mean(1) - A_.detach().numpy()))
```

输出结果：

```text
4.0823516e-06
4.2045417e-07
```

### 4. 完整 Transformer 模块（Transformer Block）

最后将上述组件组装成完整的 Transformer Block：一层多头自注意力接残差连接与层归一化（Layer Norm），再接一个两层前馈网络（Feedforward Network）配合第二组残差连接与层归一化。几行代码即可完成。需要注意：在真实训练实现中，LayerNorm 通常带有可学习的仿射缩放（Scale）与偏置（Bias）参数以提升模型表达能力；下方无仿射参数的简化版仅在模型初始化状态（即 $\gamma = 1, \beta = 0$）下与 PyTorch 模块输出一致。

```python
def layer_norm(Z, eps):
    return (Z - Z.mean(axis=-1, keepdims=True)) / np.sqrt(Z.var(axis=-1, keepdims=True) + eps)
    
def relu(Z):
    return np.maximum(Z,0)

def transformer(X, mask, heads, W_KQV, W_out, W_ff1, W_ff2, eps):
    Z = layer_norm(multihead_attention(X, mask, heads, W_KQV, W_out)[0] + X, eps)
    return layer_norm(Z + relu(Z@W_ff1)@W_ff2, eps)
```

与 PyTorch 的 `nn.TransformerEncoderLayer` 对齐验证（将前馈层两处偏置清零，设置 `dropout=0.0` 与 `batch_first=True`）：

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

输出结果：

```text
2.7750326e-05
```

### 5. 关于“高效 Transformer”的思考（The Question for "Efficient Transformers"）

自 Transformer 提出以来，学术界涌现了海量试图打造“高效（Efficient）”变体的工作。如前所述，标准 Transformer 的核心瓶颈在于必须构造 $T \times T$ 的注意力矩阵并与 $V$ 相乘，时间复杂度为 $O(T^2 d)$：

$$
\mathrm{softmax}\!\left(\frac{KQ^T}{\sqrt{d}}\right)V
$$

当序列长度 $T$ 远大于隐藏维度 $d$（例如超长上下文序列）时，这一平方级计算开销非常昂贵。

构造近似高效注意力的经典思路大体可分为两类：尝试用**稀疏性**（Sparsity）或**低秩**（Low Rank）结构来表示注意力矩阵

$$
A = \mathrm{softmax}\!\left(\frac{KQ^T}{\sqrt{d}}\right).
$$

在一般情况下，矩阵 $A$ 既不稀疏也不低秩。

- **稀疏化路线**：人为指定只计算注意力权重矩阵中的一个子集，从而削减需要执行的内积数量——这正是“稀疏注意力（Sparse Attention）”层的基本思路（类似设计被多次提出，[Sparse Transformers (arXiv:1904.10509)](https://arxiv.org/abs/1904.10509) 是代表性工作之一）。另一种变体则是试图自动推断某种硬稀疏模式，例如利用三角不等式或其他几何界来剪枝（因为注意力打分本质上是在计算不同时间步输入 $x$ 之间的某种相似度度量）。
- **低秩化路线**：尝试将 $A$ 表达为低秩形式。为了看清其吸引力，不妨假设去掉 `softmax`，退化为线性“注意力”层：

$$
\left(\frac{KQ^T}{\sqrt{d}}\right)V
$$

当 $T \gg d$ 时，利用矩阵乘法结合律将计算顺序改写为 $K(Q^T V)$，计算复杂度便从 $O(T^2 d)$ 降至 $O(T d^2)$，在长序列下可小上几个数量级。不少论文正是直接采用此类线性注意力，或尝试为真实注意力权重构造低秩近似以达到同等渐近复杂度。

评估所有这些层出不穷的“高效”替代方案时，最关键的系统准绳是：**在同等模型效果下，计入真实硬件上的实际运行时间，它们究竟是否真的更高效？** 结合工程实践的共识可归纳为两点：
1. 对于需要极长历史上下文的模型，**显式稀疏自注意力**在实践中确实具有一定价值；
2. 绝大多数依赖低秩近似或动态推断稀疏结构的“高效 Transformer”方案，在真实 GPU 执行效率与精度权衡上，相比（经由 FlashAttention 等硬件感知内核优化后的）标准注意力并未带来显著的实际优势。
