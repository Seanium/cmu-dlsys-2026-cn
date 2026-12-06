在前面 18 讲中，我们从零搭建了 Needle 自动微分引擎、神经网络模块化接口、CUDA 分块矩阵乘（GEMM）内核以及完整的 Transformer 架构。然而，一旦将模型规模推向十亿（7B）、百亿（70B）乃至千亿参数量级，单卡训练会瞬间撞上两堵物理高墙：**显存墙（Memory Wall）**与**算力墙（Compute Wall）**。本精学指南围绕 Lecture 19 的核心主线，从字节级显存账本、IEEE 754 数值精度、亚线性检查点推导，一直穿透到 Ring-AllReduce、ZeRO/FSDP、GPipe/1F1B 流水线气泡以及 Megatron-LM 张量并行与 3D 并行系统架构设计。

## 1. 系统全局定位：为什么单卡装不下、也算不完大模型？

现代大语言模型的 Scaling Laws 揭示了性能与**数据量（Data）**、**参数规模（Model）**和**计算预算（Compute）**之间的幂律关系。三者环环相扣：更大的语料需要更大的参数容量，而更大的模型不仅令单卡 HBM 显存瞬间溢出（OOM），还使得单卡完成一次训练需要数年时间。

![Lecture 19 Slide 4：机器学习系统三要素（Data、Model、Compute）协同推进至硬件极限，引出单设备显存压缩与多设备分布式扩展两大系统课题](/assets/images/lec19_s04.png)

<div class="callout" markdown="1">
**系统设计核心视角**：大模型训练系统的全部技术，本质上都在回答两个正交问题：
1. **显存维度（Memory Scaling）**：如何在有限的 GPU HBM 容量（如 A100/H100 80 GB）内放下模型状态与海量中间激活？手段包括**混合精度、激活检查点、状态分片（ZeRO/FSDP）与模型切分（PP/TP）**。
2. **吞吐维度（Compute Scaling）**：如何在千卡集群上保持高 **MFU（Model FLOPs Utilization）**，避免 GPU 算力被网络通信延迟和流水线气泡空转浪费？手段包括**带宽最优集合通信（Ring-AllReduce）、计算通信重叠（Overlap）与 3D 并行拓扑映射**。
</div>

---

## 2. 训练期显存账本精确拆解（Byte-Level Memory Audit）

幻灯片第 6 页指出，训练显存由**模型权重（Weights）**、**优化器状态（Optimizer States）**与**中间激活（Activations）**三部分构成。在工程落地中，我们必须精确到**每个参数占多少字节**，才能判断到底哪一项导致了 OOM。

### 2.1 模型状态显存：纯 FP32 vs 混合精度（AdamW）

设模型总参数量为 $\Psi$（例如 Llama-7B 中 $\Psi = 7 \times 10^9$），使用主流的 Adam / AdamW 优化器（需为每个参数维护一阶动量 $m$ 与二阶动量 $v$）：

1. **纯 FP32 训练（每值 4 Bytes）**：
   - 模型权重 $w$：$4\Psi$ Bytes
   - 参数梯度 $g$：$4\Psi$ Bytes
   - Adam 一阶动量 $m$ 与二阶动量 $v$：$4\Psi + 4\Psi = 8\Psi$ Bytes
   - **合计**：**$16\Psi$ Bytes**（7B 模型需 $112\text{ GB}$，已超过单张 80 GB A100/H100！）。

2. **混合精度训练（FP16 / BF16 前反向 + FP32 Master Weights）**：
   - 低精度前向权重 $w_{\text{16}}$：$2\Psi$ Bytes
   - 低精度反向梯度 $g_{\text{16}}$：$2\Psi$ Bytes（若框架采用 FP32 梯度累加缓冲区如 Megatron 分布式优化器，则梯度区占 $4\Psi$ Bytes）
   - FP32 主权重副本（Master Weights）$w_{\text{32}}$：$4\Psi$ Bytes
   - FP32 Adam 一阶动量 $m_{\text{32}}$ 与二阶动量 $v_{\text{32}}$：$4\Psi + 4\Psi = 8\Psi$ Bytes
   - **合计**：**$16\Psi$ Bytes**（或含 FP32 梯度缓冲时为 $18\Psi \sim 20\Psi$ Bytes）。

| 显存组成部分 | 纯 FP32 + Adam | 混合精度（BF16/FP16 + FP32 Master） | 7B 模型混合精度占用 | 70B 模型混合精度占用 |
| :--- | :---: | :---: | :---: | :---: |
| 模型权重（前向使用） | $4\Psi$ | $2\Psi$ | 14 GB | 140 GB |
| 梯度缓冲区（Gradients） | $4\Psi$ | $2\Psi$（或 $4\Psi$） | 14 GB | 140 GB |
| 优化器状态（Master $w$ + $m$ + $v$） | $8\Psi$（仅 $m, v$） | $12\Psi$ | 84 GB | 840 GB |
| **模型静态状态总计** | **$16\Psi$** | **$16\Psi$（至 $18\Psi$）** | **112 GB** | **1,120 GB** |

<div class="callout" markdown="1">
**关键反直觉结论**：开启混合精度训练（AMP / BF16）**并没有减少模型静态状态总显存**（依然是 $16\Psi$ Bytes，其中 Adam 状态独自占去 $75\%$ 即 $12\Psi$ Bytes）！混合精度的三大真实收益在于：
1. **算力吞吐翻倍乃至四倍**：A100/H100 的 Tensor Core 上 BF16/FP16 矩阵乘算力是 FP32 的 $2\times \sim 16\times$；
2. **中间激活显存减半**：所有前向保存的特征张量从 4 Bytes 降至 2 Bytes；
3. **梯度通信带宽需求减半**：AllReduce 只需传输 2 Bytes/参数的梯度。
</div>

### 2.2 为什么混合精度必须保留 FP32 Master Weights？（数值推导）

先对比深度学习常用浮点格式的 IEEE 754 位宽分布：

| 格式 | 符号位 | 指数位（Exponent） | 尾数位（Mantissa） | 最小正规正数 | 最大可表示数 | 机器精度 $\epsilon$（在 $1.0$ 处） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 1 | 8 | 23 | $1.18 \times 10^{-38}$ | $3.40 \times 10^{38}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ |
| **FP16** | 1 | 5 | 10 | $6.10 \times 10^{-5}$ | $6.55 \times 10^{4}$ | $2^{-10} \approx 9.77 \times 10^{-4}$ |
| **BF16** | 1 | 8 | 7 | $1.18 \times 10^{-38}$ | $3.39 \times 10^{38}$ | $2^{-7} \approx 7.81 \times 10^{-3}$ |

若强行在纯 FP16 或纯 BF16 下执行权重更新 $w \leftarrow w - \alpha g$，会遭遇两类致命数值灾难：
1. **梯度下溢（Gradient Underflow，FP16 特有）**：深度网络反向传播中的梯度绝对值常落在 $10^{-8} \sim 10^{-5}$ 区间。FP16 最小正规数仅为 $2^{-14} \approx 6.1 \times 10^{-5}$（最小次正规数 $2^{-24} \approx 5.96 \times 10^{-8}$），大量有效梯度在 FP16 中直接截断归零。
   - **解法（Dynamic Loss Scaling）**：前向算完标量损失 $\ell$ 后乘以大缩放因子 $S$（如 $2^{16}$），反向传播由链式法则自动产生 $S \cdot g$，将梯度整体平移入 FP16 有效动态范围；更新前在 FP32 中除以 $S$ 还原。若检测到梯度出现 `Inf`/`NaN`，则跳过本次更新并将 $S \leftarrow S/2$；若连续 $K$ 步无溢出，则试探性增大 $S \leftarrow 2S$。
   - **BF16 的硬件红利**：BF16 拥有与 FP32 完全相同的 8 位指数域（$10^{\pm 38}$），基本不会发生梯度下溢，因此 **BF16 混合精度通常无需 Loss Scaling**。
2. **更新量吞没（Weight Update Swamping，FP16 与 BF16 共有）**：在数值 $1.0$ 附近，BF16 相邻两个可表示浮点数的间距（ULP）高达 $2^{-7} \approx 7.8 \times 10^{-3}$（FP16 为 $9.77 \times 10^{-4}$）。大模型训练中学习率 $\alpha \sim 10^{-4}$、梯度 $|g| \sim 10^{-3}$，单步更新量 $|\alpha g| \sim 10^{-7}$。由于
   $$
   |\alpha g| \ll \frac{1}{2}\operatorname{ULP}_{\text{BF16}}(w)
   $$
   浮点舍入后直接导致 $\operatorname{fl}_{\text{BF16}}(w - \alpha g) = w$，参数完全丧失学习能力！因此 **无论是 FP16 还是 BF16，优化器都必须在 FP32 Master Weights 上累加微小更新**，再将其四舍五入拷贝回 16-bit 权重供下一次前向使用。

### 2.3 中间激活显存：为什么长序列和大 Batch 会引爆显存？

不同于模型静态状态与 Batch Size 无关，**中间激活显存与层数 $L$、微批大小 $b$、序列长度 $s$ 强相关**。以标准 Pre-Norm Transformer 层（隐藏维 $h$，注意力头数 $a$，MLP 升维 $4h$，BF16/FP16 存储）为例，根据 Megatron-LM 的逐算子精确统计，单层需为反向传播缓存的中间张量字节数为：

- **Attention 块**（不含重计算）：
  - LayerNorm 输入 + QKV 投影输入：$2 b s h$
  - $Q, K$ 缓存（用于计算 $QK^T$ 梯度）：$4 b s h$
  - Softmax 输出注意力矩阵 $P \in \mathbb{R}^{b \times a \times s \times s}$：$2 b a s^2$
  - Dropout 掩码（1 Byte/elem）与丢弃后矩阵：$b a s^2 + 2 b a s^2 = 3 b a s^2$
  - $V$ 矩阵与输出投影输入：$4 b s h$
  - 残差 Dropout 掩码：$b s h$
- **MLP 块**（$h \to 4h \to h$）：
  - LayerNorm 输入 + 第一层线性输入：$2 b s h$
  - GeLU 输入（$4h$ 维）：$8 b s h$
  - 第二层线性输入（$4h$ 维）：$8 b s h$
  - 残差 Dropout 掩码：$b s h$

逐项相加（并计入两处 LayerNorm 额外开销 $4 b s h$），得到经典的 Transformer 总激活显存公式（单位：Bytes）：

$$
M_{\text{act}} \approx L \cdot s b h \left(34 + \frac{5 a s}{h}\right)
$$

代入 7B 模型参数（$L=32,\, h=4096,\, a=32$），当微批大小 $b=4$、序列长度 $s=4096$ 时：
- $34 + \frac{5 \times 32 \times 4096}{4096} = 34 + 160 = 194$（注意二次项 $s^2$ 已经远超线性项！）
- $M_{\text{act}} \approx 32 \times 4096 \times 4 \times 4096 \times 194 \approx \mathbf{416\text{ GB}}$！

哪怕单卡已经切分或卸载了权重，仅仅是中间激活就达到 416 GB，远超单卡 HBM 容量。这正是 Lecture 19 首先引入**激活检查点（Activation Checkpointing）**的根本原因。

---

## 3. 激活检查点（Activation Checkpointing）的严谨推导与工程演进

### 3.1 从推理 $O(1)$ 到训练 $O(N)$ 再到亚线性 $O(\sqrt{N})$

对比三种执行模式下的显存生命周期（以 $N=9$ 层串行网络为例，检查点间隔 $K=\sqrt{9}=3$）：

```text
(A) 纯推理 Ping-Pong 复用：O(1) 激活显存（仅需 2 个交替缓冲区）
    [Buf0: x] ──L1──▶ [Buf1: a1] ──L2──▶ [Buf0: a2] ──L3──▶ [Buf1: a3] ...

(B) 标准训练 AD：O(N) 激活显存（前向全部保留，反向逐层释放）
    Forward:  [a0] ─▶ [a1] ─▶ [a2] ─▶ [a3] ─▶ [a4] ─▶ [a5] ─▶ [a6] ─▶ [a7] ─▶ [a8] ─▶ Loss
    Memory:   ████████████████████████████████████████████  (峰值保留全部 9 层)

(C) 分段检查点（K = sqrt(N) = 3）：O(sqrt(N)) 激活显存
    Step 0 前向（仅保留着色检查点 ●，其余 ○ 即算即弃）:
              [●a0] ─▶ ○ ─▶ ○ ─▶ [●a3] ─▶ ○ ─▶ ○ ─▶ [●a6] ─▶ ○ ─▶ ○ ─▶ Loss
              常驻显存仅 3 个节点: {a0, a3, a6}

    Step 1 反向最后一段 [6..8]：从 ●a6 重算 a7, a8 ──▶ 完成 d8, d7, d6 ──▶ 立刻释放 a6, a7, a8
    Step 2 反向中间段   [3..5]：从 ●a3 重算 a4, a5 ──▶ 完成 d5, d4, d3 ──▶ 立刻释放 a3, a4, a5
    Step 3 反向最前段   [0..2]：从 ●a0 重算 a1, a2 ──▶ 完成 d2, d1, d0 ──▶ 立刻释放 a0, a1, a2
```

### 3.2 最优分段步长 $K^*$ 与计算开销的精确数学证明

设每层激活显存为常数 $m$，前向单层计算量为 $F_{\text{layer}}$。将 $N$ 层均匀划分为 $N / K$ 个区段，每段长度为 $K$：

1. **峰值显存最小化**：
   - 全局常驻检查点数量为 $\frac{N}{K}$，显存占用 $\frac{N}{K} m$；
   - 反向处理某一段时，需临时重算并存储段内最多 $K$ 层的中间激活，显存占用 $K m$；
   - 总峰值显存为：
     $$
     M(K) = \left(\frac{N}{K} + K\right) m
     $$
   - 对 $K$ 求导并令其为零：
     $$
     \frac{\mathrm{d}M}{\mathrm{d}K} = \left(-\frac{N}{K^2} + 1\right) m = 0 \implies K^* = \sqrt{N}
     $$
   - 代回得最小峰值显存 $M^* = 2\sqrt{N}\, m = O(\sqrt{N})$。例如 $N=100$ 层时，激活显存从 $100m$ 骤降至 $20m$（节省 **$80\%$**）。

2. **重计算带来的额外算力开销（为什么是 $+33\%$ 而不是 $+100\%$？）**：
   对于任意线性层 $Y = X W$：
   - 前向计算量：$1\times$ GEMM（记作 $F$）；
   - 反向传播需要同时算输入梯度 $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top$ 和权重梯度 $\frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$，共 **$2\times$ GEMM（即 $B \approx 2F$）**；
   - 因此标准训练单步计算量为 $F + B = 3F$；
   - 启用全层检查点后，每个非检查点层在反向阶段额外重算 1 次前向（近似 $+F$），总计算量变为 $2F + B = 4F$。相对增量仅为：
     $$
     \frac{4F - 3F}{3F} = \frac{1}{3} \approx 33.3\%
     $$
   更重要的是：节省下来的海量显存允许**增大微批大小 $b$**，提升 GPU 矩阵乘的算术强度（Arithmetic Intensity）与 Tensor Core 利用率，在实践中往往能把这 $33\%$ 的计算开销大幅抵消甚至实现端到端提速！

3. **现代 Transformer 进阶：选择性激活重计算（Selective Activation Checkpointing）**：
   回到 2.3 节公式 $M_{\text{act}} \approx L s b h (34 + 5as/h)$。观察可见，占比最大的 $5 a s^2 b$ 项全部来自 **Attention Softmax 与 Dropout**，而它们的 FLOPs 占比在长序列下远低于线性层的 GEMM！因此 Megatron-LM 与 FlashAttention 的核心哲学高度一致：**仅保留大矩阵乘的输入，而在反向传播时按需重算高显存、低算力的 Softmax / Dropout / GeLU**，从而以不足 **$5\%$** 的计算代价削减 **$70\%$ 以上**的激活显存。

---

## 4. 数据并行（DP）、集合通信带宽数学与 ZeRO / FSDP

### 4.1 Parameter Server 瓶颈 vs Ring-AllReduce 带宽最优证明

假设集群有 $P$ 张 GPU，单副本梯度张量总字节数为 $M$（混合精度下 $M = 2\Psi$ Bytes），单卡网络双向带宽为 $B_{\text{net}}$，单次通信启动延迟为 $\alpha_{\text{lat}}$。

- **Parameter Server（中心化星型拓扑）的扩展性瓶颈**：
  所有 $P$ 个 Worker 同时向中心服务器 `push` 各自大小为 $M$ 的梯度，随后 `pull` 大小为 $M$ 的最新权重。中心服务器网卡必须承受 **$O(P \cdot M)$** 的汇总流量，单步通信耗时随节点数 $P$ 线性恶化：
  $$
  T_{\text{PS}} \propto \frac{2 P M}{B_{\text{server}}}
  $$
  当 $P$ 扩大到几十上百张卡时，Parameter Server 会立刻成为全集群的网络堵塞点（即使采用多台 Sharded PS，也仍受限于 Worker 到 PS 的聚合二分带宽）。

- **Ring-AllReduce（去中心化环形拓扑）的带宽最优性**：
  将 $P$ 张 GPU 逻辑上首尾相连成环，并将长度为 $M$ 的梯度张量切分为 $P$ 个等长分片（每片大小为 $\frac{M}{P}$ Bytes）。整个 AllReduce 拆解为两个对称阶段：

```text
Phase 1: Reduce-Scatter (P-1 步，每步每卡只发 1 个分片 M/P 并累加收到分片)
  GPU0 ──(chunk 0)──▶ GPU1 ──(chunk 1)──▶ GPU2 ──(chunk 2)──▶ GPU3 ──▶ GPU0
  结束后：GPU r 独自拥有第 r 个分片的全局完整规约和！

Phase 2: AllGather (P-1 步，每步每卡把已完整规约的分片沿环广播覆盖)
  GPU0 ──(full 0)───▶ GPU1 ──(full 1)───▶ GPU2 ──(full 2)───▶ GPU3 ──▶ GPU0
  结束后：所有 GPU 都拥有全部 P 个分片的全局完整规约和！
```

精确计算每张 GPU 在整个 Ring-AllReduce 中的发送（及接收）总字节数与总耗时：
- 阶段 1 发送量：$(P - 1) \cdot \frac{M}{P} = \frac{P-1}{P} M$；
- 阶段 2 发送量：$(P - 1) \cdot \frac{M}{P} = \frac{P-1}{P} M$；
- **单卡总通信量与时间模型**：
  $$
  V_{\text{Ring-AR}} = 2 \frac{P - 1}{P} M, \qquad T_{\text{Ring-AR}} = 2(P - 1)\alpha_{\text{lat}} + \frac{2(P - 1)}{P} \cdot \frac{M}{B_{\text{net}}}
  $$

当梯度体积 $M$ 很大时（大模型场景完全受带宽项主导），带宽项 $\frac{2(P-1)}{P} \frac{M}{B_{\text{net}}} \to \frac{2M}{B_{\text{net}}}$，**与 GPU 总数 $P$ 无关**！这证明了 Ring-AllReduce 在理论上达到了**带宽最优（Bandwidth-Optimal）**的下界（每个元素至少被发送一次参与规约、再被发回一次完成分发）。

### 4.2 通信与计算重叠：梯度分桶（Gradient Bucketing）机制

幻灯片第 18 页展示了跨层、跨迭代将通信隐藏在反向计算之中的关键思想：

![Lecture 19 Slide 18：通信与计算重叠。反向传播从深层向浅层推进，一旦 g2 算完即刻发起 w2 的网络同步，与计算 g1 的本地反向算子并行执行](/assets/images/lec19_s18.png)

在 PyTorch DDP 等工业级实现中，这一思想落地为**反向钩子 + 梯度分桶（Gradient Bucketing）**：
1. **为什么不能每算完一个参数张量就发一次 AllReduce？** 因为神经网络包含大量细小参数（如 LayerNorm 的 $\gamma, \beta$、偏置项 $b$），逐个发起通信会被延迟项 $2(P-1)\alpha_{\text{lat}}$ 彻底拖垮；
2. **为什么不能等全部反向结束再发一次大 AllReduce？** 因为会完全丧失重叠机会，所有网络耗时变成纯停顿；
3. **工程折中——按反向计算逆序将参数打包成固定大小的连续 Bucket（默认约 25 MB）**：当某个 Bucket 内的所有参数梯度都通过 Autograd Hook 标记就绪时，底层 NCCL 异步流（Separate CUDA Stream）立刻对该 Bucket 发射 `AllReduce`，同时默认计算流马不停蹄继续算更浅层的反向传播。只要单层反向计算时间大于该 Bucket 的 AllReduce 耗时，网络通信就几乎实现 **100% 隐藏**。

### 4.3 消除数据并行的显存冗余：ZeRO Stage 1 / 2 / 3 与 FSDP

标准数据并行有一个致命浪费：$P$ 张 GPU 上各自保存了完全一模一样的 $16\Psi$ Bytes 模型静态状态！微软 DeepSpeed 提出的 **ZeRO（Zero Redundancy Optimizer）** 与 PyTorch **FSDP（Fully Sharded Data Parallel）** 敏锐地观察到：**Ring-AllReduce 本身就是 Reduce-Scatter + AllGather**。如果我们在中间停下来，把状态按 $P$ 份切分到各张卡上，就能在几乎不增加（或少量增加）通信的前提下彻底消除显存冗余：

| 优化策略 | 分片对象 | 单卡模型静态显存（Bytes） | 单步总通信量（每卡） | 7B 模型 8 卡单卡显存 |
| :--- | :--- | :---: | :---: | :---: |
| **标准 DDP** | 无（全量复制） | $16\Psi$ | $2\Psi$（AllReduce $g$） | 112 GB（OOM） |
| **ZeRO-1 ($P_{\text{os}}$)** | 优化器状态（$12\Psi$） | $4\Psi + \frac{12\Psi}{P}$ | **$2\Psi$**（RS $g$ + AG 更新后 $w$） | 38.5 GB |
| **ZeRO-2 ($P_{\text{os}+g}$)** | 优化器状态 + 梯度 | $2\Psi + \frac{14\Psi}{P}$ | **$2\Psi$**（同上，算完即释梯度） | 26.25 GB |
| **ZeRO-3 / FSDP ($P_{\text{os}+g+p}$)** | 优化器 + 梯度 + 权重 | **$\frac{16\Psi}{P}$** | **$3\Psi$**（前反向额外 AG 权重） | **14.0 GB** |

注意 **ZeRO-1 与 ZeRO-2 的“免费午餐”魔法**：
- 标准 DDP 执行 `AllReduce(g)` = `Reduce-Scatter(g)`（$1\Psi$）+ `AllGather(g)`（$1\Psi$），然后每张卡重复更新全部参数；
- ZeRO-1/2 执行完 `Reduce-Scatter(g)`（$1\Psi$）后，每张卡**只用自己分到的 $\frac{1}{P}$ 梯度去更新自己保管的那 $\frac{1}{P}$ 优化器状态和主权重**，最后执行 `AllGather(w)`（$1\Psi$）把更新后的低精度权重广播给所有卡。总通信量严格等于 $1\Psi + 1\Psi = 2\Psi$，与标准 DDP **一比特不差**，却把 7B 模型的单卡状态显存从 112 GB 压到了 26.25 GB！
- ZeRO-3 / FSDP 进一步连模型权重 $w$ 也不常驻全量：前向算到第 $l$ 层前才通过 `AllGather` 临时拼出 $w_l$，算完立刻释放；反向算到第 $l$ 层前再 `AllGather` 一次 $w_l$（额外增加 $1\Psi$ 通信，即总通信 $3\Psi$，为 DDP 的 $1.5\times$），且同样可通过预取（Prefetch）与计算重叠隐藏。

---

## 5. 模型并行与流水线并行（PP）：调度时序与 Bubble 数学推导

当模型参数规模突破单卡乃至单机容量（例如 70B/405B 参数）或使用非全分片架构时，必须采用**模型并行（Model Parallelism）**切分计算图。

### 5.1 朴素按层切分的严重空转与微批量流水线（GPipe vs 1F1B）

如幻灯片第 20–21 页所示，将深层网络按层顺序切分到 $P$ 张 GPU（阶段 Stage $0 \dots P-1$），并在跨卡边界插入 `send`/`recv`。如果直接将整个 Batch 送入 Stage 0：
- 任何时刻全集群**只有 1 张 GPU 在工作**，其余 $P-1$ 张 GPU 全部处于等待停顿状态，硬件利用率低至 $\frac{1}{P}$！

为了填满流水线，**流水线并行（Pipeline Parallelism, PP）**将一个全局 Mini-batch 拆分为 **$M$ 个微批量（Micro-batches）** 连续注入流水线。下面用精确时空图对比两种核心调度策略（以 $P=4$ 阶段、$M=6$ 个微批量为例，设 $T_B \approx 2 T_F$）：

```text
(1) GPipe 调度（全部前向 F 完成后，再统一启动全部反向 B）：
GPU0 | F0 | F1 | F2 | F3 | F4 | F5 |······气泡······|  B5  |  B4  |  B3  |  B2  |  B1  |  B0  |
GPU1 |    | F0 | F1 | F2 | F3 | F4 | F5 |······|  B5  |  B4  |  B3  |  B2  |  B1  |  B0  |    |
GPU2 |         | F0 | F1 | F2 | F3 | F4 | F5 |  B5  |  B4  |  B3  |  B2  |  B1  |  B0  |         |
GPU3 |              | F0 | F1 | F2 | F3 | F4 | F5 |  B5  |  B4  |  B3  |  B2  |  B1  |  B0  |
     └─── Warmup ───┘                        └── 峰值同时缓存 M=6 份微批量激活 ──┘

(2) 1F1B 调度（PipeDream-Flush：预热后稳态严格 1 次前向交替 1 次反向）：
GPU0 | F0 | F1 | F2 | F3 |  B0  | F4 |  B1  | F5 |  B2  |  B3  |  B4  |  B5  |
GPU1 |    | F0 | F1 | F2 |  B0  | F3 |  B1  | F4 |  B2  | F5 |  B3  |  B4  |  B5  |
GPU2 |         | F0 | F1 |  B0  | F2 |  B1  | F3 |  B2  | F4 |  B3  | F5 |  B4  |  B5  |
GPU3 |              | F0 |  B0  | F1 |  B1  | F2 |  B2  | F3 |  B3  | F4 |  B4  | F5 |  B5  |
     └─── Warmup ───┘    └────────── 稳态 1F1B：GPU0 最多只缓存 P=4 份激活 ──────────┘
```

### 5.2 流水线气泡率（Bubble Fraction）精确推导

观察 GPipe 与 1F1B 的时空图可以严格推导二者的气泡占比：
- **理想有效计算时间（单卡）**：处理 $M$ 个微批量的前向与反向总耗时：
  $$
  T_{\text{ideal}} = M (T_F + T_B)
  $$
- **气泡空转时间（单卡）**：以 GPU 3 为例，预热阶段需等待前面 $P-1$ 个阶段传递微批 0 的前向，耗费 $(P-1) T_F$；收尾阶段（Cooldown）以 GPU 0 为例，最后需等待反向传播从 GPU $P-1$ 传回 GPU 0，耗费 $(P-1) T_B$。每一张卡的累计气泡时间严格相等：
  $$
  T_{\text{bubble}} = (P - 1)(T_F + T_B)
  $$
- **流水线气泡占比（Bubble Fraction）**：
  $$
  \text{Bubble Ratio} = \frac{T_{\text{bubble}}}{T_{\text{ideal}} + T_{\text{bubble}}} = \frac{P - 1}{M + P - 1}
  $$

对比 GPipe、1F1B 与 Interleaved 1F1B 的工程特性：

| 流水线调度算法 | 气泡占比（Bubble Ratio） | Stage 0 峰值激活缓存数 | 跨阶段 P2P 通信量（每微批） | 核心工程价值 |
| :--- | :---: | :---: | :---: | :--- |
| **GPipe** | $\frac{P-1}{M + P - 1}$ | $O(M)$ | $2 \cdot (2 b_{\text{micro}} s h)$ | 实现简单，但要压低气泡需增大 $M$，导致激活显存爆炸 |
| **1F1B** | $\frac{P-1}{M + P - 1}$ | **$O(P)$** | $2 \cdot (2 b_{\text{micro}} s h)$ | 将气泡控制（靠大 $M$）与激活显存（仅取决于 $P$）彻底解耦！ |
| **Interleaved 1F1B**（每卡 $v$ 个虚拟段） | **$\frac{P-1}{v M + P - 1}$** | $O\!\left(P \cdot (1 + \frac{1}{v})\right)$ | $v \times$（增大 $v$ 倍） | 用略增的 P2P 通信换取气泡再缩减 $v$ 倍 |

**为什么 PP 天然适合跨节点（Inter-Node）通信？**
因为 PP 仅在相邻阶段之间执行点对点 `send`/`recv`，每个微批量的边界通信量仅为单个激活张量（前向 $2 b_{\text{micro}} s h$ Bytes + 反向 $2 b_{\text{micro}} s h$ Bytes），且仅发生在切分边界层（例如每 8 层才通信一次），总通信带宽需求极低，普通节点间 InfiniBand 网络即可轻松满足。

---

## 6. 张量并行（TP）：两阶段矩阵乘、前反向共轭算子与带宽约束

当单个隐藏层权重过大（或单层激活显存超标、又不想承受过多流水线气泡）时，需要在**单个算子内部**切分矩阵乘法，即**张量并行（Tensor Parallelism，TP）**。

### 6.1 幻灯片约定 vs Megatron-LM 行主序矩阵维度对照

为了避免初学者阅读幻灯片与 Megatron-LM 论文时混淆“按行切”还是“按列切”，这里严格给出两种写法的等价对应：

- **幻灯片图示约定（列向量 $Y = W X$ 视角）**：Slide 24 与 Slide 26 将输入 $X$ 画成竖条向量，第一层权重 $W_1$ 沿水平线切分（上半块 GPU0、下半块 GPU1），产出分片中间结果；第二层权重 $W_2$ 沿竖直线切分（左半块 GPU0、右半块 GPU1）。
- **PyTorch / Megatron-LM 标准批量行主序约定（$Y = X W$，其中 $X \in \mathbb{R}^{b \times s \times h}$）**：正好是上述写法的转置——第一层 $W_1 \in \mathbb{R}^{h \times 4h}$ 沿**列（输出特征维）**切分（**Column-Parallel**），第二层 $W_2 \in \mathbb{R}^{4h \times h}$ 沿**行（输入归约维）**切分（**Row-Parallel**）。二者数学完全等价！

![Lecture 19 Slide 24：单层张量并行若直接用 AllGather 恢复复制态，每层都会引入一次全张量通信；幻灯片由此提出关键问题：如何消除这次 AllGather？](/assets/images/lec19_s24.png)

### 6.2 经典两阶段矩阵乘（Column-Parallel $\to$ GeLU $\to$ Row-Parallel）数学推导

以 Transformer MLP 块 $Z = \operatorname{GeLU}(X W_1)\, W_2$ 在 $T=2$ 张 GPU 上的切分为例：

1. **第一层——列并行（Column-Parallel Linear）**：
   将权重 $W_1 \in \mathbb{R}^{h \times 4h}$ 沿列均分为 $W_1 = \begin{bmatrix} W_1^{(0)} & W_1^{(1)} \end{bmatrix}$，各卡持有完整的复制输入 $X \in \mathbb{R}^{b \times s \times h}$：
   $$
   Y = \operatorname{GeLU}\!\left(X \begin{bmatrix} W_1^{(0)} & W_1^{(1)} \end{bmatrix}\right) = \operatorname{GeLU}\!\left(\begin{bmatrix} X W_1^{(0)} & X W_1^{(1)} \end{bmatrix}\right) = \begin{bmatrix} \operatorname{GeLU}(X W_1^{(0)}) & \operatorname{GeLU}(X W_1^{(1)}) \end{bmatrix} = \begin{bmatrix} Y^{(0)} & Y^{(1)} \end{bmatrix}
   $$
   **关键数学性质**：由于 $\operatorname{GeLU}$（或 $\operatorname{ReLU}$）是严格**逐元素（Element-wise）算子**，它与列切分完全可交换！因此 $W_1$ 与激活函数之间**零通信（Zero Communication）**，彻底省去了 Slide 24 中的 `allgather`！

2. **第二层——行并行（Row-Parallel Linear）**：
   将权重 $W_2 \in \mathbb{R}^{4h \times h}$ 沿行（归约维）均分为 $W_2 = \begin{bmatrix} W_2^{(0)} \\ W_2^{(1)} \end{bmatrix}$，由 GPU0 与 GPU1 直接消费本地分片激活 $Y^{(0)}, Y^{(1)}$：
   $$
   Z = \begin{bmatrix} Y^{(0)} & Y^{(1)} \end{bmatrix} \begin{bmatrix} W_2^{(0)} \\ W_2^{(1)} \end{bmatrix} = \underbrace{Y^{(0)} W_2^{(0)}}_{\text{GPU0 部分和 } Z^{(0)}} + \underbrace{Y^{(1)} W_2^{(1)}}_{\text{GPU1 部分和 } Z^{(1)}} = \operatorname{AllReduce}_{\text{sum}}\!\left(Z^{(r)}\right)
   $$

![Lecture 19 Slide 26：典型的两阶段矩阵乘张量并行流水线。复制输入经过输出维切分的 W1 生成分片激活，直接喂给输入维切分的 W2 生成局部部分和，最后仅通过一次 AllReduce 输出完整结果](/assets/images/lec19_s26.png)

同样的两阶段配对直接适用于 **Multi-Head Attention（MHA）**：将多头注意力按 Head 维度切分，$Q, K, V$ 投影矩阵天然构成 **Column-Parallel**（每张卡独立计算 $\frac{a}{T}$ 个完整的注意力头，包含 Softmax 零通信！），紧接着输出投影矩阵 $W_O$ 构成 **Row-Parallel**，末尾执行 1 次 `AllReduce`！

### 6.3 容易遗漏的细节：反向传播中的共轭算子 $f$ 与 $g$

许多初学者以为两层 MLP 整个前反向只需 1 次 AllReduce，实则不然！追踪反向传播的链式法则，Megatron-LM 在块入口和出口分别定义了两个互为共轭的通信算子 $f$ 与 $g$：

```text
           输入 X (Replicated)
                  │
            ┌─────▼─────┐
            │   算子 f   │  ◀── Forward: Identity (无操作)
            └─────┬─────┘      Backward: AllReduce(dX) ！
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
   GPU0: X W1^(0)      GPU1: X W1^(1)    (Column-Parallel + GeLU)
        ▼                   ▼
   GPU0: Y^(0)W2^(0)   GPU1: Y^(1)W2^(1) (Row-Parallel)
        └─────────┬─────────┘
            ┌─────▼─────┐
            │   算子 g   │  ◀── Forward: AllReduce(Z) ！
            └─────┬─────┘      Backward: Identity (无操作)
                  │
           输出 Z (Replicated)
```

- **为什么出口 $g$ 在反向传播无需通信？** 因为前向输出的 $Z$ 是复制态，所以反向传入的上游梯度 $\frac{\partial L}{\partial Z}$ 在所有 TP 卡上已经是完整相同的；每张卡直接计算 $\frac{\partial L}{\partial Y^{(r)}} = \frac{\partial L}{\partial Z} (W_2^{(r)})^\top$，天然得到各自对应的分片梯度！
- **为什么入口 $f$ 在反向传播必须执行一次 `AllReduce`？** 因为前向输入 $X$ 同时扇出（Fan-out）给了所有 $T$ 张 GPU，根据自动微分的伴随量累加规则，总输入梯度必须是所有分支的梯度之和：
  $$
  \frac{\partial L}{\partial X} = \sum_{r=0}^{T-1} \frac{\partial L}{\partial Y^{(r)}} \left(W_1^{(r)}\right)^\top = \operatorname{AllReduce}_{\text{sum}}\!\left(\frac{\partial L}{\partial X^{(r)}}\right)
  $$

### 6.4 为什么 TP 几乎总是被限制在单机 8 卡（NVLink 域）以内？

计算单个 Transformer 层（1 个 Attention 块 + 1 个 MLP 块）的 TP 总通信量：
- 前向传播：2 次 AllReduce（Attention 出口 $g$ + MLP 出口 $g$）；
- 反向传播：2 次 AllReduce（MLP 入口 $f$ + Attention 入口 $f$）；
- 每次 AllReduce 规约的激活张量大小为 $2 b s h$ Bytes（BF16），结合 Ring-AllReduce 系数 $2 \frac{T-1}{T}$，单层单卡通信总量高达：
  $$
  V_{\text{TP, layer}} = 4 \times 2 \frac{T-1}{T} \cdot (2 b s h) = 16 \frac{T-1}{T} b s h \text{ Bytes}
  $$
更致命的是，**每一次 AllReduce 都严格卡在层与层之间的串行关键路径上**（必须等 AllReduce 结束才能算下一层的 LayerNorm），极难像 DP 那样轻松隐藏。
- 在单机 8× H100 内，**NVLink / NVSwitch** 提供高达 **900 GB/s**（双向）的超高互联带宽，可以将 TP 通信占比压在 $10\%$ 左右；
- 一旦跨出节点走 InfiniBand（例如 50 GB/s 单卡带宽），通信延迟瞬间放大 $18\times$，GPU 大部分时间都在等网络！因此工业界铁律：**TP 域（$T \le 8$）严格约束在单节点 NVLink 高速互联域内部**。

---

## 7. 3D 并行（DP × PP × TP）全景对比与工业界选型矩阵

将上述并行维度正交组合，即构成训练万亿参数大模型的 **3D 并行架构（3D Parallelism）**，总卡数 $N_{\text{GPU}} = D \times P \times T$：

| 并行维度 | 切分对象 | 静态状态显存缩放 | 激活显存缩放 | 核心通信原语 | 通信位置与隐藏难度 | 推荐物理互联层级 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **数据并行（DP）** | Batch 维度 | $1\times$（无缩减） | $1\times$（按卡分微批） | AllReduce（梯度） | 反向层间，**极易重叠** | 跨机房 / 跨机柜 IB |
| **ZeRO-3 / FSDP** | Batch + 全状态分片 | $\frac{1}{D}$ | $1\times$ | AllGather + ReduceScatter | 前反向逐层，**较好重叠** | 跨节点高速 IB / RoCE |
| **流水线并行（PP）** | 网络层深度 $L$ | $\frac{1}{P}$ | 1F1B 依赖 $P$，含气泡 | P2P `send`/`recv` | 仅在阶段边界，**低带宽** | 跨节点 IB |
| **张量并行（TP）** | 隐藏维 $h$ / 头数 $a$ | $\frac{1}{T}$ | $\approx \frac{1}{T}$（线性层） | AllReduce（激活） | 每层 4 次串行，**极难隐藏** | **单机内 NVLink / NVSwitch** |

<div class="callout" markdown="1">
**工业界 3D 并行排布黄金法则（以 1024× H100 训练 70B LLM 为例）**：
1. **最内层绑定 TP（$T = 8$）**：恰好填满单台 8 卡 DGX H100 节点，吃满 900 GB/s NVSwitch 带宽；
2. **中间层按需配置 PP（例如 $P = 4$ 或 $8$）**：仅当 $T=8$ 仍放不下模型或需降低 FSDP 通信组规模时开启，跨节点走低流量 P2P 通信，并配合 1F1B（确保 $M \ge 4P$ 将气泡压至 $20\%$ 以下）；
3. **最外层横向扩展 DP / ZeRO-1（$D = \frac{1024}{8 \times 4} = 32$）**：利用 Gradient Bucketing 将跨机柜的梯度同步隐藏在反向计算之中，实现接近线性的吞吐扩展。
</div>

---

## 8. 深度推导与工程自测

{% details 深度自测 1：7B LLM 单机 8× A100（80 GB）显存规划实战 %}
**问题**：假设我们要在 1 台 8× A100（每卡 80 GB HBM）服务器上训练一个 7B 参数的 Transformer 模型（$\Psi = 7 \times 10^9,\, L = 32,\, h = 4096,\, a = 32$），采用 BF16 混合精度 + AdamW，序列长度 $s = 4096$，每卡微批大小 $b = 2$。
1. 若直接开启标准 DDP（无激活检查点），单卡总显存需求是多少？是否会 OOM？
2. 若切换为 **ZeRO-2 + 全层激活检查点（每层设为检查点）**，单卡静态状态与激活显存分别降为多少？能否顺利装入 80 GB 显存？

**分步解答**：
1. **标准 DDP（无检查点）**：
   - 模型静态状态：$16\Psi = 16 \times 7\text{ GB} = \mathbf{112\text{ GB}}$（仅静态状态就已经超出 80 GB！）；
   - 中间激活显存：$L s b h \left(34 + \frac{5as}{h}\right) = 32 \times 4096 \times 2 \times 4096 \times (34 + 160) \approx \mathbf{208\text{ GB}}$；
   - 单卡总需求 $\approx 320\text{ GB} \gg 80\text{ GB}$，严重 OOM。

2. **ZeRO-2（$P=8$）+ 逐层激活检查点**：
   - 模型静态状态（权重复制 $2\Psi$，梯度与优化器 8 份分片 $\frac{14\Psi}{8}$）：
     $$
     M_{\text{state}} = 2 \times 7 + \frac{14 \times 7}{8} = 14 + 12.25 = \mathbf{26.25\text{ GB}}
     $$
   - 激活显存：
     - 常驻检查点（仅保存每层 Transformer Block 的输入张量，尺寸 $b s h$，BF16 占 $2 b s h$ Bytes）：
       $$
       M_{\text{ckpt}} = L \cdot (2 b s h) = 32 \times 2 \times 2 \times 4096 \times 4096 \approx \mathbf{2.15\text{ GB}}
       $$
     - 反向重计算当前单层激活缓存：$\frac{208}{32} = \mathbf{6.5\text{ GB}}$；
     - 激活峰值合计约 **$8.65\text{ GB}$**！
   - 单卡总显存占用 $\approx 26.25 + 8.65 = \mathbf{34.9\text{ GB}}$（预留充足空间给 KV/临时工作区与 CUDA Context，甚至可将单卡微批大小 $b$ 翻倍至 $4$ 以进一步榨干 Tensor Core 算力）。
{% enddetails %}

{% details 深度自测 2：流水线并行气泡率与 1F1B 显存定量计算 %}
**问题**：某训练任务采用 $P = 8$ 阶段流水线并行（无 Interleaving）。
1. 若要求流水线气泡占比严格低于 $10\%$，单步至少需要切分多少个微批量 $M$？
2. 在该 $M$ 值下，Stage 0 在 **GPipe** 与 **1F1B** 两种调度模式下的峰值激活显存占用相差多少倍？
3. 若进一步开启 **Interleaved 1F1B**（每张卡托管 $v = 4$ 个不连续虚拟层段），在保持同样气泡上限 $< 10\%$ 时，所需微批量 $M$ 可缩减至多少？有什么代价？

**分步解答**：
1. 代入气泡占比公式 $\frac{P-1}{M + P - 1} < 0.10$（其中 $P = 8$）：
   $$
   \frac{7}{M + 7} < \frac{1}{10} \implies M + 7 > 70 \implies M \ge 64
   $$
   因此至少需要 $M = 64$ 个微批量。
2. 对比 Stage 0 的峰值在途（In-flight）微批量激活数：
   - **GPipe** 必须把全部 $M = 64$ 个微批量的前向都算完才开始第一个反向，Stage 0 峰值同时缓存 **$64$ 份**微批量激活；
   - **1F1B** 在 Warmup 阶段结束（注入第 $P=8$ 个微批量）后立刻进入 1F1B 稳态，每释放 1 份反向激活才新注入 1 份前向，Stage 0 峰值仅需缓存 **$8$ 份**微批量激活；
   - 二者相差 $\frac{64}{8} = \mathbf{8\times}$！
3. 开启 $v = 4$ 的 Interleaved 1F1B 后，气泡公式变为：
   $$
   \frac{P - 1}{v M + P - 1} < 0.10 \implies \frac{7}{4M + 7} < \frac{1}{10} \implies 4M > 63 \implies M \ge 16
   $$
   所需微批量数从 64 骤降至 **16**（极大解放了全局 Batch Size 约束）；工程代价是相邻阶段间的点对点激活传输频率和总通信量增加为原来的 **$v = 4$ 倍**。
{% enddetails %}

{% details 深度自测 3：为什么 LayerNorm 会破坏张量并行？Sequence Parallelism 如何“零增通信”化解？ %}
**问题**：在 6.2 节的两阶段张量并行中，线性层与 GeLU 的激活都被切分到了 $T$ 张 GPU 上，但 LayerNorm 与 Residual Dropout 处的输入输出仍是**完整复制态（Replicated）**，在长序列下这部分未切分的激活依然占据可观显存。
1. 为什么不能像 GeLU 那样直接对切分后的激活做局部 LayerNorm？
2. Megatron-LM 提出的**序列并行（Sequence Parallelism, SP）**如何将 LayerNorm / Dropout 的激活也按 $T$ 份切分，同时保持总通信量与标准 TP **完全相等**？

**分步解答**：
1. **LayerNorm 的跨特征全局依赖**：LayerNorm 需要在单个 Token 的完整隐藏维度 $h$ 上计算均值 $\mu = \frac{1}{h}\sum_{j=1}^h x_j$ 与方差 $\sigma^2 = \frac{1}{h}\sum_{j=1}^h (x_j - \mu)^2$。如果沿隐藏维 $h$ 切分，单张卡缺失其他特征分量，无法独立算出 $\mu$ 和 $\sigma^2$。
2. **Sequence Parallelism（沿序列维 $s$ 切分）的数学恒等拆解**：
   - LayerNorm 与 Dropout 在不同 Token（序列维 $s$）之间是**完全独立**的！因此如果在非张量并行区域（LayerNorm、Dropout、残差相加）将激活沿**序列长度 $s$ 切分为 $T$ 份**（每卡仅存 $b \times \frac{s}{T} \times h$），则所有激活显存都实现了完美的 $\frac{1}{T}$ 线性缩减！
   - 衔接 TP 区域与 SP 区域时，恰好利用恒等式 **$\text{AllReduce} \equiv \text{Reduce-Scatter} + \text{AllGather}$**：
     - 进入 Column-Parallel 之前：用一次 **`AllGather`（沿序列维 $s$）** 将分片序列还原为完整序列 $X$（通信量 $\frac{T-1}{T} \cdot 2 b s h$）；
     - 离开 Row-Parallel 之后：把原本的 `AllReduce` 替换为 **`Reduce-Scatter`（沿序列维 $s$）**，一步到位同时完成部分和规约与序列维切分，直接喂给下一层的 LayerNorm（通信量 $\frac{T-1}{T} \cdot 2 b s h$）！
   - **总通信量对比**：1 次 `AllGather` + 1 次 `Reduce-Scatter` $= 2 \frac{T-1}{T} \cdot (2 b s h)$，与原先单次 `AllReduce` **一字节不多、一字节不少**，却彻底消除了剩余复制态激活的显存冗余！
{% enddetails %}
