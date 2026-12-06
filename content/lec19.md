本讲（CMU 10-414/714 Fall 2026，主讲：Tianqi Chen，日期：11/5）系统讲授**大模型训练系统（Training Large Models）**的两大核心支柱：其一是**单设备显存节省技术（Techniques for Memory Saving）**，特别是基于自动微分计算图的**激活重计算 / 梯度检查点（Checkpointing）**以实现亚线性 $O(\sqrt{N})$ 显存开销；其二是**多设备并行与分布式训练（Parallel and Distributed Training）**，涵盖数据并行（AllReduce 与 Parameter Server）、通信与计算重叠、流水线/图切分式模型并行以及两阶段矩阵乘的张量并行（Tensor Parallelism）。

## 1. 机器学习系统的三要素与单卡显存瓶颈

现代机器学习系统的演进由三大核心要素共同驱动：**数据（Data）**、**模型（Model）**与**算力（Compute）**。更大规模的数据集需要具备更强表达能力的大容量模型来充分拟合，而更大的模型容量反过来对底层计算设备的算力与显存提出了极为严苛的要求。机器学习近年来的诸多突破，本质上都是将这三大要素同时推向物理与工程极限的结果。

![Lecture 19 Slide 4：机器学习系统的三要素（Data、Model、Compute）协同演进关系，以及本讲聚焦的两大主题：单设备显存压缩与分布式训练扩展](/assets/images/lec19_s04.png)

围绕这一挑战，本讲重点讨论两个系统级课题：
1. **如何降低训练期的显存消耗**，从而在单张 GPU 设备中容纳更大规模的模型；
2. **如何将训练过程扩展到多设备与多节点集群**，实现高吞吐并行训练。

### 1.1 回顾：GPU 存储层次与显存容量限制

在硬件层面，GPU 具有多级存储层次结构（以单颗 GPU 为例）：
- **寄存器（Registers）**：归属单个线程（`thread0`, `thread1`, ..., `thread8` 等），延迟最低但容量极小；
- **共享内存（Shared Memory）**：归属线程块（`block0` ... `block3` 等）所在的流多处理器（SM / Core），典型容量约为 **64 KB / core**；
- **全局内存（Global Memory / 显存）**：所有线程块共享，负责存放模型参数、优化器状态和中间激活张量。

主流单卡 GPU 的全局显存容量依然是训练大模型的首要物理约束：

| GPU 型号 | 全局显存容量（Global Memory） | 典型定位 |
| :--- | :---: | :--- |
| NVIDIA RTX 3080 | 10 GB | 消费级单卡 |
| NVIDIA RTX 3090 | 24 GB | 消费级大显存单卡 |
| NVIDIA A100 | 40 GB / 80 GB | 数据中心训练卡 |

### 1.2 训练期显存消耗的三大来源

考虑一个典型的神经网络训练计算图（为简化视图，权重节点被隐含在梯度算子步骤中）：
- **前向路径**：`input -> linear -> relu -> linear -> loss`（与 `label` 共同计算损失）；
- **反向路径**：`loss-grad -> linear-grad -> relu-grad -> linear-grad`。

在执行完整的训练迭代时，显存占用主要来源于以下三个部分：
1. **模型权重（Model Weights）**：例如线性层的参数张量 $w_1, w_2$；
2. **优化器状态（Optimizer States）**：例如动量法（Momentum）或 Adam 所需维护的一阶/二阶历史统计状态 $u_1, u_2$；
3. **中间激活值（Intermediate Activation Values）**：前向传播中各层输出的特征张量，必须在反向传播计算局部梯度时保持驻留。

---

## 2. 单设备显存节省技术：从推理复用到亚线性激活检查点

### 2.1 纯推理场景的 $O(1)$ 内存复用

在**仅执行前向推理（Inference Only）**的场景下，计算图只包含前向算子链：

```text
input ──▶ linear ──▶ relu ──▶ linear ──▶ loss
```

由于无需执行反向传播，任何一层的前向输出一旦被紧随其后的下一层消费完毕，其对应的显存缓冲区即可立即回收并覆写。因此，对于一个 $N$ 层的深度神经网络，仅需循环交替使用**两个缓冲区（Ping-Pong Buffers）**即可算出最终输出，激活显存复杂度为 **$O(1)$**。

### 2.2 训练场景的 $O(N)$ 激活显存开销

然而在**模型训练（Training）**场景下，反向传播算子（如 `linear-grad`、`relu-grad`）需要读取对应前向节点产生的中间激活值来计算权重梯度与输入梯度。为了在反向阶段能够访问这些前向输出，自动微分引擎默认会将每一层的中间结果都保留（Checkpoint）在显存中。因此，常规反向模式自动微分训练一个 $N$ 层网络所需的激活显存为 **$O(N)$**。

为了便于分析，幻灯片将前向与反向计算合并为简化视图：前向链路自左向右逐层推进并产生节点状态，反向链路自右向左逐层依赖对应的前向中间节点。

### 2.3 自动微分中的检查点（Checkpointing）技术

**激活检查点（Activation Checkpointing，又称梯度检查点 / 重计算）**的核心思想是用少量额外计算换取大幅显存节省，其执行流程可分为以下阶段：

- **步骤 0（前向阶段，稀疏保存）**：前向传播执行完整网络，但**仅保留被标记（着色）的少数检查点节点**的激活值，其余未标记层的中间激活值在消费后立即释放；
- **步骤 1、步骤 2（反向阶段，分段重计算）**：反向传播按段推进。当需要某一段内未保存的中间激活值时，从该段起点已保存的检查点出发，**在局部小段内重新执行前向计算**，恢复缺失的中间节点，随即完成该段的反向梯度计算，并在该段结束后立刻释放临时重算的中间张量。

### 2.4 亚线性显存复杂度推导：$O(\sqrt{N})$

对于一个包含 $N$ 层的串行神经网络，假设我们每隔 $K$ 层设置一个检查点（即全网络划分为 $N / K$ 个长度为 $K$ 的区段）：

1. **检查点保存开销（Checkpoint Cost）**：全网络前向过程需要常驻显存的检查点数量为 $N / K$，显存开销为 $O\left(\frac{N}{K}\right)$；
2. **段内重计算开销（Re-computation Cost）**：反向传播每次只需针对当前正在处理的一个区段（长度为 $K$）重算并临时保存该段内部的中间激活，显存开销为 $O(K)$。

由此得到总激活显存占用：

$$
\text{Memory Cost} = O\!\left(\frac{N}{K}\right) + O(K)
$$

通过均值不等式最小化上述两项之和，令两项同阶，选取分段步长：

$$
K = \sqrt{N}
$$

此时总激活显存从 $O(N)$ 降至亚线性级别的 **$O(\sqrt{N})$**，同时整个反向过程仅对每个非检查点节点额外重算一次前向传播，计算量仅增加约一次前向传播的开销。

---

## 3. 并行与分布式训练：编程抽象与数据并行

当单卡显存优化仍不足以支撑模型规模或训练吞吐需求时，需要借助**并行与分布式训练（Parallel and Distributed Training）**：利用多张 GPU 设备（可能分布于多台跨网络的 Worker 节点之上）协同完成同一个模型的训练任务。

### 3.1 数据并行（Data Parallel Training）

标准小批量随机梯度下降（Mini-batch SGD）的更新公式为：

$$
\theta \coloneqq \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\!\left(h_\theta(x^{(i)}),\, y^{(i)}\right)
$$

其中 $\theta$ 为模型参数，$\alpha$ 为学习率，$B$ 为全局批大小（Minibatch Size），$\ell$ 为单样本损失函数。

在**数据并行（Data Parallelism）**模式下，假设集群共有 $K$ 个工作节点（Workers）：
- **每个 Worker 持有完整的一份模型副本（Replica）**；
- 将全局大小为 $B$ 的小批量样本均匀切分，每个 Worker 仅读取其中的 $\frac{B}{K}$ 份子批量数据并独立完成前向与反向梯度计算；
- 随后通过集合通信将所有 Worker 上计算出的局部梯度求和聚合，完成一致的参数更新。

### 3.2 AllReduce 编程抽象与基于 AllReduce 的数据并行

**AllReduce** 是分布式同步数据并行中最核心的集合通信原语，其接口定义为：

```c
result = allreduce(float buffer[size])
```

**运行示例（两个 Worker 执行求和规约 `op=sum`）**：

```python
# Worker 0
comm = communicator.create()
a = [1, 2, 3]
b = comm.allreduce(a, op=sum)
assert b == [2, 2, 4]

# Worker 1
comm = communicator.create()
a = [1, 0, 1]
b = comm.allreduce(a, op=sum)
assert b == [2, 2, 4]
```

调用 `allreduce` 后，所有参与通信的 Worker 都会在本地获得完全相同的全局规约结果 `[2, 2, 4]`。

**基于 AllReduce 的数据并行训练流程**：
多个相同的计算图副本并行执行（每份副本包含 `data`, `label` 输入，前向 `linear(w1) -> linear(w2) -> loss`，以及反向 `loss-grad -> linear-grad(g2) -> linear-grad(g1)`）。以权重 $w_1$ 为例，跨网络同步与更新步骤如下：

$$
G_1 \leftarrow \operatorname{sum}\!\left(g_1 \text{ over replicas}\right), \qquad w_1 \leftarrow w_1 - \alpha G_1
$$

每个 Worker 在本地执行相同的权重更新，从而保证下一迭代开始时各副本的模型权重严格一致。

### 3.3 参数服务器（Parameter Server）抽象与数据并行

另一种经典的分布式数据并行编程抽象是**参数服务器（Parameter Server，PS）**，它将模型参数维护在远程的键值存储（Key-Value Store）服务端，并提供两个核心接口：

```python
ps.push(index, gradient)  # Worker 将指定参数索引的梯度推送至参数服务器
ps.pull(index)            # Worker 从参数服务器拉取最新更新后的参数权重
```

**基于 Parameter Server 的数据并行训练流程**：
- 各个 Worker 上同样并行运行完整的计算图副本，分别算出局部梯度 $g_1, g_2$；
- Worker 通过 `push` 将局部梯度发送到远程 Parameter Server；
- Parameter Server 在服务端聚合所有副本的梯度并直接执行权重更新：

$$
w_1 \leftarrow w_1 - \alpha \cdot \operatorname{sum}\!\left(g_1 \text{ over replicas}\right)
$$

- 更新完成后，服务端再将最新的权重 $w_1$ 发送（或由 Worker `pull`）回各工作节点，供下一轮前向传播使用。

### 3.4 通信与计算重叠（Communication-Computation Overlap）

在同步数据并行训练中，若严格等待整个反向传播全部结束后再统一同步所有参数梯度，网络通信延迟会直接暴露在关键路径上。然而观察跨迭代（Epoch $T$ 到 Epoch $T+1$）的计算图依赖关系可以发现：**存在大量机会在通过网络发送数据的同时继续执行本地计算**。

![Lecture 19 Slide 18：通信与计算重叠示意图。Epoch T 反向传播先产生浅层梯度 g2 即可启动 w2 的网络同步与更新，与计算 g1 并行；w1 更新完成后即可立即启动 Epoch T+1 的第一层前向计算，与 w2 的同步重叠](/assets/images/lec19_s18.png)

具体而言，如 Slide 18 所示：
1. 在 Epoch $T$ 的反向传播中，靠近损失函数的深层梯度 $g_2$ 最先计算完毕。此时无需等待前层梯度 $g_1$ 算完，即可立刻发起 $w_2$ 的同步与更新操作（`Sync and update w2`），使其与计算 $g_1$ 的反向算子（`linear-grad`）并行重叠；
2. 同样地，在进入 Epoch $T+1$ 时，一旦第一层权重 $w_1$ 完成同步与更新，即可立即启动 Epoch $T+1$ 的前向第一层计算（`linear(w1)`），而无需等待较后层权重 $w_2$ 的同步彻底结束。

---

## 4. 模型并行（Model Parallelism）

当单个模型本身的体积超出单张 GPU 的显存容量时，仅靠数据并行已无法在单卡上放下完整副本，必须引入**模型并行（Model Parallel Training）**，将单个计算图的不同部分映射到不同的 Worker（例如 Worker 0、Worker 1、Worker 2）上协同执行。

### 4.1 计算图切分与边界通信原语

考虑一个需要跨两张设备（Worker 0 与 Worker 1）运行的模型计算图：
1. **图划分（Graph Partitioning）**：将前向网络与对应的反向梯度子图按层（或按子模块）划分为两个区域，分别部署在 Worker 0（靠近 `Data` 输入侧）和 Worker 1（靠近 `Label` 损失侧）；
2. **插入点对点通信（`send` / `recv` Pairs）**：在跨设备的计算图切分边界处显式插入成对的通信节点：
   - **前向边界**：Worker 0 完成前段计算后执行 `send` 将中间激活发送给 Worker 1，Worker 1 通过 `recv` 接收后继续后段前向与损失计算；
   - **反向边界**：Worker 1 完成局部反向传播后执行 `send` 将切分边界处的激活梯度回传给 Worker 0，Worker 0 通过 `recv` 接收后继续执行前段反向传播。

---

## 5. 张量并行（Tensor Parallelism, TP）

除了按层切分计算图之外，对于单个体量极大的矩阵乘法算子（例如大模型中的宽线性层），可以直接将**单个张量及其矩阵乘法切分到多张 GPU 上并行执行**，即**张量并行（Tensor Parallelism，TP）**。

### 5.1 单个线性层的张量切分与 AllGather 抽象

考虑单个线性层计算：$Y = X \mathbin{@} W$（注：幻灯片示意图采用列向量/输出行分块视角展示权重矩阵 $W$ 的水平切分，输入 $X$ 在 GPU0 与 GPU1 上处于**复制（replicated）**状态，权重 $W$ 沿输出维度均分到 GPU0 与 GPU1）。

经过各自设备上的局部矩阵乘法后，输出激活向量处于**分片（sharded）**状态（GPU0 持有上半部分输出特征，GPU1 持有下半部分输出特征）。此时自然引出一个问题：**如何将该分片结果送入下一层？**

最直接的方式是使用集合通信原语 **AllGather** 将各卡的分片拼接还原为完整张量。AllGather 的接口与运行示例如下：

```c
result = allgather(float buffer[size])
```

```python
# Worker 0
comm = communicator.create()
a = [1, 2]
b = comm.allgather(a)
assert b == [1, 2, 3, 4]

# Worker 1
comm = communicator.create()
a = [3, 4]
b = comm.allgather(a)
assert b == [1, 2, 3, 4]
```

如图所示，执行 `allgather` 可以将分片视图（sharded）转换为每张卡都持有的完整复制视图（replicated），从而无缝喂给下一层：

![Lecture 19 Slide 24：张量并行中的单层切分与 AllGather 同步。输入 X 在 GPU0/GPU1 上复制，权重 W 按输出维度分片，产出分片输出后经 allgather 汇聚为复制视图，引出“如何避免这次 allgather”的核心优化问题](/assets/images/lec19_s24.png)

### 5.2 消除中间 AllGather：分片输入与 AllReduce 规约

为了避免在连续两层之间引入冗余的 `allgather` 通信，幻灯片提出了**互补切分方式**：假设输入张量 $X$ 已经是分片状态（GPU0 持有前半部分特征，GPU1 持有后半部分特征），此时只需将权重矩阵 $W$ 沿**归约维（输入特征维度）**做对应的切分：

- GPU0 计算局部部分和：$Y_1 = X_{\text{shard}, 0} \mathbin{@} W_{\text{shard}, 0}$；
- GPU1 计算局部部分和：$Y_2 = X_{\text{shard}, 1} \mathbin{@} W_{\text{shard}, 1}$；
- 最后通过一次 **`allreduce`（求和）** 将两张卡上的部分结果相加，直接得到完整的复制输出：

$$
Y = Y_1 + Y_2
$$

### 5.3 经典两阶段矩阵乘张量并行流水线

将上述两种互补的切分策略串联起来，就构成了大模型（如 Transformer 的 MLP 与 Multi-Head Attention 块）中最标准的**两阶段矩阵乘张量并行流水线（Two-Matmul TP Pipeline）**：

1. **第一层矩阵乘（$W_1$）**：输入为复制态（replicated），权重 $W_1$ 沿输出维度切分在 GPU0 与 GPU1 上，产出**分片态（sharded）**的中间激活（若中间存在逐元素非线性激活如 ReLU/GeLU，可直接在各卡分片上零通信完成）；
2. **第二层矩阵乘（$W_2$）**：直接消费第一层的分片态输出，权重 $W_2$ 沿输入维度切分在 GPU0（左半块）与 GPU1（右半块）上，各自计算出相同形状的**部分结果（partial results）**；
3. **跨卡规约（`allreduce`）**：在第二层之后仅执行**一次 `allreduce`**，将两张卡的部分结果相加，输出完整的复制态激活进入下一个模块。

![Lecture 19 Slide 26：典型的两阶段矩阵乘张量并行流水线。复制输入经输出维切分的 W1 得到分片中间结果，直接送入输入维切分的 W2 生成部分和，最终仅需一次 allreduce 即可得到完整输出](/assets/images/lec19_s26.png)

通过这种配对设计，连续两层矩阵乘法之间完全省去了中间的 `allgather` 通信，将通信频率减半。

---

## 6. 并行策略总结与进阶参考文献

### 6.1 核心并行范式总结

- **模型并行（Model Parallel Training）**：按照计算图的**子结构 / 算子 / 张量维度**对模型本身进行切分；
- **数据并行（Data Parallel Training）**：按照**训练数据（Batch 维度）**对计算负载进行切分；
- **统一系统优化原则**：无论采用何种并行范式，都必须充分挖掘**计算与通信重叠（Compute-Communication Overlap）**的机会，将网络延迟隐藏在 GPU 算力执行之中。

### 6.2 进阶并行与显存优化参考文献

除了本讲介绍的基础并行范式外，计算图还可以以更细粒度、自动化的方式进行混合并行与状态分片。幻灯片列出了以下四篇经典扩展读物：

1. **ZeRO**：*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*（将优化器状态、梯度与模型参数沿数据并行组逐级分片，消除数据并行的显存冗余）；
2. **FlexFlow**：*Beyond Data and Model Parallelism for Deep Neural Networks*（在样本、算子、属性、参数等多个维度自动搜索最优并行策略）；
3. **GSPMD**：*GSPMD: General and Scalable Parallelization for ML Computation Graphs*（基于张量分片注解在编译器层面自动推导并生成通用分布式 SPMD 计算图）；
4. **FSDP**：*FSDP: Fully Sharded Data Parallel*（PyTorch 生态中对 ZeRO-3 思想的工业级实现，按需聚合参数并即时释放）。
