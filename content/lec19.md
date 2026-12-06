本讲（CMU 10-414/714 Fall 2026，主讲：Tianqi Chen，课程共同主讲：Tim Dettmers）系统讲授**大模型训练系统（Training Large Models）**的两大核心支柱：其一是**单设备显存节省技术（Techniques for Memory Saving）**，重点剖析基于自动微分计算图的**激活重计算 / 梯度检查点（Checkpointing）**以实现亚线性 $O(\sqrt{N})$ 显存开销；其二是**多设备并行与分布式训练（Parallel and Distributed Training）**，系统讲解数据并行（AllReduce 与 Parameter Server 抽象）、通信与计算重叠、计算图切分式模型并行以及两阶段矩阵乘的张量并行（Tensor Parallelism）。

## 课程导论与知识大纲（Slides 01–03）

### Slide 01 · 课程标题：大模型训练（Training Large Models）

![Slide 01：10-414/714 深度学习系统课程第 19 讲标题页——大模型训练（Fall 2026，Tianqi Chen 与 Tim Dettmers，Carnegie Mellon University）](/assets/slides/lec19/slide-01.jpg)

本讲为卡内基梅隆大学（CMU）**10-414/714：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）** 2026 年秋季学期第 19 讲，主题为**大模型训练（Training Large Models）**，由 **Tianqi Chen（陈天奇）** 主讲（课程由 Tianqi Chen 与 Tim Dettmers 联合开设）。

当模型参数规模与训练数据集持续膨胀时，单张加速卡的显存容量与算力迅速成为系统瓶颈。本讲将自底向上回答两个核心问题：如何在单设备上尽可能压缩训练期显存占用，以及如何通过多种分布式并行范式将训练扩展到多设备与多机集群。

---

### Slide 02 · 本讲大纲（Outline）

![Slide 02：本讲核心大纲——显存节省技术（Techniques for memory saving）与并行和分布式训练（Parallel and distributed training）](/assets/slides/lec19/slide-02.jpg)

本讲内容分为两大主题：
1. **显存节省技术（Techniques for memory saving）**：分析训练期显存占用的主要来源，通过自动微分中的检查点（Checkpointing / 重计算）策略将激活显存从 $O(N)$ 降至 $O(\sqrt{N})$；
2. **并行与分布式训练（Parallel and distributed training）**：探讨数据并行、通信与计算重叠、模型并行以及张量并行等分布式训练编程抽象与系统优化技术。

---

### Slide 03 · 专题一：显存节省技术（Outline）

![Slide 03：大纲高亮进入第一部分——显存节省技术（Techniques for memory saving）](/assets/slides/lec19/slide-03.jpg)

幻灯片高亮进入第一部分：**显存节省技术（Techniques for memory saving）**，聚焦单设备场景下的 GPU 存储约束与激活内存管理。

---

## 一、单设备显存瓶颈与激活检查点技术（Slides 04–10）

### Slide 04 · 机器学习系统的三大要素（Elements of machine learning systems）

![Slide 04：机器学习系统的三要素（Model、Data、Compute）循环驱动关系，以及本讲关注的单卡降显存与训练扩展两大课题](/assets/slides/lec19/slide-04.jpg)

现代机器学习系统的演进由 **模型（Model）**、**数据（Data）** 与 **算力（Compute）** 三大要素共同驱动，三者形成相互促进的闭环：
- **原页内容翻译**：更大规模的数据集需要具备更强表达能力的大容量模型来充分拟合；而更大的模型容量反过来对底层计算设备提出了严苛要求。机器学习的成功是这三大要素协同作用的结果，近年的诸多前沿突破都要求我们将三者同时推向物理与工程极限。
- **今日聚焦的两个系统课题**：
  1. **如何降低显存消耗（reduce the memory consumption）**，从而在单张设备中容纳更大规模的模型；
  2. **如何扩展训练过程（scale up the training process）**，利用多设备高效完成大模型训练。

---

### Slide 05 · 回顾：GPU 存储层次结构（Recap: GPU memory hierarchy）

![Slide 05：GPU 存储层次结构示意图——Thread 私有寄存器、Block 内线程共享内存（64 KB/core）与全局显存（RTX 3080 10 GB、RTX 3090 24 GB、A100 40/80 GB）](/assets/slides/lec19/slide-05.jpg)

在硬件层面，GPU 具有多级存储层次结构（以片上与片外存储为例）：
- **寄存器（Registers）**：归属单个线程（如 `thread0`、`thread1`、...、`thread8` 等），访问延迟最低但容量极其有限；
- **共享内存（Shared memory）**：归属同一线程块（如 `block0` ... `block3` 等）所在的流多处理器（SM / Core），典型容量约为 **64 KB / core**；
- **全局内存（Global memory / 显存）**：所有线程块共同访问的大容量片外显存，用于存放模型权重、优化器状态和中间激活张量。

主流单卡 GPU 的全局显存容量依然是制约大模型单卡训练的首要物理边界：

| GPU 型号 | 全局显存容量（Global Memory） | 典型硬件定位 |
| :--- | :---: | :--- |
| NVIDIA RTX 3080 | 10 GB | 消费级单卡 |
| NVIDIA RTX 3090 | 24 GB | 消费级大显存单卡 |
| NVIDIA A100 | 40 GB / 80 GB | 数据中心训练卡 |

---

### Slide 06 · 训练期显存消耗的来源（Sources of memory consumption）

![Slide 06：典型神经网络训练计算图简化视图及显存消耗的三大来源——模型权重、优化器状态与中间激活值](/assets/slides/lec19/slide-06.jpg)

幻灯片左侧展示了一个典型神经网络训练计算图的简化视图（为突出激活与算子流向，权重节点被隐含在梯度算子步骤中）：
- **前向路径**：`input -> linear -> relu -> linear -> loss`（其中 `loss` 同时接收 `label` 输入计算损失）；
- **反向路径**：`label -> loss-grad -> linear-grad -> relu-grad -> linear-grad`；
- **跨路径依赖边**：前向节点 `input`、`linear`、`relu`、`linear` 的输出张量分别通过斜向依赖边送入对应的反向算子 `linear-grad`、`relu-grad`、`linear-grad`、`loss-grad`。

在执行完整的训练迭代时，GPU 全局显存占用主要来源于三个部分：
1. **模型权重（Model weights）**：例如各线性层的参数张量 $w_1, w_2$；
2. **优化器状态（Optimizer states）**：如左下角虚线框所示，除权重 $w_1, w_2$ 外，动量法（Momentum）或 Adam 等优化器还需长期维护一阶/二阶历史统计状态 $u_1, u_2$；
3. **中间激活值（Intermediate activation values）**：前向传播中各层产生的特征张量，必须在反向传播计算局部梯度时继续驻留在显存中。

---

### Slide 07 · 仅推理场景的显存节省：$O(1)$ 内存复用（Techniques for memory saving inference only）

![Slide 07：纯前向推理计算链示意图，通过交替循环复用两个缓冲区即可实现 O(1) 激活显存开销](/assets/slides/lec19/slide-07.jpg)

在 **仅执行前向推理（Inference only）** 的场景下，计算图只包含单纯的前向算子链：

```text
input ──▶ linear ──▶ relu ──▶ linear ──▶ loss
```

由于无需执行反向传播，任何一层的前向输出一旦被紧随其后的下一层消费完毕，其对应的显存缓冲区即可立即回收并覆写。因此，只需交替循环使用**两个缓冲区（Ping-Pong Buffers）**，计算一个 $N$ 层深度神经网络的最终输出就只需要 **$O(1)$** 的激活内存。

---

### Slide 08 · 训练期的激活显存开销：$O(N)$（Activation memory cost for training）

![Slide 08：训练期因反向梯度需要读取前向中间结果，常规自动微分需要 O(N) 激活显存；底部给出合并前向与反向计算的简化链式视图](/assets/slides/lec19/slide-08.jpg)

然而在 **模型训练（Training）** 场景下，上方的前向计算图中被标为橙色的中间节点（`linear`、`relu`、`linear`）输出激活值不能立即丢弃：
- 由于需要把这些中间结果保存在显存中（即作为检查点保留）以供后续反向梯度步骤读取，**训练一个 $N$ 层神经网络默认需要 $O(N)$ 的激活显存**。
- 为了便于后续分析重计算策略，幻灯片底部引入了一种**合并前向与梯度计算的简化视图**：用一排顺序连接的节点表示网络各层，自左向右的箭头代表前向计算，自右向左的箭头代表反向梯度回传，橙色填充表示该节点的激活张量当前驻留在显存中。

---

### Slide 09 · 自动微分中的检查点技术（Checkpointing techniques in AD）

![Slide 09：自动微分激活检查点（重计算）执行流程——Step 0 仅保留着橙色的稀疏检查点，Step 1 与 Step 2 按小段重算缺失的中间节点并完成反向梯度](/assets/slides/lec19/slide-09.jpg)

**激活检查点（Checkpointing，又称梯度检查点 / 激活重计算）** 的核心思想是用少量额外的局部前向计算来换取大幅度的激活显存压缩。结合图示的三步执行流程：
- **Step 0（稀疏保存前向检查点）**：执行完整前向传播，但**仅保留被着橙色的少数检查点节点**（图中第 2、4、6 个节点）的激活值；其余白色未着色节点的中间激活值在被下一层消费后即刻释放；
- **Step 1（后半段局部重算与反向）**：当反向传播推进到末尾区段时，从该段起点已保存的检查点出发，**在局部小段内重新执行前向计算**，补齐缺失的中间节点（此时该小段内的 3 个节点全部变为橙色活跃状态），随后完成该段的反向梯度计算，并在该段结束后立即释放临时恢复的中间激活；
- **Step 2（前一段局部重算与反向）**：反向继续向左推进到前一个区段，同样从该段起点保存的检查点出发重算缺失的中间激活，完成该区段的反向求导并释放临时显存。

---

### Slide 10 · 亚线性显存复杂度：$O(\sqrt{N})$（Sublinear memory cost）

![Slide 10：亚线性显存复杂度推导——每 K 层设置一个检查点时，总显存开销为检查点开销 O(N/K) 与段内重计算开销 O(K) 之和，取 K = sqrt(N) 达到最优](/assets/slides/lec19/slide-10.jpg)

对上述分段重计算策略进行定量复杂度分析：假设一个深度神经网络共有 $N$ 层，我们**每隔 $K$ 层设置一个检查点**（即将整条网络划分为 $N / K$ 个长度为 $K$ 的区段）：

1. **检查点保存开销（Checkpoint cost）**：整个前向传播过程（Forward computation）中必须常驻显存的检查点数量为 $\frac{N}{K}$，对应显存开销为 $O\!\left(\frac{N}{K}\right)$；
2. **段内重计算开销（Re-computation cost）**：在按段带重计算的反向传播（Gradient per segment with re-computation）中，同一时刻只需针对当前正在处理的一个长度为 $K$ 的区段重算并临时保存该段内部的中间激活，对应显存开销为 $O(K)$。

因此，总激活显存占用为：

$$
\text{Memory cost} = O\!\left(\frac{N}{K}\right) + O(K)
$$

为最小化上述两项之和，令两项同阶，选取最优分段步长：

$$
K = \sqrt{N}
$$

此时总激活显存从线性复杂度 $O(N)$ 降至亚线性级别的 **$O(\sqrt{N})$**。与此同时，由于每个非检查点节点仅在所属区段被反向处理时重新计算一次，整体计算量仅增加约一次前向传播的开销，实现了极为划算的时间—空间权衡。

---

## 二、并行与分布式训练：编程抽象与数据并行（Slides 11–18）

### Slide 11 · 专题二：并行与分布式训练（Outline）

![Slide 11：大纲过渡页——从单卡显存优化进入第二部分：并行与分布式训练（Parallel and distributed training）](/assets/slides/lec19/slide-11.jpg)

幻灯片进入第二部分：**并行与分布式训练（Parallel and distributed training）**（顶部灰显条目 `Programming abstractions` 提示本部分将围绕 AllReduce、Parameter Server、AllGather 等分布式通信与编程抽象展开）。

---

### Slide 12 · 并行训练问题（Parallel training problem）

![Slide 12：并行训练问题定义——利用可能分布在多个工作节点上的多块 GPU 设备协同训练一个模型](/assets/slides/lec19/slide-12.jpg)

当单张 GPU 的算力吞吐或显存容量依然无法满足大模型训练需求时，就需要解决**并行训练问题（Parallel training problem）**：
- **核心目标**：利用多块（GPU）设备（这些设备既可以位于同一台多卡主机内，也可以分布跨越多个网络互联的工作节点 / Worker nodes）协同训练同一个模型。

---

### Slide 13 · 数据并行训练（Data parallel training）

![Slide 13：数据并行训练原理——每个 Worker 运行相同的模型副本，各自处理 B/K 份小批量样本并计算局部梯度，最后将所有梯度求和聚合](/assets/slides/lec19/slide-13.jpg)

（注：原幻灯片图片中的损失梯度公式因演示文稿字体编码异常出现乱码，下面依据讲义原始语义与标准小批量 SGD 公式还原展示。）

标准小批量随机梯度下降（Mini-batch SGD）的优化更新公式为：

$$
\theta \coloneqq \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\!\left(h_\theta(x^{(i)}),\, y^{(i)}\right)
$$

其中 $\theta$ 为模型参数，$\alpha$ 为学习率，$B$ 为全局小批量大小（Minibatch size），$\ell$ 为单样本损失函数（Loss function）。

在 **数据并行训练（Data parallel training）** 模式下，假设集群共有 $K$ 个工作节点（Workers）：
- **每个 Worker 都运行同一份完整的模型副本（Replica）**；
- 让每个 Worker 仅读取全局小批量中的 $\frac{B}{K}$ 份子批量样本，各自独立完成前向计算与局部梯度求解；
- 随后通过集合通信将所有 Worker 计算出的局部梯度求和汇总，从而在数学上精确等价于全局批大小为 $B$ 的单机训练步骤。

---

### Slide 14 · AllReduce 编程抽象（Allreduce abstraction）

![Slide 14：AllReduce 编程抽象接口与双 Worker 求和规约运行示例](/assets/slides/lec19/slide-14.jpg)

**AllReduce** 是同步数据并行训练中最核心的集合通信原语，它将多个 Worker 上的同构缓冲区按指定规约操作（如求和 `sum`）聚合，并将结果同步分发给所有参与方。

**接口定义（Interface）**：

```c
result = allreduce(float buffer[size])
```

**运行示例（Running Example，两个 Worker 执行求和规约 `op=sum`）**：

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

调用 `comm.allreduce(a, op=sum)` 后，Worker 0 与 Worker 1 都会在本地获得完全一致的全局求和结果 `[2, 2, 4]`。

---

### Slide 15 · 基于 AllReduce 的数据并行训练（Data parallel training via allreduce）

![Slide 15：基于 AllReduce 的数据并行训练流程——多个相同计算图副本并行执行，通过网络对局部梯度 g1 执行跨副本求和规约后在本地同步更新权重 w1](/assets/slides/lec19/slide-15.jpg)

如图所示，集群中多个完全相同的计算图副本（包含 `data`、`label` 输入，前向 `linear(w1) -> linear(w2) -> loss`，以及反向 `loss-grad -> linear-grad(g2) -> linear-grad(g1)`）在各设备上并行执行：
1. 各副本基于自身分得的数据子批独立算出权重 $w_1, w_2$ 的局部梯度 $g_1, g_2$；
2. 以 $w_1$ 为例，各节点将局部梯度 $g_1$ 送入网络（Networks）执行 AllReduce 求和规约，得到全局聚合梯度：

$$
G_1 \leftarrow \operatorname{sum}\!\left(g_1 \text{ over replicas}\right)
$$

3. 所有副本利用相同的全局梯度 $G_1$ 在本地独立执行参数更新：

$$
w_1 \leftarrow w_1 - \alpha G_1
$$

由于初始权重一致且每轮更新量完全相同，各副本的模型权重在每一轮迭代后始终保持严格同步。

---

### Slide 16 · 参数服务器抽象（Parameter server abstraction）

![Slide 16：参数服务器（Parameter Server）抽象接口（push / pull）与基于键值存储的服务端架构示意图](/assets/slides/lec19/slide-16.jpg)

另一种经典的分布式数据并行编程抽象是**参数服务器（Parameter server）**。与去中心化的 AllReduce 不同，它将模型参数集中托管在远端服务端（**键值存储 / Key-value store**）之上，由服务端直接执行权重更新。

**核心接口（Interface）**：

```python
ps.push(index, gradient)  # Worker 将指定参数索引对应的局部梯度推送至参数服务器
ps.pull(index)            # Worker 从参数服务器拉取最新更新后的权重参数
```

如右侧示意图所示，训练样本（`examples`）被切分送入多台 GPU Worker 计算梯度后，通过 `push` 汇总至顶层的键值存储（`key-value store`）；参数服务器在服务端完成累加与权重更新（图中蓝色自环箭头）后，再由各 Worker 通过 `pull` 获取最新参数进入下一轮计算。

---

### Slide 17 · 基于参数服务器的数据并行训练（Data parallel training via parameter server）

![Slide 17：基于 Parameter Server 的数据并行训练流程——Worker 将局部梯度 g1 推送至远程参数服务器，服务端汇总求平均/和并更新 w1 后回传给各副本](/assets/slides/lec19/slide-17.jpg)

将 Parameter Server 抽象映射到多副本计算图执行流上，步骤如下：
1. 多个相同的计算图副本并行运行，分别计算出局部梯度 $g_1, g_2$；
2. 各 Worker 通过 `push` 将局部梯度 $g_1$ 发送至远程 **Parameter server**；
3. 参数服务器在远端聚合所有副本的梯度并直接完成权重更新：

$$
w_1 \leftarrow w_1 - \alpha \operatorname{sum}\!\left(g_1 \text{ over replicas}\right)
$$

4. 更新完成后，参数服务器将最新的权重 $w_1$ 发回（或由 Worker 执行 `pull` 取回）各计算副本，用于下一轮前向计算。

---

### Slide 18 · 通信与计算重叠（Communication computation overlap）

![Slide 18：跨迭代通信与计算重叠示意图——Epoch T 反向传播先产生深层梯度 g2 即可异步同步 w2（与计算 g1 重叠）；w1 更新完毕即可立即开启 Epoch T+1 前向第一层计算](/assets/slides/lec19/slide-18.jpg)

在同步数据并行训练中，如果在反向传播完全结束之后才统一发起所有参数的网络通信，网络传输延迟就会直接阻塞关键路径。然而观察跨迭代周期（从 `Epoch T` 到 `Synchronization` 再到 `Epoch T + 1`）的依赖图，可以发现**存在大量在通过网络发送数据的同时继续执行本地计算的重叠机会**：
1. **后向阶段的重叠（Backward Overlap）**：在 `Epoch T` 的反向传播中，靠近损失函数的深层梯度 $g_2$ 最先算完。此时无需等待浅层梯度 $g_1$ 计算完毕，即可立刻启动 `Sync and update w2` 的网络同步与更新，使其与计算 $g_1$ 的本地 `linear-grad` 算子并行执行；
2. **前向阶段的重叠（Forward Overlap）**：在进入 `Epoch T + 1` 时，只要浅层权重 $w_1$ 完成 `Sync and update w1`，即可立即启动下一轮的第一层前向算子 `linear(w1)`，而无需等待更深层权重 $w_2$ 的网络同步彻底结束。

---

## 三、模型并行与张量并行（Slides 19–26）

### Slide 19 · 模型并行训练（Model parallel training）

![Slide 19：模型并行训练示意图——将同一张计算图的不同部分映射到不同工作节点（Worker0、Worker1、Worker2）上协同执行](/assets/slides/lec19/slide-19.jpg)

当单个模型本身的体积（权重与中间激活）超出单张 GPU 的显存上限，或者希望跨设备切分单样本计算负载时，需要引入**模型并行训练（Model parallel training）**：
- **核心思想**：将单个计算图的不同部分（Maps parts of the computation graph）映射到不同的工作节点（例如图中的 `Worker0`、`Worker1`、`Worker2`）上分工执行，节点之间通过纵横相连的依赖边传递中间计算结果。

---

### Slide 20 · 为模型并行切分计算图（Breaking up the computation for model parallelism）

![Slide 20：面向模型并行的计算图划分——用垂直虚线将包含前向与反向路径的计算图拆分为 Worker0（输入侧）与 Worker1（标签侧）两部分](/assets/slides/lec19/slide-20.jpg)

考虑一个需要跨两台设备运行的前向—反向训练计算图（包含左侧的 `Data` 输入节点和右侧的 `Label` 监督节点）：
- 如图所示，可以沿图中垂直虚线将整张计算图划分为左右两个子图，分别分配给 **Worker0**（负责靠近 `Data` 输入的前半段前向层与对应反向梯度层）与 **Worker1**（负责靠近 `Label` 损失的后半段前向层与对应反向梯度层）；
- 此时，凡是跨越中间虚线的有向边，就构成了必须通过设备间通信来满足的数据依赖边界。

---

### Slide 21 · 在计算图切分边界插入 `send` / `recv` 通信对（Breaking up the computation for model parallelism）

![Slide 21：在模型并行计算图切分边界插入成对的 send 与 recv 通信节点，分别负责前向激活传递与反向梯度回传](/assets/slides/lec19/slide-21.jpg)

在完成计算图划分之后，需要在跨设备的切分边界处显式插入成对的点对点通信原语 **`send` / `recv` pairs**（图中绿色椭圆节点）：
- **前向切分边界**：`Worker0` 完成前半段前向算子后执行 `send`，将边界激活张量发送出去；`Worker1` 通过配对的 `recv` 接收该激活，继续完成后续前向计算与损失求解；
- **反向切分边界**：`Worker1` 完成局部反向算子后执行 `send`，将边界激活梯度回传；`Worker0` 通过配对的 `recv` 接收梯度，继续完成前半段的反向传播。

---

### Slide 22 · 张量并行（Tensor Parallelism, TP）

![Slide 22：张量并行（TP）原理图——单个线性层 Y = W @ X 中，输入 X 在两张卡上复制，权重 W 按输出维分片至 GPU0 与 GPU1，引出“如何送入下一层”的问题](/assets/slides/lec19/slide-22.jpg)

除了按层或子图模块划分模型外，对于大模型中体积庞大的单个矩阵乘法算子（如宽线性层），可以直接**跨设备切分张量数据本身（Partitions tensor data across devices）**，即**张量并行（Tensor Parallelism, TP）**。

考虑单个线性层计算 $Y = W \mathbin{@} X$：
- 输入张量 $X$ 在 `GPU0` 与 `GPU1` 上均保留完整副本，处于 **复制（replicated）** 状态；
- 权重矩阵 $W$ 沿输出维度水平均分，上半块存放在 `GPU0`（橙色），下半块存放在 `GPU1`（黄色）；
- 两张 GPU 各自完成局部矩阵乘后，输出张量 $Y$ 的上半部分与下半部分分别驻留在 `GPU0` 与 `GPU1` 上，处于分片状态。此时引出关键问题：**如何将该分片结果送入下一层？（How to feed to the next layer?）**

---

### Slide 23 · AllGather 编程抽象（Allgather abstraction）

![Slide 23：AllGather 编程抽象接口与双 Worker 拼接示例，将各设备上的局部切片汇总为完整张量](/assets/slides/lec19/slide-23.jpg)

解决上述分片输出拼接问题最直接的集合通信原语是 **AllGather**，它收集所有 Worker 本地的分片缓冲区并按序拼接，使每个 Worker 都获得完整的全量张量。

**接口定义（Interface）**：

```c
result = allgather(float buffer[size])
```

**运行示例（Running Example）**：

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

经过 `allgather` 后，Worker 0 与 Worker 1 都得到了拼接后的完整数组 `[1, 2, 3, 4]`。

---

### Slide 24 · 张量并行中使用 AllGather 还原复制视图（Tensor Parallelism with Allgather）

![Slide 24：利用 AllGather 将分片输出（sharded）还原为复制视图（replicated）以喂给后续网络层，并引出“如何避免 allgather”的优化目标](/assets/slides/lec19/slide-24.jpg)

将 AllGather 应用于 Slide 22 的单层切分方案：
- 复制输入 $X$ 经过按输出维切分的权重 $W$（`GPU0` / `GPU1`）计算后，得到 **分片态（sharded）** 输出；
- 通过执行 **`allgather`** 通信，将分布在两张卡上的分片结果（sharded）转换为每张卡都持有的完整**复制视图（replicated）**，从而可以无缝接入后续网络层（`...`）；
- 但 `allgather` 会带来不可忽视的跨卡通信开销，因此幻灯片进一步追问：**如何避免这次 `allgather`？（How to avoid allgather?）**

---

### Slide 25 · 消除 AllGather：分片输入与 AllReduce 规约（Tensor Parallelism with Allreduce）

![Slide 25：从分片输入 X 出发，将权重 W 沿列/输入维切分，各 GPU 计算部分和 Y1 与 Y2，再通过一次 allreduce 求和得到完整输出 Y](/assets/slides/lec19/slide-25.jpg)

为了消去中间层的 `allgather`，可以采用**互补的矩阵切分方式**：不再要求下一层的输入 $X$ 是复制态，而是**直接从分片态的输入 $X$（Start with sharded $X$）出发**：
- 输入 $X$ 沿特征维切分，上半部分在 `GPU0`（橙色），下半部分在 `GPU1`（黄色）；
- 权重矩阵 $W$ 相应地沿 **输入/归约维度（列方向）** 切分为左半块（橙色，`GPU0`）与右半块（黄色，`GPU1`）；
- 两张 GPU 各自使用本地分片完成局部矩阵乘，生成形状完整但数值仅为部分和的结果 $Y_1$ 与 $Y_2$；
- 最后通过一次 **`allreduce`（求和）** 将所有部分结果相加，直接得到完整的复制态输出：

$$
Y = Y_1 + Y_2
$$

---

### Slide 26 · 典型两阶段矩阵乘张量并行流水线（Typical TP Pipeline）

![Slide 26：典型的两阶段矩阵乘张量并行流水线——复制输入经输出维切分权重 W1 得到分片结果，直接送入输入维切分权重 W2 得到部分和，最终仅需一次 allreduce](/assets/slides/lec19/slide-26.jpg)

将 Slide 24 的“复制输入 $\rightarrow$ 分片输出”层与 Slide 25 的“分片输入 $\rightarrow$ 部分和 + AllReduce”层串联配对，就构成大模型（例如 Transformer 的两层前馈网络 MLP 与多头注意力投影块）中最经典的**两阶段矩阵乘张量并行流水线（A typical tensor parallel pipeline involves two matmuls）**：
1. **第一阶段矩阵乘（$W_1$）**：输入为**复制态（replicated）**，$W_1$ 沿输出维度水平切分至 `GPU0` 与 `GPU1`，直接产出 **分片态（sharded）** 的中间激活（若两层之间存在 ReLU / GeLU 等逐元素非线性激活，各卡可直接在本地分片上零通信完成）；
2. **第二阶段矩阵乘（$W_2$）**：直接消费第一层产出的分片中间激活，无需插入 `allgather`；$W_2$ 沿输入/归约维度垂直切分，使 `GPU0` 与 `GPU1` 分别计算出相同形状的**部分结果（partial results）**；
3. **跨卡规约（`allreduce`）**：仅在第二层矩阵乘之后执行**一次 `allreduce`** 将两卡的部分结果求和，即得到完整一致的复制态输出进入下一个网络模块。

通过这种“输出维切分（行切分/列并行视具体矩阵布局而定）接输入维切分”的互补配对，连续两层线性变换之间的通信次数从两次缩减为一次。

---

## 四、总结与进阶并行参考文献（Slides 27–29）

### Slide 27 · 并行化策略总结（Parallelization summary）

![Slide 27：并行化方法总结——模型并行按计算图部件切分，数据并行按数据切分，在所有情形下均应挖掘计算与通信重叠的机会](/assets/slides/lec19/slide-27.jpg)

对本讲所讨论的分布式训练核心范式进行高度概括：
- **模型并行训练（Model parallel training）**：按照**计算图中的不同部分**（如层段、算子子图或张量切片）进行切分；
- **数据并行训练（Data parallel training）**：按照 **训练数据（Batch 维度）** 进行切分；
- **通用的系统级黄金准则**：在所有并行训练场景下，都应当充分挖掘并利用 **将计算与通信重叠（overlap compute with communication）** 的机会，把网络同步延迟隐藏在设备算力执行之中。

---

### Slide 28 · 进阶并行化方法与扩展读物（Advanced parallelization methods）

![Slide 28：进阶并行化方法与可选扩展阅读文献列表——ZeRO、FlexFlow、GSPMD 与 FSDP](/assets/slides/lec19/slide-28.jpg)

除了上述基础的数据并行、模型并行与两阶段张量并行之外，还存在更丰富、更自动化的计算图并行切分与显存分片方案。幻灯片列出了四篇极具影响力的可选扩展文献（Optional reference readings）：
1. **ZeRO**：*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* —— 通过在数据并行工作节点之间对优化器状态、梯度和模型参数进行三级分片（Stage 1/2/3），彻底消除数据并行中的冗余显存副本，支撑万亿参数级模型训练；
2. **FlexFlow**：*Beyond Data and Model Parallelism for Deep Neural Networks* —— 提出 SOAP（Sample、Operator、Attribute、Parameter）多维并行搜索空间，利用自动化搜索与代价模型为任意计算图寻找最优混合并行策略；
3. **GSPMD**：*GSPMD: General and Scalable Parallelization for ML Computation Graphs* —— 基于轻量的张量分片注解，在编译期通过分片传播自动推导并生成通用、可扩展的分布式 SPMD 计算图；
4. **FSDP**：*FSDP: Fully Sharded Data Parallel* —— PyTorch 生态中对全分片数据并行（ZeRO-3 思想）的工业级实现，在前向与反向按需通过 AllGather 聚合当前层参数并在计算完毕后即时释放，兼顾数据并行的易用性与极高的显存效率。

---

### Slide 29 · 课程回顾与总结（Outline）

![Slide 29：第 19 讲结尾大纲回顾页——显存节省技术与并行和分布式训练](/assets/slides/lec19/slide-29.jpg)

课程末尾再次回到开篇大纲（`Techniques for memory saving` 与 `Parallel and distributed training`），完成第 19 讲大模型训练系统全景的闭环：单设备内利用检查点重计算突破激活显存的 $O(N)$ 瓶颈至 $O(\sqrt{N})$；多设备间结合数据并行、通信计算重叠、计算图切分模型并行以及低通信开销的两阶段张量并行，协同实现大规模深度学习模型的高效训练。
