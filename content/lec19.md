本讲（CMU 10-414/714 Fall 2026，主讲：Tianqi Chen，共同授课：Tim Dettmers）聚焦 **大模型训练**（Training Large Models）的两大核心系统问题：其一是单设备显存优化，通过剖析训练计算图中的显存构成与自动微分中的 **激活检查点**（Checkpointing / 重计算），将 $N$ 层网络的激活显存从 $O(N)$ 压缩至亚线性的 $O(\sqrt{N})$；其二是多设备与多节点并行分布式训练，系统覆盖数据并行（AllReduce 与 Parameter Server 抽象）、通信与计算重叠、基于计算图切分的模型并行，以及以两阶段矩阵乘为核心的 **张量并行**（Tensor Parallelism）。

## 课程导览与主题大纲

### Slide 01 · 课程标题：大模型训练

![Slide 01：10-414/714 深度学习系统第 19 讲标题页——大模型训练](/assets/slides/lec19/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Training Large Models（大模型训练）
- **学期与授课教师**：Fall 2026，Tianqi Chen（本讲主讲）与 Tim Dettmers，Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 本讲大纲

![Slide 02：本讲大纲——显存节省技术与并行分布式训练](/assets/slides/lec19/slide-02.jpg)

幻灯片标题为 **Outline**（大纲），列出本讲的两大核心板块：

1. **Techniques for memory saving**（显存节省技术）
2. **Parallel and distributed training**（并行与分布式训练）

---

### Slide 03 · 进入第一部分：显存节省技术

![Slide 03：大纲高亮第一部分——显存节省技术](/assets/slides/lec19/slide-03.jpg)

幻灯片标题为 **Outline**（大纲），第一项保持黑色高亮，第二项置灰，标志正式进入第一专题：

- **Techniques for memory saving**（显存节省技术）——当前主题
- *Parallel and distributed Training*（并行与分布式训练）——下一主题

---

## 一、单设备显存瓶颈与激活检查点

### Slide 04 · 机器学习系统的三大要素

![Slide 04：机器学习系统三要素（Model、Data、Compute）循环示意图与本讲两大核心问题](/assets/slides/lec19/slide-04.jpg)

幻灯片标题为 **Elements of machine learning systems**（机器学习系统的要素）。

- **左侧图示解析**：图中由蓝色虚线圆环串联起三个彩色圆形节点，构成相互驱动的闭环——顶部蓝色节点为 **Model**（模型），左下橙棕色节点为 **Data**（数据），右下绿色节点为 **Compute**（算力）。
- **右侧正文翻译**：
  > 更大规模的数据集需要更大的模型容量，而更大的模型容量反过来对计算设备提出了更高要求。机器学习的成功是这三大要素共同作用的结果；近年来的诸多突破都要求我们将三者同时推向极限。
- **今日研究的两个主题**（*Today we will study two topics:*）：
  - **如何降低显存消耗**，使我们能够将更大的模型装入单个设备中（*How to reduce the memory consumption, so we can fit bigger models into a single device.*）；
  - **如何扩展训练过程**（*How to scale up the training process*）。

---

### Slide 05 · 回顾：GPU 存储层次结构

![Slide 05：GPU 存储层次结构示意图与主流 GPU 全局显存容量对比](/assets/slides/lec19/slide-05.jpg)

幻灯片标题为 **Recap: GPU memory hierarchy**（回顾：GPU 存储层次结构）。

- **左侧硬件层次图解析**：
  - 顶层划分为多个线程块（`block0`、`...`、`block3`）。
  - 在 `block0` 内部包含多个并行线程（`thread0`、`thread1`、`...`、`thread8`），每个线程拥有私有的 **Registers**（寄存器，蓝色矩形）。
  - 同一线程块内的所有线程共同访问块内的 **Shared memory**（共享内存，位于各线程下方的横向蓝色长条）。
  - 所有线程块下方是跨越整张 GPU 的 **Global memory**（全局显存，底部宽幅蓝色长条）。
- **右侧容量参数翻译**：
  - **共享内存**（Shared memory）：每个核心（SM / core）**64 KB**（*64 KB per core*）。
  - **GPU 显存 / 全局内存**（GPU memory / Global memory）：

| GPU 型号 | 全局显存容量 |
| :--- | :--- |
| `RTX3080` | 10 GB |
| `RTX3090` | 24 GB |
| `A100` | 40 / 80 GB |

尽管全局显存是 GPU 上容量最大的存储层级，但在大模型训练场景下，数十 GB 的物理上限仍是首要硬约束。

---

### Slide 06 · 显存消耗的主要来源

![Slide 06：训练阶段计算图、优化器状态与显存消耗三大来源示意图](/assets/slides/lec19/slide-06.jpg)

幻灯片标题为 **Sources of memory consumption**（显存消耗的来源）。

- **左上角说明文字**：*A simplified view of a typical computational graph for training, weights are omitted and implied in the grad steps.*（典型训练计算图的简化视图，权重在图中省略并隐含于梯度计算步骤中。）
- **左侧训练计算图解析**：
  - **前向传播链**（上排，从左到右）：圆形输入节点 `input` $\to$ `linear` $\to$ `relu` $\to$ `linear` $\to$ `loss`。右侧圆形节点 `label` 向上连入 `loss`，同时向左连入 `loss-grad`。
  - **反向传播链**（下排，从右到左）：`label` $\to$ `loss-grad` $\to$ `linear-grad` $\to$ `relu-grad` $\to$ `linear-grad`。
  - **跨前反向的斜向依赖边**：从前向的 `input`、第一个 `linear`、`relu` 与第二个 `linear` 分别引出斜向右下方的箭头，指向对应的反向节点（`linear-grad`、`relu-grad`、`linear-grad`、`loss-grad`），表明反向求导必须读取前向阶段产生的中间结果。
- **左下角虚线框**：标注为 **Optimizer states**（优化器状态），内部包含四个绿色圆形节点——深绿色的权重参数 $w_1, w_2$ 与浅绿色的优化器辅助状态 $u_1, u_2$（如动量项、Adam 一阶/二阶矩估计等）。
- **右侧显存消耗来源清单**（*Sources of memory consumption*）：
  - **模型权重**（Model weights）
  - **优化器状态**（Optimizer states）
  - **中间激活值**（Intermediate activation values）

---

### Slide 07 · 仅推理阶段的显存节省技术

![Slide 07：仅推理前向计算图与双缓冲 O(1) 显存复用说明](/assets/slides/lec19/slide-07.jpg)

幻灯片标题为 **Techniques for memory saving inference only**（仅适用于推理阶段的显存节省技术）。

- **图示解析**：相较于上一页的训练计算图，推理阶段仅保留单向前向链：`input`（圆）$\to$ `linear` $\to$ `relu` $\to$ `linear` $\to$ `loss`，不再包含任何反向节点或跨层斜向依赖边。
- **正文翻译**：
  > 通过循环复用两个缓冲区（cycling through two buffers），我们只需 $O(1)$ 的显存即可计算一个 $N$ 层深度网络的最终输出。
- **机制说明**：在前向推理中，只要当前层的输出计算完毕，上一层的输入激活张量便不再被后续算子引用，其显存可以立即释放并交替复用于下一层输出（双缓冲 ping-pong buffer），因此峰值激活显存仅取决于相邻两层的最大张量尺寸，与网络深度 $N$ 无关。

---

### Slide 08 · 训练阶段的激活显存开销

![Slide 08：训练阶段必须保留中间激活的橙色标记图与双向箭头简化表示](/assets/slides/lec19/slide-08.jpg)

幻灯片标题为 **Activation memory cost for training**（训练阶段的激活显存开销）。

- **顶部图示解析**：在完整的前反向训练计算图中，前向路径上的三个中间节点（`linear`、`relu`、`linear`）被涂成 **橙色**，直观标出它们由于被下方对应的 `grad` 节点引用，在整个前向传播结束到对应反向算子执行完毕之前都必须驻留在显存中。
- **正文翻译**：
  > 由于需要为后续梯度计算步骤保留（检查点保存 / checkpoint）中间激活值，训练一个 $N$ 层神经网络需要 $O(N)$ 的显存。
  >
  > 接下来我们将使用如下简化视图，将前向计算与梯度计算合并表示：
- **底部简化视图解析**：一条由 6 个橙色方块组成的横向链，相邻方块之间用一对反向的水平箭头连接——上方指向右的箭头表示 **前向传播**，下方指向左的箭头表示 **反向梯度传播**。图中所有 6 个节点均为橙色，代表标准反向模式自动微分会缓存全部 $N$ 层的激活值，带来 $O(N)$ 的线性显存占用。

---

### Slide 09 · 自动微分中的检查点技术

![Slide 09：自动微分中分段检查点与局部重计算的 Step 0、Step 1、Step 2 执行流程](/assets/slides/lec19/slide-09.jpg)

幻灯片标题为 **Checkpointing techniques in AD**（自动微分中的检查点技术）。

- **三步执行图示解析**（以 6 个顺序节点 1–6 为例）：
  - **Step 0**（前向传播与稀疏保存）：仅存在向右的前向箭头。6 个节点按「白、橙、白、橙、白、橙」交替排列，即仅将第 2、4、6 个节点（橙色）作为检查点常驻显存，而第 1、3、5 个白色节点在算出后继节点后即刻释放。
  - **Step 1**（后段重计算与反向求导）：对应于原链第 4–6 号节点的局部子段，三个节点均变为橙色并带有双向箭头——系统以已保存的第 4 号检查点为起点，沿向右箭头重新前向算出缺失的第 5 号中间节点，随即沿向左箭头完成 $6 \to 5 \to 4$ 的梯度回传；完成后释放第 5、6 号节点的临时激活。
  - **Step 2**（前段重计算与反向求导）：对应于原链第 2–4 号节点的局部子段，三个节点变为橙色并带有双向箭头——以第 2 号检查点为起点重新前向算出第 3 号节点，再沿向左箭头完成 $4 \to 3 \to 2$ 的梯度回传。
- **底部要点翻译**：
  - 仅对着色节点保存检查点（*Only checkpoint colored nodes (step 0)*）；
  - 按小段重新计算缺失的中间节点（*Recompute the missing intermediate nodes in small segments (step 1, 2)*）。

---

### Slide 10 · 亚线性显存开销分析

![Slide 10：每 K 层设置检查点的 O(N/K) + O(K) 显存公式与 K = sqrt(N) 最优解](/assets/slides/lec19/slide-10.jpg)

幻灯片标题为 **Sublinear memory cost**（亚线性显存开销）。

- **上部图示解析**：复用 Slide 09 的三行分段重计算示意图，左侧标签改写为更通用的阶段名称：
  - 第 1 行：**Forward computation**（前向计算，仅保留每隔 $K$ 层的橙色检查点）；
  - 第 2–3 行：**Gradient per segment with re-computation**（带重计算的逐段梯度计算）。
- **下部公式与最优参数推导**：
  - 条件说明：对于一个 $N$ 层神经网络，如果我们每隔 $K$ 层保存一个检查点（*For a $N$ layer neural network, if we checkpoint every $K$ layers*），其总激活显存开销为：

$$\text{Memory cost} = \underbrace{O\left(\frac{N}{K}\right)}_{\text{Checkpoint cost（检查点开销）}} + \underbrace{O(K)}_{\text{Re-computation cost（段内重计算开销）}}$$

  - 图中两支箭头分别指向两项：第一项 $O(N/K)$ 为 **Checkpoint cost**（全网保存的检查点数量），第二项 $O(K)$ 为 **Re-computation cost**（单段反向求导时需临时展开并保留的局部激活数量）。
  - 右侧给出最优分段间隔：**Pick $K = \sqrt{N}$**（选取 $K = \sqrt{N}$）。代入后两项达到平衡，总激活显存从 $O(N)$ 降至 **亚线性** 的 $O(\sqrt{N})$，而代价仅仅是额外增加约一次前向传播的计算量（总前向计算次数由 1 次变为约 2 次）。

---

## 二、数据并行训练与通信计算重叠

### Slide 11 · 进入第二部分：并行与分布式训练

![Slide 11：大纲高亮第二部分——并行与分布式训练](/assets/slides/lec19/slide-11.jpg)

幻灯片标题为 **Outline**（大纲），第一项置灰（注：原页幻灯片置灰条目文字写作 *Programming abstractions*，应为沿用旧版大纲模板所致），第二项保持黑色高亮，标志正式进入第二专题：

- *Programming abstractions*（置灰项）
- **Parallel and distributed training**（并行与分布式训练）——当前主题

---

### Slide 12 · 并行训练问题定义

![Slide 12：并行训练问题定义与多卡 GPU 服务器硬件示意](/assets/slides/lec19/slide-12.jpg)

幻灯片标题为 **Parallel training problem**（并行训练问题）。

- **左侧正文翻译**：
  > 利用多个（GPU）设备——这些设备可能分布在多个工作节点（worker nodes）上——来协同训练一个模型。（*Leverage multiple (GPU) devices that are possibly distributed over several worker nodes to train a model.*）
- **右侧配图说明**：展示了一台搭载 4 张 NVIDIA GeForce GTX TITAN 显卡并列插槽的多 GPU 硬件平台，直观对应单机多卡乃至多机多卡集群的并行算力基础设施。

---

### Slide 13 · 数据并行训练

![Slide 13：数据并行训练的小批量梯度更新公式与工作节点分工说明](/assets/slides/lec19/slide-13.jpg)

幻灯片标题为 **Data parallel training**（数据并行训练）。

- **损失函数与小批量梯度更新公式**（*Loss function*；注：幻灯片栅格化图片中存在数学字体渲染乱码，以下依据原始 PDF 文本层还原精确公式）：

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_{\theta} \ell\big(h_{\theta}(x^{(i)}), y^{(i)}\big)$$

  其中 $\theta$ 为模型参数，$\alpha$ 为学习率，$B$ 为小批量（minibatch）样本总数，$(x^{(i)}, y^{(i)})$ 为第 $i$ 个训练样本及标签，$h_{\theta}$ 为模型前向函数，$\ell$ 为损失函数。
- **正文翻译**：
  - 让每个工作节点（worker）访问该小批量的 $\frac{B}{K}$ 份数据，各自独立执行梯度计算，然后将所有工作节点的梯度汇总相加（*Let each worker access $\frac{B}{K}$ fraction of the minibatch, and run gradient computation then sum up all gradients together.*）。
  - 每个工作节点运行的都是同一个模型的完整副本（*Every worker runs the same replica of the model*）。

由于总梯度是各样本梯度的线性求和，将数据按 $K$ 路切分后再做梯度求和，在数学上与单卡使用批量大小 $B$ 训练完全等价。

---

### Slide 14 · AllReduce 通信抽象

![Slide 14：AllReduce 接口定义与 Worker 0 / Worker 1 双节点运行示例](/assets/slides/lec19/slide-14.jpg)

幻灯片标题为 **Allreduce abstraction**（AllReduce 抽象）。

- **接口定义**（*Interface*）：

```c
result = allreduce(float buffer[size])
```

- **运行示例**（*Running Example*）：图中左右并列展示 `Worker 0` 与 `Worker 1` 各自的执行代码，中间的水平虚线表示集合通信同步屏障（barrier）：

```python
# Worker 0
comm = communicator.create()
a = [1, 2, 3]
b = comm.allreduce(a, op=sum)
# ---------- synchronization barrier ----------
assert b == [2, 2, 4]
```

```python
# Worker 1
comm = communicator.create()
a = [1, 0, 1]
b = comm.allreduce(a, op=sum)
# ---------- synchronization barrier ----------
assert b == [2, 2, 4]
```

`allreduce` 属于对称的集合通信原语：所有参与节点提供同形状的本地缓冲区，按指定归约算子（此处为逐元素求和 `op=sum`）聚合所有节点的输入，并将相同的归约结果 `[2, 2, 4]` 同步返回给每一个工作节点。

---

### Slide 15 · 基于 AllReduce 的数据并行训练

![Slide 15：基于 AllReduce 实现数据并行训练的多副本计算图与梯度归约更新流程](/assets/slides/lec19/slide-15.jpg)

幻灯片标题为 **Data parallel training via allreduce**（基于 AllReduce 的数据并行训练）。

- **顶部说明**：*Many replicas of the same graph run in parallel*（同一个计算图的多个副本并行运行）。
- **图示解析**：
  - **左侧重叠虚线框**：代表在多个设备上并行运行的相同模型副本。以前景副本为例：
    - 左侧纵向路径为前向计算：`data` 经权重 $w_1$（绿色圆）参与第一层 `linear`，经激活层后与权重 $w_2$（绿色圆）参与第二层 `linear`，最后与 `label` 共同算出 `loss`。
    - 右侧纵向路径自底向上为反向计算：`label` $\to$ `loss-grad` $\to$ 第二层 `linear-grad`（产出局部梯度 $g_2$）$\to$ 激活梯度 $\to$ 第一层 `linear-grad`（产出局部梯度 $g_1$）。
  - **右侧通信与本地更新流程**：
    - 各副本将本地算出的梯度 $g_1$ 发送至 **Networks**（网络层）执行 AllReduce 求和：
      $$G_1 \leftarrow \mathrm{sum}(g_1 \text{ over replicas})$$
    - 归约后的全局梯度 $G_1$ 返回各副本内部，每个副本在本地执行相同的参数更新：
      $$w_1 \leftarrow w_1 - \alpha G_1$$

由于所有副本初始权重一致且每步接收完全相同的全局梯度 $G_1$，各副本的参数在本地更新后天然保持一致，无需中心化的参数管理节点。

---

### Slide 16 · 参数服务器（Parameter Server）抽象

![Slide 16：Parameter Server 键值存储接口与多 GPU 推拉架构示意图](/assets/slides/lec19/slide-16.jpg)

幻灯片标题为 **Parameter server abstraction**（参数服务器抽象）。

- **左侧接口定义**（*Interface*）：

```python
ps.push(index, gradient)
ps.pull(index)
```

- **左下角说明翻译**：
  > 在服务端（键值存储 / key value store）上执行权重更新。（*Performs weight update on the server(key value store)*）
- **右侧架构图解析**（自底向上）：
  - 最底部的灰色方块 `examples`（训练样本）通过 4 条灰色箭头分发为 4 份本地数据分片，送入 4 张 GPU。
  - 每张 GPU 上方配对两个条块：蓝色条块代表从服务端拉取（`pull`）的最新权重副本，绿色条块代表本地计算出的梯度。
  - 绿色与蓝色箭头向上汇入顶部的蓝色圆角矩形 **key-value store**（键值存储服务器），该服务器右侧带有一条自环箭头，表示参数服务器在收到各工作节点推送（`push`）的梯度后，直接在服务端原地完成权重更新。

---

### Slide 17 · 基于参数服务器的数据并行训练

![Slide 17：基于 Parameter Server 实现数据并行训练的梯度推送与权重回传流程图](/assets/slides/lec19/slide-17.jpg)

幻灯片标题为 **Data parallel training via parameter server**（基于参数服务器的数据并行训练）。

- **顶部说明**：*Many replicas of the same graph run in parallel*（同一个计算图的多个副本并行运行）。
- **图示解析**：
  - 左侧同样是多个并行执行前反向传播的计算图副本，产出局部梯度 $g_1$ 与 $g_2$。
  - 右侧为远程 **Parameter server**（参数服务器）节点：
    - 上方箭头：副本将局部梯度 $g_1$ 推送至参数服务器；
    - 服务端计算：参数服务器聚合所有副本的梯度并直接更新权重，公式为：
      $$w_1 \leftarrow w_1 - \alpha\,\mathrm{sum}(g_1 \text{ over replicas})$$
    - 下方箭头：参数服务器将更新后的新权重 $w_1$ 发送回各个计算副本。
- **右下角文字翻译**：
  > 在远程服务器上更新结果，并将更新后的结果发回。（*Update result on remote server and send updated results back*）

对比 Slide 15 与 Slide 17 可见：AllReduce 架构在每个工作节点本地完成权重更新，而 Parameter Server 架构将聚合与更新集中到远端键值存储中完成。

---

### Slide 18 · 通信与计算重叠

![Slide 18：跨 Epoch T、Synchronization 与 Epoch T+1 的层间通信与计算重叠调度图](/assets/slides/lec19/slide-18.jpg)

幻灯片标题为 **Communication computation overlap**（通信与计算重叠）。

- **图示解析**（从左到右分为三个阶段：`Epoch T`、`Synchronization`、`Epoch T + 1`）：
  - 左侧为 `Epoch T` 的完整前反向计算图：反向传播自底向上进行，因此靠近损失函数的浅层梯度（第二层权重梯度 $g_2$）**先于** 靠近输入层的权重梯度 $g_1$ 计算完成。
  - 中间 `Synchronization` 列包含两个独立的同步与更新任务：
    - 上方灰色圆角框：**Sync and update $w_1$**（由 `Epoch T` 的 $g_1$ 通过虚线连入，完成后通过虚线输出给 `Epoch T + 1` 的 $w_1$）；
    - 下方灰色圆角框：**Sync and update $w_2$**（由 `Epoch T` 的 $g_2$ 通过虚线连入，完成后通过虚线输出给 `Epoch T + 1` 的 $w_2$）。
  - 右侧为 `Epoch T + 1` 的前反向计算图：前向传播自顶向下进行，先使用 $w_1$ 计算第一层，随后才需要用到 $w_2$。
- **底部正文翻译**：
  > 在通过网络发送数据的同时，存在大量继续执行计算的机会。（*Many opportunities to continue computation while sending data over the network*）
- **调度优势剖析**：
  1. 在 `Epoch T` 的反向传播中，一旦 $g_2$ 就绪即可立即发起 `Sync and update` $w_2$ 的网络通信，与正在本地计算的 $g_1$ 反向算子完全重叠；
  2. 在 `Epoch T + 1` 启动时，只要 $w_1$ 完成同步更新即可立刻开始第一层的前向计算，无需等待 $w_2$ 同步完毕，从而将网络通信延迟最大限度地隐藏在计算流水线背后。

---

## 三、模型并行与计算图切分

### Slide 19 · 模型并行训练

![Slide 19：将多层序列计算图按层映射至 Worker0、Worker1、Worker2 的模型并行示意图](/assets/slides/lec19/slide-19.jpg)

幻灯片标题为 **Model parallel training**（模型并行训练）。

- **左侧正文翻译**：
  > 将计算图的不同部分映射到不同的工作节点上。（*Maps parts of the computation graph to workers*）
- **右侧图示解析**：图中展示了一个 3 层 $\times$ 3 时间步的网格状计算图（典型如多层循环神经网络或深度序列网络）：
  - 节点之间存在向上的层间数据流箭头，以及各层内部向右的时间步依赖箭头；
  - 三个横向虚线框将三层算子分别切分并分配给三个独立工作节点：最底层归属 `Worker2`，中间层归属 `Worker1`，最顶层归属 `Worker0`。每个工作节点只需保存其所负责子图的权重与中间激活。

---

### Slide 20 · 拆解模型并行的计算图

![Slide 20：使用垂直虚线将完整前反向计算图切分到 Worker0 与 Worker1 两侧](/assets/slides/lec19/slide-20.jpg)

幻灯片标题为 **Breaking up the computation for model parallelism**（为模型并行拆解计算）。

- **图示解析**：将完整的训练计算图横向展开，并以一条垂直虚线从中部切分为左右两部分——左侧归属 **Worker0**，右侧归属 **Worker1**：
  - **下排前向路径**（从左到右）：`Data` $\to$ 算子 1 $\to$ 算子 2 $\to$ （跨越虚线边界）$\to$ 算子 3 $\to$ 算子 4 $\to$ 算子 5（同时接收来自 `Label` 的向下箭头）。
  - **上排反向路径**（从右到左）：`Label` $\to$ 反向算子 4' $\to$ 反向算子 3' $\to$ （跨越虚线边界）$\to$ 反向算子 2' $\to$ 反向算子 1'。
  - **跨边界依赖观察**：共有三条数据依赖边穿过了 `Worker0` 与 `Worker1` 之间的垂直切分线——底部的正向激活边（算子 2 $\to$ 算子 3）、斜向上的保存激活依赖边（算子 2 $\to$ 反向算子 3'），以及顶部的反向梯度边（反向算子 3' $\to$ 反向算子 2'）。

---

### Slide 21 · 在切分边界插入 Send / Recv 通信节点

![Slide 21：在 Worker0 与 Worker1 的切分边界插入绿色 send/recv 通信节点对](/assets/slides/lec19/slide-21.jpg)

幻灯片标题为 **Breaking up the computation for model parallelism**（为模型并行拆解计算）。

- **图示解析**：在 Slide 20 的垂直切分边界处显式插入两对绿色椭圆形通信原语节点（`send` 与 `recv`），以虚线箭头表示跨设备网络传输：
  - **前向边界**（下排）：`Worker0` 的算子 2 输出进入绿色 `send` 节点，跨边界发送至 `Worker1` 的绿色 `recv` 节点。注意 `Worker1` 的 `recv` 节点输出同时连向两个去处——前向的算子 3 以及反向的算子 3'，即接收到的边界激活直接在 `Worker1` 本地复用于后续反向求导，避免重复传输。
  - **反向边界**（上排）：`Worker1` 的反向算子 3' 输出梯度进入绿色 `send` 节点，跨边界传回 `Worker0` 的绿色 `recv` 节点，再继续向左回传给 `Worker0` 的反向算子 2' 与 1'。
- **底部正文翻译**：
  > 切分计算图，并在切分边界处放置 send/recv 通信节点对。（*Partition the graph, put send/recv pairs in the boundary*）

通过把跨设备边统一改写为计算图内的 `send` / `recv` 算子，自动微分与执行调度器即可在统一的图抽象下协调分布式模型并行。

---

## 四、张量并行（Tensor Parallelism）

### Slide 22 · 张量并行（TP）与线性层切分

![Slide 22：张量并行在线性层 Y = W @ X 中将权重矩阵 W 按行切分到 GPU0 和 GPU1](/assets/slides/lec19/slide-22.jpg)

幻灯片标题为 **Tensor Parallelism (TP)**（张量并行）。

- **图示解析**：针对单个线性层（`Linear layer:`），采用列向量矩阵乘约定 $Y = W \, @ \, X$：
  - 输入张量 $X$（白色竖条）标注为 **replicated**（在各 GPU 上完整复制）；
  - 权重矩阵 $W$ 沿输出维度水平切分为上下两块：上半部分橙色块存放在 `GPU0`，下半部分黄色块存放在 `GPU1`，即 $W = \begin{bmatrix} W_0 \\ W_1 \end{bmatrix}$；
  - 矩阵乘结果 $Y$ 天然沿对应维度切分：`GPU0` 本地算出上半部分橙色结果 $Y_0 = W_0 X$，`GPU1` 本地算出下半部分黄色结果 $Y_1 = W_1 X$，全程无需通信。
- **底部正文翻译**：
  - 将张量数据跨设备进行切分（*Partitions tensor data across devices*）。
  - 如何将输出结果送入下一层？（*How to feed to the next layer?*）

---

### Slide 23 · AllGather 通信抽象

![Slide 23：AllGather 接口定义与 Worker 0 / Worker 1 拼接示例](/assets/slides/lec19/slide-23.jpg)

幻灯片标题为 **Allgather abstraction**（AllGather 抽象）。

- **接口定义**（*Interface*）：

```c
result = allgather(float buffer[size])
```

- **运行示例**（*Running Example*）：图中左右并列展示 `Worker 0` 与 `Worker 1` 的代码，水平虚线表示同步屏障：

```python
# Worker 0
comm = communicator.create()
a = [1, 2]
b = comm.allgather(a)
# ---------- synchronization barrier ----------
assert b == [1, 2, 3, 4]
```

```python
# Worker 1
comm = communicator.create()
a = [3, 4]
b = comm.allgather(a)
# ---------- synchronization barrier ----------
assert b == [1, 2, 3, 4]
```

与 `allreduce` 执行逐元素归约不同，`allgather` 会将每个工作节点持有的局部张量分片收集并 **拼接**（concatenate）成完整张量，并让所有工作节点均获得这份完整的拼接结果 `[1, 2, 3, 4]`。

---

### Slide 24 · 用 AllGather 将分片视图还原为复制视图

![Slide 24：通过 AllGather 将张量并行输出的 sharded 激活还原为 replicated 视图](/assets/slides/lec19/slide-24.jpg)

幻灯片标题为 **Tensor Parallelism (TP)**（张量并行）。

- **流水线图示解析**（从左到右）：
  1. 输入 $X$（白色竖条，**replicated**）送入按行切分的权重 $W$（上橙 `GPU0`、下黄 `GPU1`）；
  2. 输出得到分布于两卡上的分片结果（上橙下黄，**sharded**）；
  3. 经过一次 **allgather** 集合通信后，两张 GPU 均恢复出完整的输出张量（白色竖条，**replicated**），进而可以送入后续网络层（`...`）。
- **底部正文翻译**：
  - AllGather 将分片（sharded）视图转换为复制（replicated）视图（*Allgather turns sharded to replicated view*）。
  - 如何避免这次 AllGather 通信？（*How to avoid allgather?*）

如果在每一个线性层之后都执行一次 `allgather`，层间通信开销将会非常高昂；下一张幻灯片给出了消除该通信的经典切分技巧。

---

### Slide 25 · 直接消费分片输入的第二种矩阵切分方式

![Slide 25：输入 X 与权重 W 分别按分片维度切分，计算部分和 Y1、Y2 后通过 AllReduce 求和得到 Y](/assets/slides/lec19/slide-25.jpg)

幻灯片标题为 **Tensor Parallelism (TP)**（张量并行）。

- **图示与数学原理**：图中自左向右给出如下分块矩阵乘等式：

$$Y = \underbrace{Y_1 + Y_2}_{\text{allreduce}} = \begin{bmatrix} W_1 & W_2 \end{bmatrix} @ \begin{bmatrix} X_1 \\ X_2 \end{bmatrix} = W_1 X_1 + W_2 X_2$$

  - 输入 $X$ 直接保持 **sharded** 状态（上半部分橙色 $X_1$ 在 `GPU0`，下半部分黄色 $X_2$ 在 `GPU1`），无需提前 `allgather`；
  - 权重矩阵 $W$ 改为沿输入维度 **垂直切分**（左半橙色 $W_1$ 在 `GPU0`，右半黄色 $W_2$ 在 `GPU1`）；
  - `GPU0` 本地计算部分结果 $Y_1 = W_1 X_1$（橙色竖条），`GPU1` 本地计算部分结果 $Y_2 = W_2 X_2$（黄色竖条）；
  - 最后通过一次 **allreduce** 将两张卡上的部分和 $Y_1$ 与 $Y_2$ 逐元素相加，即可在各卡上得到完整的复制输出 $Y$（白色竖条）。
- **底部正文翻译**：
  > 从已分片的 $X$ 出发，各自生成部分结果（$Y_1, Y_2$），再将它们求和汇总到一起。（*Start with sharded X, generate partial result(Y1, Y2), then sum them together*）

---

### Slide 26 · 典型的两阶段矩阵乘张量并行流水线

![Slide 26：由水平切分 W1 与垂直切分 W2 串联而成的经典两阶段张量并行流水线](/assets/slides/lec19/slide-26.jpg)

幻灯片标题为 **Tensor Parallelism (TP)**（张量并行）。

- **完整流水线图示解析**（从左到右）：
  1. **输入**（白色竖条，**replicated**）$\to$
  2. **第一层权重 $W_1$**：沿行水平切分（上橙 `GPU0`、下黄 `GPU1`）$\to$
  3. **中间激活**（上橙下黄，**sharded**；注意若两层之间存在逐元素非线性激活如 ReLU/GeLU，可直接在各卡的分片上独立执行，零通信开销）$\to$
  4. **第二层权重 $W_2$**：沿列垂直切分（左橙 `GPU0`、右黄 `GPU1`）$\to$
  5. **局部输出**（方框内并列的橙色与黄色竖条，**partial results**）$\to$
  6. **allreduce** 集合通信求和 $\to$
  7. **最终输出**（白色竖条，**replicated**），恰好恢复为下一组模块所需的复制视图。
- **底部正文翻译**：
  > 一个典型的张量并行流水线包含两次矩阵乘法。（*A typical tensor parallel pipeline involves two matmuls*）

这种「第一层按输出维度切分 + 第二层按输入维度切分 + 末尾单次 AllReduce」的配对结构（即 Megatron-LM 中的核心 TP 模式），完美契合 Transformer 中的两层 MLP 以及多头注意力（QKV 投影与输出投影 $W_O$），将两层线性变换的跨卡同步压缩至仅需一次 `allreduce`。

---

## 五、并行范式总结与进阶扩展阅读

### Slide 27 · 并行化总结

![Slide 27：模型并行与数据并行核心思想及通信计算重叠原则总结](/assets/slides/lec19/slide-27.jpg)

幻灯片标题为 **Parallelization summary**（并行化总结），凝练全讲分布式训练的核心原则：

- **模型并行训练**（Model parallel training）按计算图中的不同部分进行切分（*partition by parts in the computational graph.*）。
- **数据并行训练**（Data parallel training）按训练数据进行切分（*partition by data.*）。
- **在所有场景下，都应充分利用一切机会将计算与通信重叠**（*In all cases, leverage the opportunities to overlap compute with communication.*）。

---

### Slide 28 · 进阶并行化方法与参考阅读

![Slide 28：ZeRO、FlexFlow、GSPMD 与 FSDP 四篇进阶分布式训练参考阅读](/assets/slides/lec19/slide-28.jpg)

幻灯片标题为 **Advanced parallelization methods**（进阶并行化方法）。

- **导语翻译**：
  > 对计算图进行并行化还有更多方式。（*There are more ways to parallelize a computational graph.*）
  >
  > 以下为若干可选参考阅读文献（*Some optional reference readings:*）：
- **参考文献列表**：
  1. **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.**（DeepSpeed ZeRO：面向万亿参数模型训练的显存优化，对优化器状态、梯度和参数进行跨数据并行分片）
  2. **Beyond Data and Model Parallelism for Deep Neural Networks.**（FlexFlow：在 SOAP 多维并行空间中自动搜索超越传统数据/模型并行的最优切分策略）
  3. **GSPMD: General and Scalable Parallelization for ML Computation Graphs**（Google GSPMD：基于通用张量分片注解与编译器自动推导的大规模计算图并行系统）
  4. **FSDP: Fully Sharded Data Parallel**（PyTorch 全分片数据并行，借鉴 ZeRO 思想在工程上实现的通信计算重叠分片训练框架）

---

### Slide 29 · 本讲大纲回顾

![Slide 29：本讲结束大纲回顾页——显存节省技术与并行分布式训练](/assets/slides/lec19/slide-29.jpg)

幻灯片标题为 **Outline**（大纲），首尾呼应回顾本讲涵盖的两大核心主题：

1. **Techniques for memory saving**（显存节省技术）
2. **Parallel and distributed training**（并行与分布式训练）
