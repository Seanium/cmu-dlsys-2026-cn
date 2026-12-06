本页面为卡内基梅隆大学（Carnegie Mellon University）**10-414 / 10-714：Deep Learning Systems: Algorithms and Implementation（Fall 2026）** 课程的**讲义精译版**总览。课程由 **Tim Dettmers** 与 **Tianqi Chen（陈天奇）** 联合主讲，官方主页为 [dlsyscourse.org](https://dlsyscourse.org/)。全课程围绕「**从零构建类 PyTorch 深度学习框架 `needle`**」这一工程主线，系统贯通自动微分、优化与神经网络库抽象、CPU/CUDA 线性代数硬件加速、卷积/循环/Transformer 架构实现，以及大模型分布式训练、生成模型、预训练微调（LoRA/QLoRA）与编译部署全栈技术。

<div class="announce" markdown="1">
**双版本对照阅读说明**：当前为**讲义精译版**，忠实还原全部 **24 讲（L01–L23、L25）** 原版幻灯片、公式推导、现场编码 Notebook 与 **5 套官方源码作业（HW0–HW4）**，确保零信息丢失。若希望结合系统级直观图解、完整公式展开、常见工程陷阱与交互式实验室深度学习，可随时点击页面顶部导航栏切换至 [**交互精学版 →**](./guide/)。
</div>

## 课程信息与考核体系（Fall 2026）

CMU 10-414（本科生）与 10-714（研究生）采用「算法理论课（Algorithm Lectures） + 现场代码实现课（Implementation Lectures）」双轨交替的教学组织方式。根据 [Lecture 01](lec01/) 官方课程导论，2026 秋季学期核心课程配置如下：

| 项目 | 课程配置详情（Fall 2026） |
| :--- | :--- |
| **课程编号与名称** | CMU 10-414 / 10-714 · Deep Learning Systems: Algorithms and Implementation |
| **授课教师** | **Tianqi Chen（陈天奇）**（TVM / XGBoost / MXNet / MLC-LLM 核心作者）<br>**Tim Dettmers**（QLoRA、8-bit / 4-bit 量化与 `bitsandbytes` 作者） |
| **授课时间与地点** | 周二 / 周四 11:00–12:20，Doherty Hall 2315（采用 In-Person Rotation 轮换出席机制） |
| **核心教学目标** | ① 掌握现代 DL 框架内部原理（AD、梯度优化、模块化抽象）；② 从零实现 MLP、CNN、RNN/LSTM、Transformer；③ 深入理解 CPU/GPU 硬件加速机制并编写高效底层算子 |
| **先修知识要求** | 系统编程（如 CMU 15-213）、线性代数（21-240/241）、微积分与概率论基础、Python 与 C++ 工程开发能力、基础机器学习经验（以 [HW0](hw0/) 作为自测基准） |
| **官方讨论平台** | Ed Discussion（课堂参与分基于论坛讨论评定，至少参与 5 次有效讨论获满分，前 5 名活跃贡献者获额外加分） |

### 课程考核构成与政策

- **个人编程作业（45%）**：包含 1 套热身摸底作业（[HW0](hw0/)）与 4 套核心递进作业（[HW1](hw1/)–[HW4](hw4/)），全程纯代码自动评测。通过这 5 套作业，学习者将独立完成 `needle` 深度学习框架从前端 Python API 到 C++/CUDA 算子后端的全部核心模块。
- **小组期末项目（45%）**：严格以 2–3 人小组形式完成，必须在 `needle` 框架内部开发实质性的新系统功能（如新硬件后端、算子优化、编译/量化模块）或实现前沿模型架构（不得使用 PyTorch / TensorFlow 替代）。
- **课程讨论参与（10%）**：积极参与 Ed 论坛关于讲义推导、作业调试与系统设计的深度讨论。
- **协作与生成式 AI（Generative AI）政策（Fall 2026 更新）**：
  - 允许同学之间就思路与概念充分讨论，但所有提交的代码与文字必须出自本人（或项目小组成员），遵循「合理人原则（Reasonable Person Principle）」，严禁直接抄袭答案。
  - 课程允许使用生成式 AI 编程工具（如 Claude Code、Codex CLI、Cursor），无需标注出处；但**提交者对代码中的一切缺陷与真实学习成效负全部责任**。课程强烈建议完全不借助 AI 工具独立完成 [HW0](hw0/)，并给出基于编码代理的 7 步深度学习闭环（搜集资料 → 注入上下文 → 实现并补写测试 → 追问细节并归档 → 让代理出题自测 → 达成 90% 正确率并复盘代码盲区 → 持续追问「为什么」）。

## Needle 框架全栈架构图

整个学期与五套作业的工程产物，是一套结构精炼、设计哲学与 PyTorch 高度一致的深度学习系统——**`needle`（NEcessary Elements of Deep Learning）**。其自顶向下的 5 层软件/硬件抽象架构如下：

```text
+======================================================================================+
|  Layer 5: 端到端模型与训练应用（Models & Training Loops）               [L11–L21 / HW4] |
|    MLPResNet · ResNet9 (CIFAR-10) · RNN / LSTM (PTB LM) · Transformer · GAN          |
+==========================================|===========================================+
                                           v
+======================================================================================+
|  Layer 4: 神经网络高级库抽象（needle.nn / optim / init / data）         [L06–L09 / HW2] |
|  +--------------------+  +--------------------+  +----------------+  +-------------+ |
|  | nn.Module/Parameter|  | optim.SGD / Adam   |  | init (Kaiming/ |  | Dataset /   | |
|  | Linear/Conv/BN/LN  |  | Weight Decay       |  | Xavier/Uniform)|  | DataLoader  | |
|  | Residual/Dropout   |  | Momentum / BiasCor |  |                |  | Transforms  | |
|  +--------------------+  +--------------------+  +----------------+  +-------------+ |
+==========================================|===========================================+
                                           v
+======================================================================================+
|  Layer 3: 计算图与自动微分引擎（needle.autograd / ops）                 [L04–L05 / HW1] |
|    Value / Tensor（节点） <---> Op / TensorOp（算子：compute & gradient）              |
|    - 前向：构图（DAG）并支持 Lazy / Eager 求值（realize_cached_data）                  |
|    - 反向：DFS 拓扑排序 -> 逆序传播 Adjoint -> 多分支梯度求和（compute_gradient）       |
+==========================================|===========================================+
                                           v
+======================================================================================+
|  Layer 2: 多维数组与零拷贝视图层（needle.backend_ndarray.NDArray）      [L13–L14 / HW3] |
|    NDArray = (device, _handle, _shape, _strides, _offset)                            |
|    - 零拷贝 O(1) 视图变换：reshape / permute / broadcast_to / __getitem__ / as_strided |
|    - 内存物理重排：compact() / ewise_setitem() / scalar_setitem()                     |
+==========================================|===========================================+
                                           v
+======================================================================================+
|  Layer 1: 原生高性能硬件计算后端（Native C++ & CUDA Backends）         [L10, L12 / HW3] |
|  +---------------------------------------+  +--------------------------------------+ |
|  | CPU Backend (ndarray_backend_cpu.cc)  |  | GPU Backend (ndarray_backend_cuda.cu)| |
|  | - pybind11 暴露 AlignedArray 内存句柄  |  | - cudaMalloc / cudaMemcpy 显存管理    | |
|  | - SIMD 向量化 + 缓存/寄存器 Tiling GEMM|  | - Grid/Block/Thread 与 Warp 并行映射  | |
|  | - Compact / Strided 通用元素/归约算子  |  | - Shared Memory 协作分块与线程粗化    | |
|  +---------------------------------------+  +--------------------------------------+ |
+======================================================================================+
```

- **HW0 → HW1 → HW2** 在 NumPy 后端之上快速建立完整的数学直觉、反向模式自动微分引擎与 `nn` / `optim` / `data` 模块化神经网络库；
- **HW3** 彻底拔掉 NumPy 拐杖，用纯 C++ 与 CUDA 手写 `NDArray` 内存布局、零拷贝 Stride 视图系统以及分块加速矩阵乘法；
- **HW4** 在自研 CUDA 后端之上补齐卷积（基于 `as_strided` / Im2col 与 `dilate`）、循环网络（RNN / LSTM）与语言模型，跑通 ResNet9 与 Penn Treebank 语言建模训练。

## Fall 2026 完整课程大纲与逐讲导航（24 讲）

以下大纲严格对齐 CMU 10-414 / 10-714 Fall 2026 官方课表（共 24 讲，官方讲次编号自 L23 跳转至 L25，无 L24）。点击任意课程名称即可进入对应的完整中文讲义页面。

### 模块 I · 自动微分与神经网络库（L01–L09）

| 讲次 | 日期 | 课程主题（点击进入讲义） | 主讲 | 官方材料 | 核心内容摘要 |
| :---: | :---: | :--- | :---: | :---: | :--- |
| L01 | 8/25 | [Lecture 01：深度学习系统导论与课程架构](lec01/) | Dettmers | Slides | 为何学习并手写 DL 系统、DL 发展脉络、课程政策、AI 辅助学习法与 Needle 路线图 |
| L02 | 8/27 | [Lecture 02：机器学习基础复习与 Softmax 回归](lec02/) | Dettmers | Slides | 机器学习三要素（假设类/损失/优化）、Softmax 交叉熵、矩阵化梯度与小批量 SGD |
| L03 | 9/1 | [Lecture 03：手动构建多层神经网络与反向传播](lec03/) | Dettmers | Slides | 非线性特征与两层 ReLU MLP、通用深度网络矩阵链式法则与梯度维度对齐检验 |
| L04 | 9/3 | [Lecture 04：自动微分——前向模式与反向模式 AD](lec04/) | Chen | Slides | 数值/符号/自动微分对比、计算图 DAG、Adjoint 反向模式 AD 算法与高阶导扩展图 |
| L05 | 9/8 | [Lecture 05：自动微分现场实现（Notebook）](lec05/) | Chen | Notebook | 现场演示 `Value` / `Op` / `Tensor` 设计、Lazy Evaluation 与 `compute_gradient_of_variables` |
| L06 | 9/10 | [Lecture 06：全连接网络、初始化与现代优化器](lec06/) | Dettmers | Slides | 参数初始化方差保持（Kaiming/Xavier）、GD/Newton、Momentum、Nesterov 与 Adam |
| L07 | 9/15 | [Lecture 07：深度学习框架与神经网络库模块化抽象](lec07/) | Chen | Slides | 编程范式演化、`Module`/`Parameter`/`Loss`/`Optimizer`/`DataLoader` 解耦设计 |
| L08 | 9/17 | [Lecture 08：归一化、残差连接与正则化](lec08/) | Dettmers | Slides | BatchNorm 与 LayerNorm 数学与训练/推理分离、残差连接梯度流、L2 正则与 Inverted Dropout |
| L09 | 9/22 | [Lecture 09：神经网络库现场实现（Notebook）](lec09/) | Chen | Notebook | 手写 `Module` 参数递归收集、`Linear`/`ReLU`/`Sequential`、初始化与端到端训练循环 |

### 模块 II · 硬件加速与 GPU 后端（L10–L14）

| 讲次 | 日期 | 课程主题（点击进入讲义） | 主讲 | 官方材料 | 核心内容摘要 |
| :---: | :---: | :--- | :---: | :---: | :--- |
| L10 | 9/24 | [Lecture 10：线性代数硬件加速——缓存、向量化与分块](lec10/) | Chen | Slides | 通用加速原则（向量化/局部性/并行）、多级 Cache 与寄存器分块矩阵乘（Tiled GEMM）分析 |
| L11 | 9/29 | [Lecture 11：卷积神经网络系统——Im2col、Padding 与 Stride](lec11/) | Dettmers | Slides | 多通道 2D 卷积、NHWC 内存布局、Padding/Stride/Dilated 卷积、Im2col 降维与卷积反向传播 |
| L12 | 10/1 | [Lecture 12：GPU 硬件加速——SIMT、Shared Memory 与 CUDA](lec12/) | Chen | Slides | GPU 硬件微架构、Grid/Block/Thread 与 Warp 调度、Shared Memory 协作分块与线程粗化 |
| L13 | 10/6 | [Lecture 13：硬件加速与 NDArray 后端现场实现（Notebook）](lec13/) | Chen | Notebook | `NDArray` 底层句柄、Stride 零拷贝视图（转置/切片/广播）、`compact` 与 C++/CUDA 绑定 |
| L14 | 10/8 | [Lecture 14：卷积算子与 Im2col Strided 现场实现（Notebook）](lec14/) | Dettmers | Notebook + `.py` | 从 7 重朴素循环到 `as_strided` 零复制构建 6D 滑窗张量并映射至高效 GEMM |

### 模块 III · 序列模型、Transformer 与大模型系统（L15–L25）

| 讲次 | 日期 | 课程主题（点击进入讲义） | 主讲 | 官方材料 | 核心内容摘要 |
| :---: | :---: | :--- | :---: | :---: | :--- |
| L15 | 10/20 | [Lecture 15：序列建模、RNN 与 LSTM 系统实现](lec15/) | Dettmers | Slides | 时序展开计算图（BPTT）、梯度爆炸与消失分析、LSTM 门控细胞状态与截断反向传播 |
| L16 | 10/22 | [Lecture 16：RNN / LSTM 现场代码实现（Notebook）](lec16/) | Dettmers | Notebook | 在框架内手写 `RNNCell` / `LSTMCell`、多层双向序列模块与状态传递验证 |
| L17 | 10/27 | [Lecture 17：Transformer 架构与自回归语言模型](lec17/) | Dettmers | Slides | Scaled Dot-Product Self-Attention、多头并行、因果掩码、位置编码、计算复杂度与 KV Cache |
| L18 | 10/29 | [Lecture 18：Transformer 现场代码实现（Slides + Notebook）](lec18/) | Dettmers | Slides + Notebook + `.py` | 批量多头注意力张量转置重排、Pre-Norm Transformer Block 组装与自回归序列解码 |
| L19 | 11/5 | [Lecture 19：大模型训练系统——显存优化与分布式并行](lec19/) | Chen | Slides | 显存账本（权重/梯度/优化器/激活）、Activation Checkpointing、混合精度、DP/PP/TP 并行 |
| L20 | 11/10 | [Lecture 20：深度生成模型系统——GAN、VAE 与扩散模型](lec20/) | Chen | Slides | 生成建模框架、GAN 极小极大博弈、VAE 变分下界与重参数化、去噪扩散模型（DDPM） |
| L21 | 11/12 | [Lecture 21：生成模型现场代码实现（Notebook）](lec21/) | Chen | Notebook | 在 `needle` 框架中完整实现 GAN 判别器/生成器交替训练与 `detach()` 梯度截断控制 |
| L22 | 11/17 | [Lecture 22：预训练模型定制——PEFT / LoRA 与模型适配](lec22/) | Chen | Slides | 预训练大模型微调显存瓶颈、低秩适配（LoRA）数学原理、QLoRA 量化微调与多适配器服务 |
| L23 | 11/19 | [Lecture 23：模型部署、机器学习编译与推理优化](lec23/) | Chen | Slides | 计算图编译（TVM/Relax）、算子融合、静态内存规划、权重量化与端侧/云端 LLM 推理部署 |
| L25 | 11/24 | [Lecture 25：深度学习系统前沿方向与全课程回顾](lec25/) | Both | Q&A / Summary | 全学期系统图谱复盘、低精度训练与推理引擎前沿趋势、开源社区与研究方向展望 |

## Needle 官方源码作业（HW0–HW4）

五套官方源码作业均来自 `dlsyscourse` 仓库，按周次与授课进度严密咬合，共同构成从数学原型到 GPU 加速深度网络的全栈闭环：

| 作业 | 对应模块 | 作业主题（点击进入源码精解） | 核心交付模块与关键技术点 |
| :---: | :---: | :--- | :--- |
| HW 0 | L01–L03 | [HW0：NumPy / C++ Softmax 回归与两层 MLP](hw0/) | MNIST IDX 二进制数据解析、数值稳定 Softmax 交叉熵、手动两层 ReLU MLP 反向传播、`pybind11` C++ 扩展实现 Softmax 梯度更新 |
| HW 1 | L04–L05 | [HW1：从零构建 Needle 自动微分引擎](hw1/) | 基础张量算子前向与反向 VJP 规则（加减乘除、幂、矩阵乘、转置、广播、求和、重塑、对数/指数）、DFS 拓扑排序与 `compute_gradient_of_variables` |
| HW 2 | L06–L09 | [HW2：Needle `nn`、`optim`、`init` 与 `data` 全栈库](hw2/) | Xavier/Kaiming 参数初始化、`Linear`/`ReLU`/`LayerNorm1d`/`BatchNorm1d`/`Dropout`/`Residual`/`SoftmaxLoss`、SGD（含 Momentum）与 Adam、数据变换与 `DataLoader`、MLPResNet 训练 |
| HW 3 | L10, L12–L13 | [HW3：手写 C++ 与 CUDA `NDArray` 高性能后端](hw3/) | `NDArray` Stride 视图（`reshape`/`permute`/`broadcast_to`/`__getitem__`）、`compact`/`setitem`、C++ 对齐寄存器分块 GEMM（`MatmulTiled`）与 CUDA Shared Memory 分块矩阵乘 |
| HW 4 | L11, L14–L18 | [HW4：基于自研 CUDA 后端实现 ResNet9、LSTM 与语言模型](hw4/) | 后端切换至自研 `NDArray`、补全 `tanh`/`stack`/`flip`/`dilate`/`conv` 等算子与反向传播、实现 `Conv`/`RNN`/`LSTM`/`Embedding`、在 CIFAR-10 与 PTB 数据集上完成端到端训练 |

## 使用与学习建议

1. **先读讲义、再看代码、最后啃 HW**：每一节理论讲义（如 L04 自动微分、L10/L12 硬件加速、L11 卷积）都会在紧随其后的现场实现课（L05、L13、L14）中落地为具体 Python/C++/CUDA 代码，并在对应 HW 中通过严格单元测试验收。
2. **双版本对照使用**：查阅原版幻灯片细节、公式原文与完整 Notebook 源码时，优先阅读本**讲义精译版**；遇到矩阵形状转置、反向梯度流推导、Stride 物理寻址或 CUDA 分块并行直觉卡壳时，一键切换至 [**交互精学版**](./guide/) 查看分步推导与可视化图解。
3. **重视数值梯度与单元测试验证**：从 HW1 到 HW4，建议养成使用中心有限差分（Numerical Gradient Check）与 PyTorch 对拍验证每一个自定义算子前向/反向正确性的工程习惯。
