本讲由陈天奇（Tianqi Chen）主讲（CMU 10-414/714 Deep Learning Systems，2026 年秋季学期，共 25 页幻灯片），系统介绍了如何将训练完成的深度学习模型部署到多样化的真实应用环境中，并重点剖析了**传统算子库驱动的推理引擎架构**及其局限性，进而引出**机器学习编译（Machine Learning Compilation, MLC）**的核心抽象、高层与底层中间表示（IR）变换、循环调度原语以及基于学习代价模型（Learned Cost Model）的自动搜索框架。

---

## 课程脉络与本讲大纲（Slides 1–4）

### Slide 01 · 课程主题与主讲人介绍

![Slide 01：CMU 10-414/714 第 23 讲封面页——Model Deployment（Fall 2026，Tianqi Chen 与 Tim Dettmers）](/assets/slides/lec23/slide-01.jpg)

- **课程名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Model Deployment（模型部署）
- **学期与机构**：Fall 2026（2026 年秋季学期），Carnegie Mellon University（卡内基梅隆大学）
- **主讲教师**：Tianqi Chen（this time，本讲主讲）and Tim Dettmers

---

### Slide 02 · 本讲大纲（Outline）

![Slide 02：本讲内容大纲——模型部署概述与机器学习编译](/assets/slides/lec23/slide-02.jpg)

本讲围绕以下两大核心主题展开：

1. **模型部署概述（Model deployment overview）**：讨论为什么需要模型部署、部署环境约束，以及现有推理引擎与模型导出格式的内部机制。
2. **机器学习编译（Machine learning compilation）**：探讨如何突破手工算子库的局限，通过中间表示、程序变换与基于学习代价模型的自动搜索生成高性能推理代码。

---

### Slide 03 · 第一部分导引：模型部署概述

![Slide 03：大纲导引——聚焦第一部分 Model deployment overview](/assets/slides/lec23/slide-03.jpg)

本页以高亮方式进入第一部分内容——**模型部署概述（Model deployment overview）**，而第二部分**机器学习编译（Machine learning compilation）**暂置灰待讲。

---

### Slide 04 · 前序课程回顾（What we have learned so far in this class）

![Slide 04：前序课程回顾——在标准 GPU 计算环境下构建高效深度学习训练系统](/assets/slides/lec23/slide-04.jpg)

截至本讲之前，我们在本课程中主要围绕**如何在标准计算环境（配备 GPU）下构建一个能够高效训练深度学习模型的系统**展开（*How to build a deep learning system that trains deep learning models efficiently on a standard computing environment (with GPUs).*），已经系统学习并实践了四大核心模块：

1. **自动微分（Automatic differentiation）**：基于计算图的前向/反向模式自动微分机制。
2. **深度学习建模技术（Deep learning modeling techniques）**：MLP、CNN、RNN/LSTM、Transformer 与生成模型等架构的系统实现。
3. **硬件加速与扩展（Hardware accelerations and scale up）**：CPU/GPU 线性代数优化、底层 `NDArray` 后端与大规模分布式训练。
4. **归一化、初始化与优化（Normalization, initialization, optimization）**：数值稳定性保障与现代优化器实现。

---

## 第一部分：模型部署概述（Slides 5–8）

### Slide 05 · 什么是模型部署（Model deployment）

![Slide 05：模型部署全景图——从 Needle/Python 训练环境产出 Learned Model 并部署到服务器 CPU、独立 GPU、智能手机与树莓派等终端环境](/assets/slides/lec23/slide-05.jpg)

- **左侧虚线框——训练阶段（Training）**：在标准的开发与训练环境中，我们使用深度学习框架（例如本课程构建的 **Needle** 以及 Python 生态）训练 Transformer、ResNet、LSTM 等模型，最终产出**已学习模型（Learned model）**。
- **右侧与下方——部署阶段（Deployment）**：**将已学习模型带入各种不同的应用环境中运行**（*Bring learned models to different application environments*）。图底部的箭头展示了典型的异构目标硬件：
  - 服务器级处理器（如 Intel Xeon CPU）
  - 独立桌面或数据中心 GPU（如 NVIDIA GPU）
  - 移动智能手机（如 iPhone）
  - 嵌入式边缘开发板（如 Raspberry Pi 树莓派）

---

### Slide 06 · 模型部署的核心考量因素（Model deployment considerations）

![Slide 06：模型部署考量因素——应用环境限制、本地硬件加速与上层应用集成](/assets/slides/lec23/slide-06.jpg)

将训练好的模型迁移至生产与应用端时，系统工程师必须面对以下三类关键考量：

1. **应用环境可能带来的限制（Application environment may bring restrictions (model size, no-python)）**：目标运行环境往往存在严格的资源与运行时约束，例如**模型体积受限（model size）**，以及**无 Python 运行时环境（no-python）**（如移动端 App、嵌入式固件或纯 C++/Rust 服务进程）。
2. **充分利用本地硬件加速（Leverage local hardware acceleration (mobile GPUs, accelerated CPU instructions, NPUs)）**：需要针对目标设备特有的硬件计算单元进行加速，包括**移动端 GPU（mobile GPUs）**、**CPU 加速指令集（accelerated CPU instructions，如 AVX-512 / ARM NEON）**以及专用**神经网络处理器（NPUs）**。
3. **与上层应用的集成（Integration with the applications (data preprocessing, post processing)）**：模型推理并非孤立执行，必须与实际业务应用中的**数据预处理（data preprocessing）**和**后处理（post processing）**流水线紧密集成。

---

### Slide 07 · 模型导出与部署至推理引擎（Model exportation and deploy to inference engines）

![Slide 07：模型导出与推理引擎部署流程——提取计算图与权重，导出为 ONNX/CoreML/TFLite 并交由 TensorRT/ARMComputeLib/TFLite/CoreML 等后端执行](/assets/slides/lec23/slide-07.jpg)

为了脱离训练框架（如 Python/Needle/PyTorch），工业界常见的部署流程如下：

1. **已学习模型（Learned model）**被拆解并导出为**计算图与权重（Computational graph and weights）**：
   - 图中的典型示例计算图为：`input` $\rightarrow$ `linear`（附带权重 $w_1$）$\rightarrow$ `relu` $\rightarrow$ `linear`（附带权重 $w_2$）$\rightarrow$ `softmax` $\rightarrow$ 输出。
2. **转换为推理引擎可识别的模型格式（Model formats recognized by inference engines）**：包括 **ONNX**、**CoreML**、**TFLite** 等标准序列化格式。
3. **交由特定硬件的后端推理框架执行（Backend frameworks）**：
   - NVIDIA GPU：使用 **TensorRT**；
   - 嵌入式与 ARM 设备（如树莓派）：使用 **ARMComputeLib** 或 **TFLite**；
   - Apple 移动设备（如 iPhone）：使用 **CoreML**。

---

### Slide 08 · 推理引擎的内部工作机制（Inference engine internals）

![Slide 08：推理引擎内部机制——作为计算图解释器的通用执行架构与局限](/assets/slides/lec23/slide-08.jpg)

给定上方的**计算图（Computational graph）**（`input` $\rightarrow$ `linear(w_1)` $\rightarrow$ `relu` $\rightarrow$ `linear(w_2)` $\rightarrow$ `softmax`），传统推理引擎内部通常按如下方式工作：

1. **许多推理引擎被构建为计算图解释器（Many inference engines are structured as computational graph interpreters）**：它们并不把整个模型编译为单一原生程序，而是以解释执行计算图的方式运行。
2. **为中间激活分配内存（Allocate memories for intermediate activations）**：在图执行前或执行中为各个算子节点的输出张量分配缓冲区。
3. **遍历计算图并执行每一个算子（Traverse the graph and execute each of the operators）**：按依赖拓扑顺序逐个调度算子，并调用底层实现库完成计算。
4. **通常仅支持有限集合的算子与受限编程模型（Usually only support a limited set of operators and programming models (e.g. dynamism)）**：面对新型自定义算子，或带有条件分支、循环、动态形状等**动态性（dynamism）**需求的模型时，往往难以直接支持。

---

## 第二部分：机器学习编译（Slides 9–25）

### Slide 09 · 第二部分导引：机器学习编译（Machine learning compilation）

![Slide 09：大纲导引——聚焦第二部分 Machine learning compilation](/assets/slides/lec23/slide-09.jpg)

本页将第一部分“模型部署概述（Model deployment overview）”置灰，正式进入第二部分核心主题——**机器学习编译（Machine learning compilation）**。

---

### Slide 10 · 算子库驱动推理引擎部署的局限性（Limitation of library driven inference engine deployments）

![Slide 10：算子库驱动推理引擎部署的两大局限——为每个硬件后端构建专用库与高昂的优化工程开销](/assets/slides/lec23/slide-10.jpg)

传统基于手工算子库（Library-driven）的推理引擎部署方案面临两大根本挑战：

1. **需要为每一个硬件后端构建专用算子库（Need to build specialized libraries for each hardware backend）**：每当出现一种新的硬件架构（新款 GPU、手机 NPU 或边缘端加速器），厂商与系统团队都必须为其重新编写并维护一整套算子库。
2. **高昂的优化工程投入（A lot of engineering efforts to optimization）**：为了适配不同芯片的缓存大小、向量指令与内存层次，针对海量算子及其融合组合进行手工性能调优需要极高的人力与工程成本。

---

### Slide 11 · 机器学习编译总体架构（Machine learning compilation）

![Slide 11：机器学习编译总体架构——高层 IR 优化、张量算子级优化与直接代码生成](/assets/slides/lec23/slide-11.jpg)

为了突破手工算子库驱动模式的瓶颈，**机器学习编译（Machine learning compilation, MLC）**将部署流程重构为多层端到端编译流水线：

- **输入——机器学习模型（ML Models）**：例如图中的图像分类 CNN 模型，接收小狗图像输入，输出类别概率分布（如 $p(\text{cat}) = 0.02$，$p(\text{dog}) = 0.85$）。
- **第一层——高层 IR 优化与变换（High-level IR Optimizations and Transformations）**：在计算图与函数级别进行图优化与算子融合决策。
- **第二层——张量算子级优化（Tensor Operator Level Optimization）**：在循环与内存层级对单个或融合后的张量算子进行深度调度优化。
- **第三层——直接代码生成（Direct code generation）**：直接面向目标硬件生成原生机器码或设备内核，部署至服务器 CPU（Intel Xeon）、独立 GPU、移动端与树莓派，乃至大规模数据中心计算集群。

---

### Slide 12 · 模型的编译器表示：IRModule（Compiler representation of a model）

![Slide 12：模型的编译器表示——由相互依赖的函数构成的 IRModule](/assets/slides/lec23/slide-12.jpg)

在机器学习编译器中，一个模型不再只是一张单一扁平的算子图，而是被统一表示为 **IRModule**（**中间表示，Intermediate Representation / IR**）：

- **IRModule 定义**：**一组相互依赖的函数集合**（*IRModule: a collection of interdependent functions*），图中的 `@model(x, w, b)` 与 `@dot-add(x, w, b)` 即为该模块内的两个**函数（functions）**。
- **函数间调用（call）**：入口函数 `@model(x, w, b)` 不直接展开底层矩阵乘细节，而是通过 `call` 调用子函数 `@dot-add(x, w, b)`，再将输出送入 `softmax`。
- **子函数内部计算**：`@dot-add(x, w, b)` 内部封装了 `dot(x, w)` 与 `add(..., b)` 两个算子节点。

```text
IRModule:
  @dot-add(x, w, b):
    t0 = dot(x, w)
    t1 = add(t0, b)
    return t1

  @model(x, w, b):
    t2 = call @dot-add(x, w, b)
    out = softmax(t2)
    return out
```

---

### Slide 13 · 编译流程示例：模型导入与高层变换（Example compilation flow: high-level transformations）

![Slide 13：编译流程示例（阶段一）——Model 导入为单函数计算图并经高层变换抽离为 @dot-add 子函数](/assets/slides/lec23/slide-13.jpg)

以图中的分类模型为例，端到端编译流程的第一步包含两个环节：

1. **导入（import）**：将原始模型（`Model`）导入编译器，生成初始 `IRModule`，其中仅包含一个高层函数 `@model(x, w, b)`，依次串联 `dot(x, w)` $\rightarrow$ `add(..., b)` $\rightarrow$ `softmax`。
2. **高层变换（High-level transformations）**：编译器分析计算图中的算子依赖与融合机会，将紧邻的 `dot` 与 `add` 抽离并打包为独立的子函数 `@dot-add(x, w, b)`，同时将主函数 `@model(x, w, b)` 改写为调用 `@dot-add` 后接 `softmax`。

---

### Slide 14 · 编译流程示例：下沉至循环 IR（Example compilation flow: lowering to loop IR）

![Slide 14：编译流程示例（阶段二）——将 @dot-add(x, w, b) 子图下沉为底层 Loop IR](/assets/slides/lec23/slide-14.jpg)

完成高层图分组后，编译器进入**下沉（Lowering to loop IR）**阶段：主函数 `@model(x, w, b)` 仍保留高层调用图结构，而子函数 `@dot-add(x, w, b)` 则从计算图节点下沉为显式的循环嵌套代码（Loop IR）：

```python
# @dot-add(x, w, b) 下沉后的初始 Loop IR（Slide 14）
for i, j in grid(16, 16):
    Y[i, j] = 0
for i, j, k in grid(16, 16, 16):
    Y[i, j] += x[i, k] * w[j, k]   # 注：原幻灯片排版误印为 w[j, x]，数学上归约轴为 k
for i, j in grid(16, 16):
    Z[i, j] = Y[i, j] + b[j]
return Z                           # 注：原幻灯片末尾误印为小写 z
```

在这一初始循环表示中，`dot` 的归约初始化、`dot` 乘加以及 `add` 偏置加法分别位于三个独立的循环嵌套中，且引入了中间缓冲区 `Y` 与最终输出缓冲区 `Z`。

---

### Slide 15 · 编译流程示例：底层变换（Example compilation flow: low-level transformations）

![Slide 15：编译流程示例（阶段三）——在 Loop IR 上执行循环融合与偏置初始化合并](/assets/slides/lec23/slide-15.jpg)

在 Loop IR 上，编译器执行**底层变换（Low-level transformations）**来消除冗余访存与中间缓冲区：

- **偏置初始化合并**：不再先将 `Y[i, j]` 初始化为 `0` 再额外遍历一次加 `b[j]`，而是直接将初始化语句替换为 `Y[i, j] = b[j]`。
- **循环融合（Loop Fusion）**：将归约循环 `for k in range(16)` 直接融合进外层空间循环 `for i, j in grid(16, 16)` 内部，彻底省去临时数组 `Z` 的分配与读写开销。

```python
# @dot-add(x, w, b) 经底层变换后的 Loop IR（Slide 15）
for i, j in grid(16, 16):
    Y[i, j] = b[j]
    for k in range(16):
        Y[i, j] += x[i, k] * w[j, k]   # 注：原幻灯片中印刷为 w[j, x]
return Y
```

---

### Slide 16 · 编译流程示例：代码生成与运行时执行（Example compilation flow: code generation and execution）

![Slide 16：编译流程示例（阶段四）——将底层循环编译为算子函数并在运行时由图解释器调度执行](/assets/slides/lec23/slide-16.jpg)

经过底层变换优化后，编译器执行**代码生成与执行（Code generation and execution）**：

- **已编译算子函数（Compiled Op Functions）**：将所有底层循环函数（`@dot-add`、`@softmax` 等）编译为面向目标硬件的本地高效函数实现（`dot-add`、`softmax`、`....`）。
- **运行时执行（Runtime Execution）与图解释（Graph Interpretation）**：顶层 `@model(x, w, b)` 在运行期通过轻量级图解释器按照计算图拓扑顺序，依次调度并调用对应的已编译算子函数完成整网推理。

---

### Slide 17 · 高层 IR 与优化（High-level IR and optimizations）

![Slide 17：高层 IR 与优化——计算图表示、算子融合与设备放置注解](/assets/slides/lec23/slide-17.jpg)

总结高层中间表示（High-level IR）与图级优化的核心特征：

1. **计算图或类图表示（Computation graph (or graph-like) representation）**：如左侧的 `@model(x, w, b)` 所示，用有向无环图刻画数据流向与依赖。
2. **每个节点都是一个张量算子（Each node is a tensor operator (e.g. convolution)）**：例如卷积（`convolution`）、矩阵乘（`dot`）、加法（`add`）、`softmax` 等。
3. **可被变换与注解（Can be transformed (e.g. fusion) and annotated (e.g. device placement)）**：既可以执行算子融合（fusion）等结构变换，也可以在节点上附加设备放置（device placement）等执行属性。
4. **绝大多数机器学习框架都包含这一抽象层（Most ML frameworks have this layer）**。

---

### Slide 18 · 底层代码优化与搜索空间（Low-level code optimizations）

![Slide 18：底层代码优化——从算子计算规约（Specification）到优化搜索空间及多类底层程序变体](/assets/slides/lec23/slide-18.jpg)

对于高层计算图中的任意张量算子节点（如图中橙色框选的节点），底层代码优化的核心范式是**计算规约（Specification）与调度优化分离**：

- **计算规约（Specification）**：以声明式语法精确描述算子的数学语义，例如 TVM 中的矩阵乘规约（$C = A^T B$）：
  ```python
  C = tvm.compute((m, n), lambda y, x: tvm.sum(A[k, y] * B[k, x], axis=k))
  ```
- **可能程序优化的搜索空间（Search Space of Possible Program Optimizations）**：同一份数学规约可以通过不同的循环分块、内存布局与硬件指令映射，衍生出庞大的**底层程序变体（Low-level Program Variants）**空间。幻灯片底部展示了三种语义等价但面向不同硬件策略的变体（以 $1024 \times 1024 \times 1024$ 为例）：

  1. **专用硬件加速器 / DMA 原语变体（左侧，面向类似 VTA/VDLA 的张量加速器）**：使用片上输入缓冲区 `AL`/`BL`、累加缓冲区 `CL` 以及 2D DMA 搬运与融合矩阵乘指令：
     ```python
     inp_buffer AL[8][8], BL[8][8]
     acc_buffer CL[8][8]
     for yo in range(128):
         for xo in range(128):
             vdla.fill_zero(CL)
             for ko in range(128):
                 vdla.dma_copy2d(AL, A[ko*8:ko*8+8][yo*8:yo*8+8])
                 vdla.dma_copy2d(BL, B[ko*8:ko*8+8][xo*8:xo*8+8])
                 vdla.fused_gemm8x8_add(CL, AL, BL)
             vdla.dma_copy2d(C[yo*8:yo*8+8, xo*8:xo*8+8], CL)
     ```
  2. **循环分块（Tiling）变体（$8 \times 8 \times 8$，面向缓存局部性优化）**：
     ```python
     for yo in range(128):
         for xo in range(128):
             C[yo*8:yo*8+8][xo*8:xo*8+8] = 0
             for ko in range(128):
                 for yi in range(8):
                     for xi in range(8):
                         for ki in range(8):
                             C[yo*8+yi][xo*8+xi] += (
                                 A[ko*8+ki][yo*8+yi] * B[ko*8+ki][xo*8+xi]
                             )
     ```
  3. **朴素三层循环变体（右侧，未分块基准实现）**：
     ```python
     for y in range(1024):
         for x in range(1024):
             C[y][x] = 0
             for k in range(1024):
                 C[y][x] += A[k][y] * B[k][x]
     ```

---

### Slide 19 · 底层循环表示的构成要素（Elements of low-level loop representations）

![Slide 19：底层循环表示三要素——多维缓冲区、循环嵌套与数组计算](/assets/slides/lec23/slide-19.jpg)

以 `@dot-add(x, w, b)` 的 Loop IR 为例，底层循环中间表示由三大基本要素构成：

1. **多维缓冲区（Multi-dimensional buffer）**：承载输入、输出与中间结果的张量存储区域（如图中标注指向 `Y[i, j]` 等多维数组）。
2. **循环嵌套（Loop nests）**：刻画迭代空间与遍历顺序的多重循环结构（如图中标注指向 `for i, j, k in grid(16, 16, 16):`）。
3. **数组计算（Array computation）**：循环体内部对缓冲区元素的读取与算术更新语句（如图中标注指向 `Y[i, j] += x[i, k] * w[j, x]` 与 `Z[i, j] = Y[i, j] + b[j]`）。

---

### Slide 20 · 循环变换原语：切分（Transforming loops: splitting）

![Slide 20：循环变换原语之切分（Splitting）——将长度 128 的单层循环切分为 32x4 的双层嵌套循环](/assets/slides/lec23/slide-20.jpg)

编译器通过语义等价的变换原语系统性地探索优化空间。第一个基本原语是**循环切分（Splitting）**：

- **变换指令（Transformation）**：获取循环轴 `"x"`，并按内层因子 4 将其切分为外层循环 `xo` 与内层循环 `xi`：
  ```python
  x = get_loop("x")
  xo, xi = split(x, 4)
  ```
- **代码演化（Code）**：单层长度为 128 的循环被拆解为 $32 \times 4$ 的两层嵌套循环，原始索引 `x` 映射为 `xo * 4 + xi`：
  ```python
  # 变换前
  for x in range(128):
      C[x] = A[x] + B[x]

  # 变换后
  for xo in range(32):
      for xi in range(4):
          C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]
  ```

---

### Slide 21 · 循环变换原语：重排（Transforming loops: reorder）

![Slide 21：循环变换原语之重排（Reorder）——交换外层 xo 与内层 xi 的嵌套次序](/assets/slides/lec23/slide-21.jpg)

第二个基本原语是**循环重排（Reorder）**，用于改变嵌套循环的迭代顺序（从而改变访存步幅与并行维度）：

- **变换指令（Transformation）**：在切分之后，调用 `reorder(xi, xo)` 将 `xi` 置于外层、`xo` 置于内层：
  ```python
  x = get_loop("x")
  xo, xi = split(x, 4)
  reorder(xi, xo)
  ```
- **代码演化（Code）**：数组下标表达式 `xo * 4 + xi` 保持不变，但循环嵌套顺序交换：
  ```python
  # 变换前
  for xo in range(32):
      for xi in range(4):
          C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]

  # 变换后
  for xi in range(4):
      for xo in range(32):
          C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]
  ```

---

### Slide 22 · 循环变换原语：线程绑定（Transforming loops: thread binding）

![Slide 22：循环变换原语之线程绑定（Thread Binding）——将循环轴映射为 GPU threadIdx.x 与 blockIdx.x](/assets/slides/lec23/slide-22.jpg)

第三个关键原语是**线程绑定（Thread binding）**，用于将循环迭代轴直接映射到 GPU 的硬件并行执行层级：

- **变换指令（Transformation）**：将 `xo`（范围 32）绑定到线程块内线程索引 `"threadIdx.x"`，将 `xi`（范围 4）绑定到线程块索引 `"blockIdx.x"`：
  ```python
  x = get_loop("x")
  xo, xi = split(x, 4)
  reorder(xi, xo)
  bind_thread(xo, "threadIdx.x")
  bind_thread(xi, "blockIdx.x")
  ```
- **代码演化（Code）**：两个循环均被硬件并行轴吸收消除，直接生成单步并行的 GPU 核函数：
  ```python
  # 变换前
  for xi in range(4):
      for xo in range(32):
          C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]

  # 变换后生成的 GPU 核函数（注：原幻灯片中将 threadIdx.x 简写为 threadId.x）
  def gpu_kernel():
      C[threadIdx.x * 4 + blockIdx.x] = (
          A[threadIdx.x * 4 + blockIdx.x] + B[threadIdx.x * 4 + blockIdx.x]
      )
  ```

---

### Slide 23 · 基于学习代价模型的自动搜索（Search via learned cost model）

![Slide 23：基于学习代价模型的自动搜索闭环——Search Planner、ML Cost Model、Code Generator 与真机实测反馈](/assets/slides/lec23/slide-23.jpg)

由于底层循环变换组合所形成的搜索空间规模极为庞大，逐一在真实设备上编译并实测所有方案的开销不可接受。自动化机器学习编译器采用**基于学习代价模型的搜索闭环（Search via learned cost model）**：

1. **搜索空间（Search Space）与搜索规划器（Search Planner）**：规划器在合法的变换空间中探索候选配置实例 $c$（*One configuration instance in the search space*）。
2. **机器学习代价模型（ML Cost Model）**：搜索规划器将候选配置 $c$ 提交给 ML Cost Model，代价模型无需真机编译运行即可快速返回性能预测分数 $\hat{f}(e, c)$，帮助规划器过滤低效方案并挑选出最有潜力的少量配置。
3. **代码生成器（Code Generator）与真机测量**：将选中的配置 $c$ 送入代码生成器编译为目标可执行程序 $x$，随后部署到真实硬件（如图中的树莓派等目标设备）测得实际运行性能 $f(x)$。
4. **训练数据（Training data $\mathcal{D}$）与持续学习（learning）**：将真实硬件测得的 $(x, f(x))$ 性能样本记录至数据集 $\mathcal{D}$，持续训练更新 ML Cost Model，使后续搜索的预测精度不断提升。

---

### Slide 24 · 总结：自动化机器学习编译器的核心要素（Summary: elements of an automated ML compiler）

![Slide 24：自动化机器学习编译器总结——程序表示、基于变换的搜索空间、高效搜索与开放研究前沿](/assets/slides/lec23/slide-24.jpg)

构建一个自动化机器学习编译器需要三大核心支柱（且右侧红色标注指出：这**仍然是一个开放的研究领域！/ Still an open research area!**）：

1. **程序表示（Program representation）**：
   - 准确表达所关注的计算程序与优化对象（例如稠密张量线性代数以及各类数据结构：*Represent the program/optimization of interest, (e.g. dense tensor linear algebra, data structures)*）。
2. **通过一组变换构建搜索空间（Build search space through a set of transformations）**：
   - 覆盖硬件上常见的核心优化手段（*Cover common optimizations*）；
   - 为领域专家提供输入调度知识与先验指导的途径（*Find ways for domain experts to provide input*）。
3. **高效搜索（Effective search）**：
   - 高精度代价模型（Cost models）以及跨算子、跨硬件的可迁移性（transferability）。

---

### Slide 25 · 课程大纲回顾与收束（Outline）

![Slide 25：第 23 讲收尾大纲——面向不同后端的模型部署与机器学习编译](/assets/slides/lec23/slide-25.jpg)

幻灯片最后再次回到本讲的全局大纲（Outline），点明全讲的两大核心落脚点：

1. **将模型部署到不同后端（Deploying models to different backends）**：理解无 Python 运行时、模型体积约束、本地加速器利用及计算图解释型推理引擎的设计与局限。
2. **机器学习编译（Machine learning compilation）**：通过多层 IR（如 `IRModule`）、算子规约与循环调度变换原语（`split`、`reorder`、`bind_thread`）以及学习代价模型引导的自动搜索，打通从高层模型到各类异构硬件的自动化高性能代码生成之路。
