本讲为 CMU 10-414/714（Fall 2026）第 23 讲，由陈天奇（Tianqi Chen）主讲，主题为**模型部署**（Model Deployment）。全讲先从训练环境过渡到真实异构应用环境，梳理模型导出格式与传统计算图解释型推理引擎的内部机制及工程局限；随后系统展开**机器学习编译**（Machine Learning Compilation, MLC）的核心抽象，依次覆盖 `IRModule` 中间表示、高层图变换与循环下沉、循环调度变换原语（切分、重排、线程绑定），以及基于学习代价模型（Learned Cost Model）的自动化搜索闭环。

---

## 课程脉络与本讲大纲（Slides 1–4）

### Slide 01 · 课程信息与本讲主题

![Slide 01：10-414/714 第 23 讲封面——Model Deployment](/assets/slides/lec23/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Model Deployment（模型部署）
- **学期**：Fall 2026（2026 年秋季学期）
- **授课教师**：Tianqi Chen（本讲主讲，this time）and Tim Dettmers
- **所属院校**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 本讲大纲

![Slide 02：本讲内容大纲——模型部署概述与机器学习编译](/assets/slides/lec23/slide-02.jpg)

**大纲**（Outline）：

1. **模型部署概述**（Model deployment overview）
2. **机器学习编译**（Machine learning compilation）

---

### Slide 03 · 第一部分导引：模型部署概述

![Slide 03：大纲高亮第一部分——模型部署概述](/assets/slides/lec23/slide-03.jpg)

**大纲**（Outline）：本页高亮第一部分主题**模型部署概述**（Model deployment overview），同时将第二部分“Machine learning compilation”置灰，标志课程正式进入模型部署场景与推理引擎基础的介绍。

---

### Slide 04 · 课程前序内容回顾

![Slide 04：前序课程回顾——在标准 GPU 计算环境下构建高效深度学习训练系统](/assets/slides/lec23/slide-04.jpg)

**我们在本课程中目前学到了什么**（What we have learned so far in this class）：

- 核心主线：**如何构建一个能在标准计算环境（配备 GPU）下高效训练深度学习模型的深度学习系统**（How to build a deep learning system that trains deep learning models efficiently on a standard computing environment (with GPUs).）。
- 四大已学核心模块：
  1. **自动微分**（Automatic differentiation）
  2. **深度学习建模技术**（Deep learning modeling techniques）
  3. **硬件加速与规模扩展**（Hardware accelerations and scale up）
  4. **归一化、初始化与优化**（Normalization, initialization, optimization）

---

## 第一部分：模型部署概述（Slides 5–8）

### Slide 05 · 什么是模型部署

![Slide 05：模型部署全景图——从 Needle/Python 训练产出 Learned model 并部署至多类异构硬件](/assets/slides/lec23/slide-05.jpg)

**模型部署**（Model deployment）的核心目标是**将已学习模型带入不同的应用环境中运行**（Bring learned models to different application environments）。图示从左至右、从上至下刻画了训练与部署的边界：

- **训练阶段**（Training，左侧虚线框）：在标准 Python 生态与课程框架 **Needle** 中，定义并训练 `Transformer`、`ResNet`、`LSTM` 等神经网络模型。
- **已学习模型**（Learned model，中间绿色矩形）：训练流程通过蓝色箭头产出包含网络结构与参数权重的已学习模型。
- **部署阶段**（Deployment，中部白色矩形及向下分支箭头）：将已学习模型下发至多样化的目标硬件与运行平台，底部图示四类代表性终端与服务器设备：
  - 服务器级处理器（Intel Xeon processor）
  - 独立数据中心或桌面 GPU（NVIDIA TITAN X 等）
  - 移动智能手机（iPhone）
  - 嵌入式边缘开发板（Raspberry Pi 树莓派）

---

### Slide 06 · 模型部署的核心考量因素

![Slide 06：模型部署考量因素——应用环境限制、本地硬件加速与上层应用集成](/assets/slides/lec23/slide-06.jpg)

**模型部署考量因素**（Model deployment considerations）涵盖以下三个工程维度：

1. **应用环境可能带来诸多限制**（Application environment may bring restrictions (model size, no-python)）：例如端侧与生产环境对**模型体积**（model size）的严格上限，以及**无 Python 运行时**（no-python）约束（如移动端原生 App、嵌入式设备或纯 C++/Rust 服务进程）。
2. **充分利用本地硬件加速能力**（Leverage local hardware acceleration (mobile GPUs, accelerated CPU instructions, NPUs)）：需要针对目标设备搭载的专用算力进行适配，包括**移动端 GPU**（mobile GPUs）、**CPU 加速指令集**（accelerated CPU instructions，如 SIMD/向量扩展）以及专用**神经网络处理器**（NPUs）。
3. **与上层业务应用紧密集成**（Integration with the applications (data preprocessing, post processing)）：模型推理只是完整链路的一环，必须与前端**数据预处理**（data preprocessing）及后端**结果后处理**（post processing）无缝衔接。

---

### Slide 07 · 模型导出与推理引擎部署

![Slide 07：模型导出与推理引擎部署流程——计算图与权重、标准中间格式及硬件后端框架](/assets/slides/lec23/slide-07.jpg)

**模型导出与部署至推理引擎**（Model exportation and deploy to inference engines）展示了工业界主流的离线导出—引擎执行流水线：

1. **提取计算图与权重**（Computational graph and weights）：将顶部的**已学习模型**（Learned model）剥离训练框架依赖，表示为虚线框内的静态计算图及其参数权重：

$$\text{input} \longrightarrow \text{linear}\,(w_1) \longrightarrow \text{relu} \longrightarrow \text{linear}\,(w_2) \longrightarrow \text{softmax} \longrightarrow \text{output}$$

   图中 `input` 为输入节点（白色圆圈），`linear`、`relu`、`softmax` 为算子节点（白色矩形），$w_1$ 与 $w_2$ 为绑定在两个线性层上的权重张量（绿色圆圈）。
2. **导出为推理引擎可识别的模型格式**（Model formats recognized by inference engines，橙色矩形）：将计算图与权重序列化为标准跨平台格式，图中列举了 **ONNX**、**CoreML** 与 **TFLite**。
3. **交由特定硬件的后端框架执行**（Backend frameworks，底部四个蓝色矩形及对应目标设备）：

| 后端推理框架 | 图示目标硬件 | 典型适用场景 |
| --- | --- | --- |
| **TensorRT** | NVIDIA GPU | 数据中心与边缘端 NVIDIA GPU 高性能推理 |
| **ARMComputeLib** | ARM 边缘开发板（树莓派） | ARM CPU / Mali GPU 嵌入式计算加速 |
| **TFLite** | ARM 边缘开发板（树莓派） | 轻量级移动端与嵌入式端侧推理 |
| **CoreML** | Apple 移动设备（iPhone） | iOS / macOS 生态 CPU、GPU 与神经引擎加速 |

---

### Slide 08 · 推理引擎的内部工作机制

![Slide 08：推理引擎内部机制——计算图解释器执行模型与动态性局限](/assets/slides/lec23/slide-08.jpg)

**推理引擎内部机制**（Inference engine internals）承接上一页的计算图（Computational graph：`input` $\to$ `linear`($w_1$) $\to$ `relu` $\to$ `linear`($w_2$) $\to$ `softmax`），概括了传统推理引擎的通用设计及其短板：

- **许多推理引擎在架构上表现为计算图解释器**（Many inference engines are structured as computational graph interpreters）：运行时加载计算图并按图解释执行，而非将整图端到端编译为单一底层机器码。
- **典型执行步骤**：
  - **为中间激活值分配内存**（Allocate memories for intermediate activations）：在执行各层前为中间张量预留缓冲区。
  - **遍历计算图并逐个执行算子**（Traverse the graph and execute each of the operators）：依拓扑序调度各个节点，调用后端预置的算子实现完成计算。
- **核心局限**：**通常仅支持有限集合的算子与受限的编程模型，例如难以支持动态性**（Usually only support a limited set of operators and programming models (e.g. dynamism)），面对自定义新算子、动态控制流或可变输入形状时往往需要额外修改引擎源码。

---

## 第二部分：机器学习编译（Slides 9–25）

### Slide 09 · 第二部分导引：机器学习编译

![Slide 09：大纲高亮第二部分——机器学习编译](/assets/slides/lec23/slide-09.jpg)

**大纲**（Outline）：本页将第一部分“Model deployment overview”置灰，高亮第二部分主题**机器学习编译**（Machine learning compilation），正式进入深度学习编译系统的设计与自动化优化方法。

---

### Slide 10 · 算子库驱动推理引擎部署的局限性

![Slide 10：算子库驱动推理引擎部署的两大局限——硬件专用库重复建设与高昂优化工程代价](/assets/slides/lec23/slide-10.jpg)

**算子库驱动的推理引擎部署局限**（Limitation of library driven inference engine deployments）归纳为两个核心瓶颈：

1. **需要为每一个硬件后端构建专用算子库**（Need to build specialized libraries for each hardware backend）：每出现一款新芯片或加速器架构，都必须重新实现并维护一整套覆盖各类网络算子的底层库。
2. **性能优化需要投入巨额工程成本**（A lot of engineering efforts to optimization）：针对不同硬件的缓存层次、向量指令和并行结构，手工调优海量算子及其融合组合的人力与维护代价极高。

---

### Slide 11 · 机器学习编译总体架构

![Slide 11：机器学习编译总体架构——高层 IR 优化、张量算子级优化与直接代码生成](/assets/slides/lec23/slide-11.jpg)

**机器学习编译**（Machine learning compilation）通过分层编译栈替代手工堆砌硬件算子库的模式，图示自顶向下由四个层级组成：

- **输入——机器学习模型**（ML Models，顶部蓝色圆圈与 CNN 分类网络示意）：例如接收小狗衔球图像的卷积分类模型，前向输出各类别概率（如 $p(\text{cat}) = 0.02$，$p(\text{dog}) = 0.85$）。
- **高层 IR 优化与变换**（High-level IR Optimizations and Transformations，浅绿色横条）：在计算图与函数抽象层执行算子融合、布局变换、常量折叠等高层优化。
- **张量算子级优化**（Tensor Operator Level Optimization，深绿色横条）：面向具体张量计算与循环嵌套开展分块、重排、缓存局部性与并行调度优化。
- **直接代码生成**（Direct code generation，蓝色向下箭头）：直接面向目标平台生成可执行代码，统一覆盖底部图示的多类硬件后端——服务器 Intel Xeon CPU、独立 NVIDIA GPU、智能手机与树莓派边缘设备，以及大规模数据中心计算集群。

---

### Slide 12 · 模型的编译器表示：IRModule

![Slide 12：模型的编译器表示——由相互依赖的函数组成的 IRModule](/assets/slides/lec23/slide-12.jpg)

**模型的编译器表示**（Compiler representation of a model）引入了机器学习编译器的核心数据结构 **IRModule**，也称为**中间表示**（Also called intermediate representation (IR)）：

- **定义**：**IRModule 是一组相互依赖的函数集合**（IRModule: a collection of interdependent functions）。
- **图示结构**（灰色外框代表整个 `IRModule`，内部包含两个虚线框标注的 **functions**，绿色圆点表示输入张量，蓝色圆点表示计算节点）：
  - **主函数 `@model(x, w, b)`**：接收 `x`、`w`、`b`，先执行节点 `@dot-add`，再将其结果送入 `softmax` 并输出；图中一条标注 `call` 的红色弧形箭头从 `@model` 中的 `@dot-add` 节点指向右侧函数，明确表示函数间调用关系。
  - **子函数 `@dot-add(x, w, b)`**：接收 `x`、`w`、`b`，内部先执行 `dot(x, w)`，再将输出与 `b` 送入 `add` 并返回结果。

用伪代码刻画该 `IRModule` 的函数依赖关系如下：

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

### Slide 13 · 编译流程示例：导入与高层变换

![Slide 13：编译流程示例（阶段一）——Model 导入为计算图并经高层变换抽离为 @dot-add 子函数](/assets/slides/lec23/slide-13.jpg)

**编译流程示例：高层变换**（Example compilation flow: high-level transformations）展示了端到端编译的前两步演化：

1. **导入**（import，左至中蓝色箭头）：将外部训练框架产出的原始模型（`Model`，图示图像分类网络）导入编译器，构建初始 `IRModule`。此时模块内仅有一个单一计算图函数 `@model(x, w, b)`，按序串联 `dot(x, w)` $\to$ `add(..., b)` $\to$ `softmax`。
2. **高层变换**（High-level transformations，中至右蓝色箭头）：在计算图层面执行算子分组与融合划分，将 `dot` 与 `add` 打包抽离为独立子函数 `@dot-add(x, w, b)`，同时将主函数 `@model(x, w, b)` 改写为调用 `@dot-add` 后接 `softmax`。

---

### Slide 14 · 编译流程示例：下沉至循环 IR

![Slide 14：编译流程示例（阶段二）——将 @dot-add 子图下沉为底层 Loop IR](/assets/slides/lec23/slide-14.jpg)

**编译流程示例：下沉至循环 IR**（Example compilation flow: lowering to loop IR）展示了从高层计算图向底层张量循环表示的过渡：

- **左侧**：上一阶段生成的双函数 `IRModule`，`@model(x, w, b)` 与 `@dot-add(x, w, b)` 均仍以计算图节点形式表示。
- **右侧**：经过蓝色箭头指示的下沉（Lowering）操作后，主函数 `@model(x, w, b)` 保持高层调用图结构不变，而 `@dot-add(x, w, b)` 被展开为显式的底层循环嵌套代码（Loop IR）：

```python
# @dot-add(x, w, b) 下沉后的初始 Loop IR（按幻灯片原文还原）
for i, j in grid(16, 16):
    Y[i, j] = 0
for i, j, k in grid(16, 16, 16):
    Y[i, j] += x[i, k] * w[j, x]  # 原页笔误：归约索引应为 w[j, k]
for i, j in grid(16, 16):
    Z[i, j] = Y[i, j] + b[j]
return z                          # 原页笔误：返回变量应为大写 Z
```

在此初始循环形式中，清零初始化、矩阵乘累加与偏置加法分别位于三段独立循环内，需要同时维护中间缓冲区 `Y` 与输出缓冲区 `Z`。

---

### Slide 15 · 编译流程示例：底层变换

![Slide 15：编译流程示例（阶段三）——在 Loop IR 上执行循环融合与偏置初始化合并](/assets/slides/lec23/slide-15.jpg)

**编译流程示例：底层变换**（Example compilation flow: low-level transformations）展示了如何在循环 IR 上进行语义等价的底层性能优化：

- **左侧**：上一阶段下沉得到的 `@dot-add(x, w, b)` 初始 Loop IR（本页原图已将末尾修正为 `return Z`，而 `w[j, x]` 笔误沿用上一页）。
- **右侧**：经过**底层变换**（Low-level transformations）后，编译器合并了偏置初始化并实施循环融合，消除了多余的中间数组 `Z` 与两次外层遍历：

```python
# @dot-add(x, w, b) 经底层变换后的 Loop IR（按幻灯片原文还原）
for i, j in grid(16, 16):
    Y[i, j] = b[j]
    for k in range(16):
        Y[i, j] += x[i, k] * w[j, x]  # 原页笔误：归约索引应为 w[j, k]
return Y
```

关键优化效果包括：
- 直接以 `Y[i, j] = b[j]` 初始化累加器，替代先赋 `0` 再独立遍历加偏置 `b[j]` 的两步操作；
- 将归约循环 `for k in range(16)` 融合进空间循环 `for i, j in grid(16, 16)` 内部，复用寄存器与缓存中的 `Y[i, j]`，并彻底省去临时输出缓冲区 `Z` 的分配与写入。

---

### Slide 16 · 编译流程示例：代码生成与运行时执行

![Slide 16：编译流程示例（阶段四）——将算子编译为本地函数并在运行时由图解释器调度执行](/assets/slides/lec23/slide-16.jpg)

**编译流程示例：代码生成与执行**（Example compilation flow: code generation and execution）完成端到端编译链路的闭环：

- **左侧**：包含顶层调用图 `@model(x, w, b)` 与已优化底层循环 `@dot-add(x, w, b)` 的 `IRModule`。
- **右侧**：经代码生成后构建出完整的**运行时执行环境**（Runtime Execution，黑色实线大框），内部由两大组件协同工作：
  1. **图解释执行层**（Graph Interpretation，左侧虚线框）：顶层模型图中的各节点绑定为对已编译函数的调用（图中 `@dot-add` 与 `@softmax` 均带有 `@` 前缀），运行时按图拓扑顺序发起调度。
  2. **已编译算子函数库**（Compiled Op Functions，右侧虚线框）：存放由底层 Loop IR 直接代码生成的原生高性能算子实现（蓝色矩形块 `dot-add`、`softmax`、`....`）。

---

### Slide 17 · 高层 IR 与图级优化

![Slide 17：高层 IR 与优化——计算图表示、张量算子节点、变换与设备放置注解](/assets/slides/lec23/slide-17.jpg)

**高层 IR 与优化**（High-level IR and optimizations）以左侧的 `@model(x, w, b)` 计算图（`dot` $\to$ `add` $\to$ `softmax`）为直观参照，总结了编译器高层抽象的四项基本性质：

1. **计算图（或类图）表示**（Computation graph (or graph-like) representation）：以有向图结构描述张量数据流与算子依赖。
2. **每个节点代表一个张量算子**（Each node is a tensor operator (e.g. convolution)）：例如卷积（convolution）、矩阵乘（`dot`）、逐元素加法（`add`）、`softmax` 等。
3. **支持图级变换与元数据注解**（Can be transformed (e.g. fusion) and annotated (e.g. device placement)）：既可进行算子融合（fusion）等结构重写，也可为节点附加设备放置（device placement）等执行策略注解。
4. **绝大多数机器学习框架都具备这一层**（Most ML frameworks have this layer）。

---

### Slide 18 · 底层代码优化与程序变体搜索空间

![Slide 18：底层代码优化——从算子计算规约到程序优化搜索空间及三类等价底层变体](/assets/slides/lec23/slide-18.jpg)

**底层代码优化**（Low-level code optimizations）展示了现代张量编译器“**计算规约与调度实现分离**”的核心思想：

- **计算规约**（Specification）：针对左上角计算图中被橙色方框选中的单个张量算子节点，先用声明式接口定义其精确数学语义（图中为 TVM 语法，计算 $C_{y, x} = \sum_k A_{k, y} B_{k, x}$，即 $C = A^\top B$）：

```python
C = tvm.compute((m, n),
  lambda y, x: tvm.sum(A[k, y] * B[k, x], axis=k))
```

- **可能程序优化的搜索空间**（Search Space of Possible Program Optimizations，中部深绿色横条）：同一份声明式规约在不同循环调度、内存层次和硬件指令映射下，会衍生出庞大的等价实现集合。
- **底层程序变体**（Low-level Program Variants）：从搜索空间向下引出三条箭头，以 $1024 \times 1024 \times 1024$ 矩阵乘为例展示三类典型变体：

  1. **专用张量加速器原语变体**（左侧代码块，面向类似 VDLA/VTA 的加速器，显式声明片上输入/累加缓冲区并调用 2D DMA 与融合矩阵乘指令）：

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

  2. **循环分块变体**（中间代码块，采用 $8 \times 8 \times 8$ 分块以提升通用 CPU/GPU 缓存局部性）：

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

  3. **朴素三层循环变体**（右侧代码块，未经分块优化的基础实现）：

  ```python
  for y in range(1024):
      for x in range(1024):
          C[y][x] = 0
          for k in range(1024):
              C[y][x] += A[k][y] * B[k][x]
  ```

---

### Slide 19 · 底层循环表示的构成要素

![Slide 19：底层循环表示三要素——多维缓冲区、循环嵌套与数组计算](/assets/slides/lec23/slide-19.jpg)

**底层循环表示的构成要素**（Elements of low-level loop representations）以左侧虚线框内的 `@dot-add(x, w, b)` 为例，拆解了 Loop IR 的三个基本组成部件：

```python
# @dot-add(x, w, b)（按幻灯片原文还原）
for i, j in grid(16, 16):
    Y[i, j] = 0
for i, j, k in grid(16, 16, 16):
    Y[i, j] += x[i, k] * w[j, x]  # 原页笔误：归约索引应为 w[j, k]
for i, j in grid(16, 16):
    Z[i, j] = Y[i, j] + b[j]
```

右侧三条红色标签与虚线箭头分别指向代码中的对应要素：

1. **多维缓冲区**（Multi-dimensional buffer）：指向 `Y[i, j] = 0` 中的张量存储区 `Y[i, j]`，承载输入、中间结果与输出的多维数组数据。
2. **循环嵌套**（Loop nests）：指向 `for i, j, k in grid(16, 16, 16):`，刻画多维迭代空间及其遍历次序。
3. **数组计算**（Array computation）：两条箭头分别指向 `Y[i, j] += x[i, k] * w[j, x]` 与 `Z[i, j] = Y[i, j] + b[j]`，表示循环体内对缓冲区元素的访存与标量算术更新语句。

---

### Slide 20 · 循环变换原语：切分

![Slide 20：循环变换原语之切分——将 128 次单层循环切分为 32x4 的双层循环](/assets/slides/lec23/slide-20.jpg)

**循环变换：切分**（Transforming loops: splitting）演示了构造程序优化搜索空间的第一个基础调度原语。页面左侧为**代码演化**（Code），右侧为**变换指令**（Transformation）：

- **变换指令**（Transformation）：定位循环轴 `"x"`，并按内层因子 4 将其切分为外层循环 `xo` 与内层循环 `xi`：

```python
x = get_loop("x")
xo, xi = split(x, 4)
```

- **代码演化**（Code）：单层长度 128 的向量加法循环被等价重写为外层 32 次、内层 4 次的双层嵌套循环，索引由 `x` 映射为 `xo * 4 + xi`：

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

### Slide 21 · 循环变换原语：重排

![Slide 21：循环变换原语之重排——交换外层 xo 与内层 xi 的循环嵌套顺序](/assets/slides/lec23/slide-21.jpg)

**循环变换：重排**（Transforming loops: reorder）演示了第二个基础调度原语，用于在保持数学语义等价的前提下改变循环嵌套顺序：

- **变换指令**（Transformation）：在切分 `xo, xi = split(x, 4)` 之后，追加 `reorder(xi, xo)` 将 `xi` 提升至外层、`xo` 下沉至内层：

```python
x = get_loop("x")
xo, xi = split(x, 4)
reorder(xi, xo)
```

- **代码演化**（Code）：内部数组下标表达式 `xo * 4 + xi` 保持不变，而外层循环变为 `range(4)`、内层循环变为 `range(32)`：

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

### Slide 22 · 循环变换原语：线程绑定

![Slide 22：循环变换原语之线程绑定——将循环轴映射为 GPU threadIdx.x 与 blockIdx.x](/assets/slides/lec23/slide-22.jpg)

**循环变换：线程绑定**（Transforming loops: thread binding）演示了如何通过调度原语将串行循环轴直接映射到 GPU 的硬件并行执行层级：

- **变换指令**（Transformation）：在切分与重排之后，将内层循环 `xo`（范围 32）绑定到线程块内线程轴 `"threadIdx.x"`，将外层循环 `xi`（范围 4）绑定到线程块轴 `"blockIdx.x"`：

```python
x = get_loop("x")
xo, xi = split(x, 4)
reorder(xi, xo)
bind_thread(xo, "threadIdx.x")
bind_thread(xi, "blockIdx.x")
```

- **代码演化**（Code）：两层循环轴均被 GPU 硬件并行维度吸收，最终直接生成 GPU 核函数 `gpu_kernel()`：

```python
# 变换前
for xi in range(4):
    for xo in range(32):
        C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]

# 变换后（按幻灯片原文还原）
def gpu_kernel():
    C[threadId.x * 4 + blockIdx.x] = . . .
```

> 勘误与说明：幻灯片核函数体中将 `threadIdx.x` 简写为 `threadId.x`，右侧完整赋值表达式为 `A[threadIdx.x * 4 + blockIdx.x] + B[threadIdx.x * 4 + blockIdx.x]`。

---

### Slide 23 · 基于学习代价模型的自动搜索

![Slide 23：基于学习代价模型的自动搜索闭环——Search Space、Search Planner、ML Cost Model、Code Generator 与真机测量反馈](/assets/slides/lec23/slide-23.jpg)

**基于学习代价模型的搜索**（Search via learned cost model）描绘了自动化张量编译器的核心闭环架构，用于高效探索由上述循环变换组合构成的庞大优化空间：

1. **搜索空间与搜索规划器**（Search Space $\to$ Search Planner）：规划器在给定算子的合法变换空间中提出候选调度配置实例 $c$（图中红色箭头批注：`One configuration instance in the search space`）。
2. **机器学习代价模型评估**（Search Planner $\leftrightarrow$ ML Cost Model）：直接对所有候选方案做真机编译与实测代价过高，因此搜索规划器先将候选配置 $c$ 提交给 **ML Cost Model**，由模型快速返回预测性能评估值 $\hat{f}(e, c)$（其中 $e$ 表示计算任务/表达式，$c$ 表示配置实例），据此筛选出高潜力候选。
3. **代码生成与真实硬件实测**（Code Generator $\to$ 目标设备）：将筛选出的配置 $c$ 送入 **Code Generator** 生成可执行代码 $x$，并部署至真实目标硬件（图示树莓派开发板）运行，测得实际执行性能 $f(x)$。
4. **训练数据累积与在线学习**（Training data $\mathcal{D}$ $\xrightarrow{\text{learning}}$ ML Cost Model）：将真实硬件测得的样本结果写入训练数据集 $\mathcal{D}$，持续迭代训练（learning）以更新 **ML Cost Model**，不断提升后续搜索轮次的预测精度。

---

### Slide 24 · 总结：自动化机器学习编译器的核心要素

![Slide 24：自动化机器学习编译器总结——程序表示、变换搜索空间、高效搜索与开放研究前沿](/assets/slides/lec23/slide-24.jpg)

**总结：自动化机器学习编译器的要素**（Summary: elements of an automated ML compiler）将全讲第二部分收束为三大核心设计支柱，并在右下角以醒目红字强调：**这仍然是一个开放的研究领域！**（Still an open research area!）

1. **程序表示**（Program representation）
   - 表达所关注的计算程序与优化对象，例如稠密张量线性代数以及各类数据结构（Represent the program/optimization of interest, (e.g. dense tensor linear algebra, data structures)）。
2. **通过一组变换构建搜索空间**（Build search space through a set of transformations）
   - 覆盖硬件上常见的核心优化手段（Cover common optimizations）；
   - 找到让领域专家向编译器提供先验知识的途径（Find ways for domain experts to provide input）。
3. **高效搜索**（Effective search）
   - 代价模型与可迁移性（Cost models, transferability）。

---

### Slide 25 · 课程大纲收束

![Slide 25：第 23 讲收尾大纲——将模型部署到不同后端与机器学习编译](/assets/slides/lec23/slide-25.jpg)

**大纲**（Outline）：本讲结尾重新回归两大主题（注意首项措辞较开篇的“Model deployment overview”进一步具体化为面向异构后端的部署）：

1. **将模型部署到不同后端**（Deploying models to different backends）
2. **机器学习编译**（Machine learning compilation）
