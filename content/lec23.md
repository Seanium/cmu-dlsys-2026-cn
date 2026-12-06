本讲由陈天奇（Tianqi Chen）主讲（CMU 10-414/714 Deep Learning Systems，2026 年秋季学期，11 月 19 日，共 25 页幻灯片），系统介绍了如何将训练完成的深度学习模型部署到多样化的真实应用环境中，并重点剖析了**传统算子库驱动的推理引擎架构**及其局限性，进而引出**机器学习编译（Machine Learning Compilation, MLC）**的核心抽象、高层与底层中间表示（IR）变换、循环调度原语以及基于学习代价模型（Learned Cost Model）的自动搜索框架。

## 课程脉络与本讲大纲（Slides 1–4）

### 前序课程回顾（Slide 4）

截至本讲之前，我们在本课程中主要围绕**如何在标准计算环境（配备 GPU）下构建一个能够高效训练深度学习模型的系统**展开，已经系统学习并实践了四大核心模块：

1. **自动微分（Automatic Differentiation）**：基于计算图的前向/反向模式自动微分机制。
2. **深度学习建模技术（Deep Learning Modeling Techniques）**：MLP、CNN、RNN/LSTM、Transformer 与生成模型等架构的系统实现。
3. **硬件加速与扩展（Hardware Accelerations and Scale Up）**：CPU/GPU 线性代数优化、底层 `NDArray` 后端与大规模分布式训练。
4. **归一化、初始化与优化（Normalization, Initialization, Optimization）**：数值稳定性保障与现代优化器实现。

### 本讲内容提纲（Slides 2–3, 9, 25）

本讲围绕以下两大主题展开：

1. **模型部署概述（Model Deployment Overview）**：如何将训练好的模型导出并部署到异构应用环境与各类推理后端。
2. **机器学习编译（Machine Learning Compilation）**：如何通过多层中间表示（IR）、程序变换与自动搜索，自动生成跨硬件后端的高性能推理代码。

---

## 第一部分：模型部署概述（Slides 5–8）

### 什么是模型部署？（Slide 5）

在训练阶段，我们在标准开发环境中使用深度学习框架（例如本课程构建的 **Needle** 及 Python 生态）训练 Transformer、ResNet、LSTM 等模型，产出**已学习模型（Learned Model）**。而**模型部署（Model Deployment）**的核心目标，则是将这些训练好的模型带入各种截然不同的真实应用环境中运行——包括服务器级 CPU（如 Intel Xeon）、独立桌面/数据中心 GPU（如 NVIDIA GPU）、移动智能手机以及嵌入式边缘设备（如 Raspberry Pi）。

![Slide 5：模型部署全景图——从训练阶段（在 Needle 与 Python 环境中训练 Transformer、ResNet、LSTM 等模型）产出已学习模型（Learned Model），再经由部署（Deployment）分发至服务器 CPU、独立 GPU、智能手机与树莓派等多样化终端硬件环境。](/assets/images/lec23_s05.png)

### 模型部署的核心考量因素（Slide 6）

将训练好的模型迁移至生产与应用端时，系统工程师必须面对三类关键约束与需求：

1. **应用环境限制（Application Environment Restrictions）**：目标环境通常存在严格的资源与运行时限制，例如**模型体积受限（Model Size）**，以及**无 Python 运行时环境（No-Python）**（例如移动端 App、嵌入式固件或 C++/Rust 服务进程）。
2. **充分利用本地硬件加速（Leverage Local Hardware Acceleration）**：需要针对目标设备特有的计算单元进行加速，包括**移动端 GPU（Mobile GPUs）**、**CPU 加速指令集（Accelerated CPU Instructions，如 AVX-512/NEON）**以及专用**神经网络处理器（NPUs）**。
3. **与上层应用的深度集成（Integration with Applications）**：模型推理并非孤立执行，必须与业务逻辑中的**数据预处理（Data Preprocessing）**和**后处理（Post-processing）**无缝衔接。

### 模型导出与部署至推理引擎（Slide 7）

为了脱离训练框架（如 Python/Needle/PyTorch），标准的工程流程是将已学习模型拆解并导出为**计算图与权重（Computational Graph and Weights）**，并序列化为推理引擎可识别的标准模型格式：

- **典型计算图结构**：例如 `input` $\rightarrow$ `linear`（绑定权重 $w_1$）$\rightarrow$ `relu` $\rightarrow$ `linear`（绑定权重 $w_2$）$\rightarrow$ `softmax`。
- **推理引擎可识别的模型格式（Model Formats）**：**ONNX**、**CoreML**、**TFLite** 等。
- **后端推理框架（Backend Frameworks）**：针对不同硬件平台，分别交由专用推理后端执行——例如 NVIDIA GPU 上的 **TensorRT**、ARM 嵌入式设备上的 **ARMComputeLib** 与 **TFLite**，以及 Apple 移动设备上的 **CoreML**。

![Slide 7：模型导出与推理引擎部署流程——将训练好的模型提取为计算图与权重（含线性层权重 $w_1, w_2$、ReLU 与 Softmax），导出为 ONNX / CoreML / TFLite 等中间格式，再交由 TensorRT、ARMComputeLib、TFLite、CoreML 等特定硬件后端推理框架执行。](/assets/images/lec23_s07.png)

### 推理引擎的内部工作机制（Slide 8）

尽管各厂商推出的后端推理框架接口各异，但许多经典推理引擎在内部架构上都被组织为**计算图解释器（Computational Graph Interpreters）**。给定前文的计算图（`input` $\rightarrow$ `linear(w_1)` $\rightarrow$ `relu` $\rightarrow$ `linear(w_2)` $\rightarrow$ `softmax`），其标准执行流程包括：

1. **为中间激活分配内存（Allocate Memories for Intermediate Activations）**：预先或动态规划计算图中各节点输出张量的缓冲区。
2. **遍历计算图并依次执行算子（Traverse the Graph and Execute Each Operator）**：按照拓扑顺序逐个调度并调用底层算子库实现。
3. **表达能力局限（Limited Operators & Programming Models）**：这类推理引擎通常仅支持**有限集合的预定义算子**与**受限的编程模型**（例如难以灵活支持控制流、动态张量形状等**动态性 / Dynamism**）。

---

## 第二部分：机器学习编译（Slides 9–24）

### 算子库驱动推理引擎的局限性（Slide 10）

依赖手工编写的算子库（Library-Driven）来支撑推理引擎部署，在硬件碎片化与模型快速演进的背景下暴露出两大根本瓶颈：

- **需要为每个硬件后端构建专用算子库（Need to build specialized libraries for each hardware backend）**：每出现一款新芯片（新型 GPU、手机 NPU、定制加速器），都必须重新实现一整套算子库。
- **高昂的手动优化工程成本（A lot of engineering efforts to optimization）**：针对不同硬件的缓存层次、向量宽度与指令集手工调优每一个算子及其融合变体，需要极其庞大的人力与工程投入。

### 机器学习编译总体架构（Slide 11）

为了突破算子库驱动模式的瓶颈，**机器学习编译（Machine Learning Compilation, MLC）**将“模型部署”重新定义为端到端的**编译流水线**：接收任意机器学习模型（例如图像分类 CNN，输出 $p(\text{cat}) = 0.02, p(\text{dog}) = 0.85$ 等概率分布），自上而下依次经过：

1. **高层 IR 优化与变换（High-level IR Optimizations and Transformations）**
2. **张量算子级优化（Tensor Operator Level Optimization）**
3. **直接代码生成（Direct Code Generation）**

最终直接面向异构硬件目标（服务器 CPU、独立 GPU、智能手机与树莓派等边缘设备，以及大规模集群加速器）生成可执行机器码。

![Slide 11：机器学习编译架构全景——机器学习模型依次经过高层 IR 优化与变换（High-level IR Optimizations and Transformations）、张量算子级优化（Tensor Operator Level Optimization）和直接代码生成（Direct Code Generation），直接编译部署至 CPU、GPU、移动/嵌入式设备与数据中心集群。](/assets/images/lec23_s11.png)

### 模型的编译器表示：IRModule（Slide 12）

在机器学习编译器中，一个模型不再只是孤立的算子图，而是被表示为一个 **IRModule**——即**一组相互依赖的函数集合（a collection of interdependent functions）**，统称为**中间表示（Intermediate Representation, IR）**。

例如，对于包含矩阵乘（`dot`）、偏置加（`add`）与归一化（`softmax`）的模型，其 `IRModule` 由两个函数组成：

- 顶层函数 `@model(x, w, b)`：通过函数调用（`call`）执行 `@dot-add(x, w, b)`，再将结果送入 `softmax`。
- 子函数 `@dot-add(x, w, b)`：封装了内部的 `dot(x, w)` 与 `add(..., b)` 计算子图。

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

### 端到端编译流程示例（Slides 13–16）

下面以 `@model(x, w, b)` 为例，完整追踪一个模型从导入到最终生成可执行代码的四个编译阶段：

#### 阶段 1：模型导入与高层变换（Slide 13）

首先将原始模型导入（`import`）为高层计算图表示（单个 `@model(x, w, b)` 内串联 `dot` $\rightarrow$ `add` $\rightarrow$ `softmax`）。随后执行**高层变换（High-level Transformations）**（例如算子融合分组 / 子函数提取），将紧邻的 `dot` 与 `add` 打包抽离为独立子函数 `@dot-add(x, w, b)`，主函数 `@model(x, w, b)` 则改为调用 `@dot-add(x, w, b)` 后接 `softmax`。

#### 阶段 2：下沉至循环 IR（Lowering to Loop IR，Slide 14）

接下来，编译器将高层计算图中的算子子函数 `@dot-add(x, w, b)` **下沉（Lowering）**为显式的底层循环嵌套表示（Loop IR），明确暴露缓冲区读写与循环迭代空间：

```python
# @dot-add(x, w, b) 下沉后的初始 Loop IR（Slide 14）
for i, j in grid(16, 16):
    Y[i, j] = 0
for i, j, k in grid(16, 16, 16):
    Y[i, j] += x[i, k] * w[j, k]   # 注：原幻灯片排版误印为 w[j, x]，数学上归约维度为 k
for i, j in grid(16, 16):
    Z[i, j] = Y[i, j] + b[j]
return Z
```

#### 阶段 3：底层循环变换（Low-level Transformations，Slide 15）

在底层循环 IR 上，编译器进一步实施**底层变换（Low-level Transformations）**：将偏置加法的初始化直接合并进 `Y[i, j] = b[j]`，并将归约循环 `for k in range(16)` 融合进外层空间循环 `for i, j in grid(16, 16)` 内部，彻底消除多余的中间张量 `Z` 以及三次独立遍历的访存开销：

```python
# @dot-add(x, w, b) 经底层循环融合变换后的 Loop IR（Slide 15）
for i, j in grid(16, 16):
    Y[i, j] = b[j]
    for k in range(16):
        Y[i, j] += x[i, k] * w[j, k]  # 注：原幻灯片中写作 w[j, x]
return Y
```

#### 阶段 4：代码生成与运行时执行（Code Generation and Execution，Slide 16）

完成底层优化后，所有底层循环函数（`@dot-add`、`@softmax` 等）经由目标硬件的代码生成器编译为本地可执行机器码，形成**已编译算子函数（Compiled Op Functions：`dot-add`、`softmax`、...）**。而在运行期，顶层 `@model(x, w, b)` 负责**运行时执行 / 图解释（Runtime Execution / Graph Interpretation）**，按数据依赖依次调用这些高效编译后的算子函数。

---

### 高层 IR 与优化（Slide 17）

高层中间表示（High-level IR）具有以下典型特征：

- 采用**计算图（Computation Graph）或类图表示（Graph-like Representation）**。
- 图中的**每个节点都是一个张量算子**（例如卷积 `convolution`、`dot`、`add`、`softmax`）。
- 支持多种图级**变换（Transformation，例如算子融合 Fusion）**与**注解（Annotation，例如设备放置 Device Placement）**。
- **绝大多数现代机器学习框架都包含这一抽象层**。

### 底层代码优化与搜索空间（Slide 18）

底层张量算子优化的核心思想是**计算声明（Specification）与调度优化（Optimization）分离**。例如，在 TVM 中可以用极简的数学规约声明一个矩阵乘法（$A^T B$ 形式）：

```python
# 计算规约（Specification）
C = tvm.compute(
    (m, n),
    lambda y, x: tvm.sum(A[k, y] * B[k, x], axis=k)
)
```

同一份数学规约对应一个庞大的**可能程序优化搜索空间（Search Space of Possible Program Optimizations）**，其中包含成千上万种语义完全等价、但硬件性能差异悬殊的**底层程序变体（Low-level Program Variants）**。例如，对 $m = n = k = 1024$ 的矩阵乘应用 $8 \times 8 \times 8$ 三维分块（Tiling）后得到的底层循环变体如下：

```python
# 底层程序变体示例（Low-level Program Variant：8x8x8 分块矩阵乘）
for yo in range(128):
    for xo in range(128):
        C[yo * 8 : yo * 8 + 8][xo * 8 : xo * 8 + 8] = 0
        for ko in range(128):
            for yi in range(8):
                for xi in range(8):
                    for ki in range(8):
                        C[yo * 8 + yi][xo * 8 + xi] += (
                            A[ko * 8 + ki][yo * 8 + yi] * B[ko * 8 + ki][xo * 8 + xi]
                        )
```

### 底层循环表示的三要素（Slide 19）

回看 `@dot-add(x, w, b)` 的底层循环代码，任何底层循环 IR（如 TensorIR）均由三个基本元素构成：

1. **多维缓冲区（Multi-dimensional Buffer）**：输入、输出及中间张量内存区域（如 `x`、`w`、`b`、`Y`、`Z`）。
2. **循环嵌套（Loop Nests）**：定义迭代域与执行顺序的多重循环结构（如 `for i, j in grid(16, 16)`、`for i, j, k in grid(16, 16, 16)`）。
3. **数组计算（Array Computation）**：循环体内部对缓冲区元素的读写与算术更新语句（如 `Y[i, j] = 0`、`Y[i, j] += x[i, k] * w[j, k]`、`Z[i, j] = Y[i, j] + b[j]`）。

### 循环变换原语实战（Slides 20–22）

编译器通过一组保持程序语义等价的**循环变换原语（Loop Transformation Primitives）**，将朴素循环系统性地转换为适配特定硬件（如 GPU）的高效内核。以长度为 128 的向量加法为例：

```python
# 原始朴素循环
for x in range(128):
    C[x] = A[x] + B[x]
```

#### 1. 循环切分（Splitting，Slide 20）

将长度为 128 的单层循环 `x` 按内层因子 4 切分为外层循环 `xo`（长度 32）与内层循环 `xi`（长度 4）：

```python
# 变换指令（Transformation）
x = get_loop("x")
xo, xi = split(x, 4)
```

```python
# 变换后的代码（Code）
for xo in range(32):
    for xi in range(4):
        C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]
```

#### 2. 循环重排（Reorder，Slide 21）

交换 `xo` 与 `xi` 的嵌套顺序，使 `xi` 成为外层循环、`xo` 成为内层循环：

```python
# 变换指令（Transformation）
x = get_loop("x")
xo, xi = split(x, 4)
reorder(xi, xo)
```

```python
# 变换后的代码（Code）
for xi in range(4):
    for xo in range(32):
        C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]
```

#### 3. 线程绑定（Thread Binding，Slide 22）

将嵌套循环的迭代轴直接绑定到 GPU 硬件执行层级——将 `xo` 绑定到线程块内的线程索引 `threadIdx.x`，将 `xi` 绑定到线程块索引 `blockIdx.x`，从而将顺序循环消除并映射为并行执行的 GPU 核函数：

```python
# 变换指令（Transformation）
x = get_loop("x")
xo, xi = split(x, 4)
reorder(xi, xo)
bind_thread(xo, "threadIdx.x")
bind_thread(xi, "blockIdx.x")
```

```python
# 变换后生成的 GPU 核函数（Code）
def gpu_kernel():
    C[threadIdx.x * 4 + blockIdx.x] = A[threadIdx.x * 4 + blockIdx.x] + B[threadIdx.x * 4 + blockIdx.x]
    # 注：原幻灯片简写为 C[threadId.x * 4 + blockIdx.x] = ...
```

---

### 基于学习代价模型的自动搜索（Slide 23）

由于底层变换组合形成的搜索空间极其庞大，逐一在真实硬件上编译并实测所有候选配置（Configuration）的开销不可接受。现代自动化机器学习编译器采用**基于学习代价模型的闭环搜索（Search via Learned Cost Model）**：

1. **搜索空间（Search Space）**与**搜索规划器（Search Planner）**：从合法的程序变换空间中探索候选配置实例 $c$（One configuration instance in the search space）。
2. **机器学习代价模型（ML Cost Model）**：规划器向代价模型查询候选配置 $c$，代价模型无需真机运行即可快速输出预测性能分数 $\hat{f}(e, c)$，引导搜索规划器高效筛选出最有潜力的少量配置。
3. **代码生成器（Code Generator）与真机实测**：将选中的配置 $c$ 送入代码生成器编译为实际可执行程序 $x$，下发至真实目标硬件（如树莓派、GPU 或边缘芯片）测量其真实运行性能 $f(x)$。
4. **在线反馈学习（Training Data $\mathcal{D}$ & Learning）**：将实测记录收集到训练数据集 $\mathcal{D}$ 中，持续迭代训练（learning）并更新 ML Cost Model，使预测越来越精准。

![Slide 23：基于学习代价模型的自动搜索闭环——Search Planner 在 Search Space 中探索配置实例 $c$，借助 ML Cost Model 给出的预测代价 $\hat{f}(e, c)$ 筛选候选配置；选中配置经 Code Generator 编译生成可执行代码 $x$ 并部署到真实目标硬件测得实际性能 $f(x)$，测得结果存入训练数据集 $\mathcal{D}$ 以持续迭代更新代价模型。](/assets/images/lec23_s23.png)

### 总结：自动化机器学习编译器的核心要素（Slide 24）

构建一个端到端的自动化机器学习编译器包含三大核心要素（且至今仍是活跃的前沿研究领域）：

1. **程序表示（Program Representation）**：准确表达所关注的计算程序与优化对象（例如稠密张量线性代数、各类稀疏或定制数据结构）。
2. **通过一组变换构建搜索空间（Build Search Space through a Set of Transformations）**：覆盖硬件上所有常见的关键优化手段，同时设计良好的接口让领域专家能够注入先验知识与调度模板。
3. **高效搜索（Effective Search）**：设计高精度、低开销的代价模型（Cost Models）以及跨算子/跨硬件的**可迁移性（Transferability）**机制。
4. **开放研究前沿**：自动化机器学习编译在动态形状、低比特量化内核自动生成及大模型异构部署等方向上**仍然是一个开放的研究领域（Still an open research area!）**。
