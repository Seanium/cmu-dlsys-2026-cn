本讲为 CMU 10-414/714（2026 年秋季）**Lecture 10：硬件加速（Hardware Acceleration）**，由陈天奇（Tianqi Chen）与 Tim Dettmers 共同授课（本讲主讲：陈天奇）。本讲从机器学习框架的系统分层切入，系统介绍通用硬件加速技术（SIMD 向量化、数据布局与 Stride 步长视图、OpenMP 多线程并行），并以矩阵乘法（GEMM）为核心案例，建立面向现代 CPU 多级存储层次的定量访存代价模型，逐步推导寄存器分块（Register Tiling）、缓存行感知分块（Cache Line Aware Tiling）以及两级联合分块优化，最后提炼出普适的内存加载复用规律并延伸至卷积算子。

## 1. 课程导论、大纲与 ML 框架系统分层（Slides 1–4）

### Slide 01 · 课程封面：硬件加速（Hardware Acceleration）

![Slide 01：10-414/714 Deep Learning Systems — Hardware Acceleration 课程封面](/assets/slides/lec10/slide-01.jpg)

- **课程名称**：`10-414/714 – Deep Learning Systems: Algorithms and Implementation`（深度学习系统：算法与实现）
- **本讲主题**：**Hardware Acceleration（硬件加速）**
- **学期与授课教师**：Fall 2026，Carnegie Mellon University（卡内基梅隆大学），由 **Tianqi Chen（陈天奇，本讲主讲）** 与 **Tim Dettmers** 共同讲授。

### Slide 02 · 本讲大纲（Outline）

![Slide 02：本讲大纲 — 通用加速技术与矩阵乘法案例研究](/assets/slides/lec10/slide-02.jpg)

本讲围绕以下两大核心部分展开：

1. **通用加速技术（General acceleration techniques）**：向量化（Vectorization）、数据布局与步长（Data layout and strides）、多线程并行化（Parallelization）。
2. **案例研究：矩阵乘法（Case study: matrix multiplication）**：朴素实现、现代 CPU 存储层次结构、体系结构感知代价分析、寄存器分块、缓存分块、两级整合以及内存加载复用规律。

### Slide 03 · 第一部分：通用加速技术（Outline 导航）

![Slide 03：大纲导航 — 高亮第一部分通用加速技术](/assets/slides/lec10/slide-03.jpg)

大纲导航页高亮第一部分 **General acceleration techniques（通用加速技术）**（第二部分“案例研究：矩阵乘法”置灰待展开）。本部分首先介绍深度学习系统所处的抽象层级，以及适用于各类张量算子的通用底层加速原语。

### Slide 04 · 机器学习框架中的系统分层（Layers in Machine Learning Frameworks）

![Slide 04：机器学习框架的四层软件栈架构](/assets/slides/lec10/slide-04.jpg)

现代机器学习框架的软件栈自上而下可划分为四个核心层级：

- **机器学习模型层（ML Models）**：左侧蓝色圆标标注 `ML Models`；右侧示意图展示输入样本 $x$（如图像）经由多层神经网络映射到预测输出 $h_\theta(x)$ 的高层模型定义。
- **计算图层（Computational graph）**：绿色横条，将高层模型表达为由张量算子构成的有向无环图（DAG），负责自动微分、图优化与算子调度。
- **张量线性代数库层（Tensor linear algebra libraries）**：橙色横条，负责在底层高效执行核心数值算子（如矩阵乘法 GEMM、卷积、归约等），直接决定硬件算力的实际利用率——这正是本讲聚焦的核心抽象层。
- **底层异构硬件层（Hardware targets）**：底部黑框中自左至右列举了五类典型硬件目标，涵盖多核服务器 CPU（Intel Xeon 处理器）、独立 GPU（NVIDIA 显卡）、移动端智能手机、嵌入式开发板（如 Raspberry Pi）以及大规模数据中心服务器集群。

---

## 2. 通用硬件加速技术（Slides 5–8）

### Slide 05 · 向量化（Vectorization）

![Slide 05：SIMD 向量化数组加法与 128 位内存对齐要求](/assets/slides/lec10/slide-05.jpg)

现代 CPU 提供单指令多数据（SIMD）向量指令，能够在单个指令周期内对多个连续浮点元素同时执行算术运算。以两个长度为 $256$ 的单精度浮点数组相加（**Adding two arrays of length 256**）为例，使用 4 路浮点向量指令（`float4`，位宽 $4 \times 32 = 128\text{ bit}$），可将 $256$ 次标量循环压缩为 $64$ 次向量迭代：

```c
void vecadd(float* A, float *B, float* C) {
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i*4);
    float4 b = load_float4(B + i*4);
    float4 c = add_float4(a, b);
    store_float4(C + i* 4, c);
  }
}
```

- **计算规模**：对两个长度为 $256$ 的数组执行逐元素加法（$64 \times 4 = 256$）。
- **额外硬件约束（Additional requirements）**：内存数组 `(A, B, C)` 必须满足 **128 位（16 字节）内存对齐**（`memory (A, B, C) needs to be aligned to 128 bits`），以保证单次向量加载/存储指令不跨越硬件缓存边界而产生额外性能惩罚或触发对齐异常。

### Slide 06 · 数据布局与步长格式（Data Layout and Strides）

![Slide 06：矩阵内存存储布局 — 行主序、列主序与步长格式](/assets/slides/lec10/slide-06.jpg)

**核心问题（Question）**：如何在连续的一维线性内存中存储二维矩阵（`how to store a matrix in memory`）？

幻灯片对比了三种常见的内存索引映射格式：

| 布局格式 | 逻辑索引到一维物理内存的映射公式 | 典型特征 |
| :--- | :--- | :--- |
| **行主序（Row major）** | `A[i, j] => Adata[i * A.shape[1] + j]` | 同一行内相邻元素在内存中连续（C/C++、NumPy、PyTorch 默认） |
| **列主序（Column major）** | `A[i, j] => Adata[j * A.shape[0] + i]` | 同一列内相邻元素在内存中连续（Fortran、传统 BLAS 默认） |
| **步长格式（Strides format）** | `A[i, j] => Adata[i * A.strides[0] + j * A.strides[1]]` | 通过显式步长数组统一泛化行主序、列主序及各类非连续视图 |

### Slide 07 · 关于步长格式的讨论（Discussion about Strides）

![Slide 07：步长（Strides）表示法的优劣势权衡分析](/assets/slides/lec10/slide-07.jpg)

采用步长格式（Strides format）表达张量在系统实现中具有鲜明的两面性：

- **优势（Advantages）**：能够以**零拷贝（zero-copy）**的方式执行各类张量变换与切片操作（`can perform transformation/slicing in zero copy way`）：
  - **切片（Slice）**：只需修改起始偏移量（`begin offset`）与逻辑形状（`shape`），无需复制底层数据缓冲。
  - **转置（Transpose）**：只需交换各维度的步长（`swap the strides`），例如将 `(strides[0], strides[1])` 互换为 `(strides[1], strides[0])`。
  - **广播（Broadcast）**：在需要扩展的维度上插入一个值为 `0` 的步长（`insert a stride equals 0`），使不同逻辑索引反复读取同一物理地址。
- **劣势（Disadvantages）**：内存访问变得**不再连续（memory access becomes not continuous）**：
  - **使向量化变得困难（Makes vectorization harder）**：破坏了 SIMD 向量加载指令所需的连续地址局部性。
  - **算子前置紧致化需求（Many linear algebra operations may require compact the array first）**：许多高性能线性代数算子在执行计算前，往往必须先对张量执行**紧致化重排（compact）**，将数据拷贝整理为连续内存布局后再运行。

### Slide 08 · 多线程并行化（Parallelization）

![Slide 08：基于 OpenMP 的向量化循环多线程并行](/assets/slides/lec10/slide-08.jpg)

在单核 SIMD 向量化的基础上，可以通过 OpenMP 编译制导语句 `#pragma omp parallel for` 将循环迭代分发到多个 CPU 线程上并发执行（**Executes the computation on multiple threads**）：

```c
void vecadd(float* A, float *B, float* C) {
  #pragma omp parallel for
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i*4);
    float4 b = load_float4(B + i*4);
    float4 c = add_float4(a, b);
    store_float4(C * 4, c); // 注：原幻灯片此处排版简写为 C * 4，实际写回地址应为 C + i*4
  }
}
```

通过在 `for` 循环前添加 `#pragma omp parallel for`，运行时将 $64$ 次向量迭代划分到多个物理 CPU 线程上同时运行，从而实现指令级数据并行（SIMD）与线程级并行（TLP）的叠加加速。

---

## 3. 案例研究：矩阵乘法与 CPU 存储层次（Slides 9–12）

### Slide 09 · 第二部分：案例研究——矩阵乘法（Outline 导航）

![Slide 09：大纲导航 — 高亮第二部分矩阵乘法案例研究](/assets/slides/lec10/slide-09.jpg)

大纲导航页高亮第二部分 **Case study: matrix multiplication（案例研究：矩阵乘法）**（第一部分“通用加速技术”置灰）。接下来以矩阵乘法这一深度学习最核心的基础算子为例，深入分析现代 CPU 存储层次下的访存代价与分块优化原理。

### Slide 10 · 朴素矩阵乘法（Vanilla Matrix Multiplication）

![Slide 10：朴素矩阵乘法三重循环实现与 O(n^3) 复杂度](/assets/slides/lec10/slide-10.jpg)

考虑计算 `Compute C = dot(A, B.T)`（即 $C = \text{dot}(A, B^T)$，其中 $A, B, C \in \mathbb{R}^{n \times n}$）。这里将右矩阵显式按转置形态存储（即内层循环读取 `B[j][k]` 而非 `B[k][j]`），其朴素三重循环实现与计算复杂度标注如下：

```c
float A[n][n], B[n][n], C[n][n];

for (int i = 0; i < n; ++i)
  for (int j = 0; j < n; ++j) {
    C[i][j] = 0;
    for (int k = 0; k < n; ++k) {
      C[i][j] += A[i][k] * B[j][k];
    }
  }
```

- **计算目标**：$C = \text{dot}(A, B^T)$，即 $C_{i,j} = \sum_{k=0}^{n-1} A_{i,k} B_{j,k}$。
- **时间复杂度**：幻灯片右侧红字标注 **$O(n^3)$**（共执行 $n^3$ 次乘加运算，即 $2n^3$ 次浮点算术操作）。

### Slide 11 · 现代 CPU 存储层次结构（Memory Hierarchy on Modern CPUs）

![Slide 11：现代 CPU 多级存储层次与典型访问延迟对比](/assets/slides/lec10/slide-11.jpg)

现代 CPU 并非平坦的一致性内存机器，而是由容量逐级增大、访问延迟逐级飙升的多级存储层次构成。幻灯片左侧以金字塔结构展示了从 `CPU Thread` 出发的各级存储，右侧给出了延迟量级（数据来源：*Latency numbers every programmer should know*）：

| 存储层级（距 CPU 线程由近及远） | 幻灯片标注延迟 | 相对延迟倍数（幻灯片基准） |
| :--- | :--- | :--- |
| **CPU Thread → Registers（寄存器）** | 最接近执行单元 | 约 $1$ 个时钟周期级 |
| **L1 Cache（一级缓存）** | `0.5 ns` | 基准（$1\times$） |
| **L2 Cache（二级缓存）** | `7ns` | `14x L1 cache`（约 L1 缓存的 $14$ 倍） |
| **`...`（L3 等更低层级缓存）** | 介于 L2 与 DRAM 之间 | — |
| **DRAM（主存）** | `200ns` | `20x L2 cache, 200x L1 cache`（约 L2 的 $20$ 倍，约 L1 的 $200$ 倍量级） |

由于主存访问延迟比片上 L1 缓存高出两个数量级以上，决定矩阵乘法实际运行速度的往往不是算术单元（ALU/FMA）的计算次数，而是各级存储之间的数据搬运代价。

### Slide 12 · 面向体系结构的定量访存分析（Architecture Aware Analysis）

![Slide 12：显式存储层级标注的朴素矩阵乘法访存与寄存器代价分析](/assets/slides/lec10/slide-12.jpg)

为了精确刻画各级存储的数据流与占用开销，使用显式存储空间修饰符（`dram` 与 `register`）重写朴素矩阵乘法：

```c
dram float A[n][n], B[n][n], C[n][n];
for (int i = 0; i < n; ++i) {
  for (int j = 0; j < n; ++j) {
    register float c = 0;
    for (int k = 0; k < n; ++k) {
      register float a = A[i][k];
      register float b = B[j][k];
      c += a * b;
    }
    C[i][j] = c;
  }
}
```

在仅建模 DRAM 与寄存器两级的基准分析模型下，右侧给出的各项定量代价如下：

- **A's dram->register time cost**：`n^3`（即 $n^3$ 次主存读取）
- **B's dram->register time cost**：`n^3`（即 $n^3$ 次主存读取）
- **A's register memory cost**：`1`
- **B's register memory cost**：`1`
- **C's register memory cost**：`1`
- **总加载时间代价（Load cost）**：

$$\text{Load cost} = 2 \cdot \text{dramspeed} \cdot n^3$$

- **总寄存器占用（Register cost）**：`3`

（注：`C[i][j] = c` 的写回仅发生在内层 $k$ 循环之外，总计 $n^2$ 次写回，相较于 $O(n^3)$ 的读取开销属于低阶项。）

---

## 4. 寄存器分块矩阵乘法（Slides 13–14）

### Slide 13 · 寄存器分块矩阵乘法（Register Tiled Matrix Multiplication）

![Slide 13：寄存器分块矩阵乘法代码与矩阵几何切分示意图](/assets/slides/lec10/slide-13.jpg)

为了减少从慢速内存向寄存器的重复加载，可以对矩阵进行**分块（Tiling）**，并将底层数据按分块布局重排。设分块因子分别为 $v_1$（沿 $i$ 维）、$v_2$（沿 $j$ 维）与 $v_3$（沿 $k$ 维），左侧给出了分块重排后的循环实现：

```c
dram float A[n/v1][n/v3][v1][v3];
dram float B[n/v2][n/v3][v2][v3];
dram float C[n/v1][n/v2][v1][v2];

for (int i = 0; i < n/v1; ++i) {
  for (int j = 0; j < n/v2; ++j) {
    register float c[v1][v2] = 0;
    for (int k = 0; k < n/v3; ++k) {
      register float a[v1][v3] = A[i][k];
      register float b[v2][v3] = B[j][k];
      c += dot(a, b.T);
    }
    C[i][j] = c;
  }
}
```

右侧几何图示直观刻画了分块累加过程：
- 沿行方向从 $A$ 中切取高为 $v_1$ 的横向条带，在每次 $k$ 迭代中取出大小为 $v_1 \times v_3$ 的子块 `a`；
- 沿列方向从 $B^T$ 中切取宽为 $v_2$ 的纵向条带，在每次 $k$ 迭代中取出大小为 $v_3 \times v_2$ 的子块 `b.T`（对应 `B[j][k]`）；
- 两个子块相乘并沿 $k$ 维累加，不断更新输出矩阵 $C$ 中对应位置、大小为 $v_1 \times v_2$ 且常驻寄存器的深绿色子块 `c`。

### Slide 14 · 寄存器分块的代价分析（Cost Analysis）

![Slide 14：寄存器分块矩阵乘法的访存时间代价与寄存器空间代价](/assets/slides/lec10/slide-14.jpg)

结合左侧同一套寄存器分块代码，幻灯片右侧给出了精确的访存与寄存器空间代价公式。三层块循环的总迭代次数为 $\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} = \frac{n^3}{v_1 v_2 v_3}$；每次内层 $k$ 迭代中，`a` 加载 $v_1 v_3$ 个元素，`b` 加载 $v_2 v_3$ 个元素，因此：

- **A's dram->register time cost**：`n^3/v2`

$$\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} \cdot (v_1 v_3) = \frac{n^3}{v_2}$$

- **B's dram->register time cost**：`n^3/v1`

$$\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} \cdot (v_2 v_3) = \frac{n^3}{v_1}$$

- **A's register memory cost**：`v1*v3`
- **B's register memory cost**：`v2*v3`
- **C's register memory cost**：`v1*v2`
- **总加载时间代价（load cost）**：

$$\text{load cost} = \text{dramspeed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right)$$

- **总寄存器占用（Register cost）**：

$$\text{Register cost} = v_1 v_3 + v_2 v_3 + v_1 v_2$$

寄存器分块在不增加任何总算术运算量的前提下，将 $A$ 和 $B$ 的加载流量分别压缩至原来的 $1/v_2$ 与 $1/v_1$；但受限于 CPU 物理寄存器数量上限，$v_1, v_2$ 不能无限增大。

---

## 5. 缓存行感知分块与两级联合优化（Slides 15–17）

### Slide 15 · 缓存行感知分块（Cache Line Aware Tiling）

![Slide 15：L1 缓存感知分块代码、几何示意图与嵌套子过程](/assets/slides/lec10/slide-15.jpg)

由于寄存器容量极小（无法容纳大尺寸分块），必须利用容量更大的片上 **L1 Cache** 来拦截对 DRAM 的重复读取。将 $A$ 沿行方向按块大小 $b_1$ 分条（每条大小为 $b_1 \times n$），将 $B$ 沿行方向（即 $B^T$ 的列方向）按块大小 $b_2$ 分条（每条大小为 $b_2 \times n$）：

```c
dram float A[n/b1][b1][n];
dram float B[n/b2][b2][n];
dram float C[n/b1][n/b2][b1][b2];
for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1][n] = A[i];
  for (int j = 0; j < n/b2; ++j) {
    l1cache b[b2][n] = B[j];

    C[i][j] = dot(a, b.T);
  }
}
```

右侧几何图示表明：外层循环将 $A$ 中高为 $b_1$、宽为 $n$ 的绿色行条带 `a` 与 $B^T$ 中高为 $n$、宽为 $b_2$ 的绿色列条带 `b.T` 载入 L1 缓存，计算 $C$ 中大小为 $b_1 \times b_2$ 的输出子块 `C[i][j]`。幻灯片底部箭头特别指向 `C[i][j] = dot(a, b.T);` 并标注：**`Sub-procedure, can apply register tiling here`（子过程，可在此处继续嵌套应用寄存器分块）**。

### Slide 16 · 缓存分块的代价与约束条件（Cost & Constraints）

![Slide 16：缓存分块的 DRAM->L1 访存代价与容量/整除约束条件](/assets/slides/lec10/slide-16.jpg)

依据 Slide 15 的 L1 缓存分块循环结构，幻灯片右侧总结了 DRAM 至 L1 缓存的数据搬运代价以及必须满足的工程约束（**Constraints**）：

- **A's dram->l1 time cost**：`n^2`（外层循环 $i$ 共执行 $n/b_1$ 次，每次从 DRAM 向 L1 加载 $b_1 \cdot n$ 个元素）：

$$\frac{n}{b_1} \cdot (b_1 n) = n^2$$

- **B's dram->l1 time cost**：`n^3 / b1`（两层循环 $(i, j)$ 共执行 $(n/b_1)(n/b_2)$ 次，每次向 L1 加载 $b_2 \cdot n$ 个元素）：

$$\frac{n}{b_1} \cdot \frac{n}{b_2} \cdot (b_2 n) = \frac{n^3}{b_1}$$

- **约束条件（Constraints）**：
  1. **L1 缓存容量约束**：`b1 * n + b2 * n < l1 cache size`（必须保证两个工作条带能够同时驻留在 L1 缓存中不被驱逐）。
  2. **嵌套寄存器分块整除约束（To still apply register blocking on dot）**：为了能够在内层子过程 `dot(a, b.T)` 上干净地施加寄存器分块，分块尺寸还需满足整除条件：
     - `b1 % v1 == 0`
     - `b2 % v2 == 0`

### Slide 17 · 两级整合：L1 缓存分块 + 寄存器分块（Putting It Together）

![Slide 17：两级分块整合代码与综合加载代价公式](/assets/slides/lec10/slide-17.jpg)

将 L1 缓存分块（块大小 $b_1, b_2$）与寄存器分块（块大小 $v_1, v_2$，此处内层沿 $k$ 维取 $v_3 = 1$ 的外积微内核形态）整合，得到完整的两级分块矩阵乘法架构：

```c
dram float A[n/b1][b1/v1][n][v1];
dram float B[n/b2][b2/v2][n][v2];

for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1/v1][n][v1] = A[i];
  for (int j = 0; j < n/b2; ++j) {
    l1cache b[b2/v2][n][v2] = B[j];
    for (int x = 0; x < b1/v1; ++x)
      for (int y = 0; y < b2/v2; ++y) {
        register float c[v1][v2] = 0;
        for (int k = 0; k < n; ++k) {
          register float ar[v1] = a[x][k][:];
          register float br[v2] = b[y][k][:];
          C += dot(ar, br.T) // 注：原幻灯片写作 C，意为累加至寄存器子块 c 并最终写回 C
        }
      }
  }
}
```

右侧给出的两级联合分块**总加载代价（load cost）**为：

$$\text{load cost} = \text{l1speed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right) + \text{dramspeed} \cdot \left(n^2 + \frac{n^3}{b_1}\right)$$

相比朴素实现的 $2 \cdot \text{dramspeed} \cdot n^3$，两级分块把昂贵的 DRAM 流量从 $2n^3$ 削减为 $n^2 + n^3/b_1$，同时将高频内层加载转移到速度高出约两百倍的 L1 缓存上，并通过寄存器分块进一步削减 $v_1, v_2$ 倍。

---

## 6. 核心洞见：内存加载复用与卷积推广（Slides 18–21）

### Slide 18 · 核心洞见：内存加载复用（Key Insight: Memory Load Reuse）

![Slide 18：核心洞见 — 通过分块实现内存加载数据复用](/assets/slides/lec10/slide-18.jpg)

回看寄存器分块代码，访存代价大幅下降的本质在于**内存加载复用（Memory Load Reuse）**：

```c
dram float A[n/v1][n/v3][v1][v3];
dram float B[n/v2][n/v3][v2][v3];
dram float C[n/v1][n/v2][v1][v2];

for (int i = 0; i < n/v1; ++i) {
  for (int j = 0; j < n/v2; ++j) {
    register float c[v1][v2] = 0;
    for (int k = 0; k < n/v3; ++k) {
      register float a[v1][v3] = A[i][k];
      register float b[v2][v3] = B[j][k];
      c += dot(a, b.T);
    }
    C[i][j] = c;
  }
}
```

右侧定量解释如下：
- `a get reused v2 times`：寄存器块 `a`（大小 $v_1 \times v_3$）每加载一次，在计算 $v_1 \times v_2$ 个输出元素时会被**复用 $v_2$ 次**，因此 `A's dram->register time cost` 降至 `n^3/v2`。
- `b get reused v1 times`：寄存器块 `b`（大小 $v_2 \times v_3$）每加载一次会被**复用 $v_1$ 次**，因此 `B's dram->register time cost` 降至 `n^3/v1`。

### Slide 19 · 通用数据复用模式（Common Reuse Patterns）

![Slide 19：声明式归约表达式与索引独立性决定分块复用的通用规律](/assets/slides/lec10/slide-19.jpg)

以声明式张量归约表达式来审视矩阵乘法：

```c
float A[n][n];
float B[n][n];
float C[n][n];

C[i][j] = sum(A[i][k] * B[j][k], axis=k)
```

幻灯片底部总结了适用于绝大多数张量算子的通用数据复用规律：
- **原文法则**：`Access of A is independent of j, tile the j dimension by v enables reuse of A for v times.`
- **中文释义**：对张量 `A[i][k]` 的访问索引**不依赖于输出维度 `j`**；因此，**沿 `j` 维度按大小 $v$ 进行分块（tiling）**，即可使 `A` 的每次内存加载被复用 $v$ 次。同理，`B[j][k]` 的访问索引不依赖于输出维度 `i`，对 `i` 维度分块即可实现 `B` 的加载复用。

### Slide 20 · 课堂讨论：卷积中的可能复用模式（Discuss: Possible Reuse Pattern in Convolution）

![Slide 20：二维卷积张量归约表达式与潜在数据复用模式讨论](/assets/slides/lec10/slide-20.jpg)

将上述索引独立性与复用分析框架推广到二维卷积（2D Convolution）算子，思考其中蕴含的各类复用模式：

```c
float Input[n][ci][h][w];
float Weight[co][ci][K][K];
float Output[n][co][h][w];

Output[b][co][y][x] =
    sum(Input[b][k][y+ry][x+rx] *
        Weight[co][k][ry][rx], axis=[k, ry, rx])
```

结合各张量的索引依赖关系，可以识别出三类关键复用模式：
1. **输出通道维 `co` 分块复用 `Input`**：`Input[b][k][y+ry][x+rx]` 的访问索引完全不依赖于输出通道维 `co`，因此沿 `co` 维度分块可复用输入特征图 `Input`。
2. **批大小维 `b` 与空间维 `y, x` 分块复用 `Weight`**：`Weight[co][k][ry][rx]` 的索引与 `b, y, x` 均无关，沿这些维度分块可大幅复用卷积核权重 `Weight`。
3. **空间滑动窗口重叠复用（Sliding-window / Halo reuse）**：相邻输出像素 $(y, x)$ 与 $(y, x+1)$ 所访问的 `Input` 坐标 `y+ry, x+rx` 存在大量重叠区域，沿空间维度 $(y, x)$ 分块还可以进一步复用相邻卷积窗口共享的输入像素。

### Slide 21 · 本讲总结与大纲回顾（Outline）

![Slide 21：本讲大纲回顾 — 通用加速技术与矩阵乘法案例总结](/assets/slides/lec10/slide-21.jpg)

结尾大纲回顾页重申了本讲的两大核心主题：
- **通用加速技术（General acceleration techniques）**：SIMD 向量化与内存对齐、行/列主序与 Stride 步长视图权衡、OpenMP 多线程并行。
- **案例研究：矩阵乘法（Case study: matrix multiplication）**：多级存储层次定量分析、寄存器分块、L1 缓存感知分块、两级联合优化以及数据加载复用通用规律，为后续卷积实现、GPU CUDA 并行加速与 Needle C++/CUDA 后端开发奠定了体系结构基础。
