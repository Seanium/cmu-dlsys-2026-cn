本讲为 CMU 10-414/714（2026 年秋季）**Lecture 10：线性代数硬件加速（Hardware Acceleration for Linear Algebra）**，由陈天奇（Tianqi Chen）与 Tim Dettmers 共同授课（本讲主讲：陈天奇，授课日期：9 月 24 日）。本讲从深度学习框架的系统分层切入，系统介绍通用硬件加速技术（SIMD 向量化、数据布局与 Stride 步长视图、OpenMP 多线程并行），并以矩阵乘法（GEMM）为核心案例，建立面向现代 CPU 多级存储层次的定量访存代价模型，逐步推导寄存器分块（Register Tiling）、缓存行感知分块（Cache Line Aware Tiling）以及两级联合分块优化，最后提炼出普适的内存加载复用规律并延伸至卷积算子。

## 1. 课程大纲与机器学习框架系统分层（Slides 1–4）

本讲围绕以下两大主题展开：

1. **通用加速技术（General acceleration techniques）**：向量化（Vectorization）、数据布局与步长（Data layout and strides）、多线程并行化（Parallelization）。
2. **案例研究：矩阵乘法（Case study: matrix multiplication）**：朴素实现、现代 CPU 存储层次结构、体系结构感知代价分析、寄存器分块、缓存分块、两级整合与数据复用规律。

在现代机器学习框架的软件栈中，从上至下可分为四个核心层级：

- **机器学习模型层（ML Models）**：定义输入数据 $x$ 经由神经网络结构映射到预测输出 $h_\theta(x)$ 的高层模型表示。
- **计算图层（Computational graph）**：将模型表达为由张量算子构成的 DAG 计算图，负责自动微分与图级调度优化。
- **张量线性代数库层（Tensor linear algebra libraries）**：执行底层核心数值算子（如 GEMM、卷积、归约等），直接决定实际硬件吞吐率——这正是本讲聚焦的抽象层。
- **异构硬件层（Hardware targets）**：涵盖多核服务器 CPU（如 Intel Xeon）、独立 GPU（如 NVIDIA Titan 系列）、移动端智能手机、嵌入式开发板（如 Raspberry Pi）以及大规模数据中心加速器集群。

![Lecture 10 Slide 4：机器学习框架的四层软件栈架构，自上而下依次为 ML 模型层（输入 x 经神经网络输出 h_θ(x)）、计算图层、张量线性代数库层以及底层异构硬件设备（CPU、GPU、移动端、嵌入式与数据中心集群）](/assets/images/lec10_s04.png)

---

## 2. 通用加速技术（Slides 5–8）

### 2.1 向量化（Vectorization，Slide 5）

现代 CPU 提供单指令多数据（SIMD）向量指令，能够在一条指令周期内对多个连续浮点元素同时执行算术运算。以两个长度为 $256$ 的单精度浮点数组相加为例，使用 4 路浮点向量指令（`float4`，宽度 $4 \times 32 = 128\text{ bit}$），可将 $256$ 次标量循环压缩为 $64$ 次向量迭代：

```c
void vecadd(float* A, float *B, float* C) {
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i * 4);
    float4 b = load_float4(B + i * 4);
    float4 c = add_float4(a, b);
    store_float4(C + i * 4, c);
  }
}
```

- **计算规模**：对两个长度为 $256$ 的数组执行逐元素加法（$64 \times 4 = 256$）。
- **额外硬件约束**：向量加载与存储指令通常要求输入和输出指针（`A`、`B`、`C`）满足 **128 位（16 字节）内存对齐**（aligned to 128 bits），以保证单次对齐向量访存不跨越硬件边界而产生额外惩罚或触发异常。

### 2.2 数据布局与步长格式（Data Layout and Strides，Slides 6–7）

**核心问题**：如何在连续的一维线性内存中存储二维矩阵（及高维张量）？

常见的三种内存索引映射方案如下：

| 布局格式 | 逻辑索引到一维物理内存的映射公式 | 典型特征 |
| :--- | :--- | :--- |
| **行主序（Row major）** | `A[i, j] => Adata[i * A.shape[1] + j]` | 同一行内相邻元素在内存中连续（C/C++、NumPy、PyTorch 默认） |
| **列主序（Column major）** | `A[i, j] => Adata[j * A.shape[0] + i]` | 同一列内相邻元素在内存中连续（Fortran、传统 BLAS 默认） |
| **步长格式（Strides format）** | `A[i, j] => Adata[i * A.strides[0] + j * A.strides[1]]` | 统一泛化行主序、列主序及各类非连续视图 |

**关于步长格式（Strides）的权衡讨论（Slide 7）**：

- **优势：能够以零拷贝（zero-copy）的方式执行多种张量变换与切片操作**：
  - **切片（Slice）**：只需修改起始偏移量（begin offset）与逻辑形状（`shape`），无需复制底层数据缓冲。
  - **转置（Transpose）**：只需交换各维度的步长（swap `strides`），例如将 `(strides[0], strides[1])` 互换为 `(strides[1], strides[0])`。
  - **广播（Broadcast）**：在需要扩展的维度上插入一个值为 `0` 的步长（insert a stride equals `0`），使不同逻辑索引反复读取同一物理地址。
- **劣势：导致内存访问不再连续（not continuous）**：
  - 破坏了 SIMD 向量加载所需的连续地址局部性，**使向量化变得困难**。
  - 许多高性能线性代数算子在执行前可能必须先对张量执行**紧致化重排（compact）**，将数据拷贝整理为连续内存布局后再计算。

### 2.3 多线程并行化（Parallelization，Slide 8）

在单核 SIMD 向量化的基础上，可以通过 OpenMP 编译制导语句将循环迭代分发到多个 CPU 线程上并发执行：

```c
void vecadd(float* A, float *B, float* C) {
  #pragma omp parallel for
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i * 4);
    float4 b = load_float4(B + i * 4);
    float4 c = add_float4(a, b);
    store_float4(C + i * 4, c); // 注：原幻灯片排版简写为 C * 4，实际写回地址为 C + i * 4
  }
}
```

通过在 `for` 循环前添加 `#pragma omp parallel for`，运行时将 $64$ 次向量迭代划分到多个物理线程上同时执行，实现指令级数据并行（SIMD）与线程级并行（TLP）的叠加。

---

## 3. 案例研究：矩阵乘法与 CPU 存储层次（Slides 9–12）

### 3.1 朴素矩阵乘法（Vanilla Matrix Multiplication，Slide 10）

考虑计算 $C = \text{dot}(A, B^T)$，其中 $A, B, C \in \mathbb{R}^{n \times n}$。这里将右矩阵显式按转置形态存储（即代码中读取 `B[j][k]` 而非 `B[k][j]`），其朴素三重循环实现如下：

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
- **时间复杂度**：$O(n^3)$（共执行 $n^3$ 次乘加运算，即 $2n^3$ 次浮点操作）。

### 3.2 现代 CPU 存储层次结构（Memory Hierarchy on Modern CPUs，Slide 11）

现代 CPU 并非平坦的一致性内存机器，而是由容量逐级增大、访问延迟逐级飙升的多级存储层次构成（数据来源：*Latency numbers every programmer should know*）：

| 存储层级（距 CPU 执行线程由近及远） | 典型访问延迟 | 相对延迟倍数（幻灯片基准） |
| :--- | :--- | :--- |
| **CPU Thread → Registers（寄存器）** | 约 $1$ 周期（$< 0.5\text{ ns}$） | 最快执行操作数存储 |
| **L1 Cache（一级缓存）** | $\approx 0.5\text{ ns}$ | 基准（$1\times$） |
| **L2 Cache（二级缓存）** | $\approx 7\text{ ns}$ | 约 L1 缓存的 $14\times$ |
| **DRAM（主存）** | $\approx 200\text{ ns}$ | 约 L2 缓存的 $20\times$，约 L1 缓存的 $200\times$（量级对比） |

由于主存访问延迟比片上 L1 缓存高出两个数量级以上，决定矩阵乘法实际运行速度的往往不是算术单元（ALU/FMA）的计算次数，而是各级存储之间的数据搬运代价。

### 3.3 面向体系结构的定量访存分析（Architecture-Aware Analysis，Slide 12）

为了精确刻画各级存储的数据流与占用开销，我们用显式存储空间修饰符（`dram` 与 `register`）重写朴素矩阵乘法：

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

在不考虑缓存（仅建模 DRAM 与寄存器两级）的基准模型下，各矩阵的访存时间代价与寄存器空间代价如下：

- $A$ 从 `dram -> register` 的读取次数代价：$n^3$
- $B$ 从 `dram -> register` 的读取次数代价：$n^3$
- $A$ 的寄存器空间开销：$1$
- $B$ 的寄存器空间开销：$1$
- $C$ 的寄存器空间开销：$1$
- **总加载时间代价（Load cost）**：
  $$\text{Load cost} = 2 \cdot \text{dramspeed} \cdot n^3$$
- **总寄存器占用（Register cost）**：$3$

（注：$C$ 的写回仅发生在内层 $k$ 循环之外，总计 $n^2$ 次写回，相较于 $O(n^3)$ 的读取开销属于低阶项。）

---

## 4. 寄存器分块矩阵乘法（Register Tiled Matrix Multiplication，Slides 13–14）

为了减少从慢速内存向寄存器的重复加载，可以对矩阵进行**分块（Tiling）**，并将底层数据按分块布局重排。设分块因子分别为 $v_1$（沿 $i$ 维）、$v_2$（沿 $j$ 维）与 $v_3$（沿 $k$ 维），则分块后的内存布局与计算伪代码如下：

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

![Lecture 10 Slide 13：寄存器分块矩阵乘法示意图。左侧为按四维分块布局重排后的循环代码；右侧几何图示表明：从 A 取高为 v1、宽为 v3 的子块，从 B.T 取高为 v3、宽为 v2 的子块，沿 k 维累加更新输出矩阵 C 中大小为 v1 × v2 的寄存器驻留子块](/assets/images/lec10_s13.png)

### 寄存器分块的代价分析（Slide 14）

外层三层循环的总迭代次数为 $\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} = \frac{n^3}{v_1 v_2 v_3}$。在每次内层 $k$ 迭代中，加载 $A$ 子块搬运 $v_1 v_3$ 个元素，加载 $B$ 子块搬运 $v_2 v_3$ 个元素。因此：

- $A$ 从 `dram -> register` 的总读取量：
  $$\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} \cdot (v_1 v_3) = \frac{n^3}{v_2}$$
- $B$ 从 `dram -> register` 的总读取量：
  $$\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} \cdot (v_2 v_3) = \frac{n^3}{v_1}$$
- 各矩阵的寄存器空间占用：
  - $A$ 的寄存器开销：$v_1 \cdot v_3$
  - $B$ 的寄存器开销：$v_2 \cdot v_3$
  - $C$ 的寄存器开销：$v_1 \cdot v_2$
- **总加载时间代价（Load cost）**：
  $$\text{Load cost} = \text{dramspeed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right)$$
- **总寄存器占用（Register cost）**：
  $$\text{Register cost} = v_1 v_3 + v_2 v_3 + v_1 v_2$$

寄存器分块在不增加任何总算术运算量的前提下，将 $A$ 和 $B$ 的加载流量分别压缩至原来的 $1/v_2$ 与 $1/v_1$，但受限于 CPU 物理寄存器数量上限，$v_1, v_2$ 不能无限增大。

---

## 5. 缓存行感知分块与两级联合优化（Slides 15–17）

### 5.1 L1 缓存分块（Cache Line Aware Tiling，Slides 15–16）

由于寄存器容量极小（无法容纳大尺寸分块），必须充分利用容量更大的片上 **L1 Cache** 来拦截对 DRAM 的重复读取。将 $A$ 沿行方向按块大小 $b_1$ 分条（每条大小为 $b_1 \times n$），将 $B$ 沿行方向（即 $B^T$ 的列方向）按块大小 $b_2$ 分条（每条大小为 $b_2 \times n$）：

```c
dram float A[n/b1][b1][n];
dram float B[n/b2][b2][n];
dram float C[n/b1][n/b2][b1][b2];
for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1][n] = A[i];
  for (int j = 0; j < n/b2; ++j) {
    l1cache float b[b2][n] = B[j];
    C[i][j] = dot(a, b.T);
  }
}
```

其中内层计算 `C[i][j] = dot(a, b.T)` 是一个规整的子矩阵乘法子过程（Sub-procedure），可以直接在其内部继续嵌套应用前述的寄存器分块（register tiling）。

![Lecture 10 Slide 15：缓存行感知分块（L1 Cache Tiling）示意图。外层循环每次将 A 中大小为 b1 × n 的行条带与 B.T 中大小为 n × b2 的列条带加载进 L1 缓存，随后调用子过程 dot(a, b.T) 计算 C 中大小为 b1 × b2 的子块，并可在该子过程中继续嵌套寄存器分块](/assets/images/lec10_s15.png)

### 缓存分块的代价与约束条件（Slide 16）

- $A$ 从 `dram -> l1` 的总加载量：外层循环 $i$ 执行 $n/b_1$ 次，每次加载 $b_1 \cdot n$ 个元素，总计：
  $$\frac{n}{b_1} \cdot (b_1 n) = n^2$$
- $B$ 从 `dram -> l1` 的总加载量：两层循环 $(i, j)$ 共执行 $(n/b_1)(n/b_2)$ 次，每次加载 $b_2 \cdot n$ 个元素，总计：
  $$\frac{n}{b_1} \cdot \frac{n}{b_2} \cdot (b_2 n) = \frac{n^3}{b_1}$$
- **容量与整除约束条件（Constraints）**：
  1. **L1 缓存容量约束**：为了使两个工作条带能同时驻留在 L1 缓存中不被驱逐，须满足：
     $$b_1 \cdot n + b_2 \cdot n < \text{L1 cache size}$$
  2. **嵌套寄存器分块整除约束**：为了能够在子过程 `dot(a, b.T)` 上干净地施加寄存器分块，须满足：
     $$b_1 \bmod v_1 = 0, \qquad b_2 \bmod v_2 = 0$$

### 5.2 两级分块整合（Putting It Together，Slide 17）

将 L1 缓存分块（块大小 $b_1, b_2$）与寄存器分块（块大小 $v_1, v_2$，此处取 $v_3 = 1$ 的外积微内核形态）有机组合，得到完整的两级分块矩阵乘法架构：

```c
dram float A[n/b1][b1/v1][n][v1];
dram float B[n/b2][b2/v2][n][v2];
for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1/v1][n][v1] = A[i];
  for (int j = 0; j < n/b2; ++j) {
    l1cache float b[b2/v2][n][v2] = B[j];
    for (int x = 0; x < b1/v1; ++x)
      for (int y = 0; y < b2/v2; ++y) {
        register float c[v1][v2] = 0;
        for (int k = 0; k < n; ++k) {
          register float ar[v1] = a[x][k][:];
          register float br[v2] = b[y][k][:];
          c += dot(ar, br.T); // 注：原幻灯片写作 C += dot(ar, br.T)，意为累加至寄存器子块 c 并最终写回 C
        }
      }
  }
}
```

**两级联合分块的总访存代价**：

$$\text{load cost} = \text{l1speed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right) + \text{dramspeed} \cdot \left(n^2 + \frac{n^3}{b_1}\right)$$

相比朴素实现的 $2 \cdot \text{dramspeed} \cdot n^3$，两级分块把昂贵的 DRAM 流量从 $2n^3$ 削减为 $n^2 + n^3/b_1$，同时将高频内层加载转移到快两百倍的 L1 缓存上并通过寄存器分块进一步削减 $v_1, v_2$ 倍。

---

## 6. 核心洞见：内存加载复用与卷积推广（Slides 18–21）

### 6.1 核心洞见：内存加载复用（Key Insight: Memory Load Reuse，Slide 18）

回顾寄存器分块代码：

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

访存代价下降的本质在于**数据复用（Reuse）**：

- 寄存器块 `a`（大小 $v_1 \times v_3$）每加载一次，在计算 $v_1 \times v_2$ 个输出元素时会被**复用 $v_2$ 次**，因此 $A$ 从 DRAM 到寄存器的总读取量降至 $n^3 / v_2$。
- 寄存器块 `b`（大小 $v_2 \times v_3$）每加载一次，会被**复用 $v_1$ 次**，因此 $B$ 从 DRAM 到寄存器的总读取量降至 $n^3 / v_1$。

### 6.2 通用数据复用模式（Common Reuse Patterns，Slide 19）

以声明式张量归约表达式来审视矩阵乘法：

```c
float A[n][n];
float B[n][n];
float C[n][n];
C[i][j] = sum(A[i][k] * B[j][k], axis=k)
```

从中可以直接提炼出一条适用于绝大多数张量算子的通用规则：

- **索引独立性决定复用维度**：张量 `A[i][k]` 的访问索引**不依赖于输出维度 `j`**；因此，**对 `j` 维度按步长 $v$ 进行分块（tiling）**，即可使 `A` 的每次加载被复用 $v$ 次。
- 同理，`B[j][k]` 的访问索引不依赖于输出维度 `i`，因此对 `i` 维度按步长 $v_1$ 分块，即可使 `B` 的每次加载被复用 $v_1$ 次。

### 6.3 课堂讨论：卷积算子中的潜在复用模式（Slide 20）

将上述复用分析框架推广到二维卷积（2D Convolution）算子：

```c
float Input[n][ci][h][w];
float Weight[co][ci][K][K];
float Output[n][co][h][w];
Output[b][co][y][x] =
    sum(Input[b][k][y+ry][x+rx] *
        Weight[co][k][ry][rx], axis=[k, ry, rx])
```

请结合索引依赖关系分析其中蕴含的多维复用机会：

1. **输出通道维 `co` 分块**：`Input[b][k][y+ry][x+rx]` 的索引与 `co` 无关，沿 `co` 分块可复用输入特征图 `Input`。
2. **批大小维 `b` 与空间维 `y, x` 分块**：`Weight[co][k][ry][rx]` 的索引与 `b, y, x` 均无关，沿这些维度分块可大幅复用卷积核权重 `Weight`。
3. **空间滑动窗口重叠复用（Halo / Sliding-window reuse）**：相邻输出像素 $(y, x)$ 与 $(y, x+1)$ 所访问的 `Input` 坐标 `y+ry, x+rx` 存在高度重叠区域，沿空间维 $(y, x)$ 分块还可以额外复用相邻卷积窗口共享的输入像素。

### 6.4 本讲总结（Slide 21）

本讲从机器学习框架底层的线性代数算子层出发，系统梳理了通用硬件加速原语（SIMD 向量化、Stride 内存布局与多线程并行），并通过矩阵乘法案例建立了面向 CPU 存储层次的分块优化与访存复用分析方法论，为后续卷积实现、GPU CUDA 并行加速与 Needle C++/CUDA 后端开发奠定了体系结构基础。
