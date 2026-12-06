本讲由陈天奇（Tianqi Chen）主讲（CMU 10-414/714 Fall 2026），主题为**GPU 硬件加速（GPU Acceleration）**。承接上一讲 CPU 端缓存与向量化加速思路，本讲系统介绍面向大规模并行计算的 GPU 架构与 SIMT 编程模型、GPU 多级存储层级与线程协作数据加载，并通过**GPU 矩阵乘法（Matrix Multiplication）**的完整案例，从线程级寄存器分块（Register Tiling）、线程块级共享内存分块（Shared Memory Tiling）到访存复用定量分析与协作加载展开，勾勒出高性能 CUDA 算子开发的核心方法论。

---

## 课程导入与大纲（Slides 1–3）

### Slide 01 · 课程标题页

![Slide 01：10-414/714 深度学习系统——GPU 硬件加速](/assets/slides/lec12/slide-01.jpg)

- **课程名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：GPU Acceleration（GPU 硬件加速）
- **学期与授课教师**：Fall 2026；陈天奇（Tianqi Chen，本讲主讲）与 Tim Dettmers，卡内基梅隆大学（Carnegie Mellon University）

### Slide 02 · 课程大纲

![Slide 02：本讲课程大纲](/assets/slides/lec12/slide-02.jpg)

本讲围绕以下两大核心板块展开：

1. **GPU 编程基础（GPU programming）**：GPU 硬件定位、SIMT 执行模型、主机-设备内存管理、跨平台 GPU 编程接口、GPU 存储层级以及基于共享内存的协作加载案例（Window Sum）。
2. **案例研究：GPU 矩阵乘法（Case study: matrix multiplication on GPU）**：线程级寄存器分块、线程块级共享内存分块、访存复用定量分析、协作抓取代码展开以及进阶 GPU 优化技术。

### Slide 03 · 第一部分大纲：GPU 编程

![Slide 03：进入第一部分——GPU 编程](/assets/slides/lec12/slide-03.jpg)

首先进入第一部分：**GPU 编程（GPU programming）**，重点建立对 GPU 硬件微架构差异、SIMT 线程层次以及片上存储模型的直观认识。

---

## 第一部分：GPU 编程基础（Slides 4–13）

### Slide 04 · 什么是 GPU

![Slide 04：什么是 GPU——CPU 与 GPU 芯片架构对比](/assets/slides/lec12/slide-04.jpg)

与面向低延迟单线程执行的 CPU 不同，**GPU（Graphics Processing Unit）本质上是面向高吞吐量设计的大规模并行计算单元（Massive parallel computing units）**。

如幻灯片图示（来源：*CUDA Programming Guide*）：

- **左侧 CPU 架构**：将大量芯片晶体管面积用于少量高性能核心（Core）、复杂的分支预测与乱序执行等控制逻辑（Control）以及大容量的多级缓存（L1 / L2 / L3 Cache），再连接外部 DRAM，旨在最小化单个指令流的执行延迟。
- **右侧 GPU 架构**：将绝大部分片上面积分配给密集排布的轻量级算术逻辑单元阵列（绿色网格），每一行计算单元仅配备精简的控制逻辑（黄色）和极小的片上缓存（紫色），共享 L2 Cache 与外部 DRAM，通过海量线程并发来隐藏访存延迟、提供极高的算术吞吐量。

### Slide 05 · GPU 编程模型：SIMT

![Slide 05：GPU 编程模型——SIMT 与线程层级](/assets/slides/lec12/slide-05.jpg)

GPU 采用 **SIMT（Single Instruction, Multiple Threads，单指令多线程）** 编程模型。左侧示意图展示了其三层逻辑组织：**线程（thread）**、**线程块（thread block）**与**网格（grid）**（由 `block0`、`block1`、`block2`、`block3` 组成）。

右侧核心要点逐条翻译与说明如下：

- **单指令多线程（Single instruction multiple threads, SIMT）**：大量线程由同一份指令流驱动并发执行。
- **所有线程执行相同的代码，但可以走不同的执行路径（All threads executes the same code, but can take different path）**：所有线程运行同一份内核函数（Kernel），但在遇到条件分支（如 `if/else`）时，不同线程可根据自身线程索引或数据条件进入不同分支路径。
- **线程被组织为线程块（Threads are grouped into blocks）**：
  - **同一线程块内的线程拥有共享内存（Thread within the same block have shared memory）**：块内线程可以通过高速片上共享内存交换与复用数据，并执行块内同步。
- **线程块被组织为启动网格（Blocks are grouped into a launch grid）**。
- **一个核函数执行一整个网格（A kernel executes a grid）**。

> **术语说明（NOTE）**：本讲统一采用 **CUDA** 的术语体系（`Grid` / `Thread Block` / `Thread` / `Shared Memory`），但在其他主流 GPU 编程模型（如 **OpenCL**、**SYCL**、**Metal**）中，这些概念通常都存在直接的一一对应关系。

### Slide 06 · 示例一：向量加法（CPU vs CUDA Kernel）

![Slide 06：向量加法示例——CPU 串行实现与 CUDA Kernel 对比](/assets/slides/lec12/slide-06.jpg)

以长度为 `n` 的向量逐元素相加 $C = A + B$ 为例，对比 CPU 串行代码与 GPU CUDA 核函数代码：

```cpp
// CPU 端串行实现
void VecAddCPU(float* A, float *B, float* C, int n) {
  for (int i = 0; i < n; ++i) {
    C[i] = A[i] + B[i];
  }
}

// GPU 端 CUDA Kernel 实现
__global__ void VecAddKernel(float* A, float *B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}
```

- CPU 版本通过显式 `for` 循环遍历索引 `i = 0 .. n-1`。
- GPU 版本使用 `__global__` 声明核函数，将原本的循环迭代空间直接映射为并行线程的全局一维索引 `i = blockDim.x * blockIdx.x + threadIdx.x`，每个线程只需负责计算单个元素 `C[i] = A[i] + B[i]`。
- 条件判断 `if (i < n)` 用于在数组长度 `n` 不是线程块大小整数倍时防止末尾多余线程发生越界访存。

### Slide 07 · 向量加法：线程索引到全局偏移的映射

![Slide 07：向量加法线程块与全局索引映射示意图](/assets/slides/lec12/slide-07.jpg)

本页以具体数值图解 `VecAddKernel` 中的索引计算。假设每个线程块包含 4 个线程，即 `blockDim.x = 4`，则前两个线程块（`blockIdx.x = 0` 和 `blockIdx.x = 1`）中每个线程对应的 `threadIdx.x` 与全局偏移量 $i = \text{blockDim.x} \times \text{blockIdx.x} + \text{threadIdx.x}$ 如下表所示：

| `i`（全局偏移 / global offset） | **0** | **1** | **2** | **3** | **4** | **5** | **6** | **7** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`threadIdx.x`** | 0 | 1 | 2 | 3 | 0 | 1 | 2 | 3 |
| **`blockIdx.x`** | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

（上表对应图中连续划分：前 4 个元素属于 `blockIdx.x = 0`，`threadIdx.x` 从 `0` 到 `3`；后 4 个元素属于 `blockIdx.x = 1`，`threadIdx.x` 同样从 `0` 到 `3`，经公式映射后恰好覆盖连续的全局位置 `0..7`。）

### Slide 08 · 向量加法：主机端调用与设备内存管理

![Slide 08：向量加法主机端启动与设备内存管理](/assets/slides/lec12/slide-08.jpg)

本页展示完整的设备端核函数与主机（Host / CPU）端调度代码：

```cpp
__global__ void VecAddKernel(float* A, float *B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

void VecAddCUDA(float* Acpu, float *Bcpu, float* Ccpu, int n) {
  float *dA, *dB, *dC;
  cudaMalloc(&dA, n * sizeof(float));
  cudaMalloc(&dB, n * sizeof(float));
  cudaMalloc(&dC, n * sizeof(float));
  cudaMemcpy(dA, Acpu, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, Bcpu, n * sizeof(float), cudaMemcpyHostToDevice);

  int threads_per_block = 512;
  int nblocks = (n + threads_per_block - 1) / threads_per_block;
  VecAddKernel<<<nblocks, threads_per_block>>>(dA, dB, dC, n);

  cudaMemcpy(Ccpu, dC, n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
```

主机端流程包括五步：

1. 调用 `cudaMalloc` 在 GPU 显存（Device Memory）上分配缓冲区 `dA`、`dB`、`dC`。
2. 调用 `cudaMemcpy(..., cudaMemcpyHostToDevice)` 将输入数据从 CPU 内存拷贝到 GPU 显存。
3. 设定每块线程数 `threads_per_block = 512`，向上取整计算所需线程块数量 `nblocks = (n + threads_per_block - 1) / threads_per_block`，并通过执行配置语法 `<<<nblocks, threads_per_block>>>` 启动核函数（注：原幻灯片中启动参数笔误写为 `thread_per_block`，此处已修正为与变量名一致的 `threads_per_block`）。
4. 调用 `cudaMemcpy(..., cudaMemcpyDeviceToHost)` 将结果 `dC` 拷回主机内存 `Ccpu`。
5. 调用 `cudaFree` 释放设备显存。

> **工程实践提示（幻灯片底部说明）**：本例仅用于演示主机端核函数启动与设备内存分配流程。**与本示例不同，真实深度学习应用通常会尽可能长时间将数据驻留在 GPU 显存中（keep data in gpu memory as long as possible）**，避免频繁经由 PCIe 总线执行昂贵的 Host-Device 往返拷贝。

### Slide 09 · 其他 GPU 编程模型对照（OpenCL 与 Metal）

![Slide 09：OpenCL 与 Metal 中的向量加法核函数对照](/assets/slides/lec12/slide-09.jpg)

为了印证 Slide 05 中“其他 GPU 编程模型存在直接概念映射”的观点，本页展示了同一向量加法内核在 **OpenCL**（常用于 ARM GPU 等平台）与 **Metal**（Apple 设备 GPU 框架）中的实现：

```c
// OpenCL (常用于 ARM GPU；原幻灯片 get_global_id(0) 行末漏写分号)
__kernel void VecAdd(__global float *a,
                     __global float* b,
                     __global float* c,
                     int n) {
  int gid = get_global_id(0);
  if (gid < n) {
    c[gid] = a[gid] + b[gid];
  }
}
```

```cpp
// Metal (Apple 设备；原幻灯片示例中 c 的缓冲区编号笔误重复写为 [[buffer(1)]]，且 gid 参数后漏写逗号)
kernel void VecAdd(float* a [[buffer(0)]],
                   float* b [[buffer(1)]],
                   float* c [[buffer(1)]],
                   uint gid [[thread_position_in_grid]],
                   int n) {
  if (gid < n) {
    c[gid] = a[gid] + b[gid];
  }
}
```

可以看到，无论是 CUDA 的 `blockDim.x * blockIdx.x + threadIdx.x`、OpenCL 的 `get_global_id(0)`，还是 Metal 的 `[[thread_position_in_grid]]`，核心编程范式完全同构：均通过全局线程标识定位输出元素，在边界检查后执行并行运算。

### Slide 10 · GPU 存储层级结构

![Slide 10：GPU 存储层级结构与 SIMT 线程层级的对应关系](/assets/slides/lec12/slide-10.jpg)

GPU 的三级可编程存储层级与 SIMT 三层线程组织严格对应：

- **全局内存（Global memory）**：位于芯片外（DRAM/HBM），容量最大、延迟最高，对整个 Grid 中的所有线程块（如 `block0` 至 `block3`）及其中所有线程全局可见。
- **共享内存（Shared memory）**：位于芯片内部（On-Chip），延迟极低、带宽极高，作用域限定在单个**线程块（Thread Block）**内部（例如 `block0` 拥有独立的 Shared memory，对 `block3` 不可见），供同一线程块内的线程（`thread0`, `thread1`, ..., `thread8`）共享数据与协作复用。
- **寄存器（Registers）**：速度最快、延迟最低，属于每个**线程（Thread）**私有（如 `thread0` 和 `thread1` 各自拥有独立的 Registers）。

### Slide 11 · 示例二：滑动窗口求和（朴素全局内存实现）

![Slide 11：滑动窗口求和示例——直接从全局内存读取的朴素实现](/assets/slides/lec12/slide-11.jpg)

任务定义：给定一维输入数组 `A`，计算半径为 `RADIUS = 2`（即窗口总长度为 $2 \times \text{RADIUS} + 1 = 5$）的滑动窗口元素和（Compute the sums over a sliding window of radius=2），并将结果写入输出数组 `B`。图中展示了绿色标识的 5 个连续输入元素求和得到橙色标识的 1 个输出元素。

```cpp
#define RADIUS 2

__global__ void WindowSumSimpleKernel(float* A, float *B, int n) {
  int out_idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (out_idx < n) {
    float sum = 0;
    for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
      sum += A[dx + out_idx + RADIUS];
    }
    B[out_idx] = sum;
  }
}
```

在朴素实现中，每个线程独立计算一个输出元素 `B[out_idx]`，并在内层循环中直接向全局内存 `A` 发起 5 次读取。由于相邻输出窗口高度重叠，每个输入元素会被 5 个相邻线程重复从高延迟的 Global Memory 读取 5 次，造成显存带宽浪费。

### Slide 12 · 示例二：基于共享内存的滑动窗口求和

![Slide 12：使用共享内存协作抓取实现滑动窗口求和](/assets/slides/lec12/slide-12.jpg)

为了消除对全局内存的重复读取，假定使用大小为 4 的线程块（`THREADS_PER_BLOCK = 4`），让线程块内的线程**协作将本块所需的全部输入数据一次性加载到共享内存中（Use thread block of size 4 to cooperatively fetch the data to shared memory）**。如示意图所示，4 个输出元素（黄色）共依赖 $4 + 2 \times 2 = 8$ 个连续输入元素（绿色）。

```cpp
__global__ void WindowSumSharedKernel(float* A, float *B, int n) {
  __shared__ float temp[THREADS_PER_BLOCK + 2 * RADIUS];
  int base = blockDim.x * blockIdx.x;
  int out_idx = base + threadIdx.x;

  // 第一步：块内全部线程协作加载主体区域的 THREADS_PER_BLOCK 个元素
  if (base + threadIdx.x < n) {
    temp[threadIdx.x] = A[base + threadIdx.x];
  }
  // 第二步：前 2 * RADIUS 个线程额外加载末尾晕环（Halo）区域的 2 * RADIUS 个元素
  if (threadIdx.x < 2 * RADIUS && base + THREADS_PER_BLOCK + threadIdx.x < n) {
    temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
  }

  // 块内栅栏同步：保证所有线程均已完成对共享内存 temp 的写入
  __syncthreads();

  if (out_idx < n) {
    float sum = 0;
    for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
      sum += temp[threadIdx.x + dx + RADIUS];
    }
    B[out_idx] = sum;
  }
}
```

关键设计点解析：

- **`__shared__` 数组声明**：在共享内存中分配长度为 `THREADS_PER_BLOCK + 2 * RADIUS` 的缓冲区 `temp`。
- **协作加载（Cooperative Fetching）**：每个线程先搬运与自己索引对应的主体元素；由于所需窗口还要向右多延伸 `2 * RADIUS` 个元素，因此再由前 `2 * RADIUS` 个线程顺带将右侧晕环（Halo）元素搬入 `temp` 的末尾。（注：原幻灯片在加载 Halo 时以 `< n` 作为边界演示；若输入数组 `A` 的有效长度为 `n + 2 * RADIUS`，工程实现中应以 `< n + 2 * RADIUS` 作为上界以完整覆盖最后一个线程块的右侧晕环）。
- **`__syncthreads()` 栅栏同步**：强制块内所有线程在此处汇合等待，确保全部写入 `temp` 的操作彻底完成后，任何线程才能开始从 `temp` 读取并计算滑窗求和，从而避免数据竞争（Data Race）。

### Slide 13 · 第一部分核心要点总结

![Slide 13：第一部分核心要点总结](/assets/slides/lec12/slide-13.jpg)

第一部分的两个高层次核心要点（High level takeaways）：

1. **启动线程网格与线程块（Launch thread grid and blocks）**：通过二维/一维线程组织映射大规模并行任务。
2. **向共享内存协作抓取公共数据以提升复用（Cooperatively fetch common to shared memory to increase reuse）**：利用块内共享内存与 `__syncthreads()` 同步，将全局内存的重复访问转化为高速片上存储复用。

---

## 第二部分：案例研究——GPU 矩阵乘法（Slides 14–20）

### Slide 14 · 第二部分大纲：GPU 矩阵乘法案例研究

![Slide 14：进入第二部分——GPU 矩阵乘法案例研究](/assets/slides/lec12/slide-14.jpg)

在回顾完通用 GPU 加速技术后，本讲进入第二部分：**案例研究——GPU 矩阵乘法（Case study: matrix multiplication on GPU）**，将寄存器分块与共享内存分块系统性地应用到深度学习最核心的算子中。

### Slide 15 · 线程级优化：寄存器分块（Register Tiling）

![Slide 15：线程级优化——寄存器分块](/assets/slides/lec12/slide-15.jpg)

为使对矩阵 $A$ 和 $B$ 的切片读取均沿连续内存维度进行，本例统一计算如下形式的 $N \times N$ 方阵乘法：

$$
C = \operatorname{dot}(A^T, B), \quad \text{即 } C[i, j] = \sum_{k=0}^{N-1} A[k, i] \cdot B[k, j]
$$

如果每个线程只计算 $C$ 中的 1 个标量元素，那么每做 1 次乘加就需要读取 2 个操作数，寄存器层面的数据复用率为 1。采用**线程级寄存器分块（Thread-level: register tiling，又称线程粗化）**，让每个线程负责计算输出矩阵 $C$ 中一个 $V \times V$ 的子块（如右侧图示：`A.T` 中高度为 $V$ 的灰条向右沿归约轴移动，`B` 中宽度为 $V$ 的灰条向下沿归约轴移动，两者做外积累加到 `C` 的 $V \times V$ 灰色方阵中）：

```cpp
// Compute C = dot(A.T, B)
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
  int ybase = blockIdx.y * blockDim.y + threadIdx.y;
  int xbase = blockIdx.x * blockDim.x + threadIdx.x;

  float c[V][V] = {0};
  float a[V], b[V];
  for (int k = 0; k < N; ++k) {
    a[:] = A[k, ybase*V : ybase*V + V];
    b[:] = B[k, xbase*V : xbase*V + V];
    for (int y = 0; y < V; ++y) {
      for (int x = 0; x < V; ++x) {
        c[y][x] += a[y] * b[x];
      }
    }
  }
  C[ybase * V : ybase*V + V, xbase*V : xbase*V + V] = c[:];
}
```

- 在每个线程的私有寄存器中分配累加数组 `c[V][V]` 和向量片段 `a[V]`、`b[V]`。
- 在归约维度 `k` 的每一步中，从第 `k` 行分别加载长度为 $V$ 的连续片段到 `a[:]` 与 `b[:]`，随后通过二重循环计算外积并累加到 `c[y][x]`。
- 每读取 $2V$ 个元素即可完成 $V^2$ 次乘加运算，算术强度与数据复用倍数提升了 $V$ 倍。

### Slide 16 · 线程块级优化：共享内存分块（Shared Memory Tiling）

![Slide 16：线程块级优化——共享内存分块](/assets/slides/lec12/slide-16.jpg)

仅使用寄存器分块时，同一线程块内的不同线程仍然会从高延迟的 Global Memory 重复读取相同的行/列数据。进一步引入**块级共享内存分块（Block-level: shared memory tiling）**，构建“Global Memory $\to$ Shared Memory $\to$ Registers”的两级分块体系：

- **分块几何结构（右侧图示）**：每个线程块负责计算输出矩阵 $C$ 的一个 $L \times L$ 子块；块内包含 $(L/V) \times (L/V)$ 个线程，其中每个线程仍然计算一个 $V \times V$ 的小方阵（图中标注 `Each thread compute VxV`）。
- **沿归约维度分块**：外层循环以步长 $S$ 沿归约维 `ko` 切分，每次在共享内存中缓存 `sA[S][L]`（对应 `A.T` 的 $L \times S$ 子块）与 `sB[S][L]`（对应 `B` 的 $S \times L$ 子块）。

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
  __shared__ float sA[S][L], sB[S][L];
  float c[V][V] = {0};
  float a[V], b[V];
  int yblock = blockIdx.y;
  int xblock = blockIdx.x;

  for (int ko = 0; ko < N; ko += S) {
    __syncthreads();
    // needs to be implemented by thread cooperative fetching
    // （注：原幻灯片伪代码以 k 简记外层分块起点 ko）
    sA[:, :] = A[k : k + S, yblock * L : yblock * L + L];
    sB[:, :] = B[k : k + S, xblock * L : xblock * L + L];
    __syncthreads();

    for (int ki = 0; ki < S; ++ki) {
      a[:] = sA[ki, threadIdx.y * V : threadIdx.y * V + V];
      b[:] = sB[ki, threadIdx.x * V : threadIdx.x * V + V];
      for (int y = 0; y < V; ++y) {
        for (int x = 0; x < V; ++x) {
          c[y][x] += a[y] * b[x];
        }
      }
    }
  }

  int ybase = blockIdx.y * blockDim.y + threadIdx.y;
  int xbase = blockIdx.x * blockDim.x + threadIdx.x;
  C[ybase * V : ybase*V + V, xbase*V : xbase*V + V] = c[:];
}
```

需要注意循环体中**两次 `__syncthreads()`** 的不同语义：

1. **写入共享内存之前的 `__syncthreads()`**：防止执行较快的线程在下一轮 `ko` 迭代中提前覆写 `sA`/`sB`，破坏较慢线程在上一轮尚未读取完毕的共享内存数据。
2. **写入共享内存之后的 `__syncthreads()`**：确保线程块内所有线程都已完成对本轮 `sA`/`sB` 瓦片的协作加载，再统一进入内层 `ki` 循环进行读取与外积累加。

### Slide 17 · 访存复用定量分析

![Slide 17：共享内存分块与寄存器分块的访存复用定量分析](/assets/slides/lec12/slide-17.jpg)

针对 Slide 16 中的两级分块矩阵乘法内核（共享内存分块边长 $L$、归约步长 $S$、寄存器分块边长 $V$），统计整个核函数执行期间各级存储之间的数据搬运总量（以浮点元素个数计），幻灯片右栏给出两个核心定量结论：

- `global->shared copy: 2 * N^3 / L`
- `shared->register: 2 * N^3 / V`

详细推导如下：

$$
\text{Global Memory} \longrightarrow \text{Shared Memory 拷贝总量} = \frac{2N^3}{L}
$$

$$
\text{Shared Memory} \longrightarrow \text{Register 读取总量} = \frac{2N^3}{V}
$$

1. **Global $\to$ Shared 搬运量推导**：全矩阵 $C$ 共划分为 $(N/L) \times (N/L)$ 个线程块；每个线程块需要迭代 $N/S$ 轮 `ko` 循环，每轮加载 `sA[S][L]` 和 `sB[S][L]` 共 $2SL$ 个元素。因此总拷贝量为：

$$
\left(\frac{N}{L}\right)^2 \cdot \left(\frac{N}{S}\right) \cdot 2SL = \frac{2N^3}{L}
$$

相较无复用朴素版本的 $2N^3$ 次全局访存，全局显存流量压缩了 **$L$ 倍**（且与 $S$ 无关，不过 $S$ 的选取仍受限于片上共享内存容量与软件流水线需求）。

2. **Shared $\to$ Register 读取量推导**：全网格共有 $(N/V) \times (N/V)$ 个线程；每个线程在总共 $N$ 步归约（$N/S$ 轮外层循环 $\times$ 每轮 $S$ 步内层循环）中，每步从共享内存读取 `a[V]` 和 `b[V]` 共 $2V$ 个元素。因此总读取量为：

$$
\left(\frac{N}{V}\right)^2 \cdot N \cdot 2V = \frac{2N^3}{V}
$$

相较每线程只算一个标量的实现，共享内存读取流量压缩了 **$V$ 倍**。

### Slide 18 · 协作抓取的代码展开（Expand Cooperative Fetching）

![Slide 18：将共享内存切片赋值伪代码展开为线程协作抓取循环](/assets/slides/lec12/slide-18.jpg)

在 Slide 16 和 Slide 17 的核函数中，切片赋值伪代码：

```cpp
sA[:, :] = A[k : k + S, yblock * L : yblock * L + L];
```

在实际 CUDA C++ 代码中需要展开为由块内所有线程共同分担的显式协作加载循环。具体展开方式如下：

```cpp
int nthreads = blockDim.y * blockDim.x;
int tid = threadIdx.y * blockDim.x + threadIdx.x;

for(int j = 0; j < L * S / nthreads; ++j) {
  int y = (j * nthreads + tid) / L;
  int x = (j * nthreads + tid) % L;
  s[y, x] = A[k + y, yblock * L + x];  // 实际对应 sA[y][x] = A[k + y][yblock * L + x]
}
```

展开逻辑解析：

1. 首先计算当前线程块内的总线程数 `nthreads = blockDim.y * blockDim.x`，以及每个线程在块内的一维线性编号 `tid = threadIdx.y * blockDim.x + threadIdx.x`。
2. 需要加载的共享内存块大小为 $S \times L$，每个线程需要负责搬运其中的 `L * S / nthreads` 个元素（假定整除；否则需加边界条件保护）。
3. 在第 `j` 次循环中，一维线性偏移量为 `j * nthreads + tid`，通过整除与取模映射回二维瓦片坐标 `y = (j * nthreads + tid) / L` 与 `x = (j * nthreads + tid) % L`。
4. 由于相邻 `tid` 映射到相邻的列索引 `x`，同一个线程束（Warp）内的线程将访问全局内存 `A` 中地址连续的元素，从而天然实现**合并访存（Coalesced Memory Access）**。对 `sB` 只需将 `yblock` 替换为 `xblock`、源矩阵替换为 `B` 即可。

### Slide 19 · 更多 GPU 进阶优化技术

![Slide 19：更多 GPU 进阶优化技术列表](/assets/slides/lec12/slide-19.jpg)

在完成上述寄存器分块、共享内存分块与协作抓取后，生产级高性能 GPU 算子（如 cuBLAS / CUTLASS / TVM 生成的核函数）还会进一步结合以下关键硬件优化技术（底部提示：**Checkout CUDA Programming guide**，可查阅 *CUDA Programming Guide* 深入学习）：

- **全局内存连续读取（Global memory continuous read）**：确保同一线程束（Warp）内的相邻线程访问连续对齐的全局显存地址，以触发硬件的合并访存事务（Memory Coalescing），最大化显存带宽利用率。
- **共享内存存储体冲突消除（Shared memory bank conflict）**：共享内存按 Bank（通常为 32 个存储体）组织，需通过填充（Padding）或数据重排避免同一 Warp 内多线程同时访问同一 Bank 的不同地址而造成访存串行化。
- **软件流水线（Software pipelining）**：采用双缓冲（Double Buffering）或异步拷贝指令，将下一轮分块的全局内存加载与当前分块的片上计算在时间上重叠，掩盖长访存延迟。
- **线程束级优化（Warp level optimizations）**：引入 Warp 级分块（Warp Tiling）以及 Warp 内寄存器直接交换指令（如 `__shfl_sync`），进一步提升数据复用率并减轻共享内存压力。
- **张量核心（Tensor Core）**：调用 GPU 硬件专用的矩阵乘加计算单元（如 NVIDIA Tensor Core 的 WMMA / MMA 指令），在半精度或混合精度下获得数量级的峰值算力提升。

### Slide 20 · 课程总结与回顾

![Slide 20：课程大纲回顾与总结](/assets/slides/lec12/slide-20.jpg)

最后一页再次回到课程大纲（Outline），总结本讲的两条核心主线：

1. **GPU 编程（GPU programming）**：理解 GPU 以高吞吐为导向的大规模并行微架构、SIMT 执行模型（Grid / Block / Thread）、三级存储层级（Global / Shared / Registers）以及块内协作加载与 `__syncthreads()` 同步机制。
2. **案例研究：GPU 矩阵乘法（Case study: matrix multiplication on GPU）**：掌握寄存器分块（复用倍数 $V$）、共享内存分块（全局流量降低 $L$ 倍）、协作抓取循环展开以及迈向极致性能的进阶优化方向，为后续 NDArray GPU 后端实现与手写 CUDA 算子库打下坚实基础。
