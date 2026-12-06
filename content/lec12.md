本讲由陈天奇（Tianqi Chen）主讲（CMU 10-414/714 Fall 2026，2026 年 10 月 1 日），主题为 **GPU 硬件加速（GPU Acceleration）**。承接上一讲 CPU 端缓存与向量化加速思路，本讲系统介绍面向大规模并行计算的 GPU 架构与 SIMT 编程模型、GPU 多级存储层级与线程协作数据加载，并通过 **GPU 矩阵乘法（Matrix Multiplication）** 的完整案例，从线程级寄存器分块（Register Tiling）、线程块级共享内存分块（Shared Memory Tiling）到访存复用定量分析与协作加载展开，勾勒出高性能 CUDA 算子开发的核心方法论。

## 课程大纲（Slides 1–3）

本讲围绕以下两大核心板块展开：

1. **GPU 编程基础（GPU Programming）**：GPU 硬件定位、SIMT 执行模型、主机-设备内存管理与跨平台编程接口、GPU 存储层级以及共享内存协作加载（Window Sum 案例）。
2. **案例研究：GPU 矩阵乘法（Case Study: Matrix Multiplication on GPU）**：线程级寄存器分块、块级共享内存分块、访存复用分析、协作抓取代码展开以及进阶 GPU 优化技术。

---

## 第一部分：GPU 编程基础

### 什么是 GPU（Slide 4）

与面向低延迟单线程执行的 CPU 不同，**GPU（Graphics Processing Unit）本质上是面向高吞吐量设计的大规模并行计算单元（Massive Parallel Computing Units）**。

![Lecture 12 Slide 4：CPU 与 GPU 芯片架构对比（来源：CUDA Programming Guide）。左侧 CPU 将大量芯片面积用于复杂的控制逻辑（Control）以及多级大容量缓存（L1/L2/L3 Cache），计算核心数量较少；右侧 GPU 将绝大部分晶体管面积分配给海量并行的轻量级算术逻辑单元（绿色网格），每组计算单元仅配备精简的控制单元与小容量片上缓存，并通过 L2 Cache 连接外部 DRAM。](/assets/images/lec12_s04.png)

如图（源自 *CUDA Programming Guide*）所示，CPU 为少量高性能核心配备了庞大的分支预测、乱序执行等控制逻辑（Control）以及大容量 L1/L2/L3 缓存；而 GPU 将绝大多数片上面积投入到密集排布的计算核心阵列中，以海量线程并行来提供极高的算术吞吐量。

---

### GPU 编程模型：SIMT（Slide 5）

GPU 采用 **SIMT（Single Instruction, Multiple Threads，单指令多线程）** 编程模型，其逻辑组织分为三层：**线程（Thread）**、**线程块（Thread Block）** 与 **网格（Grid）**：

```text
Grid（启动网格，由一个 Kernel 执行）
├── block0 (Thread Block) ──► [ thread, thread, thread, ... ]  (块内共享 Shared Memory)
├── block1 (Thread Block) ──► [ thread, thread, thread, ... ]  (块内共享 Shared Memory)
├── block2 (Thread Block) ──► [ thread, thread, thread, ... ]  (块内共享 Shared Memory)
└── block3 (Thread Block) ──► [ thread, thread, thread, ... ]  (块内共享 Shared Memory)
```

SIMT 模型的核心语义如下：

- **单指令多线程（SIMT）**：所有线程执行同一份内核代码（Kernel Code），但在条件分支处不同线程可以走不同的执行路径。
- **线程分组为线程块（Thread Block）**：多个线程组成一个线程块；**同一线程块内的所有线程共享一块共享内存（Shared Memory）**，并可进行块内同步与协作。
- **线程块分组为启动网格（Launch Grid）**：多个线程块组织成一个网格；**一次 Kernel 启动（Launch）执行整个 Grid**。

> **术语说明（Slide 5 NOTE）**：本讲采用 **CUDA** 的术语体系（`Grid` / `Block` / `Thread` / `Shared Memory`），但这些核心概念在其他主流 GPU 编程模型（如 **OpenCL**、**SYCL**、**Metal**）中均存在直接的一一对应关系。

---

### 示例一：向量加法（Vector Add，Slides 6–8）

#### 1. CPU 串行实现 vs CUDA Kernel 实现（Slide 6）

在 CPU 上，两个长度为 `n` 的浮点向量相加通过显式 `for` 循环逐元素完成；而在 CUDA 中，循环迭代空间被直接映射为并行线程的全局索引 `i`：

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

其中 `__global__` 修饰符声明该函数是在 GPU 设备端执行、由 CPU 主机端发起调用的核函数（Kernel）。

#### 2. 线程索引到全局偏移的映射（Slide 7）

假设每个线程块包含 4 个线程，即 `blockDim.x = 4`。对于前两个线程块（`blockIdx.x = 0` 与 `blockIdx.x = 1`），全局偏移量 $i = \text{blockDim.x} \times \text{blockIdx.x} + \text{threadIdx.x}$ 的映射如下表所示：

| `blockIdx.x` | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`threadIdx.x`** | 0 | 1 | 2 | 3 | 0 | 1 | 2 | 3 |
| **`i`（全局偏移）** | **0** | **1** | **2** | **3** | **4** | **5** | **6** | **7** |

边界保护条件 `if (i < n)` 用于处理向量长度 `n` 不是 `blockDim.x` 整数倍时，最后一个线程块中多余线程的越界访存问题。

#### 3. 主机端启动与设备内存管理（Slide 8）

主机（Host / CPU）端负责在 GPU 显存（Device Memory）上分配缓冲区、拷贝输入数据、计算网格配置并启动 Kernel，最后将结果拷回主机并释放显存：

```cpp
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

__global__ void VecAddKernel(float* A, float *B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}
```

> **工程实践提示（Slide 8 注释）**：上述代码仅用于演示主机端核函数启动（`<<<nblocks, threads_per_block>>>`）及设备内存分配/拷贝流程（注：原幻灯片中启动参数笔误写为 `thread_per_block`，此处已修正为与变量声明一致的 `threads_per_block`）。**与本示例不同，真实深度学习应用通常会尽可能长时间将数据驻留在 GPU 显存中**，避免频繁的 Host-Device 往返拷贝开销。

---

### 其他 GPU 编程模型对照（Slide 9）

向量加法内核在 **OpenCL**（常用于 ARM GPU 等异构平台）与 **Metal**（Apple 设备 GPU 框架）中的写法与 CUDA 高度一致：

```c
// OpenCL (常用于 ARM GPU)
__kernel void VecAdd(__global float *a,
                     __global float *b,
                     __global float *c,
                     int n) {
  int gid = get_global_id(0);
  if (gid < n) {
    c[gid] = a[gid] + b[gid];
  }
}
```

```cpp
// Metal (Apple 设备，原幻灯片示例)
kernel void VecAdd(float* a [[buffer(0)]],
                   float* b [[buffer(1)]],
                   float* c [[buffer(1)]],   // 注：原幻灯片笔误，实际应为 [[buffer(2)]] 且带 device 修饰
                   uint gid [[thread_position_in_grid]],
                   int n) {
  if (gid < n) {
    c[gid] = a[gid] + b[gid];
  }
}
```

可见三者在编程范式上完全同构：均通过内建函数或属性获取全局线程 ID（`blockDim.x * blockIdx.x + threadIdx.x` / `get_global_id(0)` / `[[thread_position_in_grid]]`），再对设备缓冲区执行边界检查与并行计算。

---

### GPU 存储层级结构（Slide 10）

GPU 的三级可编程存储层级与 SIMT 线程层级严格对应：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                             Grid（全局网格）                              │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                    Global Memory（全局显存，全网格共享）              │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│          ▲                                           ▲                  │
│          │                                           │                  │
│  ┌───────┴───────────────────────┐           ┌───────┴───────────────┐  │
│  │        block0（线程块 0）       │    ...    │     block3（线程块 3）  │  │
│  │  ┌─────────────────────────┐  │           │  ┌─────────────────┐  │  │
│  │  │  Shared Memory（共享内存） │  │           │  │  Shared Memory  │  │  │
│  │  └─────────────────────────┘  │           │  └─────────────────┘  │  │
│  │     ▲            ▲            │           │          ▲            │  │
│  │  ┌──┴────┐   ┌───┴───┐        │           │      ┌───┴───┐        │  │
│  │  │thread0│   │thread1│  ...   │           │      │thread8│  ...   │  │
│  │  │  Regs │   │  Regs │        │           │      │  Regs │        │  │
│  │  └───────┘   └───────┘        │           │      └───────┘        │  │
│  └───────────────────────────────┘           └───────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Global Memory（全局显存）**：容量最大、延迟最高，对整个 Grid 中的所有线程块及所有线程可见。
- **Shared Memory（共享内存）**：位于芯片内部（On-Chip），延迟极低、带宽极高，作用域限定在单个 **Thread Block** 内部，供块内线程共享数据与协作复用。
- **Registers（寄存器）**：延迟最低、带宽最高，属于每个 **Thread** 私有（Private）。

---

### 示例二：滑动窗口求和（Window Sum，Slides 11–13）

任务定义：给定一维输入数组 `A`，计算半径为 `RADIUS = 2`（即窗口宽度为 $2 \times \text{RADIUS} + 1 = 5$）的滑动窗口元素和，写入输出数组 `B`（长度 `n`）。

#### 1. 朴素实现：直接从全局内存读取（Slide 11）

每个线程负责计算一个输出元素 `B[out_idx]`，在窗口内循环直接读取全局数组 `A`：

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

在朴素实现中，每个输入元素会被相邻的 5 个线程分别从高延迟的 Global Memory 重复读取 5 次，造成了严重的带宽浪费。

#### 2. 共享内存优化：线程块协作抓取（Slide 12）

假设使用大小为 4（一般记为 `THREADS_PER_BLOCK`）的线程块，将当前线程块所需覆盖的全部输入数据——包括主体段 `THREADS_PER_BLOCK` 个元素以及右侧晕环区（Halo）的 `2 * RADIUS` 个元素——**由块内线程协作一次性加载到共享内存 `temp` 中**，同步后再在共享内存内完成滑窗求和：

```cpp
__global__ void WindowSumSharedKernel(float* A, float *B, int n) {
  __shared__ float temp[THREADS_PER_BLOCK + 2 * RADIUS];
  int base = blockDim.x * blockIdx.x;
  int out_idx = base + threadIdx.x;

  // 第一步：块内所有线程协作搬运主体部分数据到共享内存
  if (base + threadIdx.x < n) {
    temp[threadIdx.x] = A[base + threadIdx.x];
  }
  // 第二步：前 2 * RADIUS 个线程额外搬运末尾晕环（Halo）数据
  if (threadIdx.x < 2 * RADIUS && base + THREADS_PER_BLOCK + threadIdx.x < n) {
    temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
  }

  // 块内栅栏同步：确保所有线程完成共享内存写入后，才开始读取计算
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

> **边界提示**：原幻灯片在加载 Halo 元素时以 `< n` 作为上界演示（若 `A` 的有效长度为 `n + 2 * RADIUS`，严格实现中应使用 `< n + 2 * RADIUS` 以确保最后一个 Block 末尾的 `2 * RADIUS` 个晕环元素被完整载入）。

#### 3. 第一部分核心要点总结（Slide 13）

- 通过启动线程网格（Grid）与线程块（Block）将计算大规模并行化。
- 利用同一线程块内线程**协作抓取（Cooperatively Fetch）**共享数据到 **Shared Memory**，显著提升数据复用率并降低全局显存访问压力。

---

## 第二部分：案例研究——GPU 矩阵乘法（Slides 14–20）

本部分以深度学习最核心的计算原语——矩阵乘法为例，逐步叠加寄存器分块与共享内存分块优化。为便于连续内存访问，本讲统一考虑计算如下形式的方阵乘法（维度均为 $N \times N$）：

$$
C = \operatorname{dot}(A^T, B), \quad \text{即 } C[i, j] = \sum_{k=0}^{N-1} A[k, i] \cdot B[k, j]
$$

---

### 线程级优化：寄存器分块（Register Tiling，Slide 15）

如果每个线程只计算输出矩阵 $C$ 中的 1 个标量元素，每做一次乘加（2 FLOPs）就需要读取 2 个操作数，数据复用极低。采用 **线程级寄存器分块（Register Tiling，又称线程粗化 / Thread Coarsening）**，令每个线程负责计算 $C$ 中一个 $V \times V$ 的局部子块：

- 在寄存器中声明累加子块 `float c[V][V] = {0}` 以及长度为 $V$ 的操作数向量 `float a[V], b[V]`。
- 对归约维度 $k \in [0, N)$ 迭代：每次分别从 $A$ 的第 $k$ 行和 $B$ 的第 $k$ 行各加载连续的 $V$ 个元素到寄存器 `a[:]`、`b[:]`，随后通过 $V \times V$ 的**外积（Outer Product）**更新 `c[y][x]`。
- 循环结束后，将寄存器中的 $V \times V$ 结果写回全局内存 `C`。

```cpp
// Compute C = dot(A.T, B)
// A, B, C 尺寸均为 N x N；每个线程计算 C 的一个 V x V 子块
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
  int ybase = blockIdx.y * blockDim.y + threadIdx.y;
  int xbase = blockIdx.x * blockDim.x + threadIdx.x;

  float c[V][V] = {0};
  float a[V], b[V];
  for (int k = 0; k < N; ++k) {
    a[:] = A[k, ybase * V : ybase * V + V];
    b[:] = B[k, xbase * V : xbase * V + V];
    for (int y = 0; y < V; ++y) {
      for (int x = 0; x < V; ++x) {
        c[y][x] += a[y] * b[x];
      }
    }
  }
  C[ybase * V : ybase * V + V, xbase * V : xbase * V + V] = c[:];
}
```

每读取 $2V$ 个元素，线程即可在寄存器内完成 $V^2$ 次乘加运算，寄存器层面的访存复用倍数达到 $V$。

---

### 线程块级优化：共享内存分块（Shared Memory Tiling，Slide 16）

仅靠寄存器分块时，同一个线程块内同行/同列的线程仍会重复从 Global Memory 读取相同的 $A$ 和 $B$ 数据。进一步引入 **块级共享内存分块（Shared Memory Tiling）**：

- 每个线程块负责计算 $C$ 的一个 $L \times L$ 子块，块内线程按二维网格排列，每个线程仍计算 $V \times V$ 子块（因此每个线程块沿 $y$ 和 $x$ 维度各有 $L/V$ 个线程）。
- 沿归约维度 $K$ 以步长 $S$ 进行外层分块（`ko = 0, S, 2S, ...`）。
- 在共享内存中开辟两个缓存块 `__shared__ float sA[S][L], sB[S][L]`。
- 在每次外层迭代中，线程块协作将 $A[k_o : k_o + S,\; \text{yblock}\cdot L : \text{yblock}\cdot L + L]$ 与 $B[k_o : k_o + S,\; \text{xblock}\cdot L : \text{xblock}\cdot L + L]$ 加载到 `sA` 和 `sB`；随后内层循环遍历 `ki = 0 .. S-1`，直接从高速共享内存中读取向量 `a[:]`、`b[:]` 到寄存器完成外积累加。

```cpp
// 每个线程块计算 C 的 L x L 子块；块内每个线程计算 V x V 子块
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
  __shared__ float sA[S][L], sB[S][L];
  float c[V][V] = {0};
  float a[V], b[V];
  int yblock = blockIdx.y;
  int xblock = blockIdx.x;

  for (int ko = 0; ko < N; ko += S) {
    __syncthreads();
    // 需要通过块内线程协作抓取（cooperative fetching）具体实现
    // （注：原幻灯片伪代码以 k 简记外层分块起点 ko）
    sA[:, :] = A[ko : ko + S, yblock * L : yblock * L + L];
    sB[:, :] = B[ko : ko + S, xblock * L : xblock * L + L];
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
  C[ybase * V : ybase * V + V, xbase * V : xbase * V + V] = c[:];
}
```

注意循环中出现了**两次 `__syncthreads()`**：

1. 协作写入 `sA`/`sB` **之前**的同步：确保所有线程已经用完上一轮 `ko` 迭代的数据，防止快线程覆盖慢线程尚未读完的共享内存。
2. 协作写入 `sA`/`sB` **之后**的同步：确保本轮 `sA`/`sB` 的所有元素都已写入完成，再允许各线程进入 `ki` 内层循环读取计算。

---

### 访存复用定量分析（Slide 17）

对上述两级分块（Shared Memory 分块边长 $L$ + Register 分块边长 $V$）的 GPU 矩阵乘法内核进行总数据搬运量（以浮点元素个数计）统计，可得两个核心结论：

$$
\text{Global Memory} \longrightarrow \text{Shared Memory 拷贝总量} = \frac{2N^3}{L}
$$

$$
\text{Shared Memory} \longrightarrow \text{Register 读取总量} = \frac{2N^3}{V}
$$

- **Global $\to$ Shared**：共有 $(N/L) \times (N/L)$ 个线程块；每个线程块在 $N/S$ 次外层迭代中，每次加载 `sA[S][L]` 和 `sB[S][L]` 共 $2SL$ 个元素，总搬运量为 $(N/L)^2 \cdot (N/S) \cdot 2SL = 2N^3 / L$。相较朴素实现的 $2N^3$，全局显存流量压缩了 **$L$ 倍**。
- **Shared $\to$ Register**：共有 $(N/V) \times (N/V)$ 个线程；每个线程在 $N$ 步归约中每步读取 `a[V]` 和 `b[V]` 共 $2V$ 个元素，总读取量为 $(N/V)^2 \cdot N \cdot 2V = 2N^3 / V$。相较单标量线程实现，共享内存读取流量压缩了 **$V$ 倍**。

---

### 协作抓取的代码展开（Expand Cooperative Fetching，Slide 18）

前述伪代码中的切片赋值 `sA[:, :] = A[ko : ko + S, yblock * L : yblock * L + L]` 需要展开为由块内所有线程共同分担的显式 CUDA 代码。

![Lecture 12 Slide 18：将共享内存分块赋值伪代码展开为线程协作抓取循环。先计算线程块内的总线程数 nthreads 和一维线性线程编号 tid，再通过跨步循环将 S×L 个二维坐标均匀分配给块内所有线程执行搬运。](/assets/images/lec12_s18.png)

具体展开方式如下：先计算线程块内的总线程数 `nthreads` 以及当前线程在块内的线性编号 `tid`，然后通过循环以步长 `nthreads` 遍历整个 $S \times L$ 瓦片（Tile），并将一维偏移量重新映射回二维坐标 `(y, x)`：

```cpp
// 伪代码目标：
// sA[:, :] = A[k : k + S, yblock * L : yblock * L + L];

// 展开为显式线程协作抓取代码：
int nthreads = blockDim.y * blockDim.x;
int tid = threadIdx.y * blockDim.x + threadIdx.x;
for (int j = 0; j < L * S / nthreads; ++j) {
  int y = (j * nthreads + tid) / L;
  int x = (j * nthreads + tid) % L;
  sA[y][x] = A[k + y][yblock * L + x];  // 原幻灯片写作 s[y, x] = A[k + y, yblock * L + x]
}
```

对于 `sB` 同理，只需将 `yblock` 替换为 `xblock`、源数组替换为 `B` 即可。当相邻线性线程编号 `tid` 映射到相邻列索引 `x` 时，同一线程束（Warp）内的线程将访问全局内存中地址连续的元素，从而天然满足高效连续读取。

---

### 更多 GPU 进阶优化技术与总结（Slides 19–20）

在完成基本的两级分块与协作抓取之后，生产级高性能 GPU 算子（如 cuBLAS / CUTLASS / TVM 生成的内核）还会进一步引入以下关键硬件优化技术（详见 *CUDA Programming Guide*）：

1. **全局内存连续读取（Global Memory Continuous Read / Coalescing）**：确保同一线程束（Warp）内的线程访问连续对齐的全局显存地址段，合并为最少的显存事务。
2. **共享内存存储体冲突消除（Shared Memory Bank Conflict）**：避免同一 Warp 内多个线程同时访问同一 Shared Memory Bank 的不同地址导致访问串行化。
3. **软件流水线（Software Pipelining）**：通过双缓冲（Double Buffering）等技术，将下一轮分块的全局内存加载与当前分块的寄存器计算在时间上重叠，隐藏长访存延迟。
4. **线程束级优化（Warp-Level Optimizations）**：利用 Warp 级别的分块（Warp Tiling）与寄存器间直接通信原语（Warp Shuffle）进一步提升数据复用并减少共享内存争用。
5. **张量核心（Tensor Core）**：调用硬件专用矩阵乘加单元（如 NVIDIA Tensor Core 的 WMMA/MMA 指令），在低精度/混合精度下实现数量级的算力跃升。

最后，Slide 20 回顾了本讲的两大主线——**GPU 编程基础（SIMT 与存储层级）**与 **GPU 矩阵乘法分层优化案例**，为后续 Lecture 13（NDArray 后端现场实现）与 HW3（手写 CUDA 高性能算子库）奠定完整的架构与实现基础。
