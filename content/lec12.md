本讲为卡内基梅隆大学（Carnegie Mellon University）CMU 10-414/714 *Deep Learning Systems: Algorithms and Implementation*（2026 年秋季）第 12 讲，由陈天奇（Tianqi Chen）主讲，主题为 **GPU 加速**（GPU Acceleration）。内容分为两部分：首先剖析面向高吞吐量的大规模并行 GPU 硬件微架构、SIMT 执行模型、主机-设备内存管理、跨平台编程接口与三级存储层级，并通过向量加法与滑动窗口求和演示块内共享内存协作抓取；随后以 **GPU 矩阵乘法** 为完整案例，逐步构建线程级寄存器分块与线程块级共享内存分块，定量推导各级访存复用倍数，给出协作抓取的循环展开实现，并梳理迈向生产级算子的进阶优化技术。

---

## 课程导入与大纲

### Slide 01 · 课程封面：GPU 加速

![Slide 01：10-414/714 深度学习系统——GPU 加速](/assets/slides/lec12/slide-01.jpg)

- **课程名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：GPU Acceleration（GPU 加速）
- **学期**：Fall 2026（2026 年秋季）
- **授课教师**：Tianqi Chen (this time) and Tim Dettmers（陈天奇，本讲主讲；与 Tim Dettmers 联合授课）
- **授课机构**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 课程大纲

![Slide 02：课程大纲](/assets/slides/lec12/slide-02.jpg)

本讲大纲（Outline）包含两大主题：

1. **GPU 编程**（GPU programming）
2. **案例研究：GPU 上的矩阵乘法**（Case study: matrix multiplication on GPU）

### Slide 03 · 第一部分导览：GPU 编程

![Slide 03：第一部分导览——GPU 编程](/assets/slides/lec12/slide-03.jpg)

大纲当前高亮第一部分：

- **GPU 编程**（GPU programming）
- ~~案例研究：GPU 上的矩阵乘法~~（Case study: matrix multiplication on GPU，待展开）

---

## 第一部分：GPU 编程基础

### Slide 04 · 什么是 GPU

![Slide 04：什么是 GPU——CPU 与 GPU 微架构对比](/assets/slides/lec12/slide-04.jpg)

与面向低延迟单线程执行的 CPU 不同，GPU 的本质是**大规模并行计算单元**（Massive parallel computing units）。

**架构对比图示解析**（来源：*CUDA Programming Guide*）：

- **左侧 CPU**：芯片上部署少量高复杂度计算核心（图中为 $2 \times 2$ 排布的 4 个大型绿色 `Core`），每个核心右侧配备占比较大的黄色控制逻辑（`Control`，用于分支预测、乱序调度等），下方配备紫色一级缓存（`L1 Cache`）；两列核心下方分别连接两个蓝色二级缓存（`L2 Cache`），再往下是全宽共享的三级缓存（`L3 Cache`）与橙色主存（`DRAM`）。CPU 将大量晶体管投入控制逻辑与多级大容量缓存，以尽可能压低单个指令流的执行延迟。
- **右侧 GPU**：将绝大部分硅片面积分配给高密度排布的轻量级绿色算术逻辑单元阵列；阵列左侧每一组计算行仅配备极精简的黄色控制逻辑与紫色片上缓存，底部共享一块蓝色 `L2 Cache` 与橙色 `DRAM`。GPU 通过极高的算术单元密度与海量线程并发隐藏访存延迟，换取远超 CPU 的并行吞吐量。

> **图示来源**：`Source: CUDA Programming guide`（来源：CUDA 编程指南）。

### Slide 05 · GPU 编程模式：SIMT

![Slide 05：GPU 编程模式——SIMT 与三层线程组织](/assets/slides/lec12/slide-05.jpg)

**左侧三层线程结构示意图**：

- **线程**（`thread`）：单条向下箭头，表示一个独立的标量执行流。
- **线程块**（`thread block`）：浅绿色矩形内含 8 条平行向下的线程箭头，表示归属同一协作组的若干线程。
- **网格**（`grid`）：外框内按 $2 \times 2$ 排布的 4 个线程块（`block0`、`block1`、`block2`、`block3`），构成单次核函数启动的全部执行单元。

**右侧核心要点**：

- **单指令多线程**（Single instruction multiple threads, SIMT）。
- **所有线程执行相同的代码，但可以走不同的路径**（All threads executes the same code, but can take different path）：所有线程运行同一份核函数代码，在遇到条件分支时可依据各自的索引或数据走不同执行路径。
- **线程被分组为线程块**（Threads are grouped into blocks）：
  - **同一线程块内的线程拥有共享内存**（Thread within the same block have shared memory），可借此高速交换与复用片上数据。
- **线程块被分组为启动网格**（Blocks are grouped into a launch grid）。
- **一个核函数执行整个网格**（A kernel executes a grid）。

> **术语说明（NOTE）**：本讲统一使用 CUDA 的术语体系，但这些概念在其他 GPU 编程模型（如 OpenCL、SYCL、Metal）中通常都存在直接的一一对应关系。

### Slide 06 · 示例：向量加法（CPU 与 CUDA 内核对比）

![Slide 06：向量加法示例——CPU 串行版本与 CUDA 核函数对比](/assets/slides/lec12/slide-06.jpg)

以长度为 `n` 的一维向量加法 $C[i] = A[i] + B[i]$ 为例，对比 CPU 串行实现与 CUDA 并行核函数：

```cpp
void VecAddCPU(float* A, float *B, float* C, int n) {
  for (int i = 0; i < n; ++i) {
    C[i] = A[i] + B[i];
  }
}

__global__ void VecAddKernel(float* A, float *B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}
```

- **CPU 实现** `VecAddCPU`：通过显式 `for` 循环逐一遍历 `i = 0, ..., n - 1`。
- **CUDA 内核** `VecAddKernel`：使用 `__global__` 声明设备端核函数，将循环空间直接映射到全局一维线程索引 `i = blockDim.x * blockIdx.x + threadIdx.x`，每个线程负责计算单个元素。
- **边界保护** `if (i < n)`：当向量长度 `n` 不能被线程块大小整除时，末尾线程块会产生超出 `n` 的多余线程，必须通过该条件防止越界读写。

### Slide 07 · 向量加法：线程索引与全局偏移映射

![Slide 07：向量加法线程块索引、块内索引与全局偏移映射](/assets/slides/lec12/slide-07.jpg)

本页以具体数值图解 `VecAddKernel` 的线程索引映射。假设每个线程块包含 4 个线程，即 `blockDim.x = 4`（`Suppose each block includes 4 threads: blockDim.x = 4`），则前两个线程块（`blockIdx.x = 0` 与 `blockIdx.x = 1`）对应的全局偏移量 $i = \text{blockDim.x} \times \text{blockIdx.x} + \text{threadIdx.x}$ 如下表所示：

| 索引项 | 元素 0 | 元素 1 | 元素 2 | 元素 3 | 元素 4 | 元素 5 | 元素 6 | 元素 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `i (global offset)` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| `threadIdx.x` | 0 | 1 | 2 | 3 | 0 | 1 | 2 | 3 |
| `blockIdx.x` | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

（图示中 `blockIdx.x` 的 `0` 跨越前 4 格、`1` 跨越后 4 格；块内 `threadIdx.x` 在每个块中均从 `0` 递增到 `3`，相加后无缝覆盖全局索引 `0..7`。）

幻灯片下方再次列出对应核函数代码：

```cpp
__global__ void VecAddKernel(float* A, float *B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}
```

### Slide 08 · 向量加法：主机端启动与设备显存管理

![Slide 08：向量加法主机端代码——显存分配、拷贝、内核启动与释放](/assets/slides/lec12/slide-08.jpg)

本页展示设备端核函数与主机（Host / CPU）端调用函数的完整代码：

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
  VecAddKernel<<<nblocks, thread_per_block>>>(dA, dB, dC, n);
  cudaMemcpy(Ccpu, dC, n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
```

主机端调用包含五个标准步骤：

1. **分配设备显存**：调用 `cudaMalloc` 为 `dA`、`dB`、`dC` 分配 `n * sizeof(float)` 字节的 GPU 全局显存。
2. **主机到设备拷贝**：调用 `cudaMemcpy(..., cudaMemcpyHostToDevice)` 将 `Acpu`、`Bcpu` 从主机内存传输至 GPU 显存。
3. **计算网格配置并启动内核**：设定每块线程数 `threads_per_block = 512`，按向上取整公式 $\lceil n / 512 \rceil$ 计算线程块数量 `nblocks = (n + threads_per_block - 1) / threads_per_block`，再通过三尖括号语法启动内核（注：原幻灯片该行将变量名笔误写为 `thread_per_block`，实际编译时应与前文一致写为 `threads_per_block`）。
4. **设备到主机拷回结果**：调用 `cudaMemcpy(..., cudaMemcpyDeviceToHost)` 将计算结果 `dC` 拷贝回 `Ccpu`。
5. **释放设备显存**：调用 `cudaFree` 回收 `dA`、`dB`、`dC`。

> **幻灯片底部说明**：本示例仅用于演示主机端核函数启动与设备显存分配流程。与该教学示例不同，真实应用程序通常会**尽可能长时间将数据保留在 GPU 显存中**（keep data in gpu memory as long as possible），以避免反复经由主机-设备总线（如 PCIe）搬运数据造成严重带宽瓶颈。

### Slide 09 · 其他 GPU 编程模型示例（OpenCL 与 Metal）

![Slide 09：OpenCL 与 Metal 中的向量加法核函数对照](/assets/slides/lec12/slide-09.jpg)

本页以相同的向量加法为例，展示 **OpenCL**（常用于 ARM GPU）与 **Metal**（用于 Apple 设备）的核函数写法，印证 Slide 05 中不同 GPU 编程模型之间的概念直接映射：

**OpenCL**（常用于 ARM GPU）：

```c
__kernel void VecAdd(__global float *a,
                     __global float* b,
                     __global float* c,
                     int n) {
  int gid = get_global_id(0)
  if (gid < n) {
    c[gid] = a[gid] + b[gid];
  }
}
```

**Metal**（Apple 设备）：

```cpp
kernel void VecAdd(float* a [[buffer(0)]],
                   float* b [[buffer(1)]],
                   float* c [[buffer(1)]],
                   uint gid [[thread_position_in_grid]]
                   int n) {
  if (gid < n) {
    c[gid] = a[gid] + b[gid];
  }
}
```

> **代码细节勘误**：上述两段代码忠实保留了原幻灯片的教学伪代码写法。在实际编译时，OpenCL 中 `get_global_id(0)` 末尾需补充分号 `;`；Metal 中输出缓冲区 `c` 应绑定至 `[[buffer(2)]]`（原幻灯片重复写为 `[[buffer(1)]]`），`[[thread_position_in_grid]]` 后需补充逗号 `,`，且实际 Metal Shading Language 要求为指针参数添加地址空间修饰符（如 `device float*`）并通过常量缓冲区传递标量 `n`。

三种模型的核心语义对应如下：

| 抽象概念 | CUDA | OpenCL | Metal |
| :--- | :--- | :--- | :--- |
| 核函数限定符 | `__global__` | `__kernel` | `kernel` |
| 全局内存指针 | 默认设备指针 | `__global float*` | `device float*`（配合 `[[buffer(k)]]`） |
| 全局一维线程索引 | `blockDim.x * blockIdx.x + threadIdx.x` | `get_global_id(0)` | `[[thread_position_in_grid]]` |

### Slide 10 · GPU 存储层级

![Slide 10：GPU 存储层级结构及其与 SIMT 线程层级的对应关系](/assets/slides/lec12/slide-10.jpg)

本页将左侧的 SIMT 三层执行抽象（`thread`、`thread block`、`grid`）与右侧的 GPU 三级可编程存储层级建立严格一一对应：

- **寄存器**（`Registers`，线程私有）：位于最上层每个线程方框内部（图中 `block0` 内绘出 `thread0` 与 `thread1` 各自独立的 `Registers` 蓝框，省略号后标出 `thread8` 示意同块其余线程）。寄存器访问延迟最低、吞吐最高，仅对所属单个线程可见。
- **共享内存**（`Shared memory`，线程块共享）：位于单个线程块（如 `block0`）底部、横跨块内所有线程的片上高速存储，可供同块线程共享数据与协作复用，但不同线程块（如 `block0` 与 `block3`）之间的共享内存相互隔离。
- **全局内存**（`Global memory`，网格全局共享）：位于最底层、横跨 `block0` 至 `block3` 全部线程块的片外大容量显存（DRAM/HBM），容量最大但访问延迟最高、带宽远低于片上存储。

### Slide 11 · 示例：滑动窗口求和（朴素实现）

![Slide 11：滑动窗口求和任务示意与朴素全局内存实现](/assets/slides/lec12/slide-11.jpg)

**任务定义**：计算半径为 `radius=2` 的滑动窗口求和（`Compute the sums over a sliding window of radius=2`），即窗口总宽度为 $2 \times \text{RADIUS} + 1 = 5$。

**图示解析**：

- 上方 `input` 数组共有 12 格（总长度 $n + 2 \cdot \text{RADIUS}$，图中 $n = 8$），其中索引 `2..6` 连续 5 格高亮为绿色。
- 下方 `output` 数组共有 8 格（与 `input` 的中心区间 `2..9` 对齐），其中索引 `2` 的单格高亮为橙色，表示 `B[2]` 等于上方 5 个绿色输入元素 `A[2..6]` 的总和。

**朴素 CUDA 内核代码**：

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

在该朴素实现中，每个线程负责计算 1 个输出元素 `B[out_idx]`，每次迭代都直接从高延迟的全局内存 `A` 读取数据。由于相邻输出的滑窗高度重叠，内部每个输入元素会被相邻的 5 个线程重复从全局内存读取 5 次，严重浪费显存带宽。

### Slide 12 · 示例：基于共享内存的滑动窗口求和

![Slide 12：利用共享内存与线程块协作抓取优化滑动窗口求和](/assets/slides/lec12/slide-12.jpg)

**优化思路**：使用大小为 4 的线程块协作将数据抓取到共享内存中（`Use thread block of size 4 to cooperatively fetch the data to shared memory`）。

**图示解析**：

- 下方 `output` 数组中前 4 格高亮为浅黄色，代表一个包含 4 个线程的线程块（`THREADS_PER_BLOCK = 4`）所负责的输出区间。
- 计算这 4 个输出元素共同依赖的输入范围为上方 `input` 中前 8 格（高亮为绿色），即长度为 $\text{THREADS\_PER\_BLOCK} + 2 \cdot \text{RADIUS} = 4 + 4 = 8$。线程块将这 8 个元素一次性协作搬运至片上共享内存 `temp`，之后所有滑窗累加都只访问高速共享内存。

**共享内存优化内核代码**（原幻灯片以红色突出 `__shared__` 与 `__syncthreads();`）：

```cpp
__global__ void WindowSumSharedKernel(float* A, float *B, int n) {
  __shared__ float temp[THREADS_PER_BLOCK + 2 * RADIUS];
  int base = blockDim.x * blockIdx.x;
  int out_idx = base + threadIdx.x;
  if (base + threadIdx.x < n) {
    temp[threadIdx.x] = A[base + threadIdx.x];
  }
  if (threadIdx.x < 2 * RADIUS && base + THREADS_PER_BLOCK + threadIdx.x < n) {
    temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
  }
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

核心机制拆解：

1. **片上缓冲分配**：通过 `__shared__` 声明块内共享数组 `temp[THREADS_PER_BLOCK + 2 * RADIUS]`。
2. **两阶段协作加载**：首先，块内所有线程各自加载主体部分的 1 个元素 `A[base + threadIdx.x]`；随后，块内前 `2 * RADIUS` 个线程负责额外加载右侧晕环（halo）区域的 `2 * RADIUS` 个元素至 `temp` 尾部。
3. **块内同步栅栏** `__syncthreads()`：强制块内所有线程在此同步，保证全部共享内存写入彻底完成后，才允许任何线程读取 `temp` 计算局部和，从而避免数据竞争。

> **边界工程备注**：原幻灯片为简化讲解统一以 `< n` 做边界检查；鉴于输入数组 `A` 的有效长度为 `n + 2 * RADIUS`，实际生产代码中两次加载条件的上界应设为 `< n + 2 * RADIUS`（否则最后一个线程块的右侧晕环元素将被跳过），且当 `THREADS_PER_BLOCK < 2 * RADIUS` 时需将第二次条件判断改为循环。

### Slide 13 · 核心要点总结

![Slide 13：GPU 编程基础核心要点总结](/assets/slides/lec12/slide-13.jpg)

前半讲的两条高层次核心结论（High level takeaways）：

1. **启动线程网格与线程块**（Launch thread grid and blocks）：利用 SIMT 网格与线程块组织海量并行计算。
2. **向共享内存协作抓取公共数据以提升复用**（Cooperatively fetch common to shared memory to increase reuse）：将多个线程共同访问的全局内存数据先协作载入片上共享内存，大幅削减高延迟的全局显存访存次数。

---

## 第二部分：案例研究——GPU 矩阵乘法

### Slide 14 · 第二部分导览：GPU 矩阵乘法案例研究

![Slide 14：第二部分导览——GPU 矩阵乘法案例研究](/assets/slides/lec12/slide-14.jpg)

大纲切换至第二部分：

- ~~通用加速技术~~（General acceleration techniques，已完成；对应前半讲的通用并行与片上复用基础）
- **案例研究：GPU 上的矩阵乘法**（Case study: matrix multiplication on GPU）

### Slide 15 · 线程级优化：寄存器分块

![Slide 15：线程级寄存器分块示意图与核函数伪代码](/assets/slides/lec12/slide-15.jpg)

本案例统一计算如下 $N \times N$ 矩阵乘法（`Compute C = dot(A.T, B)`）：

$$
C = A^T B, \qquad C[i, j] = \sum_{k=0}^{N-1} A[k, i] \cdot B[k, j]
$$

之所以采用 $A^T$，是为了让内核在给定归约索引 `k` 时，对 `A` 和 `B` 的读取切片都落在行主序存储的连续维度上。

**右侧矩阵分块图示解析**：

- `A.T`（尺寸 $N \times N$）：高度为 $V$ 的水平虚线带中，一个高为 $V$、宽为 1 的灰色条块沿箭头方向向右扫描整个归约维度 $N$（对应 `A` 的第 `k` 行切片）。
- `B`（尺寸 $N \times N$）：宽度为 $V$ 的垂直虚线带中，一个高为 1、宽为 $V$ 的灰色条块沿箭头方向向下扫描整个归约维度 $N$（对应 `B` 的第 `k` 行切片）。
- `C`（尺寸 $N \times N$）：水平与垂直虚线带的交集是一个 $V \times V$ 的灰色子块，由单个线程全权负责计算。

**线程级寄存器分块伪代码**：

```cpp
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

- 每个线程在私有寄存器中维护 $V \times V$ 累加器 `c[V][V]` 以及长度为 $V$ 的操作数片段 `a[V]`、`b[V]`。
- 归约循环每前进一步 `k`，仅加载 $2V$ 个标量即可执行 $V^2$ 次外积乘加（$2V^2$ 次浮点运算），使每个已加载元素在寄存器内被复用 $V$ 次，算术强度提升 $V$ 倍。

### Slide 16 · 线程块级优化：共享内存分块

![Slide 16：线程块级共享内存分块示意图与两级分块核函数伪代码](/assets/slides/lec12/slide-16.jpg)

仅做线程级寄存器分块时，同一线程块内不同线程仍会反复从全局内存读取重复的行切片。本页引入**线程块级共享内存分块**（Block-level: shared memory tiling），形成“全局内存 $\to$ 共享内存 $\to$ 寄存器”的两级分块结构。

**右侧两级分块图示解析**：

- `A.T`（$N \times N$）：高度为 $L$ 的水平虚线带内，一个 $L \times S$ 的灰色瓦片以步长 $S$ 沿箭头向右滑动。
- `B`（$N \times N$）：宽度为 $L$ 的垂直虚线带内，一个 $S \times L$ 的灰色瓦片以步长 $S$ 沿箭头向下滑动。
- `C`（$N \times N$）：相交处的 $L \times L$ 灰色大方块由单个线程块共同计算，其内部再细分为 $(L / V) \times (L / V)$ 个小方格（图中以 $2 \times 2$ 网格示意），虚线箭头标注 `Each thread compute VxV`（每个线程计算 $V \times V$）。

**两级分块核函数伪代码**（原幻灯片标红 `__shared__`、两处 `__syncthreads();` 与协作抓取注释）：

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
    sA[:, :] = A[k : k + S, yblock * L : yblock * L + L];
    sB[:, :] = B[k : k + S, xblock * L : xblock * L + L];
    __syncthreads();
    for (int ki = 0; ki < S; ++ ki) {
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

> **伪代码记号说明**：外层循环变量为 `ko`，切片表达式 `A[k : k + S, ...]` 与 `B[k : k + S, ...]` 中的 `k` 即指代 `ko`；注释 `// needs to be implemented by thread cooperative fetching` 表示此处切片赋值在实际 CUDA 代码中必须展开为线程块内的协作抓取循环（见 Slide 18）。

循环体内**两处 `__syncthreads()` 缺一不可**：

1. **写入共享内存之前**：防止进度更快的线程提前进入下一轮 `ko` 迭代并覆写 `sA`、`sB`，破坏尚未完成上一轮 `ki` 计算的慢线程所依赖的数据（防止写后读/读后写冒险）。
2. **写入共享内存之后**：确保块内所有线程都已经完成本轮 `sA`、`sB` 瓦片的协作加载，再统一进入内层 `ki` 归约循环读取片上数据。

### Slide 17 · 访存复用定量分析

![Slide 17：两级分块矩阵乘法的各级访存流量定量分析](/assets/slides/lec12/slide-17.jpg)

本页左侧复现 Slide 16 的完整两级分块内核代码：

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
    sA[:, :] = A[k : k + S, yblock * L : yblock * L + L];
    sB[:, :] = B[k : k + S, xblock * L : xblock * L + L];
    __syncthreads();
    for (int ki = 0; ki < S; ++ ki) {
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

右侧给出两级存储之间总数据搬运量（按标量元素个数统计）的核心定量结论：

- `global->shared copy: 2 * N^3 / L`
- `shared->register:    2 * N^3 / V`

详细推导如下：

1. **全局内存到共享内存的拷贝总量**（`global->shared copy`）：
   输出矩阵 $C$ 共划分为 $(N / L) \times (N / L)$ 个线程块；每个线程块沿归约维迭代 $N / S$ 轮 `ko` 循环，每轮加载 `sA[S][L]` 和 `sB[S][L]` 共 $2SL$ 个元素：

   $$
   \left(\frac{N}{L}\right)^2 \cdot \left(\frac{N}{S}\right) \cdot 2SL = \frac{2N^3}{L}
   $$

   相较无复用的朴素实现（$2N^3$ 次全局读取），全局显存流量压缩了 $L$ 倍。总流量与步长 $S$ 无关，但 $S$ 决定了共享内存容量开销（$2SL$ 个浮点数）以及同步次数。

2. **共享内存到寄存器的读取总量**（`shared->register`）：
   全网格共有 $(N / V) \times (N / V)$ 个线程；每个线程累计执行 $(N / S) \times S = N$ 步内层归约，每步从共享内存加载 `a[V]` 与 `b[V]` 共 $2V$ 个元素：

   $$
   \left(\frac{N}{V}\right)^2 \cdot N \cdot 2V = \frac{2N^3}{V}
   $$

   相较每线程仅计算单个输出标量的实现，共享内存读取带宽需求压缩了 $V$ 倍。增大 $L$ 降低全局内存流量，增大 $V$ 降低共享内存流量，两者分别受限于片上共享内存容量与单线程寄存器配额。

### Slide 18 · 协作抓取的代码展开

![Slide 18：将共享内存切片赋值展开为线程协作抓取循环](/assets/slides/lec12/slide-18.jpg)

本页展示如何将 Slide 16–17 中的共享内存切片伪代码：

```cpp
sA[:, :] = A[k : k + S, yblock * L : yblock * L + L];
```

通过图示蓝色向下箭头展开为块内全部线程共同执行的显式协作抓取循环：

```cpp
int nthreads = blockDim.y * blockDim.x;
int tid = threadIdx.y * blockDim.x + threadIdx.x;

for(int j = 0; j < L * S / nthreads; ++j) {
  int y = (j * nthreads + tid) / L;
  int x = (j * nthreads + tid) % L;
  s[y, x] = A[k + y, yblock * L + x];
}
```

（注：原幻灯片代码中 `s[y, x]` 简写对应 `sA[y][x]`，`k` 指代外层分块偏移 `ko`，`A[k + y, yblock * L + x]` 对应二维数组下标 `A[ko + y][yblock * L + x]`。）

展开逻辑解析：

1. **线程线性化**：计算线程块内的总线程数 `nthreads = blockDim.y * blockDim.x`，以及当前线程在块内的一维编号 `tid = threadIdx.y * blockDim.x + threadIdx.x`。
2. **均匀分摊负载**：共享内存瓦片 `sA[S][L]` 共包含 $L \cdot S$ 个元素，由块内 `nthreads` 个线程平均分担，每个线程迭代 `L * S / nthreads` 次（假定整除；非整除场景需添加越界判断）。
3. **行主序坐标映射与合并访存**：线性索引 `j * nthreads + tid` 通过整除 `L` 得到行坐标 `y`，取模 `L` 得到列坐标 `x`。这样相邻编号的线程（`tid, tid + 1, ...`）恰好访问全局内存 `A` 中同一行、列索引 `x` 连续的相邻元素，天然满足硬件**合并访存**（memory coalescing）条件，最大化全局显存读取效率。对 `sB` 执行完全相同的展开，只需将 `yblock` 替换为 `xblock`、源矩阵替换为 `B`。

### Slide 19 · 更多 GPU 进阶优化技术

![Slide 19：更多 GPU 进阶优化技术](/assets/slides/lec12/slide-19.jpg)

除寄存器分块、共享内存分块与协作抓取外，构建接近硬件理论峰值性能的 GPU 算子还涉及以下五项关键技术：

- **全局内存连续读取**（Global memory continuous read）：确保同一线程束（Warp）内相邻线程访问连续且对齐的全局显存地址，将分散请求合并为少量高吞吐显存事务。
- **共享内存存储体冲突**（Shared memory bank conflict）：片上共享内存按多个独立存储体（Bank，通常为 32 个）并行组织；若同一 Warp 内多个线程同时访问同一 Bank 的不同字地址会导致访存串行化，需借助数组填充（padding）或交错地址映射（swizzling）消除冲突。
- **软件流水线**（Software pipelining）：通过双缓冲（double buffering）与异步拷贝指令（如 `cp.async`），将下一轮瓦片的全局显存预取与当前瓦片的片上乘加计算在时间上重叠，隐藏长访存延迟。
- **线程束级优化**（Warp level optimizations）：在线程块与单线程之间引入 Warp 级分块（warp tiling）以及 Warp 内寄存器洗牌原语（如 `__shfl_sync`），进一步提升寄存器复用并减轻共享内存压力。
- **张量核心**（Tensor Core）：调用 GPU 硬件专用的矩阵乘加计算单元（如 NVIDIA Tensor Core 的 WMMA / MMA 指令），在半精度或混合精度下获得数量级更高的峰值计算吞吐。

> **页脚参考**：`Checkout CUDA Programming guide`（更多实现细节可查阅 *CUDA Programming Guide*）。

### Slide 20 · 大纲回顾

![Slide 20：课程大纲回顾](/assets/slides/lec12/slide-20.jpg)

本页回到课程大纲（Outline），回顾本讲两大核心模块：

1. **GPU 编程**（GPU programming）
2. **案例研究：GPU 上的矩阵乘法**（Case study: matrix multiplication on GPU）
