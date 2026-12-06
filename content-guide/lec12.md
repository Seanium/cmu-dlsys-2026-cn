在 Lecture 10 中，我们通过 CPU 端的缓存分块（Cache Tiling）与 SIMD 向量化挖掘了单机多核的算力上限；而在现代深度学习训练与推理中，真正决定端到端吞吐量的底座是 **GPU 大规模并行架构**。本讲从硬件微架构设计哲学出发，自底向上打通 **SIMT 执行模型（Grid / Block / Warp / Thread）**、**片上 Shared Memory 协作抓取** 与 **GPU GEMM 两级分块（2D 寄存器分块 + 共享内存分块）** 的核心定量规律，这也是完成 **HW3 CUDA `NDArray` 后端** 与理解 cuBLAS / CUTLASS / Triton 的直接理论基石。

---

## 一、为什么需要 GPU：吞吐量优先微架构与延迟隐藏

现代 CPU 与 GPU 虽然都由数十亿晶体管构成，但二者的优化目标截然相反：**CPU 追求单线程极低延迟（Latency-Oriented）**，而 **GPU 追求大规模数据并行的极限吞吐量（Throughput-Oriented）**。

![Lecture 12 Slide 4：CPU 与 GPU 晶体管面积分配对比（源自 CUDA Programming Guide）。CPU 将大量硅片面积投入复杂控制逻辑（分支预测、乱序执行、寄存器重命名）与多级大容量缓存（L1/L2/L3 Cache）；GPU 则大幅精简控制逻辑与单核缓存，将绝大部分面积铺满并行 ALU 计算阵列，依靠海量硬件线程上下文切换掩盖显存延迟。](/assets/images/lec12_s04.png)

从体系结构定量视角看，这一硬件取舍直接决定了两类芯片完全不同的编程范式：

| 架构维度 | CPU（延迟优先） | GPU（吞吐量优先） |
| :--- | :--- | :--- |
| **晶体管分配重心** | 复杂控制流（OoO、分支预测）+ 巨型 L2/L3 缓存 | 密集 ALU / FMA / Tensor Core 阵列 + 超大物理寄存器堆 |
| **应对访存延迟的手段** | 靠多级缓存命中 + 硬件预取**降低**单线程平均访存延迟 | 靠维护海量驻留线程与零开销 Warp 切换**隐藏（Hide）**延迟 |
| **控制流开销** | 极强，复杂不规则分支性能损失小 | 弱，同 Warp 内线程分支发散（Divergence）导致串行化惩罚 |
| **典型瓶颈** | 算术吞吐量与访存带宽天花板较低 | 需要极高并发度（Occupancy）与高算术强度喂饱数千核心 |

根据排队论中的 **利特尔法则（Little's Law）**，要打满高带宽显存（如 HBM2e/HBM3，带宽 $B \approx 2\text{ TB/s}$，单次访问延迟 $T_{\text{lat}} \approx 500\text{ ns}$），芯片上必须同时维持海量“在途（In-Flight）”访存请求：

$$
\text{In-Flight Bytes} = B \times T_{\text{lat}} = 2 \times 10^{12}\text{ B/s} \times 500 \times 10^{-9}\text{ s} = 1\text{ MB}
$$

这意味着 GPU 任何时刻都必须在 SM（Streaming Multiprocessor，流多处理器）上驻留**成千上万个活跃线程**。当某个线程束（Warp）因读取 Global Memory 陷入停顿（Stall）时，硬件 Warp 调度器在 **1 个时钟周期内** 无缝切换去发射另一个已就绪 Warp 的指令——无需像 CPU 线程切换那样保存/恢复栈帧，因为所有驻留线程的上下文始终保存在 SM 庞大的片上物理寄存器堆（Register File）中。

<div class="callout" markdown="1">
**核心硬件心智模型**：CPU 靠大缓存“避免等内存”，GPU 靠海量驻留线程“趁别人等内存时干活”。因此编写 GPU Kernel 的首要铁律是：**暴露足够多的并行线程以隐藏延迟，同时通过片上 Shared Memory 和寄存器把高频复用数据留在 SM 内部**。
</div>

---

## 二、SIMT 执行模型全链路解构：Grid / Block / Warp / Thread

CUDA 向程序员暴露的是三级逻辑并行抽象（`Grid` → `Block` → `Thread`），而在 GPU 物理硅片上，这些抽象会被硬件调度器映射为四层执行实体（`GPU Device` → `SM` → `Warp` → `CUDA Core / Lane`）。理解软件抽象与硬件实体的精确对应，是分析一切 GPU 性能问题的起点：

```text
   软件逻辑层 (CUDA Programming Model)              硬件物理层 (GPU Microarchitecture)
┌────────────────────────────────────────┐     ┌────────────────────────────────────────┐
│  Grid (一次 Kernel Launch 启动的全部计算) │ ──► │  整块 GPU 设备 (由几十至上百个 SM 组成)   │
└───────────────────┬────────────────────┘     └───────────────────┬────────────────────┘
                    │ 划分                                          │ 块级调度 (Gigathread Engine)
                    ▼                                              ▼
┌────────────────────────────────────────┐     ┌────────────────────────────────────────┐
│  Thread Block (块内共享 Shared Memory)  │ ──► │  单个 SM (整个生命周期驻留于同一个 SM 上) │
│  可调用 __syncthreads() 块内同步        │     │  分配片上 Shared Memory 与 Register File│
└───────────────────┬────────────────────┘     └───────────────────┬────────────────────┘
                    │ 按线性编号每 32 线程切分                        │ 硬件执行最小调度单元
                    ▼                                              ▼
┌────────────────────────────────────────┐     ┌────────────────────────────────────────┐
│  Warp (32 个连续 Thread，软件隐式存在)   │ ──► │  SM Warp Scheduler (每拍发射 1 条指令)   │
│  SIMT 锁步执行，分支不同步时产生发散     │     │  32 个 Lane 在同一指令周期执行相同操作码  │
└───────────────────┬────────────────────┘     └───────────────────┬────────────────────┘
                    │ 单线程上下文                                   │ 算术流水线
                    ▼                                              ▼
┌────────────────────────────────────────┐     ┌────────────────────────────────────────┐
│  Thread (拥有私有 Registers 与索引)     │ ──► │  单个 CUDA Core (FP32/INT32 ALU 通道)   │
└────────────────────────────────────────┘     └────────────────────────────────────────┘
```

### 1. Warp 执行与分支发散（Warp Divergence）的硬件代价

虽然 Slide 5 指出“所有线程执行同一份代码，但可以走不同分支路径”，在硬件底层，一个 Thread Block 会按线性线程号 `tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x` 每 **32 个连续线程** 组成一个 **Warp**。

当同一 Warp 内的 32 个线程遇到 `if (cond) { A(); } else { B(); }` 且 `cond` 在部分线程为真、部分线程为假时：

1. 硬件生成活动掩码（Active Mask）：先屏蔽 `cond == false` 的线程，仅让 `cond == true` 的线程执行 `A()`；
2. 随后反转掩码，屏蔽 `cond == true` 的线程，让 `cond == false` 的线程执行 `B()`；
3. 两条路径在汇聚点重新合并。

因此，**Warp 内的分支发散会使有效算力直接按分支数折损**（例如 2 路发散耗时为 $T_A + T_B$）。回到 Slide 6–7 的 `VecAddKernel`：

```cpp
__global__ void VecAddKernel(float* A, float *B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}
```

这里的 `if (i < n)` 之所以几乎不造成性能损失，是因为在全部 $\lceil n / 512 \rceil$ 个 Block 中，前面所有 Block 的 `i < n` 全为真，**只有最后一个 Block 里的至多 1 个 Warp** 会出现部分线程越界发散，对整体吞吐影响微乎其微。

### 2. Host-Device 传输瓶颈与数据常驻原则

Slide 8 给出了完整的 Host 端调用模板：

```cpp
int threads_per_block = 512;
int nblocks = (n + threads_per_block - 1) / threads_per_block; // 经典的无浮点向上取整公式 ceil(n / B)
VecAddKernel<<<nblocks, threads_per_block>>>(dA, dB, dC, n);
```

注意向上取整技巧 `(n + B - 1) / B` 在 `n > 0` 时严格等价于 $\lceil n / B \rceil$，避免了浮点除法精度误差。同时需要高度警惕 Slide 8 底部强调的工程原则：**在真实深度学习系统中，切忌像教学 Demo 那样每个算子都 `cudaMalloc` + `cudaMemcpy` + `cudaFree`**。原因在于带宽数量级悬殊：

- **Host $\leftrightarrow$ Device（PCIe Gen4 x16）**：单向峰值约 **$25\sim 32\text{ GB/s}$**；
- **GPU 片外显存（HBM2e / HBM3）**：峰值高达 **$1500\sim 3350\text{ GB/s}$**（高出 50–100 倍）。

对于像 `VecAdd` 这种每元素只做 1 次加法的访存密集型算子，若每次执行都要通过 PCIe 拷贝 $A, B, C$，99% 的时间都浪费在总线传输上，GPU 加速比甚至不如 CPU。这也是为什么 Needle / PyTorch 等框架的 `Tensor` / `NDArray` 底层对象始终维护显存指针，且训练时整个前向、反向和优化器更新全部在 GPU 显存内闭环完成。

### 3. 跨平台 GPU 编程模型概念映射（Slide 9 扩展）

CUDA、OpenCL、SYCL 与 Apple Metal 虽然语法细节各异（例如原 Slide 9 Metal 代码中 `c` 误写为 `[[buffer(1)]]`，真实 Metal Shader 应为 `device float* c [[buffer(2)]]` 且 `a, b` 需加 `device const float*`），但底层 SIMT 概念一一对应：

| 核心概念 | CUDA (NVIDIA) | OpenCL (ARM / 跨平台) | Metal (Apple Silicon) | SYCL (Intel / 跨平台) |
| :--- | :--- | :--- | :--- | :--- |
| **执行单元** | Thread | Work-Item | Thread | Work-Item |
| **协作线程组** | Thread Block | Work-Group | Threadgroup | Work-Group |
| **硬件锁步组** | Warp (32) | Subgroup | SIMD-Group (32) | Subgroup |
| **总启动空间** | Grid | NDRange | Grid | nd_range |
| **全局线程 ID** | `blockDim.x*blockIdx.x+threadIdx.x` | `get_global_id(0)` | `[[thread_position_in_grid]]` | `item.get_global_id(0)` |
| **块内高速内存** | `__shared__` | `__local` | `threadgroup` | `local_accessor` |
| **块内栅栏同步** | `__syncthreads()` | `barrier(CLK_LOCAL_MEM_FENCE)` | `threadgroup_barrier(...)` | `item.barrier()` |

---

## 三、GPU 存储层级与 Shared Memory 协作抓取（Window Sum 深度剖析）

### 1. GPU 多级存储定量特征（Slide 10 量化展开）

GPU 的可编程存储层次呈现出极其陡峭的“容量–延迟–带宽”倒金字塔（以典型现代数据中心 GPU 如 NVIDIA A100 为量级参考）：

| 存储层级 | 物理位置 | 作用域 | 典型访问延迟 | 聚合带宽量级 | 典型容量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Registers（寄存器）** | SM 片上 SRAM | 单个 Thread 私有 | **~1 cycle** | $> 100\text{ TB/s}$ | 256 KB / SM（65,536 个 32-bit 寄存器） |
| **Shared Memory（共享内存）** | SM 片上 SRAM | 单个 Thread Block 共享 | **~20–30 cycles** | $\sim 15\sim 20\text{ TB/s}$ | 48 KB – 164 KB / SM（与 L1 共享配置） |
| **L2 Cache** | 芯片级共享 SRAM | 整个 Grid 共享 | **~200 cycles** | $\sim 5\text{ TB/s}$ | 40 MB – 50 MB / GPU |
| **Global Memory（HBM）** | 封装内片外显存 | 整个 Grid 共享 | **~400–600 cycles** | $\sim 1.5\sim 3.3\text{ TB/s}$ | 40 GB – 80 GB / GPU |

核心结论一目了然：**Global Memory 到片上 Shared Memory 的延迟差距高达 20 倍，带宽差距接近 10 倍；而寄存器带宽又比 Shared Memory 高出一个数量级。** 这就是为什么所有 GPU 高性能算子优化本质上都是在做同一件事——**将高频重复访问的数据从 Global Memory 搬运到 Shared Memory，再进一步提升到 Registers 中反复复用**。

### 2. Window Sum 协作抓取的流量缩减定量推导（Slides 11–12）

考虑一维滑动窗口求和：窗口半径 $R = \text{RADIUS}$（Slide 11 中 $R=2$，窗口宽度 $2R+1 = 5$），输入数组 $A$ 长度为 $N + 2R$，输出数组 $B$ 长度为 $N$：

$$
B[i] = \sum_{dx=-R}^{R} A[i + R + dx], \quad i \in \{0, 1, \dots, N-1\}
$$

设每个线程块大小为 $B = \text{THREADS\_PER\_BLOCK}$，总共有 $\lceil N / B \rceil$ 个线程块：

- **朴素实现（`WindowSumSimpleKernel`）**：每个线程直接从 Global Memory 读取 $2R+1$ 次，总全局读次数为：
  $$
  Q_{\text{naive}} = (2R + 1) N
  $$
- **共享内存协作抓取（`WindowSumSharedKernel`）**：一个包含 $B$ 个线程的 Block 计算输出 $B[\text{base} \dots \text{base}+B-1]$，总共仅需输入片段 $A[\text{base} \dots \text{base} + B + 2R - 1]$，共 $B + 2R$ 个元素（主体 $B$ 个 + 右侧晕环 Halo $2R$ 个）。由块内线程协作一次性载入 `__shared__ float temp[B + 2R]` 后，所有窗口累加全部命中片上 SRAM。总全局读次数降为：
  $$
  Q_{\text{shared}} = \frac{N}{B} \cdot (B + 2R) = \left(1 + \frac{2R}{B}\right) N
  $$

因此，全局显存流量压缩比为：

$$
\text{Traffic Reduction} = \frac{Q_{\text{naive}}}{Q_{\text{shared}}} = \frac{2R + 1}{1 + 2R / B}
$$

当 $R = 2$、$B = 256$ 时，全局访存量从 $5N$ 骤降至 $1.0156N$，压缩率达到 **$4.92\times$**；而如果 $B$ 取 Slide 12 示意用的 $B = 4$，压缩率仅为 $5 / (1 + 4/4) = 2.5\times$。这定量解释了为什么 **Block 尺寸不能过小**：Halo 晕环开销比例 $2R / B$ 随 Block 增大而迅速摊薄。

### 3. Shared Memory 编程的两大经典工程陷阱

1. **Halo 边界上界截断 Bug**：回顾 Slide 12 代码：
   ```cpp
   if (threadIdx.x < 2 * RADIUS && base + THREADS_PER_BLOCK + threadIdx.x < n) {
     temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
   }
   ```
   若输入数组 `A` 的有效长度是 `n + 2 * RADIUS`（以支持 `out_idx = n - 1` 访问到 `A[n - 1 + 2 * RADIUS]`），当 `base + THREADS_PER_BLOCK + threadIdx.x` 落在 `[n, n + 2 * RADIUS)` 区间时，上述 `< n` 条件会跳过加载，导致最后一个线程块末尾几个输出读到 `temp` 中未初始化的垃圾值！**正确上界应为 `< n + 2 * RADIUS`**（且第一段主体加载同样应以 `n + 2 * RADIUS` 为界）。
2. **`__syncthreads()` 分支死锁（Barrier Deadlock）**：`__syncthreads()` 要求**线程块内所有线程必须全部到达该同步点**。如果错误地把 `__syncthreads()` 放进 `if (out_idx < n) { ... __syncthreads(); }` 内，那么最后一个 Block 里满足 `out_idx >= n` 的线程会直接跳过同步点，而其余线程将永久卡死在栅栏处，导致整个 GPU Kernel 挂起超时！因此**协作加载与 `__syncthreads()` 必须写在统一控制流路径中，仅对单条读写语句加边界 `if` 保护**。

---

## 四、GPU 矩阵乘法分层优化与访存复用数学推导

矩阵乘法 $C = A^T B$（维度 $N \times N$）包含 $N^3$ 次乘加运算（即 $2N^3$ FLOPs），却只有 $3N^2$ 个输入输出元素，理论最高算术强度可达 $\mathcal{O}(N)$。然而若不经分层分块，GPU 算力利用率往往不足 5%。下面我们沿 Slides 15–18 逐层展开其硬件级优化机制与严格数学推导。

### 1. 前置洞察：为何讲义选择计算 $C = A^T B$？

按行主序（Row-Major）存储矩阵时，普通矩阵乘 $C[i, j] = \sum_k A[i, k] B[k, j]$ 在固定 $k$ 维度时，$A[:, k]$ 沿列方向跨步 $N$ 存储（非连续），不利于外积向量化加载；而计算 $C = A^T B$ 时：

$$
C[i, j] = \sum_{k=0}^{N-1} A^T[i, k] \cdot B[k, j] = \sum_{k=0}^{N-1} A[k, i] \cdot B[k, j]
$$

对于任意固定的归约步 $k$：
- 所需 $A$ 的切片 `A[k, ybase*V : ybase*V + V]` 沿行方向**严格连续**；
- 所需 $B$ 的切片 `B[k, xbase*V : xbase*V + V]` 同样沿行方向**严格连续**。

这不仅让块级协作加载 `sA[S][L]` 和 `sB[S][L]` 对 Global Memory 的读取全部保持行连续（完美 Coalescing），也使内层微内核天然呈现极简的**外积（Outer Product）**形态。

---

### 2. 第一层优化：线程粗化与 2D 寄存器分块（Register Tiling, $V \times V$）

在 Slide 15 中，我们不再让 1 个线程只算 $C$ 的 1 个元素，而是执行 **线程粗化（Thread Coarsening）**，令每个线程独占并累加 $C$ 的一个 $V \times V$ 二维子块：

```text
         b[0..V-1] (长度 V，来自 B[k, xbase*V : xbase*V+V])
           ┌───┬───┬───┬───┐
           │b0 │b1 │b2 │b3 │
           └───┴───┴───┴───┘
  a[0..V-1]  ▼   ▼   ▼   ▼       单步 k 外积更新（全在片上 Registers 内完成）：
  ┌───┐    ┌───┬───┬───┬───┐     • 加载操作数：2V 个 float（a[V] 与 b[V]）
  │a0 │ ──►│c00│c01│c02│c03│     • 执行算术：V² 次 FMA = 2V² FLOPs
  ├───┤    ├───┼───┼───┼───┤     • 寄存器级复用倍数：每个加载元素被复用 V 次！
  │a1 │ ──►│c10│c11│c12│c13│
  ├───┤    ├───┼───┼───┼───┤
  │a2 │ ──►│c20│c21│c22│c23│
  ├───┤    ├───┼───┼───┼───┤
  │a3 │ ──►│c30│c31│c32│c33│
  └───┘    └───┴───┴───┴───┘
```

#### 定量收益与寄存器压力权衡

- **单线程计算-访存比提升**：每步归约 `k` 加载 $2V$ 个浮点数，完成 $V^2$ 次乘加（$2V^2$ FLOPs），相比 $V=1$ 的标量线程，操作数复用倍数精确提升 **$V$ 倍**。
- **寄存器占用与硬件天花板**：每个线程需要常驻 $V^2$ 个累加寄存器 `c[V][V]`，外加 $2V$ 个操作数寄存器 `a[V], b[V]`（若双缓冲则 $4V$）以及约 $10\sim 20$ 个循环/地址标量寄存器：
  $$
  R_{\text{per\_thread}} \approx V^2 + 2V + 16
  $$
  NVIDIA GPU 硬件规定**单线程最多使用 255 个 32-bit 寄存器**，且整个 SM 共享 65,536 个寄存器。当 $V = 4$ 时，$V^2 + 2V = 24$，极其宽裕；当 $V = 8$ 时，$V^2 + 2V = 80$，加上辅助寄存器约 96 个，仍可在一个 SM 上驻留多个 Block；但若激进取 $V = 16$，则仅 `c[16][16]` 就需 256 个寄存器，直接触发 **Register Spilling（寄存器溢出到极慢的 Local Memory / HBM）**，性能断崖式崩塌。

---

### 3. 第二层优化：线程块级共享内存分块（Shared Memory Tiling, $L \times L \times S$）

仅做寄存器分块时，同一个线程块内处于同一 `threadIdx.y` 行的所有线程都在重复从 Global Memory 读取完全相同的 `a[V]`；同一 `threadIdx.x` 列的所有线程都在重复读取完全相同的 `b[V]`。Slide 16 引入线程块级共享内存分块彻底消除这一冗余：

- **Grid 划分**：输出矩阵 $C \in \mathbb{R}^{N \times N}$ 划分为 $(N/L) \times (N/L)$ 个大小为 $L \times L$ 的 **Block Tile**。
- **Block 内部线程配置**：每个 Block 负责 $L \times L$ 输出，块内每个线程负责 $V \times V$ 输出，因此 Block 的二维尺寸为：
  $$
  \text{blockDim.y} = \frac{L}{V}, \qquad \text{blockDim.x} = \frac{L}{V}, \qquad \text{nthreads} = \left(\frac{L}{V}\right)^2
  $$
- **K 维度切片步长 $S$**：外层循环 `for (int ko = 0; ko < N; ko += S)` 每次仅将 $A$ 和 $B$ 的一个 $S \times L$ 窄条协作加载到 `__shared__ float sA[S][L], sB[S][L]` 中。

#### 关键同步机制：为什么必须有两次 `__syncthreads()`？

```cpp
for (int ko = 0; ko < N; ko += S) {
  __syncthreads();  // 同步点 1：消除 WAR（Write-After-Read）冒险！
  // 协作抓取 A[ko : ko+S, yblock*L : (yblock+1)*L] -> sA[S][L]
  // 协作抓取 B[ko : ko+S, xblock*L : (xblock+1)*L] -> sB[S][L]
  __syncthreads();  // 同步点 2：消除 RAW（Read-After-Write）冒险！

  for (int ki = 0; ki < S; ++ki) {
    // 从 sA, sB 加载 a[V], b[V] 到寄存器并执行 V x V 外积累加
  }
}
```

这两个栅栏缺一不可，各自对应微架构中经典的两类数据相关性冒险：

1. **同步点 1（协作写入之前）——防止 WAR（先读后写）覆盖**：GPU 不保证块内不同 Warp 进度一致。若 Warp 0 率先跑完上一轮的 `ki` 循环并进入下一轮 `ko + S`，立刻开始向 `sA`/`sB` 写入新数据，而落后的 Warp 7 此时仍在上一轮 `ki` 循环中读取旧的 `sA`/`sB`，旧数据将被提前污染！（工程上也可把同步点 1 移至 `ki` 循环末尾，效果完全等价。）
2. **同步点 2（协作写入之后）——防止 RAW（先写后读）脏读**：线程 $t_1$ 在计算时依赖由其他线程 $t_2$ 负责搬运的 `sA`/`sB` 元素，必须等待全 Block 所有线程完成共享内存填充，才能开始读数计算。

---

### 4. 核心定量推导：Global $\to$ Shared 与 Shared $\to$ Register 访存总量（Slide 17）

下面我们严格推导 Slide 17 给出的两条核心公式，并进一步推导出双层 Roofline 算术强度（Arithmetic Intensity, AI，按 FP32 每元素 4 Bytes 计）：

#### （1）Global Memory $\longrightarrow$ Shared Memory 总拷贝量

- 整个 Grid 共有 $\frac{N}{L} \times \frac{N}{L} = \frac{N^2}{L^2}$ 个线程块；
- 每个线程块沿 $K$ 维执行 $\frac{N}{S}$ 次外层分块迭代；
- 每次外层迭代协作加载 `sA[S][L]` 与 `sB[S][L]`，共加载 $2 \cdot S \cdot L$ 个浮点数。

将三者相乘，注意 **$S$ 在分子与分母中精确约去**：

$$
Q_{\text{global} \to \text{shared}} = \left(\frac{N}{L}\right)^2 \times \left(\frac{N}{S}\right) \times (2SL) = \frac{2N^3}{L} \quad (\text{个浮点元素})
$$

对应的全局显存总字节数与 **Global 层算术强度** 为：

$$
\text{Bytes}_{\text{global}} = \frac{8N^3}{L}\text{ B}, \qquad \text{AI}_{\text{global}} = \frac{2N^3\text{ FLOPs}}{8N^3 / L\text{ B}} = \frac{L}{4}\text{ FLOP/B}
$$

#### （2）Shared Memory $\longrightarrow$ Register 总读取量

- 整个 Grid 共有 $\frac{N}{V} \times \frac{N}{V} = \frac{N^2}{V^2}$ 个并行线程（验证：Block 数 $\frac{N^2}{L^2}$ × 每 Block 线程数 $\frac{L^2}{V^2} = \frac{N^2}{V^2}$）；
- 每个线程共执行 $\frac{N}{S} \times S = N$ 步内层归约 `ki`；
- 每步归约从 `sA` 和 `sB` 各读 $V$ 个元素进入寄存器 `a[V]` 和 `b[V]`，共读取 $2V$ 个浮点数。

三者相乘即得：

$$
Q_{\text{shared} \to \text{reg}} = \left(\frac{N}{V}\right)^2 \times N \times (2V) = \frac{2N^3}{V} \quad (\text{个浮点元素})
$$

对应的共享内存读取总字节数与 **Shared Memory 层算术强度** 为：

$$
\text{Bytes}_{\text{shared}} = \frac{8N^3}{V}\text{ B}, \qquad \text{AI}_{\text{shared}} = \frac{2N^3\text{ FLOPs}}{8N^3 / V\text{ B}} = \frac{V}{4}\text{ FLOP/B}
$$

<div class="callout" markdown="1">
**深度追问：既然 $S$ 在 $2N^3/L$ 中被消去了，参数 $S$ 还有什么意义？应该如何选择 $S$？**

虽然 $S$ 不改变全局显存的理论总流量，但它在物理硬件上直接受三重制约：
1. **Shared Memory 容量与 Occupancy 约束**：每个 Block 消耗 $2SL \times 4\text{B} = 8SL$ 字节共享内存（若开启双缓冲则翻倍为 $16SL$ 字节）。$S$ 过大将直接减少单个 SM 上可并发驻留的 Block 数量，削弱延迟隐藏能力。
2. **栅栏同步与循环控制开销**：整个 Kernel 共触发 $\frac{2N}{S}$ 次 `__syncthreads()`。如果 $S$ 过小（例如 $S=1$），线程频繁撞墙等待，流水线无法起速。
3. **协作抓取整除与向量化要求**：$S \cdot L$ 必须是 `nthreads` $= (L/V)^2$ 的整数倍（最好使每线程每次加载 4 个连续 float，配合 `float4` 发射 128-bit `LDG.128` 指令），常见工程取值为 $S \in \{8, 16, 32\}$。
</div>

---

### 5. 协作抓取代码展开与合并访存（Coalescing）证明（Slide 18）

在真实 CUDA 代码中，并没有原生矩阵切片语法 `sA[:, :] = A[ko : ko + S, ...]`，必须将其展开为块内全部 `nthreads` 个线程共同分担的搬运循环。

![Lecture 12 Slide 18：将共享内存分块加载伪代码展开为线程协作抓取循环。将二维 Block 线程号拉平为一维 tid，再通过跨步 j 映射到 S×L 瓦片的二维行/列索引 (y, x)，从而在保证全覆盖的同时实现全局显存连续合并读取。](/assets/images/lec12_s18.png)

我们来逐行剖析这段极其精巧的索引映射代码：

```cpp
int nthreads = blockDim.y * blockDim.x;             // (L / V)^2
int tid = threadIdx.y * blockDim.x + threadIdx.x;   // 块内线性线程号，范围 [0, nthreads - 1]

for (int j = 0; j < L * S / nthreads; ++j) {
  int linear_idx = j * nthreads + tid;
  int y = linear_idx / L;                           // 瓦片内行号，范围 [0, S - 1]
  int x = linear_idx % L;                           // 瓦片内列号，范围 [0, L - 1]
  sA[y][x] = A[ko + y][yblock * L + x];
  sB[y][x] = B[ko + y][xblock * L + x];
}
```

#### 为什么必须把 `tid` 映射到 `x`（内层连续列）而非 `y`？

GPU 的全局内存控制器以 **32-Byte Sector**（4 个 Sector 组成 128-Byte Cache Line）为粒度服务同一个 Warp（32 个连续 `tid`）的访存请求：

- **Slide 18 的行主序映射（Coalesced，100% 合并）**：设 $L = 64$，Warp 0 包含 `tid = 0..31`。在 `j = 0` 时，这 32 个线程计算出的 `(y, x)` 恰好为 `(0, 0), (0, 1), ..., (0, 31)`，它们访问的全局显存地址 `A[ko + 0][yblock * 64 + 0..31]` 严格相邻，总计 $32 \times 4\text{B} = 128\text{B}$，硬件直接合并为 **1 次 128B 缓存行事务**，带宽利用率 **100%**！
- **反例（列主序映射，Uncoalesced）**：若不小心写成 `x = linear_idx / S; y = linear_idx % S;`，那么相邻 `tid` 映射到相邻行 `y`，在全局内存中相邻线程的访问地址相差 $N \times 4\text{B}$ 字节！同一 Warp 的 32 个线程将命中 32 个不同的缓存行，单次加载分裂为 **32 次独立显存事务**，有效带宽瞬间暴跌至 $1/32$！

#### 生产级健壮性补丁（处理非整除与矩阵边界）

Slide 18 假设了 $L \cdot S$ 恰好被 `nthreads` 整除且 $N$ 是 $L$ 的整数倍。在类似 **HW3** 的真实任意维度矩阵 $(M \times K) \times (K \times N)$ 实现中，应使用如下带边界保护的通用协作抓取写法：

```cpp
// 通用协作加载（支持任意 M, N, K 及 L*S 不能被 nthreads 整除的情形）
for (int idx = tid; idx < S * L; idx += nthreads) {
  int y = idx / L;
  int x = idx % L;
  int global_k = ko + y;
  int global_row = yblock * L + x;
  sA[y][x] = (global_k < K && global_row < M) ? A[global_k * M + global_row] : 0.0f;
}
```

越界处补零（Zero-Padding）后，内层 `ki` 乘加循环完全不需要额外 `if` 判断，既消除了内层分支开销，又保持了计算结果严格精确。

---

## 五、通往生产级算子：五大进阶 GPU 优化技术（Slide 19 展开）

完成上述 Register Tiling + Shared Memory Tiling + Cooperative Fetching 后，自研 FP32 GEMM 通常已经能达到官方 cuBLAS 性能的 **50%–70%**。要进一步压榨最后 30%–50% 的极限硬件性能，就必须引入 Slide 19 列出的五大进阶优化技术：

| 优化技术 | 解决的硬件瓶颈 | 核心实现机制 |
| :--- | :--- | :--- |
| **1. Global Memory Coalescing & 向量化加载** | 显存事务分裂与指令发射带宽受限 | 确保 Warp 内相邻线程连续访问 128B 对齐地址；使用 `reinterpret_cast<float4*>` 发射单条 128-bit `LDG.128` 指令一次搬运 4 个 float，将访存指令数压缩 4 倍 |
| **2. Shared Memory Bank Conflict 消除** | 共享内存被划分为 **32 个 4-Byte 宽的 Bank**（地址映射 $\text{bank} = (\text{addr}/4) \bmod 32$）；若同 Warp 内多线程访问同 Bank 的**不同地址**，访问被硬件串行化 | 对二维共享数组加 **Padding**（如 `__shared__ float sA[S][L + 1]` 或 `L + 4`），使列方向步长与 32 互质；或采用无额外空间浪费的 **XOR Swizzling** 索引重排 |
| **3. Software Pipelining（双缓冲）** | `Global → Shared` 搬运期间 ALU 闲置、计算期间显存总线闲置 | 开辟双份共享内存 `sA[2][S][L]`（甚至寄存器预取缓冲），在计算第 `ko` 块的同时异步预取第 `ko + S` 块（Ampere+ 架构支持硬件 `cp.async` 绕过寄存器直写 Shared Memory） |
| **4. Warp-Level 优化（Warp Tiling & Shuffle）** | Block 级直接到 Thread 级跨度过大，导致共享内存带宽成为瓶颈或跨线程通信成本高 | 在 Block Tile 与 Thread Tile 之间插入 **Warp Tile** 层级（如 cuBLAS/CUTLASS 的三层分块）；归约类算子（Softmax / LayerNorm）使用 `__shfl_down_sync` 在 Warp 寄存器间直接交换数据，彻底绕过 Shared Memory |
| **5. Tensor Core（张量核心）** | CUDA Core 标量 FMA 单拍吞吐已达硅片上限 | 调用专用矩阵硬件单元（`wmma` / PTX `mma.sync`），单条指令由整个 Warp 协同完成例如 $16 \times 8 \times 16$ 的矩阵乘加，在 FP16/BF16/FP8 下提供比 FP32 CUDA Core 高 **$8\times \sim 32\times$** 的峰值算力 |

<div class="callout" markdown="1">
**衔接 HW3 实战提示**：在 CMU 10-414/714 的 **HW3 (`src/ndarray_backend_cuda.cu`)** 中，你将亲手实现 Needle 的 CUDA `Matmul` 核函数。你会直接用到本讲推导的全部结构：二维 Block 网格、Shared Memory 分块 `sA`/`sB`、协作抓取索引展开、双 `__syncthreads()` 同步以及线程私有的 `V x V` 寄存器累加数组 `c[V][V]`。务必提前检查 `sA`/`sB` 的维度顺序与合并访存方向，避免陷入非合并访存陷阱！
</div>

---

## 六、深度推导与自测思考题

{% details 思考题 1：定量配置与 Roofline 瓶颈核算（A100 GPU 上 L=64, S=8, V=4 是否已进入 Compute-Bound？） %}
**题目**：假设在 NVIDIA A100 GPU 上运行本讲的 FP32 分块矩阵乘法 $C = A^T B$（$N = 4096$），A100 的 FP32 标量算力峰值为 $P_{\text{peak}} = 19.5\text{ TFLOP/s}$，HBM 峰值带宽为 $B_{\text{global}} = 1.55\text{ TB/s}$，单 SM 共享内存上限 $164\text{ KB}$、寄存器上限 $65,536$ 个（32-bit）。现取分块参数 $L = 64, S = 8, V = 4$：
1. 计算单个 Thread Block 的线程总数、Shared Memory 占用字节数，以及每线程近似寄存器数（假设辅助寄存器占 16 个）。
2. 计算该配置下的 **Global 层算术强度** $\text{AI}_{\text{global}}$，并与 A100 FP32 的 Roofline 拐点（Ridge Point）对比，判断该核函数处于 Memory-Bound 还是 Compute-Bound 区域。
3. 为什么若把 $V$ 从 $4$ 改为 $1$（不做寄存器分块），即使 $L=64$ 保持不变，性能仍会严重受限？

**参考解答**：
1. **资源占用核算**：
   - 单 Block 线程数：$\text{blockDim.y} = \text{blockDim.x} = L / V = 64 / 4 = 16$，总计 $\text{nthreads} = 16 \times 16 = 256$ 个线程（恰好为 $8$ 个 Warp，非常利于调度）。
   - Shared Memory 占用：`sA[8][64]` + `sB[8][64]` 共 $2 \times 8 \times 64 \times 4\text{ B} = 4096\text{ B} = 4\text{ KB}$（远低于 SM 上限，单 SM 可轻松并发驻留多个 Block）。
   - 每线程寄存器数：$V^2 + 2V + 16 = 16 + 8 + 16 = 40$ 个寄存器；整个 Block 占用 $256 \times 40 = 10,240$ 个寄存器，单 SM（65,536 寄存器）最多可同时驻留 $\lfloor 65536 / 10240 \rfloor = 6$ 个 Block（共 $6 \times 256 = 1536$ 线程，Occupancy 达 $75\%$）。
2. **Roofline 瓶颈判定**：
   - A100 FP32 标量算力的 Roofline 拐点为：
     $$
     \text{Ridge Point}_{\text{global}} = \frac{P_{\text{peak}}}{B_{\text{global}}} = \frac{19.5\text{ TFLOP/s}}{1.55\text{ TB/s}} \approx 12.58\text{ FLOP/B}
     $$
   - 本配置下的 Global 算术强度为：
     $$
     \text{AI}_{\text{global}} = \frac{L}{4} = \frac{64}{4} = 16\text{ FLOP/B} > 12.58\text{ FLOP/B}
     $$
     因此从全局显存角度看，该配置**已经跨越 Roofline 拐点，进入 Compute-Bound（计算受限）区**！
3. **若 $V = 1$ 的隐蔽瓶颈（Shared Memory 受限）**：
   - 当 $V = 1$ 时，$\text{AI}_{\text{shared}} = V / 4 = 0.25\text{ FLOP/B}$。A100 全卡 Shared Memory 聚合带宽约 $19.5\text{ TB/s}$，对应 Shared 层的拐点为 $19.5 / 19.5 = 1.0\text{ FLOP/B}$。
   - 若 $V = 1$，每做 2 FLOPs（1 次 FMA）就需要从 Shared Memory 读 8 Bytes（2 条 `LDS` 指令），算术强度 $0.25 < 1.0$，内核会卡死在 **Shared Memory 带宽与发射瓶颈**上，算力利用率最多只有 $25\%$！而取 $V = 4$ 后，$\text{AI}_{\text{shared}} = 4 / 4 = 1.0\text{ FLOP/B}$（取 $V=8$ 则达 $2.0\text{ FLOP/B}$），Shared Memory 瓶颈才得以彻底解除。
{% enddetails %}

{% details 思考题 2：Shared Memory Bank Conflict 定量判定与消除 %}
**题目**：在 GPU 矩阵乘法中，声明了 `__shared__ float sA[S][L];` 且取 $S = 8, L = 64, V = 4$，Block 尺寸为 `16 x 16`（`blockDim.x = 16, blockDim.y = 16`）。已知 Shared Memory 有 32 个 4-Byte 宽的 Bank（连续的 32 个 `float` 恰好落入 Bank 0 到 Bank 31）。
考虑内层循环读取：
```cpp
a[y] = sA[ki][threadIdx.y * V + y];
b[x] = sB[ki][threadIdx.x * V + x];
```
请分析同一个 Warp（例如 `threadIdx.y = 0, threadIdx.x = 0..15` 与 `threadIdx.y = 1, threadIdx.x = 0..15` 组成的 32 个线程）在执行上述两行代码时，是否存在 Shared Memory Bank Conflict？如果是普通未转置矩阵乘法导致按列读取 `sA[threadIdx.y * V + y][ki]` 又会发生什么？

**参考解答**：
1. **读取 `sA[ki][threadIdx.y * V + y]`（无 Bank Conflict，触发 Hardware Broadcast）**：
   - 对固定 `y`：Warp 中前 16 个线程（`threadIdx.y = 0`）访问完全相同的地址 `sA[ki][y]`；后 16 个线程（`threadIdx.y = 1`）访问完全相同的地址 `sA[ki][4 + y]`。
   - 两个地址分别位于 Bank `y % 32` 和 Bank `(4 + y) % 32`，属于**不同 Bank**；而在每个 Bank 内部，16 个线程访问的是**完全相同的地址**，NVIDIA 硬件会直接触发 **Multicast / Broadcast（单周期广播）**，**0 次 Bank Conflict**！
2. **读取 `sB[ki][threadIdx.x * V + x]`（存在 2-Way Bank Conflict！）**：
   - 观察前 16 个线程 `threadIdx.x = 0, 1, ..., 15`，当 $V = 4$ 时，它们访问的列偏移依次为 $0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60$。
   - 对 32 取模得 Bank 编号：$0, 4, 8, 12, 16, 20, 24, 28, \mathbf{0, 4, 8, 12, 16, 20, 24, 28}$！
   - 线程 `threadIdx.x = 0`（偏移 0）与线程 `threadIdx.x = 8`（偏移 32）访问的是**同一个 Bank 0 的两个不同地址**，导致 **2-Way Bank Conflict**（访存延迟翻倍）。
   - **消除方法**：改用跨步线程映射（让 `threadIdx.x` 读取间隔 `blockDim.x = 16` 的元素，即 `sB[ki][x * 16 + threadIdx.x]`，此时 16 个线程落在 Bank 0..15 互不冲突），或者直接配合 `LDS.128` 向量化读取 `float4` 规避标量冲突。
3. **若是按列读取 `sA[threadIdx.y * V + y][ki]`（且行宽为 32 的倍数）**：
   - 若 `sA` 维度为 `sA[64][32]`，则同一列相邻行元素在内存中相隔 32 个 float，**全部落在同一个 Bank `ki % 32` 上**，引发严重的 **16-Way 或 32-Way Bank Conflict**。此时只需将声明改为 `__shared__ float sA[64][33]`（+1 Padding），相邻行偏移 33 个 float，$\gcd(33, 32) = 1$，即可彻底消除列访存 Bank Conflict。
{% enddetails %}

{% details 思考题 3：CUDA 并发同步与边界缺陷诊断（Window Sum 修复实战） %}
**题目**：某工程师在修改 Slide 12 的 `WindowSumSharedKernel` 时，为了图省事把代码改写如下（输入数组 `A` 长度为 `n + 2 * RADIUS`，输出数组 `B` 长度为 `n`，假设 `n = 1000`, `THREADS_PER_BLOCK = 256`, `RADIUS = 2`）：
```cpp
__global__ void WindowSumBuggy(float* A, float* B, int n) {
  __shared__ float temp[THREADS_PER_BLOCK + 2 * RADIUS];
  int base = blockDim.x * blockIdx.x;
  int out_idx = base + threadIdx.x;
  if (out_idx < n) {
    temp[threadIdx.x] = A[out_idx];
    if (threadIdx.x < 2 * RADIUS) {
      temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
    }
    __syncthreads();
    float sum = 0;
    for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
      sum += temp[threadIdx.x + dx + RADIUS];
    }
    B[out_idx] = sum;
  }
}
```
请精准指出上述代码中潜藏的 **两个严重 Bug**，并给出完全正确的修复实现。

**参考解答**：
- **Bug 1（致命死锁 / Undefined Behavior）**：`__syncthreads()` 被放进了 `if (out_idx < n)` 分支内部！对于最后一个 Block（`blockIdx.x = 3`，`base = 768`），线程 `threadIdx.x = 0..231` 满足 `out_idx < 1000` 会进入分支并在 `__syncthreads()` 处阻塞等待；而线程 `threadIdx.x = 232..255` 跳过整个 `if` 块直接退出。由于块内部分线程永远无法到达栅栏，该 Kernel 在硬件上将触发死锁或未定义行为。
- **Bug 2（最后一个 Block 的 Halo 越界读）**：在最后一个 Block（`base = 768`）中，`threadIdx.x = 0..3` 进入 `if (threadIdx.x < 4)` 后，访问的全局地址为 `A[768 + 256 + 0..3] = A[1024..1027]`！但数组 `A` 的合法长度仅为 `n + 2 * RADIUS = 1004`（最大合法下标 1003），因此直接触发 **Illegal Memory Access（全局显存越界读取）**。
- **完全正确的生产级实现**：
```cpp
__global__ void WindowSumFixed(const float* __restrict__ A, float* __restrict__ B, int n) {
  __shared__ float temp[THREADS_PER_BLOCK + 2 * RADIUS];
  int base = blockDim.x * blockIdx.x;
  int out_idx = base + threadIdx.x;
  int total_in = n + 2 * RADIUS;

  // 1. 协作加载主体段（按输入数组总长度 total_in 检查）
  if (base + threadIdx.x < total_in) {
    temp[threadIdx.x] = A[base + threadIdx.x];
  }
  // 2. 协作加载右侧 2 * RADIUS 晕环段（同样按 total_in 检查）
  if (threadIdx.x < 2 * RADIUS && base + THREADS_PER_BLOCK + threadIdx.x < total_in) {
    temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
  }

  // 3. __syncthreads() 必须位于无条件统一控制流中
  __syncthreads();

  // 4. 计算并写回有效输出
  if (out_idx < n) {
    float sum = 0.0f;
    for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
      sum += temp[threadIdx.x + dx + RADIUS];
    }
    B[out_idx] = sum;
  }
}
```
验证最后一个 Block（`base = 768`, `n = 1000`, `total_in = 1004`）：`threadIdx.x = 0..235`（共 236 个线程）恰好在第一步就把 `A[768..1003]` 全部加载进了 `temp[0..235]`，而最后一个有效输出 `out_idx = 999`（`threadIdx.x = 231`）访问 `temp[231..235]` 完全精确命中且无任何越界；同时所有 256 个线程统一通过 `__syncthreads()`，彻底杜绝死锁！
{% enddetails %}
