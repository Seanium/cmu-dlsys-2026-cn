在模块 I（Lectures 01–09）中，我们已经完成了自动微分引擎与 `nn` 神经网络库的顶层抽象，但所有底层张量运算仍依赖 NumPy 黑盒。从 Lecture 10 开始，课程正式进入**模块 II：硬件加速与底层算子后端**——你将直面现代处理器的物理约束，理解为什么同样的 $O(n^3)$ 矩阵乘法在不同实现间能产生 **$50\times\text{–}200\times$** 的实测性能差距，并掌握后续 HW3 手写高性能 C++/CUDA `NDArray` 后端的核心设计法则。

## 1. 全栈定位：为什么张量线性代数库决定系统上限

现代深度学习框架并非铁板一块，而是由严格解耦的四层抽象堆叠而成。上层模型架构的创新（CNN、Transformer、Diffusion）与计算图自动微分最终都会坍缩为底层张量线性代数库中的少数核心算子（主要是 GEMM、归约与逐元素算子）。

![Lecture 10 Slide 4：机器学习框架四层软件栈，展示从上层 ML 模型、计算图到张量线性代数库与异构硬件（CPU/GPU/移动端/嵌入式/集群）的映射关系](/assets/images/lec10_s04.png)

```text
+-------------------------------------------------------------------+
|  ML Models (ResNet, Transformer, Diffusion)      <-- 算法表达层   |
+-------------------------------------------------------------------+
|  Computational Graph (Autograd / Needle Tensor)  <-- 图调度与求导 |
+-------------------------------------------------------------------+
|  Tensor Linear Algebra Libraries (BLAS / cuBLAS / HW3 NDArray)    |
|    * 90%+ 训练/推理耗时集中在此层的 GEMM 与内存搬运               |
+-------------------------------------------------------------------+
|  Hardware: SIMD Lanes | Registers | L1/L2/L3 Cache | DRAM / HBM   |
+-------------------------------------------------------------------+
```

<div class="callout" markdown="1">
**核心工程洞察：计算力过剩与“内存墙（Memory Wall）”**

过去三十年间，CPU/GPU 的浮点峰值算力（FLOP/s）增长远超 DRAM 主存带宽与延迟的改善速度。在现代硬件上，**执行一次乘加运算（FMA）的能耗与延迟，远低于从 DRAM 搬运其操作数的代价**。因此，高性能线性代数库的第一性原理不是“减少算术次数”，而是**最大化每一字节从慢速存储读入后被复用的计算次数**。
</div>

---

## 2. 现代 CPU 存储层次结构与 Roofline 性能模型

Slide 11 给出了现代 CPU 存储层次的典型延迟量级（L1 $\approx 0.5\text{ ns}$，L2 $\approx 7\text{ ns}$，DRAM $\approx 200\text{ ns}$）。为了进行严格的体系结构性能建模，我们必须同时掌握各层级的**容量、延迟、带宽与传输粒度**：

| 存储层级 | 典型单核容量（现代 x86 服务器 CPU） | 访问延迟（时间 / 周期@3GHz） | 典型有效带宽 | 最小硬件传输粒度 |
| :--- | :--- | :--- | :--- | :--- |
| **向量寄存器（YMM/ZMM）** | $16 \times 32\text{ B} = 512\text{ B}$（AVX2）<br>$32 \times 64\text{ B} = 2\text{ KB}$（AVX-512） | $\approx 0.3\text{ ns}$（$0\text{–}1$ 周期） | $> 1\text{ TB/s}$（单核多端口读写） | 1 个向量寄存器（16/32/64 B） |
| **L1 数据缓存（L1d）** | $32\text{ KB} \text{–} 48\text{ KB}$ / 核 | $\approx 0.5\text{–}1.3\text{ ns}$（$3\text{–}5$ 周期） | $\approx 200\text{–}400\text{ GB/s}$ / 核 | **1 条缓存行（Cache Line = 64 B = 16 个 `float32`）** |
| **L2 缓存** | $256\text{ KB} \text{–} 2\text{ MB}$ / 核 | $\approx 4\text{–}7\text{ ns}$（$12\text{–}20$ 周期） | $\approx 80\text{–}150\text{ GB/s}$ / 核 | 64 B Cache Line |
| **L3 共享缓存（LLC）** | $32\text{ MB} \text{–} 256\text{ MB}$（全芯片共享） | $\approx 15\text{–}30\text{ ns}$（$40\text{–}80$ 周期） | $\approx 300\text{–}800\text{ GB/s}$（总计） | 64 B Cache Line |
| **DRAM 主存（DDR4/DDR5）** | $64\text{ GB} \text{–} 2\text{ TB}$ | $\approx 70\text{–}200\text{ ns}$（$200\text{–}600$ 周期） | $\approx 50\text{–}300\text{ GB/s}$（**所有核心共享**） | 64 B 突发传输（Burst） |

### 2.1 数据通路的硬件直觉

当 CPU 执行一条浮点乘加指令时，数据必须逐级穿过如下物理管线：

```text
  [ DRAM (数百 GB, ~200 ns, 低带宽) ]
                 |   按 64-byte Cache Line 突发加载
                 v
  [ L3 / L2 Cache (MB 级, ~7-20 ns) ]
                 |   64-byte Cache Line 填充
                 v
  [ L1d Cache (32-48 KB, ~0.5-1 ns) ]
                 |   每周期可向向量寄存器加载 2 × 256-bit (64 B)
                 v
  [ Vector Register File (YMM0..YMM15 / ZMM0..ZMM31) ]
                 |   零延迟直接供给执行端口
                 v
  [ 2 × SIMD FMA Units (每周期执行 2 × 8 × 2 = 32 FLOPs @ AVX2) ]
```

### 2.2 算术强度（Arithmetic Intensity）与 Roofline 上界

要判断一个算子是被算力卡住（Compute-Bound）还是被带宽卡住（Memory-Bound），核心指标是**算术强度（Arithmetic Intensity, AI）**：

$$\text{AI} = \frac{\text{总浮点运算数（FLOPs）}}{\text{从目标存储层级搬运的总字节数（Bytes）}} \quad \left[\text{单位：FLOP/Byte}\right]$$

设处理器单核（或整片）的峰值算力为 $P_{\text{peak}}$（FLOP/s），目标存储层级（例如 DRAM）的实测带宽为 $B_{\text{mem}}$（Byte/s），则实际能达到的最高性能严格受限于 **Roofline 上界**：

$$P_{\text{attainable}} \le \min\Big(P_{\text{peak}},\ \text{AI} \times B_{\text{mem}}\Big)$$

两者交汇处的临界算术强度称为**硬件脊点（Ridge Point）**：

$$\text{AI}^* = \frac{P_{\text{peak}}}{B_{\text{mem}}}$$

- 若算子的 $\text{AI} < \text{AI}^*$，硬件执行单元长期处于空转等待数据状态（**Memory-Bound**），此时再怎么优化指令流水也无法提速，唯有提高数据复用率（增大 $\text{AI}$）。
- 若算子的 $\text{AI} \ge \text{AI}^*$，数据供给足以喂饱所有 FMA 流水线（**Compute-Bound**），此时才真正释放硬件峰值算力。

以一颗典型单核 $P_{\text{peak}} = 96\text{ GFLOP/s}$（3 GHz × 2 个 AVX2 FMA 单元 × 8 通道 × 2 FLOP/FMA）、单核分得 DRAM 带宽 $B_{\text{DRAM}} = 24\text{ GB/s}$ 为例，其 DRAM 脊点为：

$$\text{AI}^*_{\text{DRAM}} = \frac{96\text{ GFLOP/s}}{24\text{ GB/s}} = 4.0\text{ FLOP/Byte}$$

若拓展到多核整芯片（如 32 核 $P_{\text{peak}} \approx 3000\text{ GFLOP/s}$ 共享 $B_{\text{DRAM}} \approx 200\text{ GB/s}$），DRAM 脊点会飙升至 **$15\text{ FLOP/Byte}$** 以上！接下来我们将用这一标尺精确审视向量化、朴素矩阵乘法与分块矩阵乘法。

---

## 3. 通用硬件加速原语深度剖析（Slides 5–8）

### 3.1 SIMD 向量化与 128-bit 内存对齐的硬件原理（Slide 5）

Slide 5 给出的 4 路浮点向量加法 `vecadd` 演示了 **SIMD（Single Instruction, Multiple Data）** 的基本范式：将原本需要 256 次标量 `addss` 指令的工作，压缩为 64 次 128 位 `addps`（SSE）指令，单条指令在 4 条并行浮点通道（Lane）上同步执行：

```text
  向量寄存器 a (128-bit): [ A[4i+0] | A[4i+1] | A[4i+2] | A[4i+3] ]
                               +         +         +         +
  向量寄存器 b (128-bit): [ B[4i+0] | B[4i+1] | B[4i+2] | B[4i+3] ]
                               |         |         |         |
                               v         v         v         v
  向量寄存器 c (128-bit): [ C[4i+0] | C[4i+1] | C[4i+2] | C[4i+3] ]
```

在现代 CPU 上，SIMD 宽度已经从 SSE 的 128-bit（`float4`）演进到 AVX2 的 256-bit（`float8`）乃至 AVX-512 的 512-bit（`float16`）。

**为什么 Slide 5 特别强调指针 `A, B, C` 需要 128 位（16 字节）对齐？**

1. **硬件指令契约**：早期及部分对齐向量指令（如 SSE 的 `movaps` / `_mm_load_ps`）在硬件译码层强制要求有效地址满足 $\text{addr} \bmod 16 == 0$；若不满足，CPU 直接抛出通用保护异常（`SIGSEGV` / `#GP`）。
2. **避免缓存行分裂（Cache Line Split）**：L1 缓存以 64 字节（16 个 `float32`）为对齐块存储数据。如果一个 16 字节或 32 字节的向量加载地址未对齐，极可能横跨两条相邻的 64 字节缓存行（例如从字节偏移 56 读到偏移 71）。此时即使使用非对齐指令（`movups`），LSU（加载存储单元）也必须拆分为**两次独立的 L1 缓存读操作**并在移位器中拼接结果，导致吞吐量直接减半并引入额外延迟。
3. **工程实现**：在 C/C++（以及 Needle HW3 的 `AlignedMemory`）中，通常使用 `posix_memalign` 或 C++17 `aligned_alloc(64, bytes)` 按 64 字节缓存行边界对齐分配内存，同时使用编译器提示（如 `__builtin_assume_aligned(ptr, 16)` 或 `__restrict__`）确保编译器生成无别名冲突的对齐 SIMD 指令。

<div class="callout" markdown="1">
**算术强度检验：`vecadd` 为什么无法靠 SIMD 获得 $4\times$ 真实加速？**

对长度 $N$ 的 `float32` 向量执行 `C[i] = A[i] + B[i]`：
- **计算量**：$N$ FLOPs；
- **DRAM 流量**：读 `A`（$4N$ B）+ 读 `B`（$4N$ B）+ 写 `C`（$4N$ B，若启用 Write-Allocate 缓存策略甚至需先将 `C` 读入缓存再写回，达 $16N$ B）$\implies 12N\text{–}16N$ Bytes；
- **算术强度**：$\text{AI} = \frac{1}{12} \approx 0.083\text{ FLOP/Byte}$。

当数组装在 L1 缓存内（$N = 256$ 仅占 $3\text{ KB}$）时，L1 带宽极高，SIMD 确实带来接近 $4\times$ 的加速；但一旦 $N$ 扩大到千万级（超出 L3 缓存，落入 DRAM），`vecadd` 立刻撞上 DRAM 带宽墙，SIMD 只能让单核更快打满总线，无法突破 $B_{\text{DRAM}} / 12$ 的速率上限。这也正是后续必须研究高算术强度算子（GEMM）的原因。
</div>

### 3.2 Data Layout 与 Stride 零拷贝视图系统（Slides 6–7）

一维物理内存上表示 $D$ 维张量，最优雅的抽象是三元组 `(shape, strides, offset)`。任意逻辑坐标 $(i_0, i_1, \dots, i_{D-1})$ 对应的物理一维偏移为：

$$\text{idx}(i_0, i_1, \dots, i_{D-1}) = \text{offset} + \sum_{d=0}^{D-1} i_d \cdot \text{strides}[d]$$

常见张量视图操作在零拷贝（$O(1)$ 时间、$0$ 字节数据移动）下的元数据变换规则如下：

| 视图操作 | 原元数据（设行主序 $R \times C$，stride 为 $(C, 1)$，offset 为 $0$） | 变换后 `shape` | 变换后 `strides` | 变换后 `offset` | 是否连续（Compact） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **原始行主序** | $(R, C),\ (C, 1),\ 0$ | $(R, C)$ | $(C, 1)$ | $0$ | 是 |
| **列主序存储** | 同物理内存按列解释 | $(R, C)$ | $(1, R)$ | $0$ | 否（按行扫描跨步为 $R$） |
| **转置 `transpose(1, 0)`** | 交换步长与形状 | $(C, R)$ | $(1, C)$ | $0$ | 否（末维步长为 $C \neq 1$） |
| **切片 `A[r0:r1, c0::s]`** | 收缩形状、累加起始偏移、倍增步长 | $(r_1-r_0, \lceil\frac{C-c_0}{s}\rceil)$ | $(C, s)$ | $r_0 C + c_0$ | 否（$s>1$ 或子行截断） |
| **广播 `broadcast_to(R, C)`** | 对长度为 1 的源维度设步长为 $0$ | $(R, C)$ | $(0, 1)$ | $0$ | 否（重复读同一行） |

你可以直接在下方交互实验室中调节矩阵尺寸与视图操作，实时验证 Needle `NDArray` 的 `shape`、`strides`、`offset` 与物理索引计算：

<div data-widget="dlsys-stride-lab"></div>

**为什么非连续 Stride 是向量化的天敌？**

- SIMD `load_float4(ptr)` 要求四个待加载元素位于**连续相邻的物理地址** `ptr, ptr+1, ptr+2, ptr+3`（即最内层循环维度的 `stride == 1`）。
- 一旦对矩阵做了转置（最内维 `stride = C`）或隔点切片（`stride = 2`），逻辑相邻元素在物理内存中分散在多条不同的 Cache Line 上。CPU 无法用单条连续向量指令加载，只能退化为标量循环或昂贵的硬件 `gather` 指令（`vgatherdps`），同时导致硬件流式预取器失效与缓存行利用率暴跌（读取 64B 仅用其中 4B，有效带宽缩水 $16\times$）。
- **Needle 与 PyTorch 的工程折中**：切片、转置、广播等轻操作保持零拷贝（O(1)）；在真正进入底层 C++/CUDA 矩阵乘或逐元素内核前，通过 `is_compact()` 检查——若不连续，则先执行一次 $O(N)$ 的 `compact()` 拷贝将其重排为紧致连续内存，用一次线性拷贝换取计算内核的满速 SIMD 与缓存行利用。

### 3.3 OpenMP 多线程并行与伪共享陷阱（Slide 8）

Slide 8 在 SIMD 向量循环外部叠加 `#pragma omp parallel for`，实现了 **线程级并行（TLP）× 数据级并行（DLP/SIMD）** 的双重加速：

```c
void vecadd(float* A, float *B, float* C) {
  #pragma omp parallel for
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i * 4);
    float4 b = load_float4(B + i * 4);
    float4 c = add_float4(a, b);
    store_float4(C + i * 4, c); // 修正 Slide 8 原文中的排版笔误 C * 4 -> C + i * 4
  }
}
```

在工程落地 OpenMP 循环并行时，必须警惕两类底层硬件开销：
1. **线程同步与启动开销**：对于仅 64 次迭代（256 个 float）的极小数组，OpenMP 唤醒线程池与 Barrier 同步的延迟（数微秒）远超计算本身（几十纳秒），实际反而会变慢；OpenMP 仅在单线程工作量达到微秒乃至毫秒级时才产生净收益。
2. **伪共享（False Sharing）**：由于多核 CPU 以 **64 字节 Cache Line** 为单位维护缓存一致性（MESI 协议），如果调度策略设为 `schedule(static, 1)`，线程 0 写入 `C[0..3]`（16 B）而线程 1 写入 `C[4..7]`（16 B），两者恰好落在**同一条 64 字节缓存行**内。两个核心会不断使对方的 L1 缓存行失效（Invalidate），触发剧烈的总线乒乓效应。默认的大块静态划分（`schedule(static)` 按连续大片切分，并尽量对齐到 64 字节边界）可有效规避伪共享。

---

## 4. GEMM 优化阶梯：从 $O(N^3)$ 流量到 $O(N^2)$ 下界的逐级推导

现在进入本讲最核心的实战案例：计算方阵乘法 $C = A B^T$（$A, B, C \in \mathbb{R}^{n \times n}$，总计算量恒为 $2n^3$ FLOPs）。我们将沿着 Slides 10–17 的演进路线，逐级推导每一阶段的**精确访存流量、算术强度与硬件瓶颈迁移**。

### 4.1 阶段 0：朴素三重循环与访存灾难（Slides 10, 12）

```c
dram float A[n][n], B[n][n], C[n][n];
for (int i = 0; i < n; ++i) {
  for (int j = 0; j < n; ++j) {
    register float c = 0;
    for (int k = 0; k < n; ++k) {
      register float a = A[i][k]; // 每次 k+1 步长为 1（连续）
      register float b = B[j][k]; // 因为算的是 A * B^T，步长也为 1（连续）
      c += a * b;
    }
    C[i][j] = c;
  }
}
```

**细节一：为什么 Slide 10 刻意将公式写为 $C = \text{dot}(A, B^T)$？**
在常规行主序矩阵乘 `A[i][k] * B[k][j]` 中，随着最内层 `k` 递增，`B[k][j]` 每次跳跃一整行（步长 $n$ 个元素 = $4n$ 字节）。当 $n$ 较大时，每次读取 `B[k][j]` 几乎必然触发 Cache Miss，甚至在 $n$ 为 2 的幂次时引发严重的 **缓存组冲突（Set Associativity Conflict Thrashing）**。将其写为 `B[j][k]` 保证了最内层两个操作数都具备步长为 1 的空间局部性——即便如此，其时间局部性依然极差！

**细节二：定量代价与算术强度推导**
当 $n$ 较大（例如 $n = 2048$，单个矩阵占 $16\text{ MB}$，远超 L1/L2 缓存）时，内层循环扫描完一整行 `A[i][:]` 或 `B[j][:]` 之前旧数据就会被驱逐。在无缓存复用基准模型下：
- `A` 从 DRAM 加载次数：$n \cdot n \cdot n = n^3$ 个 `float`（$4n^3$ Bytes）；
- `B` 从 DRAM 加载次数：$n \cdot n \cdot n = n^3$ 个 `float`（$4n^3$ Bytes）；
- `C` 写回 DRAM 次数：$n^2$ 个 `float`（$4n^2$ Bytes，高阶可忽略）；
- **总 DRAM 加载代价**：$2 \cdot \text{dramspeed} \cdot n^3$（总访存量 $8n^3 + 4n^2 \approx 8n^3$ Bytes，属于 **$O(n^3)$ 级流量**！）；
- **DRAM 算术强度**：
  $$\text{AI}_{\text{vanilla}} = \frac{2n^3\ \text{FLOPs}}{8n^3\ \text{Bytes}} = 0.25\ \text{FLOP/Byte}$$

对照前面算出的单核 DRAM 脊点（$4.0\text{ FLOP/Byte}$）或整芯片脊点（$15\text{ FLOP/Byte}$），朴素 GEMM 的算术强度**低了 16 到 60 倍**，CPU 超过 93% 的时间都在苦等 DRAM 数据！

---

### 4.2 阶段 1：寄存器分块（Register Tiling，Slides 13–14）

要打破每读 2 个浮点数只做 1 次乘加的僵局，最直接的办法是在寄存器中同时维护一个大小为 $v_1 \times v_2$ 的输出累加子块 `c[v1][v2]`。

![Lecture 10 Slide 13：寄存器分块矩阵乘法。A 与 B.T 被切分为 (v1, v3) 与 (v3, v2) 的微块，加载到寄存器后累加计算 C 中 (v1, v2) 的寄存器驻留输出块](/assets/images/lec10_s13.png)

#### 精确访存量与寄存器占用推导

外层三重循环 `(i, j, k)` 的迭代次数分别为 $n/v_1$、$n/v_2$、$n/v_3$：

1. **$A$ 的总加载量**：每次 `(i, j, k)` 迭代加载子块 `A[i][k]`（大小 $v_1 \times v_3$）：
   $$\text{Loads}(A) = \frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} \cdot (v_1 v_3) = \frac{n^3}{v_2}$$
   **物理意义**：`a` 的每个元素被加载进寄存器后，参与了 `b` 中 $v_2$ 列的点积计算，复用倍率为 $v_2$。
2. **$B$ 的总加载量**：每次 `(i, j, k)` 迭代加载子块 `B[j][k]`（大小 $v_2 \times v_3$）：
   $$\text{Loads}(B) = \frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3} \cdot (v_2 v_3) = \frac{n^3}{v_1}$$
   **物理意义**：`b` 的每个元素加载一次，参与了 `a` 中 $v_1$ 行的点积计算，复用倍率为 $v_1$。
3. **总寄存器空间占用**：
   $$R_{\text{used}} = \underbrace{v_1 v_2}_{c\text{ 累加器}} + \underbrace{v_1 v_3}_{a\text{ 缓存}} + \underbrace{v_2 v_3}_{b\text{ 缓存}}$$
4. **总加载代价与算术强度**：
   $$\text{Load cost} = \text{dramspeed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right)$$
   $$\text{AI}_{\text{reg}} = \frac{2n^3\ \text{FLOPs}}{4\left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right)\ \text{Bytes}} = \frac{1}{2} \cdot \frac{v_1 v_2}{v_1 + v_2}\ \text{FLOP/Byte}$$

#### 两个极其关键的数学推论

- **推论 1：为什么 $v_3$ 应该取 $1$（外积微内核 / Outer-Product Microkernel）？**
  观察总加载量 $\frac{n^3}{v_2} + \frac{n^3}{v_1}$：其中**完全不包含 $v_3$**！无论 $v_3$ 取多大，都不会减少任何一次对 $A$ 或 $B$ 的读取；但增大 $v_3$ 却会线性浪费 $(v_1 + v_2)v_3$ 个稀缺寄存器。因此，取 **$v_3 = 1$** 将寄存器预算最大限度让渡给 $v_1 \times v_2$ 的输出累加器，是工业界 GEMM 微内核（如 OpenBLAS/BLIS 的 `micro-kernel`）的铁律——这正是 Slide 17 最终将 `ar[v1]` 与 `br[v2]` 写为一维向量的深层原因！
- **推论 2：固定寄存器总数 $R$ 下的最优长宽比**
  取 $v_3 = 1$，记有效累加器面积 $S = v_1 v_2$，要最小化加载流量 $n^3\left(\frac{1}{v_1} + \frac{1}{v_2}\right) = n^3 \frac{v_1 + v_2}{v_1 v_2}$。由均值不等式 $v_1 + v_2 \ge 2\sqrt{v_1 v_2}$，当且仅当 **$v_1 = v_2$（正方形分块）** 时取得最小流量：
  $$\text{AI}_{\text{reg, max}} = \frac{v}{4}\ \text{FLOP/Byte} \qquad (\text{当 } v_1 = v_2 = v)$$
  （在具备向量指令的真实 CPU 上，若 SIMD 向量宽度为 $W$，如 AVX2 的 $W = 8$，每个向量寄存器装 $W$ 个 `float`，则最优形态对应**寄存器数量上的近似正方形**，例如占用 $m_r \times (n_r / W)$ 个向量寄存器。）

```text
  v3 = 1 外积微内核（单次 k 迭代内的寄存器数据复用，以 v1=4, v2=8 为例）:

                      br[0..7] (仅需 1 个 256-bit YMM 向量寄存器!)
                     +---+---+---+---+---+---+---+---+
                     |b0 |b1 |b2 |b3 |b4 |b5 |b6 |b7 |
                     +---+---+---+---+---+---+---+---+
     ar[0] (广播) -> | c[0][0..7] += bcast(ar[0]) * br[0..7] | (YMM 累加器 0)
     ar[1] (广播) -> | c[1][0..7] += bcast(ar[1]) * br[0..7] | (YMM 累加器 1)
     ar[2] (广播) -> | c[2][0..7] += bcast(ar[2]) * br[0..7] | (YMM 累加器 2)
     ar[3] (广播) -> | c[3][0..7] += bcast(ar[3]) * br[0..7] | (YMM 累加器 3)

  => 每次 k 步仅从 L1 读 4 + 8 = 12 floats (48 B)，执行 4 × 8 × 2 = 64 FLOPs!
  => 寄存器级 AI = 64 / 48 = 1.33 FLOP/Byte（若是 6×16 则达 192 / 88 = 2.18 FLOP/Byte）
```

---

### 4.3 阶段 2：L1 缓存行感知分块（Cache Line Aware Tiling，Slides 15–16）

寄存器数量极少（AVX2 仅 16 个 YMM 寄存器，总计 512 B），单靠寄存器分块最多将流量压缩 $4\times\text{–}8\times$，仍远远无法把 DRAM 流量压到脊点之下。我们必须利用容量大两个数量级的 **L1 缓存（32 KB）** 构建第二道防线。

![Lecture 10 Slide 15：缓存行感知分块（L1 Cache Tiling），将 A 的 b1 × n 横向条带与 B.T 的 n × b2 纵向条带驻留于 L1 缓存，内层子过程 dot(a, b.T) 嵌套执行寄存器分块](/assets/images/lec10_s15.png)

#### DRAM 流量从 $O(n^3)$ 跃迁至 $O(n^2) + O(n^3/b_1)$ 的精确推导

观察 Slide 15–16 的循环结构：

```c
for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1][n] = A[i];      // 执行 n/b1 次，每次读 b1 * n 个 float
  for (int j = 0; j < n/b2; ++j) {
    l1cache float b[b2][n] = B[j];    // 执行 (n/b1)*(n/b2) 次，每次读 b2 * n 个 float
    C[i][j] = dot(a, b.T);            // 全部在 L1 内部完成，不再触发 DRAM 读取！
  }
}
```

1. **$A$ 的 DRAM $\to$ L1 总流量**：
   $$\text{Loads}_{\text{DRAM}}(A) = \frac{n}{b_1} \cdot (b_1 \cdot n) = n^2$$
   **质的飞跃**：矩阵 $A$ 的每一个元素在整个 $O(n^3)$ 矩阵乘法过程中，**仅从 DRAM 加载了整整 1 次**！$A$ 的主存流量从 $O(n^3)$ 彻底降维至理论下界 **$O(n^2)$**。
2. **$B$ 的 DRAM $\to$ L1 总流量**：
   $$\text{Loads}_{\text{DRAM}}(B) = \frac{n}{b_1} \cdot \frac{n}{b_2} \cdot (b_2 \cdot n) = \frac{n^3}{b_1}$$
   每加载一条 $b_1$ 行的 `a` 条带，会遍历整个 $B$ 一遍，因此整个矩阵 $B$ 总共从 DRAM 被读取 $n/b_1$ 遍，流量缩减了 $b_1$ 倍。
3. **总 DRAM 流量与算术强度**：
   $$\text{Bytes}_{\text{DRAM}} = 4\left(n^2 + \frac{n^3}{b_1}\right) \implies \text{AI}_{\text{DRAM}} = \frac{2n^3}{4\left(n^2 + \frac{n^3}{b_1}\right)} = \frac{1}{2\left(\frac{1}{n} + \frac{1}{b_1}\right)} \approx \frac{b_1}{2}\ \text{FLOP/Byte}$$
4. **两条硬约束（Slide 16）**：
   - **L1 容量不溢出约束**：条带 `a` 与 `b` 必须同时驻留 L1 缓存不被互相替换（Thrashing）：
     $$b_1 \cdot n + b_2 \cdot n < \frac{C_{\text{L1}}}{4\text{ bytes}}$$
   - **子块整除对齐约束**：为了无缝衔接内层寄存器分块，要求 $b_1 \bmod v_1 = 0$ 且 $b_2 \bmod v_2 = 0$。

<div class="callout" markdown="1">
**警惕条带分块的适用边界：当 $n$ 极大时怎么办？**

若 $C_{\text{L1}} = 32\text{ KB} = 8192$ 个 `float`，当 $n = 4096$ 时，哪怕仅取 $b_1 = b_2 = 1$，条带大小也达到 $(1+1)\times 4096 = 8192$ 个 `float`，L1 瞬间爆满！这就是为什么工业级 GEMM（及下方的深度推导 2）还会沿归约维 **$k$ 进行第三维分块（$b_3$）**，把条带截断为 $b_1 \times b_3$ 与 $b_2 \times b_3$ 的矩形块，使约束变为 $b_1 b_3 + b_2 b_3 + b_1 b_2 < C_{\text{L1}}/4$，彻底摆脱对矩阵总维度 $n$ 的依赖！
</div>

---

### 4.4 阶段 3：两级联合分块与数据打包布局（Putting It Together，Slide 17）

将 L1 缓存分块与 $v_3 = 1$ 的寄存器分块合体，得到 Slide 17 的两级完整架构：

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
          c += dot(ar, br.T);
        }
        // 最终将寄存器累加子块 c[v1][v2] 写回 C[i][j][x][y]
      }
  }
}
```

**精妙的打包内存布局（Packing）解析**：
注意 Slide 17 把 `A` 的四维布局从原本的 `[n/b1][b1][n]` 进一步重排成了 **`[n/b1][b1/v1][n][v1]`**（`B` 同理重排为 `[n/b2][b2/v2][n][v2]`）。为什么要把长度为 `v1` 的维度挪到最内侧（紧跟 `k` 之后）？
- 在最内层 `k` 循环中，微内核需要提取第 `k` 列的 `v1` 个元素 `ar[0..v1-1]`。
- 若按常规布局 `[b1][n]` 存放，这 `v1` 个元素分布在 `v1` 个不同的行上，彼此相距 $4n$ 字节，无法用单条 SIMD 指令加载，还会占用 `v1` 条独立的缓存行与硬件预取流。
- 经过 `[b1/v1][n][v1]` 打包后，`a[x][k][0..v1-1]` 在物理内存中**完全连续**，且 `k` 递增时按严格顺序流式读取——硬件预取器命中率接近 100%，单条对齐向量指令即可把整个 `ar` 送入寄存器！这就是 GotoBLAS / OpenBLAS / BLIS 中著名的 **Panel Packing** 技术（打包拷贝的开销仅为 $O(n^2)$，被 $O(n^3)$ 的计算完全摊薄）。

#### 四阶段性能账本全景对比

| 优化阶段 | DRAM 读取流量（float 计数） | L1 $\to$ 寄存器流量（float 计数） | DRAM 算术强度（FLOP/Byte） | 访存总代价模型 | 主要硬件瓶颈 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0. 朴素三重循环** | $2n^3$（$O(n^3)$） | — | $0.25$ | $2\cdot t_{\text{DRAM}} n^3$ | 严重卡在 DRAM 延迟与带宽 |
| **1. 仅寄存器分块** | $\frac{n^3}{v_2} + \frac{n^3}{v_1}$ | — | $\frac{v_1 v_2}{2(v_1+v_2)}$ | $t_{\text{DRAM}}(\frac{n^3}{v_2}+\frac{n^3}{v_1})$ | 受寄存器数上限限制，仍卡 DRAM |
| **2. 仅 L1 缓存分块** | $n^2 + \frac{n^3}{b_1}$ | $2n^3$（内层未分块） | $\approx \frac{b_1}{2}$ | $2 t_{\text{L1}} n^3 + t_{\text{DRAM}}(n^2+\frac{n^3}{b_1})$ | DRAM 缓解，但 L1 $\to$ 寄存器端口打满 |
| **3. L1 + 寄存器联合分块** | **$n^2 + \frac{n^3}{b_1}$** | **$\frac{n^3}{v_2} + \frac{n^3}{v_1}$** | **$\approx \frac{b_1}{2}$** | $t_{\text{L1}}(\frac{n^3}{v_2}+\frac{n^3}{v_1}) + t_{\text{DRAM}}(n^2+\frac{n^3}{b_1})$ | **双向喂饱，逼近 FMA 算力峰值** |

---

## 5. 普适方法论：从索引独立性推导数据复用（Slides 18–20）

Slide 18–19 将前述分块技巧提炼为一条高度通用、可直接驱动深度学习编译器（如 TVM、Halide、Triton）自动搜索调度空间的核心定律：

> **数据复用定理（Index-Independence Reuse Rule）**：
> 给定归约张量计算表达式（如 `C[i][j] = sum_k A[i][k] * B[j][k]`），若某输入张量 $T$ 的下标表达式**不依赖于某输出循环变量 $d$**，则将维度 $d$ 按因子 $v$ 分块（Tile）并把内层分块循环下沉至 $T$ 的加载语句之内，就能立刻获得针对张量 $T$ 的 **$v$ 倍加载复用**。

将其应用于 Slide 20 的二维卷积算子：

```c
Output[b][co][y][x] =
    sum(Input[b][k][y+ry][x+rx] * Weight[co][k][ry][rx], axis=[k, ry, rx])
```

一眼即可系统性地列出卷积算子的完整复用矩阵：

| 分块/下沉的循环维度 | 索引与之**无关**（可完全复用）的张量 | 产生的额外复用机制 | 对应硬件优化策略 |
| :--- | :--- | :--- | :--- |
| **`co`（输出通道）** | `Input[b][k][y+ry][x+rx]` | 输入特征图复用 $v_{co}$ 倍 | 类似 GEMM 的 $j$ 维分块 |
| **`b`（Batch Size）** | `Weight[co][k][ry][rx]` | 卷积核权重跨样本复用 $v_b$ 倍 | 大 Batch 提升卷积算术强度 |
| **`y, x`（输出空间坐标）** | `Weight[co][k][ry][rx]` | 权重复用 $v_y \cdot v_x$ 倍；**且 `Input` 存在滑动窗口空间重叠（Halo 复用）** | 寄存器空间分块 / Im2col GEMM |
| **`k, ry, rx`（归约维）** | `Output[b][co][y][x]` | 输出累加器驻留寄存器零写回 | 仅归约结束写回一次（类似 GEMM 的 $k$ 维） |

这完美衔接了下一讲（Lecture 11：卷积神经网络系统）的 Im2col 降维与直接分块卷积优化。

---

## 6. 深度推导与工程自测题

{% details 深度推导 1：AVX2 架构下寄存器分块的最优 (v1, v2, v3) 求解与 HW3 实战映射 %}
**问题**：某 x86 CPU 支持 AVX2（共有 $16$ 个 256-bit YMM 向量寄存器，每个可存 $8$ 个 `float32`），单核配备 $2$ 个 FMA 单元（每周期可发射 $2$ 条 256-bit FMA 指令，即 $32$ FLOPs/cycle），L1d 缓存每周期最多向寄存器提供 $2$ 次 256-bit 向量加载（$64\text{ Bytes/cycle}$）。
1. 请设计一个满足寄存器预算限制的 $v_1 \times v_2$ 外积微内核（$v_3 = 1$），使 L1 $\to$ 寄存器的算术强度足以喂饱双 FMA 单元。
2. 这一设计与 Needle HW3 中 `MatmulTiled`（分块大小 `TILE = 8`）有何异同？

**解答与推导**：
1. **确定 L1 缓存层的脊点**：
   - 双 AVX2 FMA 算力：$32\text{ FLOP/cycle}$；
   - L1d 峰值读带宽：$64\text{ Bytes/cycle}$（双读端口各 32 B）；
   - 因此 **L1 脊点**为：
     $$\text{AI}^*_{\text{L1}} = \frac{32\text{ FLOP/cycle}}{64\text{ Bytes/cycle}} = 0.5\text{ FLOP/Byte}$$
   （注：实际微架构中还需考虑 FMA 4–5 周期延迟导致的指令级并行度要求，通常需要至少 $8\text{–}10$ 个独立累加寄存器来填满 FMA 流水线隐藏延迟！）

2. **分配 16 个 YMM 向量寄存器（经典 GotoBLAS / OpenBLAS $6 \times 16$ 微内核）**：
   - 令 $v_1 = 6$，$v_2 = 16$（沿 $v_2$ 方向宽 $2$ 个 YMM 向量，即 $2 \times 8 = 16$ 个 `float`），$v_3 = 1$。
   - **累加器 `c[6][16]`**：占用 $6 \times 2 = \mathbf{12}$ 个 YMM 寄存器（`YMM0..YMM11`）。12 条独立依赖链完全隐藏了 4 周期 FMA 延迟（$2\text{ FMA/cycle} \times 4\text{ cycles} = 8 < 12$）。
   - **向量加载 `br[0..15]`**：占用 $\mathbf{2}$ 个 YMM 寄存器（`YMM12, YMM13`），每次 $k$ 迭代加载 2 条 256-bit 连续向量。
   - **标量广播 `ar[0..5]`**：复用剩余 $\mathbf{2}$ 个 YMM 寄存器（`YMM14, YMM15`）轮流执行 `vbroadcastss`（加载单个 float 并广播到 8 条通道），与 `br` 做 FMA。
   - **总寄存器占用**：$12 + 2 + 2 = 16$ 个 YMM 寄存器，**零寄存器溢出（Zero Register Spilling）**！
   - **检验算术强度与周期吞吐**：
     - 每次 $k$ 迭代计算量：$6 \times 16 \times 2 = 192\text{ FLOPs}$（共 $12$ 条 FMA 指令，需 $6$ 个时钟周期执行）；
     - 每次 $k$ 迭代 L1 加载量：$6 \times 4\text{ B} + 16 \times 4\text{ B} = 88\text{ Bytes}$（只需 2 次 256-bit 向量读 + 6 次标量广播读，共 8 次 L1 读操作，在双读端口下仅需 $4$ 个周期，完全被 $6$ 周期的 FMA 算术时间隐藏！）；
     - 实测 L1 级算术强度：$\text{AI}_{\text{L1}} = \frac{192}{88} \approx \mathbf{2.18\text{ FLOP/Byte}} \gg 0.5\text{ FLOP/Byte}$，成功进入 **Compute-Bound**，单核效率可达理论峰值的 $85\%\text{–}95\%$！

3. **与 Needle HW3 `MatmulTiled` 的联系**：
   在 HW3 C++ 后端中，我们将矩阵切分为 `TILE × TILE`（`TILE = 8`）的紧致子块，并调用 `AlignedDot(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out)`。通过 `__builtin_assume_aligned(..., 32)` 和 `__restrict__` 消除指针别名，GCC/Clang 的自动向量化器会将内部 `8×8` 子块乘加直接展开并映射到类似的 YMM 累加寄存器组上，从而比朴素三重循环提速数十倍。
{% enddetails %}

{% details 深度推导 2：当矩阵尺寸 n 远超 L1 容量时——三维分块 (b1, b2, b3) 与 O(n^3 / sqrt(M)) 通信下界 %}
**问题**：Slide 16 的二维条带分块要求 $b_1 n + b_2 n < M$（其中 $M$ 为 L1 缓存可容纳的浮点数个数）。若 $n = 8192$ 而 $M = 8192$（32 KB L1），连 $b_1 = b_2 = 1$ 都无法满足。如何通过对 $k$ 维引入第三维分块因子 $b_3$ 来解决此问题？并由此推导缓存容量为 $M$ 时的最小 DRAM 流量与最优算术强度。

**解答与推导**：
1. **引入 $k$ 维分块 $b_3$（3D Cache Blocking）**：
   将矩阵沿 $i, j, k$ 三个维度分别按 $b_1, b_2, b_3$ 切分，使工作集同时包含大小为 $b_1 \times b_3$ 的 $A$ 块、$b_2 \times b_3$ 的 $B$ 块与 $b_1 \times b_2$ 的 $C$ 块：
   ```c
   for (int i = 0; i < n/b1; ++i)
     for (int j = 0; j < n/b2; ++j) {
       l1cache float c[b1][b2] = 0;
       for (int k = 0; k < n/b3; ++k) {
         l1cache float a[b1][b3] = A[i][k];
         l1cache float b[b2][b3] = B[j][k];
         c += dot(a, b.T);
       }
       C[i][j] = c;
     }
   ```
2. **精确统计 DRAM 总访存量（读 + 写）**：
   - 读 $A$ 总量：$\frac{n}{b_1}\cdot\frac{n}{b_2}\cdot\frac{n}{b_3}\cdot (b_1 b_3) = \frac{n^3}{b_2}$；
   - 读 $B$ 总量：$\frac{n}{b_1}\cdot\frac{n}{b_2}\cdot\frac{n}{b_3}\cdot (b_2 b_3) = \frac{n^3}{b_1}$；
   - 写 $C$ 总量：$\frac{n}{b_1}\cdot\frac{n}{b_2}\cdot (b_1 b_2) = n^2$；
   - **总 DRAM 访存量（float 个数）**：
     $$Q(b_1, b_2, b_3) = \frac{n^3}{b_2} + \frac{n^3}{b_1} + n^2$$
3. **求解容量约束下的最优分块尺寸**：
   缓存容量约束为：
   $$b_1 b_2 + b_1 b_3 + b_2 b_3 \le M$$
   （注意此处约束**完全与矩阵总尺寸 $n$ 无关**！即使 $n = 10^6$ 依然成立。）
   若取正方形块 $b_1 = b_2 = b_3 = b$，则 $3b^2 \le M \implies b = \sqrt{M/3}$。代入流量公式得：
   $$Q_{\min} = \frac{2n^3}{\sqrt{M/3}} + n^2 = \Theta\!\left(\frac{n^3}{\sqrt{M}} + n^2\right)$$
4. **对比 $O(n^2)$ 与 Hong-Kung 理论下界**：
   - 当整个矩阵能装下缓存（$3n^2 \le M$）时，只需把 $A, B, C$ 各读写一次，流量达到绝对下界 **$3n^2 = O(n^2)$**。
   - 当矩阵远大于缓存（$n^2 \gg M$）时，Hong & Kung（STOC 1981）严格证明了任何基于标准乘加的矩阵乘法算法在容量为 $M$ 的快存上**必然产生至少 $\Omega\!\left(\frac{n^3}{\sqrt{M}}\right)$ 次慢存传输**！
   - 此时可达到的最高 DRAM 算术强度为：
     $$\text{AI}_{\max} = \frac{2n^3}{4 \cdot \left(2n^3 / \sqrt{M/3}\right)} = \frac{\sqrt{M/3}}{4}\ \text{FLOP/Byte}$$
   - 代入具体数值：对于 256 KB L2 缓存（$M = 65536$ floats），$\sqrt{M/3} \approx 148$，则 $\text{AI}_{\max} \approx 37\text{ FLOP/Byte}$，轻松越过绝大多数 CPU 的 DRAM 脊点（$4\text{–}15\text{ FLOP/Byte}$）！
{% enddetails %}

{% details 工程思考题 3（Slide 20 详解）：2D 卷积中的四类数据复用与空间 Halo 重叠定量计算 %}
**问题**：针对 Slide 20 给出的 2D 卷积公式：
$$\text{Output}[b, c_o, y, x] = \sum_{k=0}^{c_i-1} \sum_{r_y=0}^{K-1} \sum_{r_x=0}^{K-1} \text{Input}[b, k, y+r_y, x+r_x] \cdot \text{Weight}[c_o, k, r_y, r_x]$$
假设在缓存中对输出特征图沿空间维度分块为 $T_h \times T_w$、沿输出通道分块为 $T_{co}$、沿 Batch 分块为 $T_b$（步长 `stride = 1`，卷积核 $K \times K$）。请定量计算：
1. `Weight` 每次加载被复用了多少次？
2. `Input` 每次加载被复用了多少次？其中“空间滑动窗口重叠（Halo）”贡献了多大的额外复用倍率？

**解答与推导**：
1. **所需加载的输入与权重尺寸**：
   - 计算输出块 $(T_b, T_{co}, T_h, T_w)$ 所需的全部乘加次数（MACs，固定单个输入通道 $k$）：
     $$\text{MACs} = T_b \cdot T_{co} \cdot T_h \cdot T_w \cdot K^2$$
   - 所需加载的 `Weight` 元素个数（单通道 $k$）：
     $$N_W = T_{co} \cdot K^2$$
   - 所需加载的 `Input` 元素个数（单通道 $k$）：由于卷积核宽为 $K$，覆盖 $T_h \times T_w$ 的输出区域需要在四周包含边界扩张（Halo），输入块大小为 $(T_h + K - 1) \times (T_w + K - 1)$，故：
     $$N_I = T_b \cdot (T_h + K - 1) \cdot (T_w + K - 1)$$

2. **权重复用倍率（Weight Reuse）**：
   $$\text{Reuse}(W) = \frac{\text{MACs}}{N_W} = \mathbf{T_b \cdot T_h \cdot T_w}$$
   这正是索引独立性法则的直接体现：`Weight` 的下标与 `b, y, x` 均无关，因此复用倍率严格等于这三个维度分块因子的乘积。

3. **输入特征图复用倍率（Input Reuse = 通道复用 × 滑动窗口重叠复用）**：
   $$\text{Reuse}(I) = \frac{\text{MACs}}{N_I} = \underbrace{T_{co}}_{\text{输出通道复用}} \times \underbrace{\frac{T_h \cdot T_w \cdot K^2}{(T_h + K - 1)(T_w + K - 1)}}_{\text{空间滑动窗口重叠复用}}$$
   - **定量直觉**：取 $K = 3$（ResNet 最常见的 $3 \times 3$ 卷积）：
     - 若不做空间分块（$T_h = T_w = 1$），空间复用倍率为 $\frac{1 \cdot 1 \cdot 9}{3 \cdot 3} = 1\times$（毫无空间复用）。
     - 若做 $T_h = T_w = 8$ 的空间分块，空间复用倍率跃升为 $\frac{64 \times 9}{10 \times 10} = \mathbf{5.76\times}$！
     - 当 $T_h, T_w \gg K$ 时，空间重叠复用倍率渐近逼近 **$K^2 = 9\times$**——这意味着相比把滑动窗口直接展开复制的朴素 Im2col（会造成近 $K^2$ 倍的内存膨胀），直接分块卷积或隐式 GEMM（Implicit GEMM）能够额外节省近 $K^2$ 倍的输入特征图流量。
{% enddetails %}
