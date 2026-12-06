第 14 讲是 **CMU 10-414/714 深度学习系统**中从理论走向底层实现的关键桥梁：它把第 13 讲推导的卷积数学结构、第 11–12 讲的 CPU/GPU 缓存分块与 GEMM 优化，以及作业 HW3/HW4 中 Needle 框架的 `NDArray.as_strided()` / `compact()` / `Conv` 模块直接串联在一起。核心工程命题只有一个：**如何通过零拷贝步长视图（Stride View）将高维滑动窗口卷积精确规约（Lowering）为底层高度优化的 GEMM / Batched GEMM，同时看清隐式内存拷贝与显存带宽的真实代价。**

---

## 1. 全栈定位与学习地图：卷积算子的四代演进

在深度学习系统栈中，2D 卷积虽然数学定义只有一行七重求和，但在 CPU 与 GPU 上直接执行七重循环会导致灾难性的性能崩塌（Python 解释器下慢 $>2000\times$，即便在 C++ 中若不做分块与向量化，算术强度和缓存命中率也远不及 BLAS/cuBLAS 的 GEMM）。

因此，现代系统将卷积转化为矩阵乘法的演进路径非常清晰：

| 实现方案 | 核心计算形态 | 额外显存/内存工作区 | 核函数调用次数 | 硬件算术强度与缓存特性 | 相对 PyTorch 速度（课堂实测） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `conv_naive`** | 7 重标量循环 | $0$ | — | 解释器/标量指令开销主导，无 SIMD/Tensor Core | 慢 $>2000\times$ |
| **2. `conv_matrix_mult`** | $K^2$ 次较小 GEMM 累加 | $0$（切片视图若非连续则需局部拷贝） | $K^2$ 次 GEMM + 累加 | 归约内维仅为 $C_{\text{in}}$；输出张量被反复读写 $K^2$ 次 | 慢约 $2\text{--}3\times$ |
| **3. 显式 `conv_im2col`** | `as_strided` 6D 视图 $\to$ 拷贝展平 $\to$ **1 次大 GEMM** | **$O(N H_{\text{out}} W_{\text{out}} K^2 C_{\text{in}})$**（膨胀 $K^2$ 倍） | 1 次 `compact` + 1 次 GEMM | 归约内维扩大至 $K^2 C_{\text{in}}$，充分打满 BLAS/Tensor Core；但受显式 `im2col` 写读带宽拖累 | 慢约 $25\%$（已接近原生） |
| **4. 工业界 Implicit GEMM** | Threadblock 加载共享内存时实时计算坐标映射 | **$0$** | 1 次融合 GEMM Kernel | 兼具单次大 GEMM 高算术强度与零工作区显存开销（cuDNN / CUTLASS 主力） | 基准 $1.0\times$（最优） |

<div class="callout" markdown="1">
<strong>课程架构映射（Lecture 14 → HW3 &amp; HW4）</strong><br/>
本讲用 NumPy 的 `as_strided` + `.reshape()` 演示的流程，在你的 Needle 框架中完全一一对应：
<ul>
  <li><code>np.lib.stride_tricks.as_strided</code> $\Longleftrightarrow$ Needle <code>NDArray.as_strided(shape, strides)</code>（仅改元数据，零拷贝）；</li>
  <li>隐式触发拷贝的 <code>.reshape()</code> $\Longleftrightarrow$ Needle 必须显式调用 <code>.compact()</code> 后再 <code>.reshape()</code>；</li>
  <li>单次 <code>@</code> 矩阵乘 $\Longleftrightarrow$ Needle HW3 你亲手写的 CPU 分块 SIMD <code>MatmulTiled</code> / CUDA 共享内存 <code>MatmulKernel</code>。</li>
</ul>
</div>

---

## 2. 内存布局（NHWC vs NCHW）与硬件访存微观机制

卷积的性能绝不仅仅取决于浮点运算次数（FLOPs），**张量在物理内存中的主序排列（Memory Layout）**直接决定了缓存行（Cache Line）利用率、GPU 合并访存（Coalesced Memory Access）与 Tensor Core 矩阵指令的喂数效率。

### 2.1 激活张量 NHWC 与 NCHW 的物理内存对比

假设小批量张量形状为 $(N, H, W, C)$（NHWC）或 $(N, C, H, W)$（NCHW），元素类型为 `float32`（4 字节）：

```text
【NHWC 布局】 float Z[N][H][W][C]   元素步长 = (H·W·C, W·C, C, 1)
物理内存地址增长方向 ──────────────────────────────────────────────────►
| (n=0,y=0,x=0): c=0,1,...,C-1 | (0,0,1): c=0,1,...,C-1 | (0,0,2): ... |
|<────── 同一像素全部通道连续 ──────>|

【NCHW 布局】 float Z[N][C][H][W]   元素步长 = (C·H·W, H·W, W, 1)
物理内存地址增长方向 ──────────────────────────────────────────────────►
| (n=0,c=0): (0,0),(0,1),...,(H-1,W-1) | (n=0,c=1): (0,0),(0,1),...   |
|<──────── 同一通道全部空间像素连续 ────────>|
```

为什么不同算子偏爱不同布局？从硬件指令和缓存行粒度看一目了然：

1. **为什么卷积（尤其是 GPU Tensor Core）偏爱 NHWC？**
   - 卷积输出像素 $(n, y, x, c_{\text{out}})$ 需要沿 $(i, j, c_{\text{in}})$ 做归约求和，其中最内层正是输入通道 $c_{\text{in}}$。
   - 在 NHWC 下，同一空间位置 $(n, y+i, x+j)$ 的所有 $C_{\text{in}}$ 个通道**物理连续**。GPU Warp 可以直接用 128-bit 向量化加载指令（如 `LDG.E.128` 一次读 4 个 `fp32` 或 8 个 `fp16`）把通道维顺滑灌入 Shared Memory / Tensor Core 的 `MMA` 矩阵乘累加碎片（Fragment），无需跨步 gather 或在线转置。
   - 此外，当权重采用 **KKIO**（`[K, K, C_in, C_out]`）布局时，最内层两个维度是 `(C_in, C_out)`，与 `im2col` 展开后的最内维 `(K, K, C_in)` 天然对齐——权重只需**零拷贝** `.reshape(K*K*C_in, C_out)` 即可进入 GEMM！
2. **为什么 BatchNorm 偏爱 NCHW？**
   - 2D BatchNorm 对每个通道 $c$ 独立计算均值与方差：
     $$\mu_c = \frac{1}{N H W} \sum_{n=0}^{N-1}\sum_{y=0}^{H-1}\sum_{x=0}^{W-1} Z_{n,c,y,x}, \qquad \sigma_c^2 = \frac{1}{N H W} \sum_{n,y,x} (Z_{n,c,y,x} - \mu_c)^2$$
   - 在 NCHW 下，单个通道 $c$ 内部的 $H \times W$ 个像素在内存中完全连续，CPU/GPU 可以以 100% 的缓存行利用率流式扫描整个平面并做并行归约；而在 NHWC 下，访问同一通道相邻像素需要跨越步长 $C$，导致大量缓存行浪费与跨步访存开销。

### 2.2 权重布局对比：KKIO（本讲/Needle）vs OIKK（PyTorch）

| 框架/实现 | 激活张量布局 | 权重张量布局 | 展平为 GEMM 权重矩阵时的操作 |
| :--- | :--- | :--- | :--- |
| **Needle / `L14_ipynb.ipynb`** | `NHWC` | `KKIO` (`[K, K, C_in, C_out]`) | `weight.reshape(K*K*C_in, C_out)`（**零拷贝**，右乘矩阵 $B$） |
| **PyTorch / `L14_py.py`** | `NCHW` | `OIKK` (`[C_out, C_in, K, K]`) | `f.reshape(C_out, C_in*K*K).T`（零拷贝视图 + GEMM 标志 `transB=True`；注意输入展开内维顺序必须是 `(C_in, K, K)` 而非 `(K, K, C_in)`！） |

---

## 3. 步长（Stride）数学原理与零拷贝分块视图

任意 $d$ 维张量 $T$ 底层都是一段连续的一维线性字节数组 `data`。张量视图由三元组 $(\text{base\_ptr},\; \text{shape},\; \text{strides})$（以及 Needle 中的 `offset`）唯一定义，逻辑坐标 $(i_0, i_1, \dots, i_{d-1})$ 对应的物理字节偏移遵循仿射线性映射：

$$\text{byte\_addr}(i_0, i_1, \dots, i_{d-1}) = \text{base\_ptr} + \text{offset}_{\text{bytes}} + \sum_{k=0}^{d-1} i_k \cdot s_k$$

其中 $s_k$ 为第 $k$ 维的**字节步长**（在 NumPy 中单位为字节，`float32` 为元素步长 $\times 4$；而在 Needle 的 `NDArray` 中，`strides` 单位为**元素个数**，底层 C++/CUDA 内核按 `scalar_t*` 指针寻址）。

### 3.1 矩阵分块（Tiling）的步长推导

给定行主序矩阵 $A \in \mathbb{R}^{M \times N}$（元素步长 $(N, 1)$），欲将其切分为 $T \times T$ 小块组成的 4D 视图 $B \in \mathbb{R}^{(M/T) \times (N/T) \times T \times T}$，满足逻辑对应关系：

$$B[i, j, k, l] \equiv A[i \cdot T + k,\; j \cdot T + l]$$

将右侧代入 $A$ 的物理地址公式并按 $i, j, k, l$ 合并同类项：

$$\begin{aligned}
\text{idx}(i, j, k, l) &= (i \cdot T + k) \cdot N + (j \cdot T + l) \cdot 1 \\
&= i \cdot (T N) + j \cdot (T) + k \cdot (N) + l \cdot (1)
\end{aligned}$$

立即读出 4D 分块视图的精确元素步长：

$$\text{strides}_B = (T \cdot N,\; T,\; N,\; 1)$$

代入课堂 $6 \times 6$ 矩阵（$M=N=6, T=2$，`float32` 占 4 字节）：
- **新形状**：`(3, 3, 2, 2)`
- **元素步长**：`(2*6, 2, 6, 1) = (12, 2, 6, 1)`
- **字节步长**：`(48, 8, 24, 4)`

此时调用 `as_strided` **不移动任何字节**，底层物理内存仍是 `[0, 1, 2, 3, 4, 5, 6, 7, ...]`。直到调用 `C = np.ascontiguousarray(B)`（即 Needle 的 `.compact()`），系统才分配新缓冲区并按 4D 字典序遍历写入：

```text
原始 A (与视图 B 共享物理内存):
[ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, ... ]
  ▲   ▲                   ▲   ▲
  └─ Tile(0,0) 第0行      └─ Tile(0,0) 第1行（物理地址相隔 6 个元素！）

调用 C = np.ascontiguousarray(B) 后的物理内存:
[ 0,  1,  6,  7, |  2,  3,  8,  9, |  4,  5, 10, 11, | 12, 13, 18, 19, ... ]
|<─ Tile(0,0) ─>|<── Tile(0,1) ──>|<── Tile(0,2) ──>|<─── Tile(1,0) ───>|
新字节步长 C.strides = (48, 16, 8, 4)  （元素步长 = (12, 4, 2, 1)）
```

每个 $2 \times 2$ 分块在物理内存中完全相邻，CPU 只需单条向量指令即可把整个小块装入 SIMD 寄存器！你可以在下方交互实验室中亲自体验不同视图操作对 `shape`、`strides`、`offset` 与物理地址的影响：

<div data-widget="dlsys-stride-lab"></div>

---

## 4. 深度展开：`as_strided` 零拷贝 6D 滑动窗口构建与 Lowering 到 GEMM / Batched GEMM

本节完整展开本讲最核心的系统工程技巧：**如何用零拷贝步长代数构造 6D 滑动窗口张量 `(N, H_out, W_out, K, K, C_in)`，并将其 Lowering 为单次合并 GEMM 或 Batched GEMM。**

### 4.1 从 2D 单通道到 6D 多通道批处理的步长代数推导

先看 2D 情形（$H \times W$ 图像与 $K \times K$ 核，单位步长）。我们要构造 4D 视图 $B$，形状为 $(H_{\text{out}}, W_{\text{out}}, K, K)$，其中 $H_{\text{out}} = H - K + 1,\; W_{\text{out}} = W - K + 1$，满足：

$$B[y, x, i, j] \equiv A[y + i,\; x + j]$$

代入 $A$ 的步长 $(H_s, W_s)$ 并按 4 个索引拆项：

$$\text{addr}_B(y, x, i, j) = (y + i) H_s + (x + j) W_s = y \cdot H_s + x \cdot W_s + i \cdot H_s + j \cdot W_s$$

步长立刻得出：`strides_B = (Hs, Ws, Hs, Ws)`！对 $6 \times 6$ `float32` 数组（$H_s=24, W_s=4$）与 $K=3$，这对应课堂中的 `(4, 4, 3, 3)` 与 `(24, 4, 24, 4)`。多个逻辑窗口**别名（Alias）指向同一份物理像素**，内存占用仍只有 36 个浮点数：

```text
原始 6×6 物理缓冲区 A（仅 144 字节）:
Row 0: [ 0,  1,  2,  3,  4,  5]   ◀── B[0,0,:,:] 读取 (0..2, 0..2)
Row 1: [ 6,  7,  8,  9, 10, 11]   ◀── B[0,1,:,:] 读取 (0..2, 1..3)（与 B[0,0] 共享第 1、2 列！）
Row 2: [12, 13, 14, 15, 16, 17]   ◀── B[1,0,:,:] 读取 (1..3, 0..2)（与 B[0,0] 共享第 1、2 行！）
...
```

现在推广至一般 **4D NHWC 输入张量** $Z \in \mathbb{R}^{N \times H \times W \times C_{\text{in}}}$（步长元组为 $(N_s, H_s, W_s, C_s)$），并一次性纳入工程作业（HW4）所需的**卷积步幅（Stride）$S \ge 1$** 与 **空洞率（Dilation）$D \ge 1$**：

1. **输出空间尺寸**：
   $$H_{\text{out}} = \left\lfloor \frac{H - D(K - 1) - 1}{S} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W - D(K - 1) - 1}{S} \right\rfloor + 1$$
   （当 $S=1, D=1$ 时退化为课堂公式 $H - K + 1$ 与 $W - K + 1$。）

2. **6D 滑动窗口张量的目标逻辑语义**：
   $$\mathcal{V}[n, y, x, i, j, c] \equiv Z\big[n,\; y \cdot S + i \cdot D,\; x \cdot S + j \cdot D,\; c\big]$$
   其中 $0 \le n < N,\; 0 \le y < H_{\text{out}},\; 0 \le x < W_{\text{out}},\; 0 \le i,j < K,\; 0 \le c < C_{\text{in}}$。

3. **展开物理地址映射**：
   $$\begin{aligned}
   \text{addr}_{\mathcal{V}}(n, y, x, i, j, c) &= n \cdot N_s + (y \cdot S + i \cdot D) \cdot H_s + (x \cdot S + j \cdot D) \cdot W_s + c \cdot C_s \\
   &= n \cdot \underbrace{N_s}_{s_0} + y \cdot \underbrace{(S \cdot H_s)}_{s_1} + x \cdot \underbrace{(S \cdot W_s)}_{s_2} + i \cdot \underbrace{(D \cdot H_s)}_{s_3} + j \cdot \underbrace{(D \cdot W_s)}_{s_4} + c \cdot \underbrace{C_s}_{s_5}
   \end{aligned}$$

4. **精确得到 6D `as_strided` 构造参数**：
   - **Shape**：`(N, H_out, W_out, K, K, C_in)`
   - **Strides**：`(Ns, S * Hs, S * Ws, D * Hs, D * Ws, Cs)`

   当 $S = 1, D = 1$ 时，即得到课堂代码中的经典一行：
   ```python
   Ns, Hs, Ws, Cs = Z.strides
   V = np.lib.stride_tricks.as_strided(
       Z,
       shape=(N, H - K + 1, W - K + 1, K, K, C_in),
       strides=(Ns, Hs, Ws, Hs, Ws, Cs),
   )
   ```
   **注意一个关键工程优点**：由于直接复用 `Z.strides` 而不是硬编码 `(H*W*C, W*C, C, 1)`，即使输入的 `Z` 本身是一个非连续的切片视图或经过转置的张量，该公式在数学上依然**完全正确**（前提是满足边界条件，不会越界访问）。

### 4.2 Lowering 路径对比：单次合并 GEMM vs Batched GEMM

构造出 6D 视图 $\mathcal{V} \in \mathbb{R}^{N \times H_{\text{out}} \times W_{\text{out}} \times K \times K \times C_{\text{in}}}$ 后，卷积公式可写作对后三维 $(i, j, c)$ 的张量缩并：

$$O[n, y, x, c_{\text{out}}] = \sum_{i=0}^{K-1} \sum_{j=0}^{K-1} \sum_{c=0}^{C_{\text{in}}-1} \mathcal{V}[n, y, x, i, j, c] \cdot W[i, j, c, c_{\text{out}}]$$

这条缩并等式有两种核心的 GEMM Lowering 路线：

```text
                  Z: (N, H, W, C_in)  [物理内存: N·H·W·C_in]
                                 │
                   as_strided (0 字节拷贝，仅改元数据)
                                 ▼
              V_6D: (N, H_out, W_out, K, K, C_in)
                    ┌────────────┴───────────────────────┐
                    │                                    │
    [路径 A: 单次合并大 GEMM]                 [路径 B: Batched GEMM / 流式分批]
    compact() + reshape()                    保持 N 独立 (或按批块 B_chunk 切分)
                    ▼                                    ▼
  A_2D: (N·H_out·W_out, K²·C_in)           A_3D: (N, H_out·W_out, K²·C_in)
                    │                                    │
       × W_2D: (K²·C_in, C_out)                 对每个 n ∈ [0, N) 执行:
       (单次 cuBLAS SGEMM)                    Y[n] = A_3D[n] @ W_2D
                    ▼                         (cuBLAS StridedBatchedGEMM，strideB=0)
  Y_2D: (N·H_out·W_out, C_out)                           ▼
                    │                      Y_3D: (N, H_out·W_out, C_out)
                    └────────────┬───────────────────────┘
                   reshape (0 字节拷贝)
                                 ▼
                 Out: (N, H_out, W_out, C_out)
```

#### 路径 A：单次合并大 GEMM（Merged GEMM，`conv_im2col` 采用）

令矩阵维度 $M = N \cdot H_{\text{out}} \cdot W_{\text{out}}$，$K_{\text{gemm}} = K^2 C_{\text{in}}$，$N_{\text{gemm}} = C_{\text{out}}$：

$$A_{\text{2D}} \in \mathbb{R}^{M \times K_{\text{gemm}}}, \qquad W_{\text{2D}} \in \mathbb{R}^{K_{\text{gemm}} \times N_{\text{gemm}}}, \qquad Y_{\text{2D}} = A_{\text{2D}} W_{\text{2D}} \in \mathbb{R}^{M \times N_{\text{gemm}}}$$

- **优势**：
  1. **最大化的权重数据复用**：同一个权重矩阵 $W_{\text{2D}}$ 横跨全部 $N$ 张图像的所有空间像素被复用，算术强度在权重维度达到理论上限；
  2. **高 GPU SM 占用率**：当网络深层特征图较小（如 $H_{\text{out}}=W_{\text{out}}=7$）时，单张图仅 $M_1 = 49$ 行，远远不够填满 GPU 的上百个 SM；合并 $N=128$ 后 $M = 6272$，能充分切分出大量 Threadblock 铺满整卡。
- **致命瓶颈**：
  - 一次性物化整批 $A_{\text{2D}}$ 的峰值临时显存高达 $4 \cdot N H_{\text{out}} W_{\text{out}} K^2 C_{\text{in}}$ 字节！
  - 例如在 ResNet 浅层（$N=128, H=W=224, C_{\text{in}}=64, K=3$），单层 `im2col` 临时矩阵就需要：
    $$128 \times 222^2 \times (9 \times 64) \times 4\text{ B} \approx 14.5\text{ GB}$$
    直接引发 OOM！

#### 路径 B：Lowering 到 Batched GEMM（以及 Chunked Streaming GEMM）

保持批次维 $N$ 独立，将 6D 视图展平为 3D 张量：

$$A_{\text{3D}} \in \mathbb{R}^{N \times (H_{\text{out}} W_{\text{out}}) \times (K^2 C_{\text{in}})}, \qquad W_{\text{2D}} \in \mathbb{R}^{(K^2 C_{\text{in}}) \times C_{\text{out}}}$$

在 GPU 上可通过 `cublasGemmStridedBatchedEx`（设置左操作数批步长 `strideA = H_out * W_out * K^2 * C_in`，**右操作数批步长 `strideB = 0`** 广播共享权重矩阵 $W_{\text{2D}}$）并行发射 $N$ 个独立的矩阵乘：

```python
# NumPy / PyTorch 中的 Batched GEMM Lowering 等价写法（利用广播 @ 沿最后两维做批矩阵乘）
A_batched = np.ascontiguousarray(V).reshape(N, H_out * W_out, K * K * C_in)  # (N, M1, K_gemm)
W_2d = weight.reshape(K * K * C_in, C_out)                                    # (K_gemm, C_out)
out = (A_batched @ W_2d).reshape(N, H_out, W_out, C_out)                      # 广播 W_2d 到所有 N 个 batch
```

更进一步，为了消除 $14.5\text{ GB}$ 的显存峰值，推理与训练框架（如早期的 Caffe、PyTorch CPU/MPS 分块后端）常采用 **微批流式（Chunked / Per-Sample）Batched Lowering**：每次仅对 $G \ll N$ 张样本（例如 $G=1$ 或 $G=8$）物化 `im2col` 缓冲区（仅占用 $14.5 / 128 \approx 113\text{ MB}$），执行一次 GEMM 写入对应输出切片，立即复用同一块工作区处理下一组 $G$ 张样本：

| Lowering 策略 | 峰值工作区显存 | 单次 GEMM 形状 $(M, K_{\text{gemm}}, N_{\text{gemm}})$ | 适用场景 |
| :--- | :--- | :--- | :--- |
| **Merged GEMM** | $O(N H_{\text{out}} W_{\text{out}} K^2 C_{\text{in}})$ | $(N H_{\text{out}} W_{\text{out}},\; K^2 C_{\text{in}},\; C_{\text{out}})$ | 深层小特征图（$H_{\text{out}} W_{\text{out}}$ 较小）、Needle HW4 简洁实现 |
| **Strided Batched GEMM**（全量 `A_3D`） | $O(N H_{\text{out}} W_{\text{out}} K^2 C_{\text{in}})$ | $N \times (H_{\text{out}} W_{\text{out}},\; K^2 C_{\text{in}},\; C_{\text{out}})$ | 分组卷积（Group Conv，按组号 $g$ 设 `strideB > 0`）、深度可分离卷积 |
| **Chunked / Per-Sample GEMM** | **$O(G H_{\text{out}} W_{\text{out}} K^2 C_{\text{in}})$**（降低 $N/G$ 倍） | $\lceil N/G \rceil$ 次 $(G H_{\text{out}} W_{\text{out}},\; K^2 C_{\text{in}},\; C_{\text{out}})$ | 浅层高分辨率图像（如 $224\times 224$），显存受限设备 |

---

## 5. 为什么 6D 视图 `.reshape()` 必然触发拷贝？内存与算术强度分析

### 5.1 严格证明：二维步长无法表示重叠滑动窗口

很多初学者会问：既然 `B = as_strided(A, (4, 4, 3, 3), (24, 4, 24, 4))` 是零拷贝视图，为什么 `C = B.reshape(16, 9)` 不能继续保持零拷贝？

**反证法（以 2D 情形为例）**：假设存在某个 2D 步长元组 $(s_{\text{row}}, s_{\text{col}})$ 能零拷贝表示 `C[r, col]`，其中行号 $r = 4y + x$、列号 $\text{col} = 3i + j$。

1. 考察同一窗口内相邻两列 $\text{col}=0 \to 1$（即 $i=0, j=0 \to 1$）：物理偏移增量必须等于 $s_{\text{col}} = W_s = 4$ 字节。
2. 考察同一窗口内跨行交界 $\text{col}=2 \to 3$（即 $(i=0, j=2) \to (i=1, j=0)$）：
   - 按 2D 步长假设，物理偏移增量必须仍是 $s_{\text{col}} = 4$ 字节；
   - 但实际上从 $A[y, x+2]$ 跳到 $A[y+1, x]$，真实物理偏移增量为：
     $$H_s - 2 W_s = 24 - 8 = 16\text{ 字节} \ne 4\text{ 字节}$$
3. 矛盾！同样地，行维上从 $r=3$（$(y=0, x=3)$）跳到 $r=4$（$(y=1, x=0)$）物理增量为 $H_s - 3 W_s = 12$ 字节，也不等于 $r=0 \to 1$ 的 $W_s = 4$ 字节。

**结论**：只要被合并的相邻维度不满足连续性条件 $s_{k-1} = \text{shape}[k] \cdot s_k$，就**不存在任何仿射步长可以表达合并后的维度**。NumPy 的 `.reshape()` 在后台静默调用了 `np.ascontiguousarray()` 执行 $O(K^2)$ 全量物理拷贝；而在 Needle 中，为避免隐蔽的性能悬崖，设计上强制要求你先显式调用 `.compact()` 再 `.reshape()`。

### 5.2 Roofline 访存流量与算术强度定量对比

设 `float32` 占 4 字节，2D 卷积的总浮点运算量恒为：

$$\text{FLOPs} = 2 \cdot N \cdot H_{\text{out}} \cdot W_{\text{out}} \cdot C_{\text{out}} \cdot K^2 \cdot C_{\text{in}}$$

比较三种向量化实现产生的**全局内存（DRAM）读写字节总量**（忽略权重较小项，主要看激活与中间缓冲）：

1. **`conv_matrix_mult`（$K^2$ 次小 GEMM）**：
   - 每次循环读一次 $Z$ 的切片，并**读出再写回**整个累加输出张量 `out`：
     $$\text{Bytes}_{\text{loop-mm}} \approx 4 \cdot K^2 \cdot N H_{\text{out}} W_{\text{out}} \cdot (C_{\text{in}} + 2 C_{\text{out}})$$
   - 当 $C_{\text{out}} \gg C_{\text{in}}$（如第一层 $C_{\text{in}}=3, C_{\text{out}}=64$）时，反复读写 `out` 的流量 $2 K^2 C_{\text{out}}$ 极其浪费，且每次 GEMM 的内维 $C_{\text{in}}=3$ 太小，BLAS 根本无法填满向量流水线！

2. **显式 `conv_im2col`（1 次大 GEMM）**：
   - 额外增加一次 `compact()` 写 $A_{\text{2D}}$ + GEMM 读 $A_{\text{2D}}$，总流量：
     $$\text{Bytes}_{\text{im2col}} \approx 4 \cdot N H_{\text{out}} W_{\text{out}} \cdot \big(\underbrace{C_{\text{in}}}_{\text{读 } Z} + \underbrace{2 K^2 C_{\text{in}}}_{\text{写+读 } A_{\text{2D}}} + \underbrace{C_{\text{out}}}_{\text{写 } O}\big)$$
   - 对比可见：当 $C_{\text{out}}$ 较大时，显式 `im2col` 避免了 `out` 的 $2 K^2$ 次读写，且内维 $K^2 C_{\text{in}}$ 扩大 $K^2$ 倍，GEMM 效率大幅提升！但代价是必须支付 $2 K^2 C_{\text{in}}$ 的额外 DRAM 写读带宽与 $K^2$ 倍峰值显存。

3. **工业界 Implicit GEMM（cuDNN / CUTLASS）**：
   - 根本不分配 $A_{\text{2D}}$！在 GEMM Kernel 把分块（Tile）从 Global Memory 搬入 Shared Memory 的瞬间，每个线程根据逻辑行列号 $(m, k)$ 实时做整数除余反解出原始坐标：
     $$n = \left\lfloor \frac{m}{H_{\text{out}} W_{\text{out}}} \right\rfloor,\quad y = \left\lfloor \frac{m \bmod (H_{\text{out}} W_{\text{out}})}{W_{\text{out}}} \right\rfloor,\quad x = m \bmod W_{\text{out}}$$
     $$i = \left\lfloor \frac{k}{K C_{\text{in}}} \right\rfloor,\quad j = \left\lfloor \frac{k \bmod (K C_{\text{in}})}{C_{\text{in}}} \right\rfloor,\quad c = k \bmod C_{\text{in}}$$
   - 直接从 `Z[n, y+i, x+j, c]` 读入 Shared Memory，DRAM 流量逼近理论下界 $4 N H W C_{\text{in}} + 4 N H_{\text{out}} W_{\text{out}} C_{\text{out}}$，彻底消灭了 $2 K^2 C_{\text{in}}$ 额外流量与工作区显存！

---

## 6. 课堂脚本 `L14_py.py` 深度诊断与 Needle HW4 避坑指南

`L14_py.py` 是讲师在课堂上现场敲写的 NCHW 布局演示脚本，代码简短却包含了非常宝贵的**维度对齐陷阱**与**两处真实的现场手写 Bug**。逐行拆解它们能帮你在作业中避开最隐蔽的错误。

### 6.1 `sliding_window_view` 与 `transpose` 的维度顺序陷阱

在 `L14_py.py` 中，输入 `inp` 形状为 `(b, inc, w, h)`（NCHW 记法），权重 `f` 形状为 `(outc, inc, k, k)`（OIKK）。调用：

```python
inp_matmul = np.lib.stride_tricks.sliding_window_view(inp, (3, 3), axis=(2, 3))
```

`sliding_window_view` 内部底层正是调用了 `as_strided`！它把窗口维度追加到**最末尾**，生成形状为 `(b, inc, w-2, h-2, 3, 3)` 的零拷贝 6D 视图（对应 `einsum` 中的脚标 `biwhxy`）。

关键一步来了——为什么后续手工 GEMM 必须执行：

```python
inp_matmul_T = np.transpose(inp_matmul, axes=(0, 2, 3, 1, 4, 5))
# 形状变为: (b, w-2, h-2, inc, 3, 3)
```

而不是 `(0, 2, 3, 4, 5, 1)`？
- 因为权重 `f` 原始布局是 `(outc, inc, k, k)`，执行 `f.reshape(outc, k*k*inc)` 时，展平后的第 1 维按行主序排列为 **`(inc, k_w, k_h)`**！
- 因此左矩阵展平后的内维也必须严格是 **`(inc, k_w, k_h)`**（即把轴 `1` 放在轴 `4, 5` 之前），才能保证内积中每一个通道与核位置精确配对。
- 如果误写成 `axes=(0, 2, 3, 4, 5, 1)`，左矩阵内维顺序变成 `(k_w, k_h, inc)`，形状依然是 `3*3*inc`，`np.matmul` **不会报任何形状错误**，但算出来的数值完全是错乱的！这就是注释里警告的 *“otherwise the shape is correct, but the output values are wrong”*。

### 6.2 `L14_py.py` 中两处现场编码 Bug 精确定位与修正

1. **Bug 1（第 439 行：运算符优先级导致的负数形状崩溃）**：
   - 原代码：`reshaped_inp = inp_matmul_T.reshape(b* w-2* h-2, 3*3*inc)`
   - 问题：乘法优先级高于减法，`b * w - 2 * h - 2` 在 `b=1, w=32, h=32` 时算出 $32 - 64 - 2 = -34$，直接抛出 `ValueError: negative dimensions are not allowed`！
   - 修正：`reshaped_inp = inp_matmul_T.reshape(b * (w - 2) * (h - 2), 3 * 3 * inc)`（或直接 `-1`）。

2. **Bug 2（第 419–420 行：反向传播变量写错 + 漏掉 Padding 与卷积核翻转）**：
   - 原代码：
     ```python
     err_matmul = np.lib.stride_tricks.sliding_window_view(err, (3, 3), axis=(2, 3))
     grad = np.einsum("bowhxy, oixy -> biwh", inp_matmul, f, optimize=True)
     ```
   - 问题 A（代码笔误）：`einsum` 第一个参数误传了 `inp_matmul`（通道维为 `inc=8`），而不是刚构造好的 `err_matmul`（通道维为 `outc=16`），会触发尺寸不匹配报错；而且传入的 `err` 尺寸为 `(b, outc, w, h)` 而不是前向输出尺寸 `(b, outc, w-2, h-2)`。
   - 问题 B（数学遗漏）：对前向无填充卷积 $Y \in \mathbb{R}^{B \times C_{\text{out}} \times (W-K+1) \times (H-K+1)}$，上游梯度 $\bar{Y} = \frac{\partial \mathcal{L}}{\partial Y}$ 传回输入 $X$ 的梯度 $\bar{X} = \frac{\partial \mathcal{L}}{\partial X}$ 时，必须对 $\bar{Y}$ 四周补零 **`pad = K - 1`**，并且将卷积核在两个空间维度上**旋转 $180^\circ$（水平与垂直翻转 `f[:, :, ::-1, ::-1]`）**！
   - **经数值校验的精确修正版**：
     ```python
     # 设 upstream_grad 形状为 (b, outc, w-k+1, h-k+1)
     pad = k - 1
     err_padded = np.pad(upstream_grad, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
     err_win = np.lib.stride_tricks.sliding_window_view(err_padded, (k, k), axis=(2, 3))
     f_flipped = f[:, :, ::-1, ::-1]
     grad_inp = np.einsum("bowhxy, oixy -> biwh", err_win, f_flipped, optimize=True)
     ```

<div class="callout" markdown="1">
<strong>Needle HW4 <code>Conv</code> 算子工程检查清单</strong>
<ol>
  <li><strong>先 Padding 再 <code>as_strided</code></strong>：在 NHWC 上用 <code>Z.pad(((0,0), (p,p), (p,p), (0,0)))</code> 显式补零，切勿试图用步长模拟补零。</li>
  <li><strong>支持非 1 步幅 $S$</strong>：直接把 6D 步长设为 <code>(Ns, S*Hs, S*Ws, Hs, Ws, Cs)</code>，输出尺寸为 <code>(H_pad - K) // S + 1</code>。</li>
  <li><strong><code>compact()</code> 不可省略</strong>：Needle 的 <code>as_strided</code> 视图是非连续的，必须先 <code>.compact()</code> 再 <code>.reshape((N * H_out * W_out, K * K * C_in))</code>。</li>
  <li><strong>PyTorch 互操作校验</strong>：对照 <code>torch.nn.functional.conv2d</code> 时牢记 <code>NHWC ↔ NCHW</code>（<code>permute(0,3,1,2)</code>）与 <code>KKIO ↔ OIKK</code>（<code>permute(3,2,0,1)</code>）。</li>
</ol>
</div>

---

## 7. 深度推导与自测思考题

{% details 深度推导 1：带步长 S 与空洞率 D 的 6D as_strided 公式与内存越界严格检验 %}
**问题**：给定紧致（compact）NHWC `float32` 张量 $Z$，形状为 $(N=4, H=9, W=9, C_{\text{in}}=16)$，核尺寸 $K=3$，步幅 $S=2$，空洞率 $D=2$。
1. 计算输出空间尺寸 $(H_{\text{out}}, W_{\text{out}})$ 及 6D 视图的精确 `shape` 与字节 `strides`；
2. 证明该 6D 视图访问的**最大物理字节偏移**严格不超过 $Z$ 分配的合法字节范围 $[0,\; Z.\text{nbytes} - 4]$（避免 `as_strided` 灾难性越界读）。

**解答**：

**第 1 步：计算原张量 $Z$ 的字节步长（`itemsize = 4`）**
- $C_s = 1 \times 4 = 4\text{ B}$
- $W_s = 16 \times 4 = 64\text{ B}$
- $H_s = 9 \times 64 = 576\text{ B}$
- $N_s = 9 \times 576 = 5184\text{ B}$
- 总字节数：$Z.\text{nbytes} = 4 \times 5184 = 20736\text{ B}$，最后一个合法元素的起始字节偏移为 $20736 - 4 = 20732\text{ B}$。

**第 2 步：计算 6D 视图 `shape` 与 `strides`**
有效感受野尺寸为 $K_{\text{eff}} = D(K - 1) + 1 = 2(3 - 1) + 1 = 5$。故：
$$H_{\text{out}} = \left\lfloor \frac{9 - 5}{2} \right\rfloor + 1 = 3, \qquad W_{\text{out}} = \left\lfloor \frac{9 - 5}{2} \right\rfloor + 1 = 3$$
- 6D `shape` = `(4, 3, 3, 3, 3, 16)`
- 6D 字节 `strides` = $(N_s,\; S H_s,\; S W_s,\; D H_s,\; D W_s,\; C_s) = (5184,\; 1152,\; 128,\; 1152,\; 128,\; 4)$。

**第 3 步：最大物理字节偏移越界检验**
因为所有步长均为非负数，最大偏移在全部索引取最大值 $(n_{\max}, y_{\max}, x_{\max}, i_{\max}, j_{\max}, c_{\max}) = (3, 2, 2, 2, 2, 15)$ 时达到：
$$\begin{aligned}
\text{max\_offset} &= 3 \times 5184 + 2 \times 1152 + 2 \times 128 + 2 \times 1152 + 2 \times 128 + 15 \times 4 \\
&= 15552 + 2304 + 256 + 2304 + 256 + 60 \\
&= 20732\text{ B}
\end{aligned}$$
对应原张量逻辑坐标：
- $y_{\max} \cdot S + i_{\max} \cdot D = 2 \times 2 + 2 \times 2 = 8 = H - 1$
- $x_{\max} \cdot S + j_{\max} \cdot D = 2 \times 2 + 2 \times 2 = 8 = W - 1$

恰好落在最后一个合法元素 `Z[3, 8, 8, 15]`（起始字节 `20732`），零越界！在工程代码中，调用 `as_strided` 前最好始终用断言 `sum((d - 1) * s for d, s in zip(shape, strides)) <= Z.nbytes - Z.itemsize` 做安全护栏。
{% enddetails %}

{% details 深度推导 2：卷积反向传播（∇Z 与 ∇W）如何完全复用前向 im2col 与 Conv 算子？ %}
**问题**：设前向无填充、步幅 $S=1$ 的卷积为（NHWC + KKIO 布局）：
$$Y[n, y, x, o] = \sum_{i=0}^{K-1} \sum_{j=0}^{K-1} \sum_{c=0}^{C_{\text{in}}-1} Z[n, y+i, x+j, c] \cdot W[i, j, c, o]$$
给定上游伴随梯度 $\bar{Y} = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{N \times H_{\text{out}} \times W_{\text{out}} \times C_{\text{out}}}$，请从逐元素链式法则推导：
1. 权重梯度 $\bar{W} = \frac{\partial \mathcal{L}}{\partial W}$ 如何用单次 GEMM 表示；
2. 输入梯度 $\bar{Z} = \frac{\partial \mathcal{L}}{\partial Z}$ 为什么等价于对 $\bar{Y}$ 补零 $K-1$ 后与“空间翻转 + 通道转置的 $W$”做一次前向卷积。

**解答**：

**1. 权重梯度 $\bar{W}$ 的 GEMM 表达**
对每个元素 $W[i, j, c, o]$ 应用多元链式法则（求和遍历所有用到它的输出像素 $(n, y, x)$）：
$$\bar{W}[i, j, c, o] = \sum_{n=0}^{N-1} \sum_{y=0}^{H_{\text{out}}-1} \sum_{x=0}^{W_{\text{out}}-1} \bar{Y}[n, y, x, o] \cdot Z[n, y+i, x+j, c]$$
注意 $Z[n, y+i, x+j, c]$ 正是前向 6D 视图 $\mathcal{V}[n, y, x, i, j, c]$！把 $(n, y, x)$ 合并为行维 $M = N H_{\text{out}} W_{\text{out}}$，把 $(i, j, c)$ 合并为列维 $K_{\text{gemm}} = K^2 C_{\text{in}}$，则：
$$\bar{W}_{\text{2D}} = A_{\text{im2col}}^\top \cdot \bar{Y}_{\text{2D}} \in \mathbb{R}^{(K^2 C_{\text{in}}) \times C_{\text{out}}}$$
再零拷贝 `.reshape(K, K, C_in, C_out)` 即可！若要避免显式调用 `im2col`，它也可写作把 $N$ 视作归约通道的一次互相关卷积（这正是 Needle HW4 中 `Conv.gradient` 利用 `conv(X_perm, out_grad_perm)` 复用前向算子的由来）。

**2. 输入梯度 $\bar{Z}$ 的翻转卷积推导**
对每个输入元素 $Z[n, u, v, c]$，找出所有满足 $y + i = u,\; x + j = v$ 的有效输出索引 $(y, x)$ 与核索引 $(i, j)$：
$$\bar{Z}[n, u, v, c] = \sum_{o=0}^{C_{\text{out}}-1} \sum_{\substack{0 \le i < K \\ 0 \le u-i < H_{\text{out}}}} \sum_{\substack{0 \le j < K \\ 0 \le v-j < W_{\text{out}}}} \bar{Y}[n, u - i, v - j, o] \cdot W[i, j, c, o]$$
引入对 $\bar{Y}$ 在空间四周各补零 $P = K - 1$ 得到的张量 $\tilde{Y} \in \mathbb{R}^{N \times (H_{\text{out}}+2K-2) \times (W_{\text{out}}+2K-2) \times C_{\text{out}}}$，满足：
$$\tilde{Y}[n, r, s, o] = \begin{cases} \bar{Y}[n, r-(K-1), s-(K-1), o], & \text{若索引合法} \\ 0, & \text{否则} \end{cases}$$
作变量代换 $i' = (K - 1) - i,\; j' = (K - 1) - j$（当 $i \in [0, K-1]$ 时，$i' \in [0, K-1]$），则：
$$u - i = u + i' - (K - 1), \qquad v - j = v + j' - (K - 1)$$
代入梯度求和式立即得到标准前向卷积形式：
$$\bar{Z}[n, u, v, c] = \sum_{i'=0}^{K-1} \sum_{j'=0}^{K-1} \sum_{o=0}^{C_{\text{out}}-1} \tilde{Y}[n, u + i', v + j', o] \cdot \underbrace{W[K-1-i',\; K-1-j',\; c,\; o]}_{W_{\text{flip}}^\top[i', j', o, c]}$$
其中 $W_{\text{flip}}^\top$ 是将原权重 $W$ 沿第 0、1 维空间翻转 $180^\circ$，并交换第 2、3 维（$C_{\text{in}} \leftrightarrow C_{\text{out}}$）后的张量。这就严格证明了 **$\nabla_Z \mathcal{L} = \text{Conv}\big(\text{pad}(\bar{Y}, K-1),\; \text{flip}_{0,1}(W).\text{transpose}(2,3)\big)$**（若前向步幅 $S > 1$，还需先在 $\bar{Y}$ 的相邻像素间插入 $S - 1$ 个零，即空洞化 / dilation 操作）。
{% enddetails %}

{% details 自测思考题 3：ResNet 首层（C_in=3, K=7）vs 深层 1×1 瓶颈层（C_in=512, K=1），conv_matrix_mult 与 conv_im2col 谁更快？ %}
**问题**：对比以下两个真实 ResNet-50 典型层（均设 `float32`，$N=64$），从 DRAM 访存流量、GEMM 内维大小与峰值内存三个角度分析 `conv_matrix_mult` 与显式 `conv_im2col` 的胜负：
- **场景 A（ResNet 首层）**：$H=W=224,\; C_{\text{in}}=3,\; C_{\text{out}}=64,\; K=7,\; S=1$（假设已 pad 至输出 $224\times 224$）；
- **场景 B（ResNet 深层 $1\times 1$ 卷积）**：$H=W=14,\; C_{\text{in}}=512,\; C_{\text{out}}=2048,\; K=1,\; S=1$。

**解答**：

**场景 A（$C_{\text{in}}=3, C_{\text{out}}=64, K=7 \implies K^2=49$）**：
- **`conv_matrix_mult` 惨败**：
  1. 要发起 **49 次**独立 GEMM，每次 GEMM 的内维 $K_{\text{gemm}} = C_{\text{in}} = 3$ 极小，无法填满 AVX2/AVX-512 或 Tensor Core 流水线（算术强度极低，完全陷入内存受限）；
  2. 每次迭代都要读写整个输出张量 `out`（尺寸 $64 \times 224^2 \times 64 \times 4\text{ B} \approx 822\text{ MB}$），49 次累加产生惊人的 $2 \times 49 \times 822\text{ MB} \approx \mathbf{80.6\text{ GB}}$ 输出读写流量！
- **显式 `conv_im2col` 速度碾压，但显存代价巨大**：
  1. 内维合并为 $K^2 C_{\text{in}} = 49 \times 3 = 147$，单次 GEMM 计算效率极高；
  2. 输出张量仅写回 1 次（$822\text{ MB}$）；但 `im2col` 临时矩阵 $A_{\text{2D}}$ 大小为 $64 \times 224^2 \times 147 \times 4\text{ B} \approx \mathbf{1.89\text{ GB}}$，写+读流量 $3.78\text{ GB}$，仍比 `conv_matrix_mult` 的 $80.6\text{ GB}$ 少了 **20 倍以上**！因此速度远胜，生产环境则进一步用 Chunked GEMM 或 Implicit GEMM 消除 $1.89\text{ GB}$ 工作区。

**场景 B（$C_{\text{in}}=512, C_{\text{out}}=2048, K=1 \implies K^2=1$）**：
- 此时 $K=1$ 退化为纯通道投影：
  - `conv_matrix_mult` 仅执行 **1 次** GEMM（$i=0, j=0$），且切片 `Z[:, 0:H, 0:W, :]` 保持连续，**零额外内存拷贝**；
  - `conv_im2col` 构造 6D 视图 `(N, H, W, 1, 1, 512)` 也是连续的，NumPy `.reshape(-1, 512)` 检测连续性后同样**零拷贝**直接退化为单次 GEMM！
  - **结论**：在 $K=1$ 瓶颈层上，两者在数学与硬件执行层面完全等价，均达到单次大 GEMM 的硬件峰值算力（这也是 ResNet / MobileNet / ConvNeXt 大量使用 $1\times 1$ 卷积的核心系统原因之一）。
{% enddetails %}
