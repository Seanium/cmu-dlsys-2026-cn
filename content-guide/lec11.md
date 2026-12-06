在 Lecture 10 中，我们从 CPU 缓存层级、SIMD 向量化与分块技术出发，证明了**通用矩阵乘法（GEMM）**是硬件利用率最高的计算核心原语。然而，计算机视觉与空间信号建模面临的核心算子是**多通道二维卷积（Multi-channel 2D Convolution）**。Lecture 11 完成了从“算法直觉”到“线性代数降维与自动微分实现”的关键桥梁：不仅建立了多通道卷积的矩阵-向量视角与核心超参数（Padding / Stride / Grouping / Dilation）的数学模型，更揭示了如何通过 **`im2col`（Image-to-Column）** 与**转置卷积（Transposed Convolution）**将卷积的前向计算与反向梯度全部规约为高效 GEMM——这正是 Lecture 14 现场编程与 HW4 实现 ResNet9 的底层基石。

<div class="callout" markdown="1">
**本讲在 DLSys 全栈中的定位**
- **承上（Lecture 04 & 10）**：将自动微分的伴随算子（Adjoint / VJP）推广到高阶张量卷积，并把看似复杂的 7 重嵌套循环映射到 Lecture 10 优化的 Tiled GEMM 上。
- **启下（Lecture 14 & HW4）**：本讲推导出的 `NHWC` 内存布局、`im2col` 展开维度、以及带 `stride` / `padding` 的卷积反向 `dilate` + `flip` + `transpose` 公式，将直接转化为 Needle 框架中的 `ops.Conv` 源码。
</div>

---

## 一、为什么全连接层不适用于图像：参数、计算与归纳偏置

将一幅尺寸为 $H \times W \times C_{\text{in}}$ 的输入图像直接展平为向量 $x \in \mathbb{R}^{HWC_{\text{in}}}$ 送入全连接层，若输出同样保持空间分辨率与通道数 $H \times W \times C_{\text{out}}$，则全连接权重矩阵的规模为：

$$
\text{Params}_{\text{FC}} = (H W C_{\text{in}}) \cdot (H W C_{\text{out}}) = H^2 W^2 C_{\text{in}} C_{\text{out}}
$$

对于 Slide 6 给出的 $256 \times 256$ 单通道灰度图像映射到同尺寸隐藏层：
- **全连接层**：$256^4 = 4{,}294{,}967{,}296 \approx 4.29 \times 10^9$ 个参数（FP32 仅权重就占 **16 GB 显存**！）。
- **$3\times 3$ 单通道卷积**：仅需 $k^2 = 9$ 个参数（参数压缩比高达 **$4.77 \times 10^8$ 倍**）。

卷积通过两条强归纳偏置（Inductive Bias）彻底改写了参数与计算结构：
1. **空间局部性（Spatial Locality）**：每个输出位置 $(i, j)$ 仅与输入中 $k \times k$ 邻域相连，对应全连接大矩阵绝大多数元素强制置零（**稀疏化**）。
2. **空间权重共享（Weight Sharing）**：所有空间位置复用同一套滤波器参数 $W$，对应稀疏权重矩阵呈现**块双层 Toeplitz（Block Doubly-Toeplitz）结构**。

这一结构直接赋予卷积层**平移等变性（Translation Equivariance）**：若平移算子 $T_{\Delta}$ 将图像沿空间偏移 $\Delta$，在忽略边界填充效应时有：

$$
(T_{\Delta} x) * W = T_{\Delta}(x * W)
$$

也就是说，特征在输入图像中移动了多少像素，它在隐藏特征图中的激活响应就会同步移动多少像素，而不会像全连接层那样触发完全陌生的权重列。

### 严格辨析：信号处理“卷积” vs 深度学习“互相关”

在传统数字信号处理（Slide 14–15）中，二维离散卷积定义需要对滤波器做 $180^\circ$ 空间翻转：$(z *_{\text{DSP}} w)[i, j] = \sum_{a,b} z[i-a, j-b]\, w[a, b]$。而在深度学习框架（PyTorch、TensorFlow、Needle）中，前向算子实际计算的是**不翻转核的二维互相关（2D Cross-Correlation）**：

$$
y[i, j] = \sum_{a=0}^{k_h - 1} \sum_{b=0}^{k_w - 1} z[i + a,\, j + b]\, w[a, b]
$$

工程上之所以直接采用互相关，是因为卷积核 $w$ 是可学习参数——翻转与否只改变参数索引的排列顺序，不改变假设空间的表达能力；且省略翻转使前向访存地址单调递增，对缓存预取更友好。但务必牢记：**在反向传播求输入梯度 $\frac{\partial \mathcal{L}}{\partial x}$ 时，由于矩阵转置的数学必然性，核的 $180^\circ$ 空间翻转会重新出现！**

![Lecture 11 Slide 14：图像处理中的预定义卷积核（高斯模糊与 Sobel 梯度算子），深度卷积网络将手工设计滤波器替换为反向传播自动学习的滤波器](/assets/images/lec11_s14.png)

---

## 二、多通道 2D 卷积与张量内存布局：`NHWC` vs `NCHW`

### 2.1 从通道求和视角到矩阵-向量视角

给定批量大小 $N$、空间尺寸 $H \times W$、输入通道 $C_{\text{in}}$ 的输入张量，以及输出通道 $C_{\text{out}}$、核尺寸 $K_h \times K_w$ 的卷积核，多通道卷积有两种完全等价的数学写法：

1. **逐通道卷积再求和（Slide 16）**：
   $$
   z[n, :, :, s] = \sum_{r=0}^{C_{\text{in}}-1} x[n, :, :, r] * W[:, :, r, s]
   $$
2. **空间滑窗内的矩阵-向量乘积累加（Slide 17）**：将输入每个空间像素视为向量 $\mathbf{x}_{n, i, j} \in \mathbb{R}^{C_{\text{in}}}$，将卷积核每个空间偏移 $(a, b)$ 处的权重视为矩阵 $\mathbf{W}_{a, b} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$（或在行向量约定下为 $\mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$）：
   $$
   \mathbf{z}_{n, i, j} = \sum_{a=0}^{K_h - 1} \sum_{b=0}^{K_w - 1} \mathbf{W}_{a, b}\, \mathbf{x}_{n,\, i+a,\, j+b}
   $$

![Lecture 11 Slide 17：多通道卷积的矩阵-向量形式，直接对应每个像素位置上通道维度的连续向量与权重矩阵相乘累加](/assets/images/lec11_s17.png)

### 2.2 硬件级张量布局剖析：`NHWC` vs `NCHW`

同一 4D 激活张量在物理 DRAM（一维线性字节数组）中主要有两种排布方式：**`NCHW`（Channel-First，PyTorch 默认）** 与 **`NHWC`（Channel-Last，Needle / TensorFlow / cuDNN Tensor Core 首选）**。

假设单个样本（$N=1$）具有 $H=2, W=2, C=3$（通道记为 `R, G, B`，像素记为 $p_{00}, p_{01}, p_{10}, p_{11}$），其 DRAM 物理连续排布与步长（Strides）对比如下：

```text
1) NCHW (Channel-First)   strides = (H*W*C, H*W, W, 1) = (12, 4, 2, 1)
DRAM 地址递增 ──────────────────────────────────────────────────────────────────▶
| p00.R | p01.R | p10.R | p11.R | p00.G | p01.G | p10.G | p11.G | p00.B | p01.B | p10.B | p11.B |
└────────── Channel R ──────────┘└────────── Channel G ──────────┘└────────── Channel B ──────────┘
  ▲ 同一像素的 R/G/B 相隔 H*W 个元素（跨步访存，大分辨率下易触发 Cache Miss / TLB 抖动）

2) NHWC (Channel-Last)    strides = (H*W*C, W*C, C, 1) = (12, 6, 3, 1)
DRAM 地址递增 ──────────────────────────────────────────────────────────────────▶
| p00.R | p00.G | p00.B | p01.R | p01.G | p01.B | p10.R | p10.G | p10.B | p11.R | p11.G | p11.B |
└─────── 像素 p00 ──────┘└─────── 像素 p01 ──────┘└─────── 像素 p10 ──────┘└─────── 像素 p11 ──────┘
  ▲ 同一像素的向量 x_{ij} ∈ R^{C_in} 在内存中严格连续，单条 SIMD / Warp 事务即可整块加载！
```

| 对比维度 | `NHWC`（Channel-Last） | `NCHW`（Channel-First） |
| :--- | :--- | :--- |
| **物理内存步长（Strides）** | $(HWC,\; WC,\; C,\; 1)$ | $(CHW,\; HW,\; W,\; 1)$ |
| **单像素通道向量连续性** | **严格连续**（直接匹配 Slide 17 矩阵-向量视角） | 跨步 $H \times W$，不连续 |
| **Im2col 展开内存拷贝效率** | 每个滑窗包含 $K_h K_w$ 段连续的 $C_{\text{in}}$ 向量，拷贝指令少、Cache 局部性极佳 | 需跨 $C_{\text{in}}$ 个大步长平面拼接，小特征图易产生碎片访存 |
| **GPU Tensor Core 适配** | **原生最优**（cuDNN FP16/BF16/INT8 Tensor Core 要求沿 $C$ 维对齐到 8/16 元素，直接做 `mma` 指令） | 往往需要先隐式转置为 `NHWC` 再进 Tensor Core，引入额外带宽开销 |
| **逐通道算子性能（如 BatchNorm2d）** | 跨像素统计均值/方差时步长为 $C$，需借助向量归约 | 单通道平面完全连续，空间归约与 2D 滤波访存极顺畅 |
| **典型框架默认选型** | **Needle（本课程）**、TensorFlow / XLA、TFLite | **PyTorch**（同时支持 `memory_format=torch.channels_last` 切换至 `NHWC`） |

### 2.3 权重张量轴序约定（HW4 避坑指南）

不同教材与框架对 4D 卷积核 $W$ 的轴序命名极易混淆，必须在一开始就建立精确映射：

| 来源 / 框架 | 输入张量轴序 | 权重张量轴序 | 展平为 GEMM 矩阵时的形状 |
| :--- | :--- | :--- | :--- |
| **本讲 Slides（Slide 16）** | $(H, W, C_{\text{in}})$ | $(C_{\text{in}}, C_{\text{out}}, K_h, K_w)$ | —（理论记号） |
| **Needle（Lecture 14 & HW4）** | **`NHWC`** $(N, H, W, C_{\text{in}})$ | **`KKIO`** $(K_h, K_w, C_{\text{in}}, C_{\text{out}})$ | $(K_h K_w C_{\text{in}}) \times C_{\text{out}}$（**零转置直接 `reshape`**！） |
| **PyTorch (`nn.Conv2d`)** | **`NCHW`** $(N, C_{\text{in}}, H, W)$ | **`OIKK`** $(C_{\text{out}}, C_{\text{in}}, K_h, K_w)$ | $C_{\text{out}} \times (C_{\text{in}} K_h K_w)$（左乘权重） |

<div class="callout" markdown="1">
**为什么 Needle 选择 `NHWC` + `KKIO`？**
在 `NHWC` 布局下，将一个感受野窗口 $(K_h, K_w, C_{\text{in}})$ 展平后，最内层连续维度是 $C_{\text{in}}$，次内层是 $K_w$，最外层是 $K_h$。如果权重恰好按 `(K_h, K_w, C_in, C_out)` 存储，那么无需任何内存转置（`transpose`），直接调用零拷贝 `reshape((K_h * K_w * C_in, C_out))` 就能作为 GEMM 的右操作数矩阵 $W_{\text{mat}}$！
</div>

---

## 三、Im2col 矩阵乘法降维（Lowering Convolution to GEMM）

### 3.1 为什么不能直接写 7 重嵌套循环？

最朴素的多通道 2D 卷积包含 7 层循环：`for n in N: for h in H_out: for w in W_out: for c_out in C_out: for kh in K_h: for kw in K_w: for c_in in C_in:`。这种写法在现代 CPU/GPU 上效率极低（往往不足峰值算力的 1%–5%）：
- 每次乘加对应非连续的 4D 索引计算，编译器难以自动矢量化（SIMD）和寄存器分块；
- 无法直接复用厂商历时数十年极致调优的 BLAS / cuBLAS / CUTLASS 高性能矩阵乘内核。

Slide 28 提出的 **Version 2（把滤波器作为列向量，把输入滑窗按行排成矩阵）**，正是工业界最经典的卷积降维算法——**`im2col`（Image-to-Column，在 `NHWC` 行主序下也常称为 `im2row`）**。

### 3.2 4D 批量多通道 `im2col` 完整维度推导

给定输入 $X \in \mathbb{R}^{N \times H \times W \times C_{\text{in}}}$（已做完 Padding），权重 $W \in \mathbb{R}^{K_h \times K_w \times C_{\text{in}} \times C_{\text{out}}}$，输出空间尺寸为 $H_{\text{out}} \times W_{\text{out}}$。

对每一个样本 $n$ 和每一个输出空间坐标 $(i, j)$，提取对应的输入局部感受野窗口 $X[n,\; i\cdot s : i\cdot s + K_h,\; j\cdot s : j\cdot s + K_w,\; :]$（形状为 $K_h \times K_w \times C_{\text{in}}$），将其拉平为一行长度为 $K_h K_w C_{\text{in}}$ 的向量。所有 $N \cdot H_{\text{out}} \cdot W_{\text{out}}$ 个窗口堆叠起来，构成矩阵 $X_{\text{col}}$：

$$
X_{\text{col}} \in \mathbb{R}^{(N \cdot H_{\text{out}} \cdot W_{\text{out}}) \times (K_h \cdot K_w \cdot C_{\text{in}})}, \qquad
W_{\text{mat}} = \operatorname{reshape}(W) \in \mathbb{R}^{(K_h \cdot K_w \cdot C_{\text{in}}) \times C_{\text{out}}}
$$

整层多通道 2D 卷积彻底等价于**单次大型稠密矩阵乘法（GEMM）**：

$$
Y_{\text{mat}} = X_{\text{col}}\, W_{\text{mat}} \in \mathbb{R}^{(N \cdot H_{\text{out}} \cdot W_{\text{out}}) \times C_{\text{out}}}
$$

最后执行零拷贝 `reshape` 还原四维张量：$Y = \operatorname{reshape}(Y_{\text{mat}},\, (N, H_{\text{out}}, W_{\text{out}}, C_{\text{out}}))$。

```text
输入张量 X (N, H, W, C_in)         Im2col 展开矩阵 X_col                 权重矩阵 W_mat              输出矩阵 Y_mat
                                   [ M = N*H_out*W_out, K = Kh*Kw*Cin ]  [ K = Kh*Kw*Cin, N_c = Cout ] [ M, Cout ]
  ┌───────────┐
  │[patch 0,0]│─ ─ ─ ─ ─ ─ ─ ─ ─▶ ┌────────────────────────────────┐   ┌──────────────┐            ┌──────────────┐
  │ [patch 0,1]─ ─ ─ ─ ─ ─ ─ ─ ─▶ │ patch(0,0,0) 展平 (Kh*Kw*Cin)  │   │  W[0,0,:,:]  │            │ Y[0,0,0, :]  │
  │   ...     │                   │ patch(0,0,1) 展平 (Kh*Kw*Cin)  │ × │  W[0,1,:,:]  │     =      │ Y[0,0,1, :]  │
  └───────────┘                   │             ...                │   │     ...      │            │     ...      │
                                  │ patch(N-1,Ho-1,Wo-1) 展平      │   │ W[Kh-1,Kw-1] │            │Y[N-1,Ho-1,..]│
                                  └────────────────────────────────┘   └──────────────┘            └──────────────┘
                                                                                                           │ reshape
                                                                                                           ▼
                                                                                                   输出 Y (N, H_out, W_out, C_out)
```

### 3.3 零拷贝 Strided 视图预览（Lecture 14 核心技巧）

利用 NDArray 的步长元数据（`as_strided`），我们甚至可以先不复制数据、仅修改 `shape` 与 `strides` 就构造出逻辑上的 6D 滑窗张量 $(N, H_{\text{out}}, W_{\text{out}}, K_h, K_w, C_{\text{in}})$，再调用一次 `compact()` 物化为连续内存送入 GEMM：

```python
import numpy as np

def conv2d_im2col_nhwc(X: np.ndarray, W: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """
    NHWC + KKIO 布局下基于 as_strided + GEMM 的多通道 2D 卷积参考实现
    X: (N, H, W, C_in), W: (K_h, K_w, C_in, C_out)
    """
    N, H, W_in, C_in = X.shape
    K_h, K_w, C_in_w, C_out = W.shape
    assert C_in == C_in_w

    # 1. 在空间维 (H, W) 上零填充，通道维和 Batch 维不填充
    if padding > 0:
        X_pad = np.pad(X, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode="constant")
    else:
        X_pad = X

    H_out = (X_pad.shape[1] - K_h) // stride + 1
    W_out = (X_pad.shape[2] - K_w) // stride + 1

    # 2. 利用 as_strided 构造 6D 滑窗视图: (N, H_out, W_out, K_h, K_w, C_in)
    sN, sH, sW, sC = X_pad.strides
    view_shape = (N, H_out, W_out, K_h, K_w, C_in)
    view_strides = (sN, sH * stride, sW * stride, sH, sW, sC)
    X_6d = np.lib.stride_tricks.as_strided(X_pad, shape=view_shape, strides=view_strides)

    # 3. compact 并 reshape 为 2D 矩阵 X_col: (N * H_out * W_out, K_h * K_w * C_in)
    X_col = np.ascontiguousarray(X_6d).reshape(N * H_out * W_out, K_h * K_w * C_in)
    W_mat = W.reshape(K_h * K_w * C_in, C_out)

    # 4. 单次 GEMM + reshape 回 NHWC
    Y_mat = X_col @ W_mat
    return Y_mat.reshape(N, H_out, W_out, C_out)
```

### 3.4 显存开销账本与生产级演进：Explicit Im2col vs Implicit GEMM

显式构造 $X_{\text{col}}$ 有一个致命的硬件代价——**显存膨胀（Memory Footprint Amplification）**。由于相邻滑窗存在大量重叠像素，当 $s = 1$ 且 $H_{\text{out}} \approx H$ 时，$X_{\text{col}}$ 的元素总数约为原输入张量 $X$ 的 $K_h \cdot K_w$ 倍：
- 对 $3 \times 3$ 卷积，显存占用放大约 **$9\times$**；
- 对 $7 \times 7$ 首层卷积（如 ResNet 第一层），若 $s=1$ 将放大近 **$49\times$**（即便 $s=2$ 也有 $49/4 \approx 12.25\times$）！

同时，显式 `im2col` 需要先从 DRAM 读 $X$、写 $X_{\text{col}}$ 回 DRAM，再由 GEMM 从 DRAM 读回 $X_{\text{col}}$，白白多出一次庞大的全局内存读写往返。

因此，工业级库（cuDNN、CUTLASS、Triton）普遍采用 **Implicit GEMM（隐式矩阵乘）**：
- **核心思想**：**绝不在 Global Memory（HBM）中物化 $X_{\text{col}}$**！而是在 GEMM 的 Tiled Kernel 内部，当线程块（Thread Block）从 HBM 搬运输入分块（Tile）到片上 Shared Memory 时，直接根据坐标映射公式实时计算 `(n, h_out, w_out, kh, kw, c_in) -> (n, h_out*s + kh - p, w_out*s + kw - p, c_in)` 并取数。
- **额外算法家族**：除了 Im2col / Implicit GEMM，小卷积核（如 $3\times 3, s=1$）还可采用 **Winograd 算法**（将 $2\times 2$ 输出块的 $3\times 3$ 卷积乘法数从 36 降至 16，理论提速 $2.25\times$），而超大卷积核（如 $k \ge 11$）则可转至频域利用 **FFT（快速傅里叶变换）** 降低渐近复杂度。

---

## 四、Padding、Stride、Dilation 与 Grouped Conv 的精确数学

### 4.1 统一输出空间尺寸公式推导

设输入空间高度为 $H$（宽度 $W$ 完全对称）、双侧对称填充为 $p$、卷积核大小为 $k$、步幅为 $s \ge 1$、膨胀率为 $d \ge 1$（标准卷积 $d = 1$）。

**第一步：计算膨胀后的等效核跨度（Effective Kernel Size）**。
在核的 $k$ 个采样点之间共有 $k - 1$ 个间隔，膨胀率 $d$ 意味着相邻两个采样点中心间距为 $d$（中间插入 $d - 1$ 个零），因此实际覆盖的输入跨度为：

$$
k_{\text{eff}} = (k - 1) \cdot d + 1
$$

- 当 $d = 1$（标准卷积）：$k_{\text{eff}} = k$；
- 当 $k = 3, d = 2$（Slide 22 右图）：$k_{\text{eff}} = 2 \times 2 + 1 = 5$。

**第二步：计算可容纳的合法滑动位置数**。
填充后的输入总长度为 $H_{\text{pad}} = H + 2p$。第一个窗口占据 $[0,\; k_{\text{eff}} - 1]$，此后每向右滑动 1 步起点增加 $s$，最大合法起点下标满足 $m \cdot s + k_{\text{eff}} \le H + 2p$，即 $m_{\max} = \left\lfloor \frac{H + 2p - k_{\text{eff}}}{s} \right\rfloor$。加上起点 $m = 0$，总输出尺寸为：

$$
H_{\text{out}} = \left\lfloor \frac{H + 2p - d(k - 1) - 1}{s} \right\rfloor + 1
$$

**用统一公式立刻验证讲义中的全部图示**：
1. **Slide 19 左图（无填充）**：$H=4, k=3, p=0, s=1, d=1 \Rightarrow H_{\text{out}} = \lfloor (4 + 0 - 2 - 1)/1 \rfloor + 1 = 2$。
2. **Slide 19 右图（Same Padding）**：$H=4, k=3, p=1, s=1, d=1 \Rightarrow H_{\text{out}} = \lfloor (4 + 2 - 2 - 1)/1 \rfloor + 1 = 4$。
3. **Slide 20 右图（Strided Conv）**：$H=4, k=3, p=1, s=2, d=1 \Rightarrow H_{\text{out}} = \lfloor (4 + 2 - 2 - 1)/2 \rfloor + 1 = \lfloor 1.5 \rfloor + 1 = 2$。
4. **Slide 22 右图（Dilation $=2$）**：$H=4, k=3, p=1, s=1, d=2 \Rightarrow H_{\text{out}} = \lfloor (4 + 2 - 4 - 1)/1 \rfloor + 1 = 2$。

![Lecture 11 Slide 19：Padding 保持空间分辨率机制——当 s=1, d=1 且 k 为奇数时，设置 p=(k-1)/2 保证 H_out = H](/assets/images/lec11_s19.png)

由此可得一般情况下的 **Same Padding 条件**（令 $s = 1$ 且 $H_{\text{out}} = H$）：

$$
2p = d(k - 1) \implies p = \frac{d(k - 1)}{2}
$$

- 当 $d = 1$ 且 $k$ 为奇数时，退化为 Slide 19 的经典公式 $p = (k - 1)/2$；
- 当 $d > 1$ 时（如 Slide 22），必须将填充扩大 $d$ 倍（$k=3, d=2$ 需要 $p = 2$ 才能维持 $4\times 4$ 同尺寸输出）。

### 4.2 多层堆叠的感受野（Receptive Field）递推

为什么现代 CNN（如 VGG / ResNet）偏好堆叠多个 $3\times 3$ 卷积而不是使用单个大核（如 $7\times 7$）？我们可以用精确的感受野递推公式定量分析。

设第 $l$ 层特征图中单个像素对应原图的感受野边长为 $R_l$（初始输入层 $R_0 = 1$），前 $l-1$ 层的累积下采样倍率（Jump）为 $J_{l-1} = \prod_{i=1}^{l-1} s_i$（其中 $J_0 = 1$）。第 $l$ 层卷积核跨度为 $k_{\text{eff}, l} - 1 = d_l(k_l - 1)$，在原图坐标上每跨 1 格相当于 $J_{l-1}$ 个原图像素，因此：

$$
R_l = R_{l-1} + d_l (k_l - 1) \cdot J_{l-1}, \qquad J_l = J_{l-1} \cdot s_l
$$

**对比**：连续堆叠 3 层 $3\times 3$ 卷积（$s=1, d=1$）：
- $R_1 = 3,\; R_2 = 5,\; R_3 = 7$，与单层 $7\times 7$ 卷积拥有**完全相同的 $7\times 7$ 感受野**；
- 参数量对比（假设通道数均为 $C$）：3 层 $3\times 3$ 共 $3 \times (9 C^2) = 27 C^2$，而单层 $7\times 7$ 需要 $49 C^2$（节省 **45% 参数与 FLOPs**），且中间多出了两层非线性激活函数，表达能力更强！

### 4.3 分组卷积与深度可分离卷积的块对角结构

在 Slide 21 的分组卷积（Grouped Convolution）中，将输入与输出通道均分为 $G$ 组（要求 $G \mid C_{\text{in}}$ 且 $G \mid C_{\text{out}}$），每组仅在 $C_{\text{in}}/G \to C_{\text{out}}/G$ 内部做全通道卷积。在 Slide 17 的矩阵-向量视角下，每个空间偏移 $(a, b)$ 处的权重矩阵 $\mathbf{W}_{a, b} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$ 被约束为**块对角矩阵**：

$$
\mathbf{W}_{a, b} =
\begin{bmatrix}
\mathbf{W}_{a,b}^{(1)} & \mathbf{0} & \cdots & \mathbf{0} \\
\mathbf{0} & \mathbf{W}_{a,b}^{(2)} & \cdots & \mathbf{0} \\
\vdots & \vdots & \ddots & \vdots \\
\mathbf{0} & \mathbf{0} & \cdots & \mathbf{W}_{a,b}^{(G)}
\end{bmatrix},
\qquad \mathbf{W}_{a,b}^{(g)} \in \mathbb{R}^{(C_{\text{out}}/G) \times (C_{\text{in}}/G)}
$$

- **参数量与 FLOPs 缩减**：单层参数从 $K_h K_w C_{\text{in}} C_{\text{out}}$ 降至 $G \cdot K_h K_w \frac{C_{\text{in}}}{G}\frac{C_{\text{out}}}{G} = \frac{1}{G} K_h K_w C_{\text{in}} C_{\text{out}}$，**严格缩减 $G$ 倍**。
- **极端特例——深度卷积（Depthwise Conv）**：令 $G = C_{\text{in}} = C_{\text{out}}$，此时每个输入通道仅配 1 个 $k\times k$ 滤波器，通道间零交互；随后紧跟一个 $1\times 1$ 逐点卷积（Pointwise Conv）混合通道信息，即构成 MobileNet / ConvNeXt 的核心原语——**深度可分离卷积（Depthwise Separable Convolution）**。

---

## 五、卷积反向传播与转置卷积（Transposed Convolution）完整推导

在反向模式自动微分中，给定前向输出 $Z = \operatorname{conv}(X, W)$ 及上游标量损失对输出的伴随梯度 $\bar{Z} = \frac{\partial \mathcal{L}}{\partial Z}$（形状与 $Z$ 完全相同），我们需要严格推导并高效计算：
1. **输入梯度（Input Gradient / Data Grad）**：$\bar{X} = \frac{\partial \mathcal{L}}{\partial X}$
2. **权重梯度（Weight Gradient / Filter Grad）**：$\bar{W} = \frac{\partial \mathcal{L}}{\partial W}$

### 5.1 输入梯度 $\bar{X}$：从 1D Toeplitz 矩阵转置到一般 2D 转置卷积

![Lecture 11 Slide 26：1D 零填充卷积展开为 Toeplitz 矩阵乘积 \hat{W}x，其反向传播即为左乘转置矩阵 \hat{W}^T](/assets/images/lec11_s26.png)

**第一步：从 $s = 1$ 的 1D 情况洞察核心结构（Slides 26–27）**。
当 $x \in \mathbb{R}^5, w \in \mathbb{R}^3, p = 1, s = 1$ 时，$z = \widehat{W} x$ 的转置乘法 $\bar{x} = \widehat{W}^T \bar{z}$ 展开为：

$$
\begin{bmatrix} \bar{x}_1 \\ \bar{x}_2 \\ \bar{x}_3 \\ \bar{x}_4 \\ \bar{x}_5 \end{bmatrix}
=
\begin{bmatrix}
w_2 & w_1 & 0 & 0 & 0 \\
w_3 & w_2 & w_1 & 0 & 0 \\
0 & w_3 & w_2 & w_1 & 0 \\
0 & 0 & w_3 & w_2 & w_1 \\
0 & 0 & 0 & w_3 & w_2
\end{bmatrix}
\begin{bmatrix} \bar{z}_1 \\ \bar{z}_2 \\ \bar{z}_3 \\ \bar{z}_4 \\ \bar{z}_5 \end{bmatrix}
=
\operatorname{pad}(\bar{z}, 1) * [w_3,\; w_2,\; w_1]
$$

如果原始卷积**没有填充**（$p = 0$），例如 $x \in \mathbb{R}^5, w \in \mathbb{R}^3 \implies z \in \mathbb{R}^3$，则前向矩阵 $\widehat{W} \in \mathbb{R}^{3\times 5}$ 与转置矩阵 $\widehat{W}^T \in \mathbb{R}^{5\times 3}$ 为：

$$
\widehat{W} =
\begin{bmatrix}
w_1 & w_2 & w_3 & 0 & 0 \\
0 & w_1 & w_2 & w_3 & 0 \\
0 & 0 & w_1 & w_2 & w_3
\end{bmatrix}
\implies
\widehat{W}^T =
\begin{bmatrix}
w_1 & 0 & 0 \\
w_2 & w_1 & 0 \\
w_3 & w_2 & w_1 \\
0 & w_3 & w_2 \\
0 & 0 & w_3
\end{bmatrix}
$$

观察 $\widehat{W}^T \bar{z}$ 的每一行：$\bar{x}_1 = w_1 \bar{z}_1$，$\bar{x}_2 = w_2 \bar{z}_1 + w_1 \bar{z}_2$，$\bar{x}_3 = w_3 \bar{z}_1 + w_2 \bar{z}_2 + w_1 \bar{z}_3 \dots$ 这恰恰是给 $\bar{z}$ 两端各填充 $p_{\text{back}} = k - 1 = 2$ 个零（称为 **Full Convolution**）后再与翻转核 $[w_3, w_2, w_1]$ 做互相关！

推广至任意前向填充 $p$（当 $s = 1$）：前向在 $x$ 上每增 1 圈填充，相当于从 $\widehat{W}$ 的两端各裁掉 1 列，对应 $\widehat{W}^T$ 两端各裁掉 1 行，因此反向填充长度严格等于：

$$
p_{\text{back}} = k - 1 - p
$$

- 验证 $p = 0$（Valid Conv）$\implies p_{\text{back}} = k - 1$（Full Conv）；
- 验证 $p = (k - 1)/2$（Same Conv）$\implies p_{\text{back}} = (k - 1)/2$（仍为 Same Conv，正是 Slide 27 的情形！）。

**第二步：推广至带步幅 $s > 1$ 的卷积——为什么必须对 $\bar{z}$ 做零插值膨胀（Dilate）？**

设 $x \in \mathbb{R}^5, w \in \mathbb{R}^3, p = 0, s = 2$，此时输出 $z \in \mathbb{R}^2$：
- $z_1 = w_1 x_1 + w_2 x_2 + w_3 x_3$
- $z_2 = w_1 x_3 + w_2 x_4 + w_3 x_5$

写出对应的矩阵 $\widehat{W} \in \mathbb{R}^{2 \times 5}$ 及其转置 $\widehat{W}^T \in \mathbb{R}^{5 \times 2}$：

$$
\widehat{W} =
\begin{bmatrix}
w_1 & w_2 & w_3 & 0 & 0 \\
0 & 0 & w_1 & w_2 & w_3
\end{bmatrix}
\implies
\bar{x} = \widehat{W}^T \bar{z} =
\begin{bmatrix}
w_1 & 0 \\
w_2 & 0 \\
w_3 & w_1 \\
0 & w_2 \\
0 & w_3
\end{bmatrix}
\begin{bmatrix} \bar{z}_1 \\ \bar{z}_2 \end{bmatrix}
=
\begin{bmatrix}
w_1 \bar{z}_1 \\
w_2 \bar{z}_1 \\
w_3 \bar{z}_1 + w_1 \bar{z}_2 \\
w_2 \bar{z}_2 \\
w_3 \bar{z}_2
\end{bmatrix}
$$

将 $\bar{z} = [\bar{z}_1, \bar{z}_2]$ 相邻元素之间插入 $s - 1 = 1$ 个零，得到膨胀向量 $\tilde{z} = \operatorname{dilate}(\bar{z}, s-1) = [\bar{z}_1, 0, \bar{z}_2]$，再在其两端各填 $p_{\text{back}} = k - 1 - p = 2$ 个零得到 $[0, 0, \bar{z}_1, 0, \bar{z}_2, 0, 0]$，与翻转核 $[w_3, w_2, w_1]$ 以步幅 $1$ 做标准互相关：
- 窗口 1：$[0, 0, \bar{z}_1] \cdot [w_3, w_2, w_1] = w_1 \bar{z}_1$
- 窗口 2：$[0, \bar{z}_1, 0] \cdot [w_3, w_2, w_1] = w_2 \bar{z}_1$
- 窗口 3：$[\bar{z}_1, 0, \bar{z}_2] \cdot [w_3, w_2, w_1] = w_3 \bar{z}_1 + w_1 \bar{z}_2$
- 窗口 4：$[0, \bar{z}_2, 0] \cdot [w_3, w_2, w_1] = w_2 \bar{z}_2$
- 窗口 5：$[\bar{z}_2, 0, 0] \cdot [w_3, w_2, w_1] = w_3 \bar{z}_2$

**丝毫不差！** 这就是著名的**转置卷积（Transposed Convolution / Fractionally-Strided Convolution）**的数学实质：
> **步幅为 $s$ 的前向卷积的伴随算子，等价于对上游梯度 $\bar{z}$ 执行 $(s - 1)$ 零插值膨胀，再与“空间 $180^\circ$ 翻转 + 通道转置”后的卷积核做步幅为 $1$、填充为 $p_{\text{back}} = k - 1 - p$ 的标准卷积。**

**第三步：扩展至多通道 4D 张量（通道转置规则）**。
在 Slide 17 的矩阵-向量形式中，$\mathbf{z}_{i,j} = \sum_{a,b} \mathbf{W}_{a,b}\, \mathbf{x}_{i+a, j+b}$，对每个局部矩阵-向量乘积求伴随都会使 $\mathbf{W}_{a,b} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$ 转置为 $\mathbf{W}_{a,b}^T \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$。对应到 Needle 的 `KKIO` 权重张量 $W \in \mathbb{R}^{K_h \times K_w \times C_{\text{in}} \times C_{\text{out}}}$：

$$
W_{\text{back}} = \operatorname{transpose}\!\Big(\operatorname{flip}(W,\; \text{axes}=(0, 1)),\; (0, 1, 3, 2)\Big) \in \mathbb{R}^{K_h \times K_w \times C_{\text{out}} \times C_{\text{in}}}
$$

于是多通道 2D 输入梯度可写成简洁的纯卷积调用（假设 $H + 2p - k$ 能被 $s$ 整除）：

$$
\bar{X} = \operatorname{conv}\!\Big(\operatorname{dilate}(\bar{Z},\; \text{axes}=(1, 2),\; \text{dilation}=s-1),\; W_{\text{back}},\; \text{stride}=1,\; \text{padding}=k - 1 - p\Big)
$$

<div class="callout" markdown="1">
**HW4 边界余数陷阱：当 $(H + 2p - k) \bmod s \ne 0$ 时怎么办？**
例如 $H = 4, k = 3, p = 1, s = 2$（Slide 20 右图），前向输出 $H_{\text{out}} = \lfloor (4+2-3)/2 \rfloor + 1 = 2$，注意前向滑窗起点只走到 $0$ 和 $2$，填充后的最后一行（原图第 4 行右侧/底侧的某些零元素或边界像素）可能存在余数 $r = (H + 2p - k) \bmod s = 1$。
- 若使用 `dilate(Z_bar, s-1)`（末尾**不**补额外零，即长度 $(H_{\text{out}}-1)s + 1 = 3$），加上两侧 $p_{\text{back}} = 1$，反向卷积输出长度为 $3 + 2 - 3 + 1 = 3 \ne 4$！缺少的那 $r = 1$ 个边界位置（在 PyTorch `ConvTranspose2d` 中即参数 `output_padding`）梯度严格为 0，必须在右/下侧补零；
- **Needle HW4 的优雅实现**：在 Needle 中，`ops.dilate(Z_bar, axes=(1, 2), dilation=s-1)` 的定义会在**每个元素之后（包括最后一个元素之后）**都插入 $s - 1$ 个零，使长度变为 $H_{\text{out}} \cdot s = 4$！此时只需根据 $H$ 的精确尺寸，在必要时对反向卷积结果切片或调整填充即可完美对齐 $(N, H, W, C_{\text{in}})$。
</div>

### 5.2 权重梯度 $\bar{W}$：Im2col 转置与“以梯度为核”的卷积等价性

回到 Slide 28（Version 2）：前向计算可写作 $Y_{\text{mat}} = X_{\text{col}} W_{\text{mat}}$。根据矩阵乘法求导法则：

$$
\bar{W}_{\text{mat}} = X_{\text{col}}^T\, \bar{Y}_{\text{mat}} \in \mathbb{R}^{(K_h K_w C_{\text{in}}) \times C_{\text{out}}}
$$

其中 $\bar{Y}_{\text{mat}} = \operatorname{reshape}(\bar{Z},\; (N H_{\text{out}} W_{\text{out}},\, C_{\text{out}}))$。这是基于 `im2col` 直接求 $\bar{W}$ 的标准路径——只需再做一次 GEMM！

**更进一步：如何在 Needle 中直接调用 `ops.conv` 自身来计算 $\bar{W}$？（HW4 标准解法）**

写出 $\bar{W}$ 的分量求和定义（以 $s = 1$ 为例，对 $s > 1$ 先对 $\bar{Z}$ 执行 `dilate(s - 1)` 记为 $\tilde{Z}$）：

$$
\bar{W}[a, b, r, c] = \sum_{n=0}^{N-1} \sum_{i=0}^{H_{\text{out}}-1} \sum_{j=0}^{W_{\text{out}}-1} X_{\text{pad}}[n,\; i\cdot s + a,\; j\cdot s + b,\; r] \cdot \bar{Z}[n, i, j, c]
$$

观察上述求和的索引角色互换：
- 归约（求和）维度是 $n$（Batch）以及 $(i, j)$（空间滑动窗口）；
- 自由输出维度是 $(a, b)$（新输出的空间坐标！）、$r$（新输出的 Batch 维！）与 $c$（新输出的 Output Channel 维！）。

把 $X$ 的轴从 $(N, H, W, C_{\text{in}})$ 重排为 **$(C_{\text{in}}, H, W, N)$**（将 $C_{\text{in}}$ 当作“伪 Batch”，将 $N$ 当作“伪输入通道”），同时把 $\tilde{Z}$ 从 $(N, H_{\text{dil}}, W_{\text{dil}}, C_{\text{out}})$ 重排为 **$(H_{\text{dil}}, W_{\text{dil}}, N, C_{\text{out}})$**（将空间维当作“伪卷积核尺寸”，$N$ 当作“伪输入通道”，$C_{\text{out}}$ 当作“伪输出通道”）：

$$
\text{tmp} = \operatorname{conv}\!\Big(\underbrace{X.\text{transpose}(3, 1, 2, 0)}_{(C_{\text{in}},\; H,\; W,\; N)},\; \underbrace{\tilde{Z}.\text{transpose}(1, 2, 0, 3)}_{(H_{\text{dil}},\; W_{\text{dil}},\; N,\; C_{\text{out}})},\; \text{stride}=1,\; \text{padding}=p\Big)
$$

所得张量 `tmp` 的形状为 $(C_{\text{in}}, K_h, K_w, C_{\text{out}})$，最后做一次轴重排 `transpose(1, 2, 0, 3)` 即精确还原为 $\bar{W} \in \mathbb{R}^{K_h \times K_w \times C_{\text{in}} \times C_{\text{out}}}$！

### 5.3 卷积前向与反向三大算子统一速查表（`NHWC` + `KKIO` 约定）

| 计算阶段 | Im2col GEMM 形式 | 等价 `conv` 算子形式（Needle HW4） | 核翻转？ | 通道 / 轴变换 | 反向填充 / 膨胀 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **前向 $Z$** | $X_{\text{col}} W_{\text{mat}}$ | $\operatorname{conv}(X, W, s, p)$ | 否 | 无 | 填充 $p$，步幅 $s$ |
| **输入梯度 $\bar{X}$** | $\operatorname{col2im}(\bar{Y}_{\text{mat}} W_{\text{mat}}^T)$ | $\operatorname{conv}(\tilde{Z}, W_{\text{back}}, 1, p_{\text{back}})$ | **是**（轴 0, 1 翻转 $180^\circ$） | $W$ 交换 $C_{\text{in}} \leftrightarrow C_{\text{out}}$ | $\bar{Z}$ 膨胀 $s-1$；填充 $k-1-p$ |
| **权重梯度 $\bar{W}$** | $X_{\text{col}}^T \bar{Y}_{\text{mat}}$ | $\operatorname{conv}(X^{T_{3120}}, \tilde{Z}^{T_{1203}}, 1, p)^{T_{1203}}$ | 否 | $N$ 变为归约通道，$C_{\text{in}}$ 变为 Batch | $\bar{Z}$ 膨胀 $s-1$；保持原填充 $p$ |

---

## 六、深度推导与自测思考题

{% details 思考题 1：Roofline 视角下对比 1×1、3×3 与 Depthwise 3×3 卷积的算术强度（Arithmetic Intensity） %}
**题目**：设输入特征图尺寸为 $H \times W$，输入输出通道数均为 $C$，批量大小 $N$，元素数据类型为 FP16（每元素 2 Bytes），步幅 $s=1$ 且使用 Same Padding。忽略激活函数与偏置，分别推导以下三种卷积的**理论最小 DRAM 访存量（假设理想缓存无重复读取）**、**FLOPs（1 次 MAC 计 2 FLOPs）**及**算术强度（AI = FLOPs / Bytes）**，并判断在 NVIDIA H100（FP16 算力约 $989\text{ TFLOP/s}$，HBM3 带宽 $3.35\text{ TB/s}$，拐点 $\text{AI}^* \approx 295\text{ FLOP/Byte}$）上哪类算子最容易陷入带宽受限（Memory-Bound）？

1. 标准 $1 \times 1$ 卷积
2. 标准 $3 \times 3$ 卷积
3. Depthwise $3 \times 3$ 卷积（$G = C$）

---

**分步解答**：

在理想片上缓存复用假设下，每种算子需读入一次输入 $X$、读入一次权重 $W$、写出一次输出 $Y$，总访存字节数为 $B = 2 \cdot (\text{elems}(X) + \text{elems}(Y) + \text{elems}(W))$。

1. **标准 $k \times k$ 卷积**：
   - 计算量：$\text{FLOPs} = 2 \cdot N H W \cdot C^2 k^2$
   - 访存字节：$B = 2 \cdot (2 N H W C + k^2 C^2)$
   - 算术强度：
     $$
     \text{AI}_{\text{std}} = \frac{N H W C^2 k^2}{2 N H W C + k^2 C^2} = \frac{1}{\frac{2}{C k^2} + \frac{1}{N H W}}
     $$
   - 代入典型 ResNet 中层参数（$N=32, H=W=28, C=256$）：
     - **$1 \times 1$ 卷积（$k=1$）**：$\text{AI} \approx \frac{1}{2/256 + 1/25088} \approx 127.4\text{ FLOP/Byte}$（仍低于 H100 拐点 295，处于轻微带宽受限区）；
     - **$3 \times 3$ 卷积（$k=3$）**：$\text{AI} \approx \frac{1}{2/(256 \times 9) + 1/25088} \approx 1101\text{ FLOP/Byte} \gg 295$，**牢牢处于计算受限（Compute-Bound）区**，能充分跑满 Tensor Core！

2. **Depthwise $3 \times 3$ 卷积（$G = C, k = 3$）**：
   - 计算量：每个通道独立做 $3\times 3$ 卷积，$\text{FLOPs} = 2 \cdot N H W C \cdot k^2$
   - 访存字节：$B = 2 \cdot (2 N H W C + k^2 C)$
   - 算术强度：
     $$
     \text{AI}_{\text{dw}} = \frac{N H W C k^2}{2 N H W C + k^2 C} = \frac{k^2}{2 + \frac{k^2}{N H W}} < \frac{k^2}{2} = 4.5\text{ FLOP/Byte}
     $$

**工程结论**：
Depthwise $3\times 3$ 卷积的算术强度存在与批量大小 $N$ 和通道数 $C$ **完全无关的硬天花板 $k^2 / 2 = 4.5\text{ FLOP/Byte}$**！在 H100 这种高算存比 GPU 上，即使把 FLOPs 削减了 $C$ 倍，Depthwise 卷积也会被严重钉死在 **Memory-Bound** 区域（硬件算力利用率不足 2%），因此大模型与 GPU 视觉骨干网络常需要算子融合（如将 Depthwise Conv 与前后 Pointwise / GeLU 融合成单 Kernel）甚至增大核尺寸（如 ConvNeXt 采用 $7\times 7$ Depthwise，将天花板从 $4.5$ 提至 $24.5$）来缓解带宽瓶颈。
{% enddetails %}

{% details 思考题 2：手工推演带 Stride 与偶数输入尺寸的 2D 卷积反向传播（直击 HW4 边界对齐） %}
**题目**：考虑一个单样本、单通道 2D 卷积：输入 $X \in \mathbb{R}^{1 \times 4 \times 4 \times 1}$，卷积核 $W \in \mathbb{R}^{3 \times 3 \times 1 \times 1}$，前向参数 `stride = 2`、`padding = 1`。
1. 计算前向输出 $Z$ 的空间尺寸，并指出 $X$ 中哪些像素参与了 $Z$ 的计算、哪些边界元素被余数裁掉。
2. 写出利用 `ops.dilate`（Needle 语义：在每个元素**之后**插入 `dilation` 个零，长度为原长 $\times (\text{dilation}+1)$）计算输入梯度 $\bar{X}$ 与权重梯度 $\bar{W}$ 的精确形状演进与必要裁剪步骤。

---

**分步解答**：

1. **前向尺寸与滑窗落点**：
   - 填充后输入 $X_{\text{pad}}$ 尺寸为 $(4 + 2) \times (4 + 2) = 6 \times 6$（下标 $0..5$，其中原图 $X$ 占据下标 $1..4$）。
   - 由统一公式：$H_{\text{out}} = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = \lfloor 1.5 \rfloor + 1 = 2$，故 $Z$ 形状为 $(1, 2, 2, 1)$。
   - 滑窗起点仅取 $0$ 和 $2$，覆盖 $X_{\text{pad}}$ 的下标为 $[0, 1, 2]$ 和 $[2, 3, 4]$。注意：**$X_{\text{pad}}$ 的第 $5$ 行与第 $5$ 列（恰好全为右侧/底侧填充的 $0$）完全未参与前向计算**，原图 $X$ 的 16 个像素（下标 $1..4$）实际上全部参与了前向计算！
   - 余数 $r = (H + 2p - k) \bmod s = (4 + 2 - 3) \bmod 2 = 1$。

2. **Needle 语义下的 $\bar{X}$ 精确形状演进**：
   - 上游梯度 $\bar{Z}$ 形状：$(1, 2, 2, 1)$。
   - 执行 Needle `dilate(Z_bar, axes=(1, 2), dilation=1)`：由于在末尾也插入 1 个零，每个空间维从 $2$ 变为 $2 \times 2 = 4$（形如 $[\bar{z}_0, 0, \bar{z}_1, 0]$），得到 $\tilde{Z}$ 形状 $(1, 4, 4, 1)$。
   - 计算反向填充：$p_{\text{back}} = k - 1 - p = 3 - 1 - 1 = 1$。
   - 对 $\tilde{Z}$ 以 `stride = 1, padding = 1` 与翻转核 $W_{\text{back}}$ 卷积：输出空间尺寸为 $(4 + 2\times 1 - 3)/1 + 1 = 4$！
   - 核对第 4 个位置（下标 $3$）的值：由于 $\tilde{Z}$ 末尾补了 1 个 0，填充后的序列为 $[0, \bar{z}_0, 0, \bar{z}_1, 0, 0]$。
     - 窗口 0：$[0, \bar{z}_0, 0] \cdot [w_2, w_1, w_0] = w_1 \bar{z}_0$（对应 $X$ 下标 0，恰好是前向窗口 0 的第 1 列 $w_1$！）
     - 窗口 1：$[\bar{z}_0, 0, \bar{z}_1] \cdot [w_2, w_1, w_0] = w_2 \bar{z}_0 + w_0 \bar{z}_1$（对应 $X$ 下标 1！）
     - 窗口 2：$[0, \bar{z}_1, 0] \cdot [w_2, w_1, w_0] = w_1 \bar{z}_1$（对应 $X$ 下标 2！）
     - 窗口 3：$[\bar{z}_1, 0, 0] \cdot [w_2, w_1, w_0] = w_2 \bar{z}_1$（对应 $X$ 下标 3，即 $X_{\text{pad}}$ 下标 4！）
   - **完全吻合！** 无需任何裁剪即精确得到 $(1, 4, 4, 1)$。

3. **Needle 语义下的 $\bar{W}$ 精确形状演进**：
   - 注意 $\tilde{Z}$ 空间尺寸为 $4 \times 4$（末尾多出 $s - 1 = 1$ 个零），而真正对应有效滑窗跨度的“最小膨胀核”尺寸应为 $(H_{\text{out}} - 1)s + 1 = 3$。
   - 若直接拿 $(4, 4, 1, 1)$ 的 $\tilde{Z}$ 作为核去和填充后的 $X_{\text{pad}}$（$6\times 6$）做卷积，输出尺寸为 $(6 - 4)/1 + 1 = 3 = K_h$！让我们检验其第 3 个输出（对应 $w_2$）：它覆盖 $X_{\text{pad}}[2..5]$ 与 $[\bar{z}_0, 0, \bar{z}_1, 0]$ 点积，恰好为 $X_{\text{pad}}[2]\bar{z}_0 + X_{\text{pad}}[4]\bar{z}_1$，末尾那个 $0$ 正好把未参与前向计算的 $X_{\text{pad}}[5]$ 乘以零消去了！
   - **关键推论（HW4 必考边界条件）**：当且仅当 $H$ 能被 $s$ 整除且 $p = (k-1)/2$ 时，Needle 末尾补零的 `dilate` 与反向输出维度自动严丝合缝；更一般地，当 $H + 2p - K_h$ 的余数与 $s-1$ 不等时，需先将 `dilate` 后的 $\tilde{Z}$ 切片至 $(H_{\text{out}} - 1)s + 1$，再根据目标输出尺寸决定右侧补零量。
{% enddetails %}

{% details 思考题 3：证明 Im2col 显存膨胀系数，并比较深度可分离卷积与标准卷积的参数/计算节省比 %}
**题目**：
1. 给定输入 $X \in \mathbb{R}^{N \times H \times W \times C_{\text{in}}}$ 与核大小 $k \times k$、步幅 $s$、Same Padding 的卷积层，导出显式 `im2col` 矩阵 $X_{\text{col}}$ 相对于原输入 $X$ 的显存倍率表达式；说明为什么当 $s = 2$ 时显式 `im2col` 的显存压力大幅减轻。
2. 将一层标准 $k \times k$ 卷积（$C_{\text{in}} \to C_{\text{out}}$）分解为“Depthwise $k \times k$ 卷积 + Pointwise $1 \times 1$ 卷积”，推导总参数量与 FLOPs 的理论压缩比。

---

**分步解答**：

1. **Im2col 显存膨胀倍率**：
   - 原输入元素数：$E_X = N H W C_{\text{in}}$。
   - $X_{\text{col}}$ 的形状为 $(N H_{\text{out}} W_{\text{out}}) \times (k^2 C_{\text{in}})$，其中 $H_{\text{out}} \approx H / s,\; W_{\text{out}} \approx W / s$。
   - 显存倍率：
     $$
     \frac{E_{X_{\text{col}}}}{E_X} = \frac{N \cdot (H/s) \cdot (W/s) \cdot k^2 C_{\text{in}}}{N H W C_{\text{in}}} \approx \frac{k^2}{s^2}
     $$
   - 当 $k = 3, s = 1$ 时倍率为 $9\times$；而当 $s = 2$ 时倍率骤降至 $9/4 = 2.25\times$（因为滑窗跳格大幅减少了窗口重叠度，输出行数锐减为原来的 $1/4$）。

2. **深度可分离卷积（Depthwise Separable Conv）的压缩比**：
   - 标准卷积参数量（与每像素 MACs 成正比）：$P_{\text{std}} = k^2 C_{\text{in}} C_{\text{out}}$。
   - 深度可分离卷积参数量：Depthwise 层 $k^2 C_{\text{in}}$ + Pointwise 层 $1^2 C_{\text{in}} C_{\text{out}}$，总计 $P_{\text{sep}} = k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}$。
   - 压缩比（新 / 旧）：
     $$
     \frac{P_{\text{sep}}}{P_{\text{std}}} = \frac{k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}}{k^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{k^2}
     $$
   - 当 $k = 3, C_{\text{out}} = 256$ 时，$\frac{1}{256} + \frac{1}{9} \approx 0.115$，即参数与理论计算量直接降至标准卷积的 **11.5%（约 $8.7\times$ 压缩）**！但结合思考题 1 可知，在端侧带宽相对充裕或批处理极小的 CPU 上能兑现接近 $6\text{–}8\times$ 的实测加速，而在大吞吐 GPU 上需警惕 Depthwise 阶段的带宽受限问题。
{% enddetails %}
