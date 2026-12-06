本讲为 **CMU 10-414/714（2026 年秋季）第 14 讲：卷积网络实现（Convolutions Network Implementation）**（授课日期：10/8，讲师：Tim Dettmers）。本讲完全围绕工程实操展开，包含两份核心课堂代码：**交互式实现笔记（`L14_ipynb.ipynb`）**与**课堂现场编码脚本（`L14_py.py`）**，系统演示如何将卷积运算从朴素的七重循环逐步演进为基于矩阵乘法、`as_strided` 步长视图与 `im2col` / `sliding_window_view` / `einsum` 的高性能实现。

---

## 1. 实现笔记：实现高效卷积（`L14_ipynb.ipynb`）

本笔记将带你一步步构建一个相当高效的卷积算子。为了便于直观演示，课堂上我们使用原生 NumPy 实现；但在课程作业中，你需要完全使用自己编写的纯 C（以及 GPU）后端代码来实现这些操作。

### 1.1 卷积算法演进路线

这里我们将逐步构建几种基本的卷积实现方法——从最简单的全 `for` 循环算法，一路演进到仅需**单次矩阵乘法加维度重排（resize）操作**的算法。

### 1.2 内存存储顺序（Storage Order）

在我们此前开发的全连接网络中，隐层单元通常只需表示为向量 $z \in \mathbb{R}^n$，或者在表示整个小批量（minibatch）时表示为矩阵 $Z \in \mathbb{R}^{B \times n}$。但当我们转向卷积网络时，必须在隐层单元中引入额外的空间结构。通常的做法是将每个样本的隐层表示为一个三维数组，维度为 `height x width x channels`；在小批量情形下再增加一个批次维度。也就是说，我们可以把隐层激活值表示为如下四维数组：

```c++
float Z[BATCHES][HEIGHT][WIDTH][CHANNELS];
```

上述内存布局被称为 **NHWC 格式**（Number/Batch - Height - Width - Channel）。当然，隐层单元也可以采用其他布局。例如，PyTorch 默认采用 **NCHW 格式**（第二维索引通道，随后是高度和宽度），不过它在较新版本中也支持 NHWC。不同布局在性能上存在微妙却显著的差异：

- **NHWC 格式**通常在**卷积运算**中更快，因为它能更充分地利用硬件张量核心（Tensor Cores）；
- **NCHW 格式**通常在 **BatchNorm 运算**中更快，因为卷积网络中的 BatchNorm 需要对单个通道内的所有空间像素进行归约统计。

尽管较少被提及，卷积权重（滤波器 / filter）的存储顺序同样存在类似的权衡。卷积滤波器由核尺寸（kernel size，理论上高度和宽度方向的核尺寸可以不同，但实际中非常少见）、输入通道数和输出通道数决定。我们将按如下布局存储权重：

```c++
float weights[KERNEL_SIZE][KERNEL_SIZE][IN_CHANNELS][OUT_CHANNELS];
```

同样地，PyTorch 在这里也采用了不同的做法（据讲者判断并没有什么特别充分的理由，纯粹是历史遗留习惯），其权重存储顺序为 `OUT_CHANNELS x IN_CHANNELS x KERNEL_SIZE x KERNEL_SIZE`（即 OIKK）。

---

### 1.3 使用简单循环实现卷积（Convolutions with Simple Loops）

我们先从最简单的卷积算子实现入手。这里实现一个支持任意核尺寸但**不内建填充（padding）**的简化版本：如果需要 padding，只需显式构造一个已经填好边界的新 `ndarray` 即可。这意味着，对于一张 $H \times W$ 的输入图像和核尺寸为 $K$ 的卷积，我们将得到尺寸为 $(H - K + 1) \times (W - K + 1)$ 的输出特征图。

虽然某种意义上有点“作弊”，但我们会借助 PyTorch 作为参考实现来校验结果正确性。由于如前所述 PyTorch 使用 NCHW 格式（且权重布局也为 OIKK），而我们使用 NHWC 格式与 KKIO 权重布局，因此在参考实现中需要先对维度进行置换（permute），运算后再置换回来：

```python
import torch
import torch.nn as nn

def conv_reference(Z, weight):
    # NHWC -> NCHW
    Z_torch = torch.tensor(Z).permute(0,3,1,2)
    
    # KKIO -> OIKK
    W_torch = torch.tensor(weight).permute(3,2,0,1)
    
    # run convolution
    out = nn.functional.conv2d(Z_torch, W_torch)
    
    # NCHW -> NHWC
    return out.permute(0,2,3,1).contiguous().numpy()
```

下面构造测试张量并测试参考实现的输出形状与耗时：

```python
Z = np.random.randn(10,32,32,8)
W = np.random.randn(3,3,8,16)
out = conv_reference(Z,W)
print(out.shape)
```

```python
%%time
out = conv_reference(Z,W)
```

现在来看最朴素的卷积实现——完全使用七重 `for` 循环逐元素完成计算：

```python
def conv_naive(Z, weight):
    N,H,W,C_in = Z.shape
    K,_,_,C_out = weight.shape
    
    out = np.zeros((N,H-K+1,W-K+1,C_out));
    for n in range(N):
        for c_in in range(C_in):
            for c_out in range(C_out):
                for y in range(H-K+1):
                    for x in range(W-K+1):
                        for i in range(K):
                            for j in range(K):
                                out[n,y,x,c_out] += Z[n,y+i,x+j,c_in] * weight[i,j,c_in,c_out]
    return out
```

我们可以通过与 PyTorch 参考实现做差并求范数来检验其正确性：

```python
out2 = conv_naive(Z,W)
print(np.linalg.norm(out - out2))
```

结果完全正确，但毫不意外（毕竟没人会在解释型语言中实际运行七重循环），PyTorch 版本要**快得多**。不同机器结果略有差异，但在讲者的笔记本电脑上，朴素实现比 PyTorch 慢了 **2000 倍以上**：

```python
%%time
out2 = conv_naive(Z,W)
```

```python
%%time
out = conv_reference(Z,W)
```

---

### 1.4 将卷积转化为矩阵乘法（Convolutions as Matrix Multiplications）

显然，没有人会真正在 Python 中逐元素写卷积。下面看看如何显著提速。最简单也相当实用的一种加速思路，是将卷积写成**一系列矩阵乘法**。回想一下，核尺寸为 $K = 1$ 的卷积本质上等价于沿通道维度执行一次矩阵乘法。假设我们有如下 $1 \times 1$ 卷积：

```python
W1 = np.random.randn(1,1,8,16)
out = conv_reference(Z,W1)
print(out.shape)
```

那么我们可以仅用**单次**矩阵乘法实现该卷积：

```python
out2 = Z @ W1[0,0]
print(np.linalg.norm(out - out2))
```

```python
W1[0,0].shape
```

这里我们利用了 NumPy 的一个便捷特性：当对多维数组与二维矩阵执行矩阵乘法（`@`）时，NumPy 会将前导维度全部视为矩阵的行。也就是说，上述运算严格等价于：

```python
out2 = (Z.reshape(-1,8) @ W1[0,0]).reshape(Z.shape[0], Z.shape[1], Z.shape[2], W1.shape[3])
```

这一观察立刻启发了一种极其自然的通用卷积写法：我们只需在卷积核的两个空间维度 $i$ 和 $j$ 上循环，每次迭代用矩阵乘法完成对应偏移位置的通道投影并累加：

```python
def conv_matrix_mult(Z, weight):
    N,H,W,C_in = Z.shape
    K,_,_,C_out = weight.shape
    out = np.zeros((N,H-K+1,W-K+1,C_out))
    
    for i in range(K):
        for j in range(K):
            out += Z[:,i:i+H-K+1,j:j+W-K+1,:] @ weight[i,j]
    return out
    
```

我们来验证其正确性并测试性能（将 batch 大小提高到 100，让计算耗时更易于观测）：

```python
Z = np.random.randn(100,32,32,8)
W = np.random.randn(3,3,8,16)

out = conv_reference(Z,W)
out2 = conv_matrix_mult(Z,W)
print(np.linalg.norm(out - out2))
```

该实现同样精确无误，而且不出所料地**快了非常多**，性能已经开始具备与 PyTorch 一较高下的水准（在讲者的机器上仅慢约 2–3 倍）：

```python
%%time
out = conv_reference(Z,W)
```

```python
%%time
out = conv_matrix_mult(Z,W)
```

---

### 1.5 通过步长（Strides）操控矩阵布局

在用 `im2col` 实现卷积之前，我们先看一个与卷积无关的例子，它来自前几讲关于高效矩阵乘法的讨论。通常我们把矩阵存成二维数组：

```c++
float A[M][N];
```

在标准行主序（row-major）布局下，内存中依次连续存放矩阵的每一行（每行含 $N$ 个元素）。然而，回想为了更好利用现代 CPU 的缓存与向量指令，将矩阵按小型“分块（tile）”组织内存会极具优势，使 CPU 向量单元可以高效加载操作数：

```c++
float A[M/TILE][N/TILE][TILE][TILE];
```

其中 `TILE` 是一个小常数（如 4），使 CPU 向量处理器能够对 `TILE x TILE` 小块执行极高吞吐的运算。关键在于：按多维数组的标准行主序规则，这种四维布局会把每个 `TILE x TILE` 块内的元素**物理连续**地排布在内存中，从而可以极快地加载到缓存与寄存器中。

那么，究竟如何将普通二维矩阵转换为这种分块布局呢？你当然可以手写循环逐元素拷贝，但每尝试一种新的分块尺寸都要重写代码非常繁琐（而且为了速度还得用 C/C++ 实现）。这里我们展示如何利用 NumPy 的利器 `np.lib.stride_tricks.as_strided()`：它允许我们仅手动修改步长而不改动底层数据，从而构造新视图；随后再调用 `np.ascontiguousarray()` 将内存按新顺序物理连续排布。借助这一组合技巧，只需一两行 NumPy 代码即可相当高效地重排矩阵。

#### 示例：一个 $6 \times 6$ 的二维数组

为了看清具体机制，先构造一个 $6 \times 6$ 的 NumPy 数组：

```python
import numpy as np
n = 6
A = np.arange(n**2, dtype=np.float32).reshape(n,n)
print(A)
```

该数组在内存中按行存储。在 Python 中直接查看 NumPy 数组的底层原始内存其实颇费周折（NumPy 刻意阻止用户直接触碰裸内存），但我们可以借助 `ctypes` 查看其真实物理排布：

```python
import ctypes
print(np.frombuffer(ctypes.string_at(A.ctypes.data, A.nbytes), dtype=A.dtype, count=A.size))
```

前几讲中我们讨论过用 `strides`（步长）结构描述 $n$ 维数组在内存中的排布。例如，要访问二维数组的元素 `A[i][j]`，我们实际访问的内存偏移为：

```c++
A.bytes[i * strides[0] + j * strides[1]];
```

同理，对于三维张量，访问 `A[i][j][k]` 对应的内存位置为：

```c++
A.bytes[i * strides[0] + j * strides[1] + k * strides[2]];
```

对于行主序二维数组，其元素级步长为：

```c++
strides[0] = num_cols;
strides[1] = 1;
```

我们可以通过 `.strides` 属性查看刚才创建的数组步长：

```python
print(A.strides)
```

需要注意一个 NumPy 略显反直觉的约定：NumPy 的 `.strides` 以**字节数（bytes）**为单位，因此输出的数值都在上述元素步长的基础上乘了 4（因为 `float32` 占 4 字节）。

#### 使用步长对矩阵进行分块（Tiling）

现在考虑如何**仅通过修改步长**，构造 `A` 的分块视图。为简单起见，假设我们要按 $2 \times 2$ 分块，即将 `A` 变为形状为 `3 x 3 x 2 x 2` 的四维数组。此时的步长应当是多少？换句话说，访问 `A[i][j][k][l]` 时应如何索引原始内存？

- 递增第 0 维索引 `i`：在原矩阵中向下移动 2 行，故元素步长 `strides[0] = 12`；
- 递增第 1 维索引 `j`：在原矩阵中向右移动 2 列，故元素步长 `strides[1] = 2`；
- 递增第 2 维索引 `k`（块内行号）：向下移动 1 行，故元素步长 `strides[2] = 6`；
- 递增第 3 维索引 `l`（块内列号）：向右移动 1 列，故元素步长 `strides[3] = 1`。

下面调用 `np.lib.stride_tricks.as_strided()` 创建这一视图。该函数基于原数组同一块内存，按指定的 `shape` 和 `strides` 生成新视图——**不发生任何内存拷贝**，因而极其高效。但也必须格外小心：它直接构造裸内存视图，一旦形状或步长计算有误，极易越界读取非法内存。

```python
B = np.lib.stride_tricks.as_strided(A, shape=(3,3,2,2), strides=np.array((12,2,6,1))*4)
print(B)
```

阅读多维 NumPy 数组的打印输出并不直观，但仔细观察可以看到，`B` 确实把矩阵拆成了一个个 $2 \times 2$ 的子块。不过，如果我们再次检查其原始物理内存，就能证实该调用并未改变底层数据排布：

```python
print(np.frombuffer(ctypes.string_at(B.ctypes.data, size=B.nbytes), B.dtype, B.size))
```

```python
B.strides
```

为了真正重排物理内存，使底层矩阵变为连续/紧致（contiguous/compact）布局（这正是高效矩阵乘法所需要的），我们可以调用 `np.ascontiguousarray()`：

```python
C = np.ascontiguousarray(B)
print(np.frombuffer(ctypes.string_at(C.ctypes.data, size=C.nbytes), C.dtype, C.size))
```

可以看到，`C` 的底层内存已经按分块紧致顺序重新排布好了，查看其 `.strides` 属性也能印证这一点：

```python
print(C.strides)
```

---

### 1.6 基于 `im2col` 的卷积实现（Convolutions via `im2col`）

现在我们来看真正工业级的卷积实现思路——它的速度最终将逼近 PyTorch 的原生实现。核心目标是将整个卷积所需的全部计算打包为**单次矩阵乘法**，从而直接复用我们在普通矩阵乘法上所做的全部底层优化。

实现这一目标的关键算子称为 **`im2col`**，它把四维特征图张量“展开（unfold）”为正好适合通过矩阵乘法完成卷积的二维形态。在进入四维多通道情形前，先用前面相同的 $6 \times 6$ 二维数组热身：

```python
A = np.arange(36, dtype=np.float32).reshape(6,6)
print(A)
```

考虑用一个 $3 \times 3$ 卷积核对它做卷积：

```python
W = np.arange(9, dtype=np.float32).reshape(3,3)
print(W)
```

回想卷积会将该滤波器与图像中的每一个 $3 \times 3$ 窗口做内积。如何提取所有这些 $3 \times 3$ 窗口？关键在于构造一个形状为 $(H - K + 1) \times (W - K + 1) \times K \times K$ 的四维数组，包含所有局部窗口，再将其展平为二维矩阵与滤波器相乘（这正是上一讲一维卷积数学推导的真实二维工程落地）。在不手动拷贝的前提下如何构造这个窗口数组？答案正是刚才介绍的 `as_strided()`！

具体而言，若要创建形状为 `(4, 4, 3, 3)` 的视图，步长该如何设定？

- 前两维的步长与原数组一致，为 `6` 和 `1`：第 0 维加 1 下移一行，第 1 维加 1 右移一列；
- 有趣的是（这正是核心技巧所在），第 2 维与第 3 维的步长**同样**为 `6` 和 `1`！因为在 $3 \times 3$ 窗口内部，第 2 维加 1 同样是在原图中下移一行，第 3 维加 1 同样是右移一列。

来看看实际效果：

```python
B = np.lib.stride_tricks.as_strided(A, shape=(4,4,3,3), strides=4*(np.array((6,1,6,1))))
print(B)
```

这正是我们所需的全部 $3 \times 3$ 窗口组成的四维数组！现在，为了把卷积做成**单次**矩阵乘法，只需把 `B` 展平为 $(4 \cdot 4) \times (3 \cdot 3)$ 的二维矩阵，把权重展平为 9 维向量（在多通道卷积中权重仍将是二维矩阵），做一次矩阵乘法，再将结果向量还原为 $4 \times 4$ 数组即可：

```python
print(np.frombuffer(ctypes.string_at(B.ctypes.data, size=A.nbytes), B.dtype, A.size))
```

```python
B.strides
```

```python
C = B.reshape(16,9)
```

```python
C.strides
```

```python
(B.reshape(16,9) @ W.reshape(9)).reshape(4,4)
```

#### 关于内存效率的关键警示

关于上述操作，有一点**极其关键**的内存效率问题必须点明：虽然把权重 `W` 展平为向量或矩阵是完全“免费”的（零拷贝），但把上面的跨步视图 `B` 通过 `.reshape(16, 9)` 展平为二维矩阵**绝非免费操作**。

原因在于：尽管四维跨步视图 `B` 与原图 `A` 共享同一块物理内存，但一旦试图把 `B` 变成二维矩阵，就不再存在任何一组二维步长能够表达这种重叠窗口的数据排布，因此 NumPy 必须**真正分配并拷贝出整个展开后的矩阵**。这意味着显式构造完整的 `im2col` 矩阵会带来相对于原始图像 $O(K^2)$ 倍的额外内存开销——对于大卷积核而言代价非常高昂。

正因如此，工程实践中许多最顶尖的卷积库并不会真正把完整的 `im2col` 矩阵物化（materialize）到显存中，而是采用一种“惰性（lazy）”构造策略，或者直接为处于原生跨步形态的 `im2col` 逻辑矩阵编写专用 GEMM 核函数（即 Implicit GEMM）。这些属于较进阶的底层优化话题，本课程暂不深入展开；在课程作业范围内，先分配该临时矩阵、算完卷积后迅速释放已完全够用（请记住我们并不需要对 `im2col` 缓冲区本身长期留存，反向传播也可按需计算）。

---

### 1.7 多通道批处理卷积的 `im2col` 实现

那么，如何为真实的多通道、小批量（minibatched）卷积实现 `im2col`？其实并不复杂多少。我们不再构造四维 $(H - K + 1) \times (W - K + 1) \times K \times K$ 数组，而是构造六维数组：

$$N \times (H - K + 1) \times (W - K + 1) \times K \times K \times C_{\text{in}}$$

即保持批次维 $N$ 和通道维 $C_{\text{in}}$ 不变。稍加思考就会发现，我们只需复用原张量 `Z` 的步长：将第 1、2 维（高度与宽度）的步长重复用于第 3、4 维（$K \times K$ 窗口），同时保持批次维与通道维的步长原封不动。甚至根本不需要手动计算字节步长——直接读取 `Z.strides` 并重复即可！

随后，将六维 `im2col` 视图展平为 $\big(N \cdot (H - K + 1) \cdot (W - K + 1)\big) \times (K \cdot K \cdot C_{\text{in}})$ 的二维矩阵（切记：这一步会触发拷贝，内存开销为 $O(K^2)$），将权重展平为 $(K \cdot K \cdot C_{\text{in}}) \times C_{\text{out}}$ 的二维矩阵，执行单次矩阵乘法，再将输出还原为四维张量 $(N, H - K + 1, W - K + 1, C_{\text{out}})$。完整实现如下：

```python
def conv_im2col(Z, weight):
    N,H,W,C_in = Z.shape
    K,_,_,C_out = weight.shape
    Ns, Hs, Ws, Cs = Z.strides
    
    inner_dim = K * K * C_in
    A = np.lib.stride_tricks.as_strided(Z, shape = (N, H-K+1, W-K+1, K, K, C_in),
                                        strides = (Ns, Hs, Ws, Hs, Ws, Cs)).reshape(-1,inner_dim)
    out = A @ weight.reshape(-1, C_out)
    return out.reshape(N,H-K+1,W-K+1,C_out)
```

再次用 PyTorch 参考实现检验其输出精度：

```python
Z = np.random.randn(100,32,32,8)
W = np.random.randn(3,3,8,16)
out = conv_reference(Z,W)
out2 = conv_im2col(Z,W)
print(np.linalg.norm(out - out2))
```

此时我们的纯 NumPy 实现终于达到了足以媲美 PyTorch 的速度——在讲者的机器上仅比 PyTorch 原生实现慢约 **25%**：

```python
%%time
out3 = conv_im2col(Z,W)
```

```python
%%time
out3 = conv_reference(Z,W)
```

### 1.8 小结

希望这份快速入门能让你直观体会现代卷积算子“引擎盖之下”的真实运行原理，也让你领略到步长操控（stride manipulation）的强大威力——无需显式编写多层矩阵循环，就能完成极为复杂的张量重组（当然，正如后续作业中会看到的，一部分隐藏的工程复杂度实际上被“外包”给了 `.reshape` 及其隐式触发的 `np.ascontiguousarray()` 调用，它本身绝非微不足道，而这正是你在作业中需要亲手攻克的核心环节）。

---

## 2. 课堂现场编码脚本（`L14_py.py`）

除交互式笔记外，本讲还包含讲师 Tim Dettmers 在课堂上现场演示的纯 Python 脚本 `L14_py.py`。该脚本直接采用与 PyTorch 一致的 **NCHW（脚本注释记作 BCWH）输入布局**与 **OIKK 权重布局**，依次展示了三种实现思路的对比：

1. **PyTorch 基线（`torch.nn.functional.conv2d`）**：作为性能与数值正确性基准；
2. **`sliding_window_view` + `np.einsum` 实现**：利用 NumPy 内置的零拷贝滑动窗口视图与爱因斯坦求和约定 `biwhxy, oixy -> bowh` 自动优化缩并路径，同时草拟了利用 `einsum` 表达反向误差传播的直觉写法；
3. **不依赖 `einsum` 的纯 NumPy 矩阵乘法实现**：通过 `sliding_window_view` 生成六维视图，经 `np.transpose` 调整维度顺序以对齐权重展开后的内维 `(inc, k, k)`，再以 `reshape + matmul + reshape + transpose` 还原为 `bowh` 输出并与 PyTorch 结果校验。

以下为 `L14_py.py` 的完整原始源码（逐字保留，未作删改；关于脚本中两处课堂现场手写笔误——包括第 420 行反向传播参数/翻转及第 439 行运算符优先级问题——请参见本讲**精学指南**第 6 节的逐行诊断与修正）：

```python
import numpy as np
import torch
import time

# different dimensions for different frameworks
# the dimensions determine the memory layout, since we matrix multiply over the last dimension of the first tensor
# and the first dimension of the second tensor, certain layouts can be very inefficient computationally

# inputs / input_gradients/errors
#BCWH
# [batch, in_channel, width, height}

# in general: filters project input dimensions to output dimension, the same as in MLPs/fully connected layers
# [out_channels, in_channels, k, k]

batch = b = 1
in_channels = inc = 8
out_channels = outc = 16
height = h = 32
widht = w = 32
k = 3

inp = np.random.randn(b, inc, w, h)
err = np.random.randn(b, outc, w, h)
f = np.random.randn(outc, inc, k, k)

# ----- PYTORCH BASELINE -----

# pytorch performance and correctness baseline
t0 = time.time()
baseline = torch.nn.functional.conv2d(torch.tensor(inp), torch.tensor(f))
print("pytorch", time.time() -t0)

# ----- EINSUM IMPLEMENTATION -----

# einsum examples. einsum, or Einstein sum notation, can help us write convolutions
# that are automatically rearranged into efficient forms that ensure correctness
# (input1), (input2) -> output
# bh, oh -> bo
t0 = time.time()
# sliding_window_view is an optimized function where the slide the filter over the inputs across dimensions (2 and 3 in this case)
# to compute the kernels. The inputs are replicated such that we can do a matrix multiplication over kernels in input and weight space
inp_matmul = np.lib.stride_tricks.sliding_window_view(inp, (3, 3), axis=(2, 3))
# biwhxy, oixy -> bowh
out_torch = np.einsum("biwhxy, oixy -> bowh", inp_matmul, f, optimize=True)
print("einsum numpy", time.time() -t0)
# Testing if our pytorch and einsum implementation yield the same outputs
np.testing.assert_allclose(baseline.numpy(), out_torch)

# example gradient calulation very easy with einsum: 1. calculate the loss/error, 2. pass the error backwards by transposing the filter
err_matmul = np.lib.stride_tricks.sliding_window_view(err, (3, 3), axis=(2, 3))
grad = np.einsum("bowhxy, oixy -> biwh", inp_matmul, f, optimize=True)

# ----- FULL NUMPY IMPLEMENTATION -----

# we need to transform the inputs into a matrix multiplication shape
# it can be helpful to first think about how we need to arrange dimensions to support 2-dimensional matrix multiplication

# dimensions needed for matmul
# bwh(x*y*i)
# (bwh)(x*y*i)
# (ixy)o
#numpy: bwho
#torch: bowh

t0 = time.time()
inp_matmul = np.lib.stride_tricks.sliding_window_view(inp, (3, 3), axis=(2, 3))
# we can use different transpose dimensions before the reshape, but they need to be consistent in input and output,
# otherwise the shape is correct, but the output values are wrong
inp_matmul_T = np.transpose(inp_matmul, axes=(0, 2, 3, 1, 4, 5))
reshaped_inp = inp_matmul_T.reshape(b* w-2* h-2, 3*3*inc)
f = f.reshape(outc, k*k*inc)

out_np = np.matmul(reshaped_inp, f.T)
out_np = out_np.reshape(b, w-2, h-2, outc)
out_np = np.transpose(out_np, axes=(0, 3, 1, 2))
print('numpy no einsum', time.time() - t0)

# Testing if our numpy and einsum implementation yield the same outputs
np.testing.assert_allclose(baseline.numpy(), out_np)

```
