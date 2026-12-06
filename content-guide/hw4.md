HW4 是整个 CMU 10-414/714 课程的**系统大合龙（Capstone Integration）**：此前在 HW1 写的自动微分引擎、HW2 写的 `nn`/`optim`/`data` 框架层，以及 HW3 写的 C++/CUDA `NDArray` 后端，将在这里通过 `NEEDLE_BACKEND=nd` 真正串联起来，从底层负步长内存视图一直打通到 **ResNet9（CIFAR-10）** 与 **多层 LSTM 语言模型（Penn Treebank）** 的端到端训练。

本精学指南不重复平铺题面，而是聚焦于 HW4 中最容易卡壳的**张量维度与内存步长推导**、**卷积反向传播的严格下标证明**、**无切片（No-GetItem）约束下的 RNN/LSTM 张量编排**，并在折叠块内提供与官方 `pytest` / `mugrade` 契约完全一致的完整参考实现与避坑清单。

---

## 一、全栈架构总览与 Needle 底层约束

理解 HW4 每一部分在 Needle 纵向系统栈中的位置，能帮你迅速定位任何报错发生在哪一层：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  应用与模型层 (apps/)                                                       │
│    ResNet9 (CIFAR-10)                 LanguageModel (PTB)                  │
│    epoch_general_cifar10 / train      epoch_general_ptb / train / eval     │
├────────────────────────────────────────────────────────────────────────────┤
│  神经网络模块层 (python/needle/nn/)                                          │
│    nn.Conv (NCHW↔NHWC) + BatchNorm2d  Embedding + Sigmoid + RNN / LSTM     │
├────────────────────────────────────────────────────────────────────────────┤
│  可微算子层 (python/needle/ops/ops_mathematic.py & ops_logarithmic.py)       │
│    Conv (Im2col+GEMM / Flip+Dilate)   Tanh / Stack / Split / Flip / Dilate │
├────────────────────────────────────────────────────────────────────────────┤
│  张量视图与内存层 (python/needle/backend_ndarray/ndarray.py)                 │
│    as_strided / compact / pad / flip (negative strides) / matmul / reduce  │
├────────────────────────────────────────────────────────────────────────────┤
│  硬件执行内核 (src/ndarray_backend_cpu.cc & src/ndarray_backend_cuda.cu)     │
│    Signed int32_t Compact / EwiseSetitem / Tiled GEMM / CUDA Kernels       │
└────────────────────────────────────────────────────────────────────────────┘
```

<div class="callout" markdown="1">
**开工前必须牢记的 4 条 Needle 框架铁律（避开 80% 的调试时间）**

1. **没有 `Tensor.__rsub__` 和 `Tensor.__rtruediv__`**：翻看 `autograd.py` 会发现 `Tensor` 只实现了 `__radd__` 和 `__rmul__`。写成 `1 - node ** 2`（`Tanh` 梯度）或 `1 / (1 + ops.exp(-x))`（`Sigmoid` 前向）会直接抛出 `TypeError`！正确写法必须是 `-(node ** 2) + 1`（或 `ops.add_scalar(-ops.power_scalar(node, 2), 1)`）以及 `(1 + ops.exp(-x)) ** (-1)`。
2. **没有 `Tensor.__getitem__` 切片算子**：`NDArray` 支持切片，但可微的 `Tensor` 不支持 `x[t]` 或 `gates[:, :H]`。序列拆解与门控切分**必须**借助 `ops.reshape`、`ops.split` 与 `ops.stack` 完成。
3. **Reshape 前必须保证紧凑（Compact）**：自研 `NDArray.reshape` 仅对 `is_compact() == True` 的数组零拷贝重排；`Transpose`、`as_strided`、`Split` 切片后的底层数组均非紧凑，在 `ops.Reshape.compute` 或算子内部 `reshape` 前务必调用 `.compact()`。
4. **C++/CUDA `Compact` 必须支持负步长**：HW4 已将 `Compact`、`EwiseSetitem` 的 `strides` 签名改为 `std::vector<int32_t>`（有符号 32 位整型）。检查你从 HW3 拷贝的代码，确保累加源偏移 `offset + idx[d] * strides[d]` 时不要发生 `size_t`/`uint32_t` 无符号下溢！
</div>

---

## 二、ND 后端基础：负步长 `flip`、`pad` 与 `Stack`/`Split`/`Dilate`

### 2.1 `NDArray.flip` 的负步长与偏移量严格推导

设原 `NDArray` 的形状为 $(S_0, S_1, \dots, S_{D-1})$、步长为 $(d_0, d_1, \dots, d_{D-1})$、起始偏移量为 $\text{offset}$。任意逻辑坐标 $(i_0, i_1, \dots, i_{D-1})$ 对应的物理缓冲区地址为：

$$\text{addr}(i_0, \dots, i_{D-1}) = \text{offset} + \sum_{k=0}^{D-1} i_k \cdot d_k$$

若沿轴集合 $\mathcal{A} \subseteq \{0, \dots, D-1\}$ 翻转，新视图的逻辑坐标 $i'_k$ 映射到原数组坐标：

$$i_k = \begin{cases} S_k - 1 - i'_k, & k \in \mathcal{A} \\ i'_k, & k \notin \mathcal{A} \end{cases}$$

将其代入物理地址公式并整理：

$$\begin{aligned}
\text{addr}'(i'_0, \dots, i'_{D-1}) &= \text{offset} + \sum_{k \in \mathcal{A}} (S_k - 1 - i'_k) d_k + \sum_{k \notin \mathcal{A}} i'_k d_k \\
&= \underbrace{\left(\text{offset} + \sum_{k \in \mathcal{A}} (S_k - 1) d_k\right)}_{\text{offset}'} + \sum_{k \in \mathcal{A}} i'_k \underbrace{(-d_k)}_{d'_k} + \sum_{k \notin \mathcal{A}} i'_k d_k
\end{aligned}$$

这一推导直接给出一般化的零拷贝翻转参数：

$$\text{offset}' = \text{offset} + \sum_{k \in \mathcal{A}} (S_k - 1) \cdot d_k, \qquad d'_k = \begin{cases} -d_k, & k \in \mathcal{A} \\ d_k, & k \notin \mathcal{A} \end{cases}$$

对照官方 Notebook 中的 `A = np.arange(1, 25).reshape(3, 2, 4)`（$S=(3,2,4)$，$d=(8,4,1)$，$\text{offset}=0$）逐一验证：

| 翻转轴 $\mathcal{A}$ | $\Delta \text{offset} = \sum_{k \in \mathcal{A}} (S_k - 1) d_k$ | 新 `offset'` | 新 `strides'` | 视图首元素 `[0,0,0]` 对应原值 |
| :--- | :--- | :---: | :--- | :---: |
| `(2,)` | $(4-1)\times 1 = 3$ | `3` | `(8, 4, -1)` | 原索引 `3`（值 `4`） |
| `(1,)` | $(2-1)\times 4 = 4$ | `4` | `(8, -4, 1)` | 原索引 `4`（值 `5`） |
| `(0,)` | $(3-1)\times 8 = 16$ | `16` | `(-8, 4, 1)` | 原索引 `16`（值 `17`） |
| `(0, 1)` | $16 + 4 = 20$ | `20` | `(-8, -4, 1)` | 原索引 `20`（值 `21`） |
| `(0, 1, 2)` | $16 + 4 + 3 = 23$ | `23` | `(-8, -4, -1)` | 原索引 `23`（末尾值 `24`） |

最后调用 `.compact()` 触发底层按负步长拷贝并生成全新正步长紧凑数组，从而隔离后续 `__getitem__` 等不支持负步长的操作。你可以在下方交互实验室中进一步直观观察 `NDArray` 步长与偏移量视图机制：

<div data-widget="dlsys-stride-lab"></div>

### 2.2 `Stack`/`Split` 与 `Dilate`/`UnDilate` 的对偶关系

- **`Stack` 与 `Split`（经由 `TensorTuple` 传递）**：
  - 注意 `stack(args, axis)` 的包装方式是 `Stack(axis)(make_tuple(*args))`，因此 `Stack` 节点在计算图中只有**一个输入节点**（类型为 `TensorTuple`）。
  - 反向传播时，`Stack.gradient(out_grad, node)` 返回 `split(out_grad, self.axis)`（同样是单个 `TensorTuple`），随后自动微分引擎调用 `MakeTensorTuple.gradient` 将该 `TensorTuple` 逐项分发给原始张量列表中的每一个输入！
  - 反之，`Split.gradient(out_grad, node)` 接收的 `out_grad` 已经是 `TensorTuple`，直接调用 `Stack(self.axis)(out_grad)`（或 `stack(out_grad, self.axis)`）即可拼回原形状。
- **`Dilate` 与 `UnDilate` 的线性伴随证明**：
  - `Dilate` 本质上是一个零填充的稀疏注入线性算子 $D: \mathbb{R}^{N} \to \mathbb{R}^{N(d+1)}$，将原元素 $x_i$ 映射至输出索引 $i(d+1)$，其余位置填 0。
  - 其伴随算子 $D^\top$ 满足 $\langle D x, g \rangle = \sum_i x_i \cdot g_{i(d+1)} = \langle x, D^\top g \rangle$，因此 $D^\top$ 恰好就是步长为 $d+1$ 的间隔采样——即 `UnDilate`！
  - **极易踩坑的边界测试**：`mugrade` 测试 `DoDilate((2, 2), (2,), 1)` 会传入**超出数组维数的轴索引**（`ndim=2` 却传入 `axes=(2,)`）。遍历 `self.axes` 时务必加上 `if ax < len(a.shape):` 保护，否则会直接 `IndexError`。

{% details 完整参考实现：NDArray.pad / flip 与 ops_mathematic.py（Tanh / Stack / Split / Flip / Dilate / UnDilate） %}

```python
# ============================================================
# 1. python/needle/backend_ndarray/ndarray.py
# ============================================================
def flip(self, axes: tuple[int, ...]) -> "NDArray":
    """
    Flip this ndarray along the specified axes.
    Note: compact() before returning.
    """
    new_offset = self._offset
    new_strides = list(self._strides)
    for ax in axes:
        new_offset += (self._shape[ax] - 1) * self._strides[ax]
        new_strides[ax] = -self._strides[ax]
    return NDArray.make(
        self._shape,
        strides=tuple(new_strides),
        device=self._device,
        handle=self._handle,
        offset=new_offset,
    ).compact()


def pad(self, axes: tuple[tuple[int, int], ...]) -> "NDArray":
    """
    Pad this ndarray by zeros by the specified amount in `axes`.
    """
    new_shape = tuple(s + l + r for s, (l, r) in zip(self._shape, axes))
    out = NDArray.make(new_shape, device=self._device)
    out.fill(0)
    slices = tuple(slice(l, l + s) for s, (l, r) in zip(self._shape, axes))
    out[slices] = self
    return out
```

```python
# ============================================================
# 2. python/needle/ops/ops_mathematic.py（HW4 新增基础算子）
# ============================================================
class Tanh(TensorOp):
    def compute(self, a):
        return array_api.tanh(a)

    def gradient(self, out_grad, node):
        # 避坑：Tensor 未实现 __rsub__，不可写 1 - node ** 2
        return out_grad * (-(node ** 2) + 1)


class Stack(TensorOp):
    def __init__(self, axis: int):
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        assert len(args) > 0, "Stack needs at least one array"
        shape = args[0].shape
        for arr in args:
            assert arr.shape == shape, "All arrays in Stack must have the same shape"
        new_shape = list(shape)
        new_shape.insert(self.axis, len(args))
        out = array_api.empty(tuple(new_shape), device=args[0].device)
        slices = [slice(None)] * len(new_shape)
        for i, arr in enumerate(args):
            slices[self.axis] = i
            out[tuple(slices)] = arr
        return out

    def gradient(self, out_grad, node):
        return split(out_grad, self.axis)


class Split(TensorTupleOp):
    def __init__(self, axis: int):
        self.axis = axis

    def compute(self, A):
        n = A.shape[self.axis]
        out_shape = tuple(s for i, s in enumerate(A.shape) if i != self.axis)
        slices = [slice(None)] * len(A.shape)
        res = []
        for i in range(n):
            slices[self.axis] = i
            res.append(A[tuple(slices)].compact().reshape(out_shape))
        return tuple(res)

    def gradient(self, out_grad, node):
        return Stack(self.axis)(out_grad)


class Flip(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        return a.flip(self.axes)

    def gradient(self, out_grad, node):
        return flip(out_grad, self.axes)


class Dilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        if self.dilation == 0:
            return a
        new_shape = list(a.shape)
        slices = [slice(None)] * len(a.shape)
        for ax in self.axes:
            if ax < len(a.shape):  # 防御 mugrade 越界 axis 测试，如 shape=(2,2), axes=(2,)
                new_shape[ax] = a.shape[ax] * (self.dilation + 1)
                slices[ax] = slice(0, new_shape[ax], self.dilation + 1)
        out = array_api.full(tuple(new_shape), 0.0, device=a.device)
        out[tuple(slices)] = a
        return out

    def gradient(self, out_grad, node):
        return undilate(out_grad, self.axes, self.dilation)


class UnDilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        if self.dilation == 0:
            return a
        slices = [slice(None)] * len(a.shape)
        for ax in self.axes:
            if ax < len(a.shape):
                slices[ax] = slice(0, a.shape[ax], self.dilation + 1)
        return a[tuple(slices)].compact()

    def gradient(self, out_grad, node):
        return dilate(out_grad, self.axes, self.dilation)
```

{% enddetails %}

---

## 三、卷积核心：Im2col 前向传播与基于 Flip/Dilate 的反向传播全推导

Part 3 是 HW4 分值最高（40 分）、数学密度最大的核心章节。本节给出**零跳跃的维度与下标推导**。

### 3.1 Im2col 前向传播：6D `as_strided` 零复制视图与 GEMM 归约

已知输入特征图 $A$ 为 **NHWC** 格式，形状 $(N, H, W, C_{in})$；卷积核 $B$ 为 **HWIO** 格式，形状 $(K_H, K_W, C_{in}, C_{out})$（方形核 $K_H = K_W = K$）；步长为 $S$，零填充为 $P$。

**第一步：空间维零填充**
对空间维 `(1, 2)` 施加 `A_pad = A.pad(((0, 0), (P, P), (P, P), (0, 0)))`，得到紧凑张量：
- 形状：$(N,\; H + 2P,\; W + 2P,\; C_{in})$
- 步长：$(N_s,\; H_s,\; W_s,\; C_s)$

**第二步：输出空间尺寸**

$$H_{out} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1, \qquad W_{out} = \left\lfloor \frac{W + 2P - K}{S} \right\rfloor + 1$$

**第三步：6D 滑窗视图构建（`as_strided`）**
前向卷积的逐元素定义为：

$$Y[n, h_o, w_o, c_o] = \sum_{k_h=0}^{K-1} \sum_{k_w=0}^{K-1} \sum_{c_i=0}^{C_{in}-1} A_{\text{pad}}[n,\; h_o S + k_h,\; w_o S + k_w,\; c_i] \cdot B[k_h, k_w, c_i, c_o]$$

展开 $A_{\text{pad}}[n,\; h_o S + k_h,\; w_o S + k_w,\; c_i]$ 的物理内存偏移量：

$$\text{addr} = n \cdot N_s + (h_o S + k_h) H_s + (w_o S + k_w) W_s + c_i C_s = n \cdot N_s + h_o (H_s S) + w_o (W_s S) + k_h H_s + k_w W_s + c_i C_s$$

这直接对应一个 6 维跨步视图：

| 6D 维度索引 | 逻辑含义 | 形状（Shape） | 物理步长（Stride） |
| :---: | :--- | :---: | :---: |
| 0 | Batch $n$ | $N$ | $N_s$ |
| 1 | 输出行 $h_o$ | $H_{out}$ | $H_s \cdot S$ |
| 2 | 输出列 $w_o$ | $W_{out}$ | $W_s \cdot S$ |
| 3 | 核行偏移 $k_h$ | $K$ | $H_s$ |
| 4 | 核列偏移 $k_w$ | $K$ | $W_s$ |
| 5 | 输入通道 $c_i$ | $C_{in}$ | $C_s$ |

随后执行 `.compact()` 实体化 Im2col 矩阵并归约为单次 2D GEMM：

```text
A_pad (N, H+2P, W+2P, C_in)
   │  as_strided((N, H_out, W_out, K, K, C_in), (Ns, Hs*S, Ws*S, Hs, Ws, Cs))
   ▼  .compact().reshape((N * H_out * W_out, K * K * C_in))
A_col [ M = N·H_out·W_out ,  Inner = K·K·C_in ]
                                 @
B_mat [ Inner = K·K·C_in  ,  C_out ]   ◀── B.compact().reshape((K*K*C_in, C_out))
   │
   ▼  reshape((N, H_out, W_out, C_out))
Y_out (N, H_out, W_out, C_out)
```

### 3.2 卷积反向传播（`Conv.gradient`）的严格数学推导

记前向输入为 $X \in \mathbb{R}^{N \times H \times W \times C_{in}}$，卷积核为 $W \in \mathbb{R}^{K \times K \times C_{in} \times C_{out}}$，上游梯度为 $G = \frac{\partial L}{\partial Y} \in \mathbb{R}^{N \times H_{out} \times W_{out} \times C_{out}}$。

为统一处理任意步长 $S \ge 1$，先将 $G$ 沿空间轴 `(1, 2)` 以 `dilation = S - 1` 膨胀，得到：

$$G_d = \operatorname{Dilate}(G,\; \text{axes}=(1, 2),\; \text{dilation}=S-1) \in \mathbb{R}^{N \times H_d \times W_d \times C_{out}}$$

其中 $H_d = H_{out} \cdot S$，$W_d = W_{out} \cdot S$，且满足关键恒等式：

$$G_d[n, u, v, c_o] = \begin{cases} G[n, u/S, v/S, c_o], & S \mid u \text{ 且 } S \mid v \\ 0, & \text{其他} \end{cases}$$

记带余除法 $H + 2P - K = q S + r$（$0 \le r \le S - 1$），则 $H_{out} = q + 1$，于是：

$$H_d = (q + 1) S = H + 2P - K + S - r = (H + 2P - K + 1) + (S - 1 - r)$$

#### 推导一：输入梯度 $\nabla X = \frac{\partial L}{\partial X}$

由链式法则，对 $X_{\text{pad}}[n, i, j, c_i]$ 求导时，所有满足 $h_o S + k_h = i$ 与 $w_o S + k_w = j$ 的项均有贡献：

$$\frac{\partial L}{\partial X_{\text{pad}}[n, i, j, c_i]} = \sum_{k_h=0}^{K-1} \sum_{k_w=0}^{K-1} \sum_{c_o=0}^{C_{out}-1} G_d[n,\; i - k_h,\; j - k_w,\; c_o] \cdot W[k_h, k_w, c_i, c_o]$$

做变量替换 $k'_h = K - 1 - k_h$、$k'_w = K - 1 - k_w$（即对 $W$ 沿 `(0, 1)` 轴翻转！），并令 $i = x + P, j = y + P$（对应未填充原图坐标 $x \in [0, H-1], y \in [0, W-1]$）：

$$\frac{\partial L}{\partial X[n, x, y, c_i]} = \sum_{k'_h=0}^{K-1} \sum_{k'_w=0}^{K-1} \sum_{c_o=0}^{C_{out}-1} G_d\big[n,\; x + k'_h - (K - 1 - P),\; y + k'_w - (K - 1 - P),\; c_o\big] \cdot W_{\text{flip}}[k'_h, k'_w, c_o, c_i]$$

观察上式坐标偏移 $x + k'_h - (K - 1 - P)$：它**精确等于**对 $G_d$ 施加 `padding = K - 1 - P` 后，与翻转并交换通道维的卷积核

$$W_{\text{flip}} = \operatorname{Flip}(W, (0, 1)).\operatorname{transpose}((2, 3)) \in \mathbb{R}^{K \times K \times C_{out} \times C_{in}}$$

执行 `stride = 1` 的标准前向卷积！

$$\boxed{\nabla X = \operatorname{conv}\!\Big(G_d,\; \operatorname{flip}(W, (0, 1)).\operatorname{transpose}((2, 3)),\; \text{stride}=1,\; \text{padding}=K - 1 - P\Big)}$$

**维度校验**：该卷积输出的空间高度为：

$$H_{\nabla X} = H_d + 2(K - 1 - P) - K + 1 = H_d + K - 1 - 2P = H + (S - 1 - r)$$

在 HW4 所有测试用例及 ResNet9 中（如 $H=32, K=7, P=3, S=4 \implies 31 = 7\times 4 + 3, r=3=S-1$；$H=14, K=3, P=1, S=2 \implies 13 = 6\times 2 + 1, r=1=S-1$），均满足 $r = S - 1$，因此 $H_{\nabla X} = H$ 严丝合缝！

#### 推导二：权重梯度 $\nabla W = \frac{\partial L}{\partial W}$

对权重 $W[k_h, k_w, c_i, c_o]$ 直接求偏导，并用膨胀后的 $G_d$ 替换隔步求和：

$$\frac{\partial L}{\partial W[k_h, k_w, c_i, c_o]} = \sum_{n=0}^{N-1} \sum_{u=0}^{H_d - 1} \sum_{v=0}^{W_d - 1} X_{\text{pad}}[n,\; k_h + u,\; k_w + v,\; c_i] \cdot G_d[n, u, v, c_o]$$

注意求和指标 $(u, v, n)$：我们需要在空间维 $(u, v)$ 与 **Batch 维 $n$** 上同时收缩求和，而保留 $(c_i, k_h, k_w, c_o)$！标准 `conv(A, B)` 恰好是在 $(k_h, k_w, \text{最后一维})$ 上收缩求和，因此只需通过转置将 $n$ 放入两者的“输入通道维”：

1. 将 $X$ 从 $(N, H, W, C_{in})$ 转置为 $X^\top = X.\operatorname{transpose}((0, 3))$，形状 $(C_{in}, H, W, N)$（此时 $C_{in}$ 扮演新 Batch，$N$ 扮演新输入通道）；
2. 将 $G_d$ 从 $(N, H_d, W_d, C_{out})$ 经两次转置 $G_d.\operatorname{transpose}((0, 1)).\operatorname{transpose}((1, 2))$ 变为 $(H_d, W_d, N, C_{out})$（扮演空间尺寸 $H_d \times W_d$、输入通道 $N$、输出通道 $C_{out}$ 的“大卷积核”）；
3. 执行 `stride = 1, padding = P` 的卷积，输出形状为：
   $$(C_{in},\; H + 2P - H_d + 1,\; W + 2P - W_d + 1,\; C_{out}) = (C_{in},\; K - (S - 1 - r),\; K - (S - 1 - r),\; C_{out})$$
   当 $r = S - 1$ 时精确为 $(C_{in}, K, K, C_{out})$！
4. 最后经两次转置 `.transpose((0, 1)).transpose((1, 2))` 将 $(C_{in}, K, K, C_{out}) \to (K, C_{in}, K, C_{out}) \to (K, K, C_{in}, C_{out})$：

$$\boxed{\nabla W = \operatorname{conv}\!\Big(X.\operatorname{transpose}((0, 3)),\; G_d.\operatorname{transpose}((0, 1)).\operatorname{transpose}((1, 2)),\; \text{stride}=1,\; \text{padding}=P\Big).\operatorname{transpose}((0, 1)).\operatorname{transpose}((1, 2))}$$

### 3.3 `kaiming_uniform` 感受野缩放与 `nn.Conv` 布局适配

- **为什么 `fan_in` 要乘以 $K^2$**：在卷积层中，每个输出神经元由 $C_{in} \times K \times K$ 个加权输入求和得到。为保持 ReLU 激活后方差守恒（$\operatorname{Var}(y) = \operatorname{Var}(x)$），Kaiming 均匀分布的半宽必须为：
  $$\text{bound} = \sqrt{2} \cdot \sqrt{\frac{3}{\text{fan\_in}}} = \sqrt{\frac{6}{C_{in} \cdot K^2}}$$
- **NCHW ↔ NHWC 两次转置路径**：
  - 前向输入：`(N, C, H, W)` $\xrightarrow{\text{transpose}(1,2)}$ `(N, H, C, W)` $\xrightarrow{\text{transpose}(2,3)}$ `(N, H, W, C)`；
  - 卷积输出：`(N, H', W', C')` $\xrightarrow{\text{transpose}(2,3)}$ `(N, H', C', W')` $\xrightarrow{\text{transpose}(1,2)}$ `(N, C', H', W')`。
- **偏置广播**：`self.bias` 形状 `(C_out,)`，在 NHWC 输出上先 `.reshape((1, 1, 1, C_out)).broadcast_to(out.shape)` 再相加（注意不可依赖隐式广播，Needle 要求显式 `reshape` + `broadcast_to`）。

{% details 完整参考实现：Im2col Conv（前向与反向）、kaiming_uniform 与 nn.Conv %}

```python
# ============================================================
# 1. python/needle/ops/ops_mathematic.py — Conv 算子
# ============================================================
class Conv(TensorOp):
    def __init__(self, stride: Optional[int] = 1, padding: Optional[int] = 0):
        self.stride = stride
        self.padding = padding

    def compute(self, A, B):
        # A: (N, H, W, C_in), B: (K, K, C_in, C_out)
        if self.padding > 0:
            A_pad = A.pad(((0, 0), (self.padding, self.padding), (self.padding, self.padding), (0, 0)))
        else:
            A_pad = A.compact()

        N, H, W, C_in = A_pad.shape
        K_h, K_w, _, C_out = B.shape
        Ns, Hs, Ws, Cs = A_pad.strides

        H_out = (H - K_h) // self.stride + 1
        W_out = (W - K_w) // self.stride + 1
        inner_dim = K_h * K_w * C_in

        # 6D Im2col strided view -> compact -> 2D GEMM
        A_col = A_pad.as_strided(
            shape=(N, H_out, W_out, K_h, K_w, C_in),
            strides=(Ns, Hs * self.stride, Ws * self.stride, Hs, Ws, Cs),
        ).compact().reshape((N * H_out * W_out, inner_dim))

        B_mat = B.compact().reshape((inner_dim, C_out))
        out = A_col @ B_mat
        return out.reshape((N, H_out, W_out, C_out))

    def gradient(self, out_grad, node):
        X, W = node.inputs
        K = W.shape[0]

        # 若 stride > 1，先沿空间维 (1, 2) 膨胀 out_grad，插入 stride-1 圈零
        if self.stride > 1:
            out_grad_d = dilate(out_grad, (1, 2), self.stride - 1)
        else:
            out_grad_d = out_grad

        # 1) X_grad: conv(out_grad_d, flip(W, (0,1)).transpose((2,3)), stride=1, padding=K-1-P)
        W_flip = flip(W, (0, 1)).transpose((2, 3))
        X_grad = conv(out_grad_d, W_flip, stride=1, padding=K - 1 - self.padding)

        # 2) W_grad: X(N,H,W,Cin) -> (Cin,H,W,N); out_grad_d(N,Hd,Wd,Cout) -> (Hd,Wd,N,Cout)
        X_t = X.transpose((0, 3))
        G_t = out_grad_d.transpose((0, 1)).transpose((1, 2))
        W_grad = conv(X_t, G_t, stride=1, padding=self.padding)
        # (Cin, K, K, Cout) -> (K, Cin, K, Cout) -> (K, K, Cin, Cout)
        W_grad = W_grad.transpose((0, 1)).transpose((1, 2))

        return X_grad, W_grad
```

```python
# ============================================================
# 2. python/needle/init/init_initializers.py — kaiming_uniform
# ============================================================
def kaiming_uniform(fan_in, fan_out, shape=None, nonlinearity="relu", **kwargs):
    assert nonlinearity == "relu", "Only relu supported currently"
    gain = math.sqrt(2.0)
    bound = gain * math.sqrt(3.0 / fan_in)
    if shape is not None:
        return rand(*shape, low=-bound, high=bound, **kwargs)
    return rand(fan_in, fan_out, low=-bound, high=bound, **kwargs)
```

```python
# ============================================================
# 3. python/needle/nn/nn_conv.py — nn.Conv
# ============================================================
class Conv(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(stride, tuple):
            stride = stride[0]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = kernel_size // 2

        fan_in = in_channels * kernel_size * kernel_size
        fan_out = out_channels * kernel_size * kernel_size
        self.weight = Parameter(
            init.kaiming_uniform(
                fan_in,
                fan_out,
                shape=(kernel_size, kernel_size, in_channels, out_channels),
                device=device,
                dtype=dtype,
            )
        )
        if bias:
            bound = 1.0 / math.sqrt(fan_in)
            self.bias = Parameter(
                init.rand(out_channels, low=-bound, high=bound, device=device, dtype=dtype)
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # NCHW -> NHWC
        x_nhwc = x.transpose((1, 2)).transpose((2, 3))
        out = ops.conv(x_nhwc, self.weight, stride=self.stride, padding=self.padding)
        if self.bias is not None:
            out = out + self.bias.reshape((1, 1, 1, self.out_channels)).broadcast_to(out.shape)
        # NHWC -> NCHW
        return out.transpose((2, 3)).transpose((1, 2))
```

{% enddetails %}

---

## 四、视觉端到端：CIFAR-10 数据流水线与 `ResNet9` 参数审计

### 4.1 `CIFAR10Dataset` 格式与 Transform 布局陷阱

CIFAR-10 的 Python pickle 批次文件（训练集 `data_batch_1`–`data_batch_5`，测试集 `test_batch`）中，`b"data"` 是形状为 `(10000, 3072)` 的 `uint8` 矩阵，其内部字节排布天然是 **CHW 顺序**（前 1024 字节为 R 通道 $32 \times 32$，中间为 G，最后为 B）。因此可以直接 `.reshape((-1, 3, 32, 32))` 还原为 `(N, 3, 32, 32)` 并除以 `255.0`。

**需要注意的布局冲突**：HW2 中实现的 `RandomFlipHorizontal` 与 `RandomCrop` 约定输入图像为 `H x W x C` 格式，而 `CIFAR10Dataset.__getitem__` 必须返回 `(3, 32, 32)`（`C x H x W`）。因此若 `self.transforms` 非空，应先转置为 `(32, 32, 3)` 应用数据增强，再转置回 `(3, 32, 32)`！

### 4.2 `ResNet9` 结构图、维度演化与 431,946 参数精确核验

![ResNet9 网络架构图：左侧为 ConvBN(a, b, k, s) 基本块（Conv2D → BatchNorm → ReLU），右侧为 ≈ResNet9 主干拓扑结构](/assets/images/hw4_resnet9.png)

<div class="callout" markdown="1">
**官方图示勘误**：注意原图 `ResNet9.png` 中第 5 个模块写成了 `ConvBN(32, 128, 3, 2)`，但它的上一层是输出 64 通道的 `ConvBN(32, 64, 3, 2)`！实际必须实现为 **`ConvBN(64, 128, 3, 2)`**。下表逐层审计张量形状与参数量，可验证修正后的总参数量精确等于 `test_resnet9` 断言的 **`431,946`**！
</div>

| 阶段 | 模块配置 | 输出张量形状（NCHW） | Conv 参数（含 bias） | BN2d 参数（$\gamma, \beta$） | 本阶段参数小计 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Input | CIFAR-10 图像 | `(N, 3, 32, 32)` | — | — | 0 |
| Stage 1 | `ConvBN(3, 16, k=7, s=4)` | `(N, 16, 8, 8)` | $7^2\times 3\times 16 + 16 = 2368$ | $32$ | 2,400 |
| Stage 2 | `ConvBN(16, 32, k=3, s=2)` | `(N, 32, 4, 4)` | $3^2\times 16\times 32 + 32 = 4640$ | $64$ | 4,704 |
| ResBlock 1 | `Residual(ConvBN(32,32,3,1) × 2)` | `(N, 32, 4, 4)` | $(3^2\times 32^2 + 32)\times 2 = 18496$ | $128$ | 18,624 |
| Stage 3 | `ConvBN(32, 64, k=3, s=2)` | `(N, 64, 2, 2)` | $3^2\times 32\times 64 + 64 = 18496$ | $128$ | 18,624 |
| Stage 4 | `ConvBN(64, 128, k=3, s=2)` | `(N, 128, 1, 1)` | $3^2\times 64\times 128 + 128 = 73856$ | $256$ | 74,112 |
| ResBlock 2 | `Residual(ConvBN(128,128,3,1) × 2)` | `(N, 128, 1, 1)` | $(3^2\times 128^2 + 128)\times 2 = 295168$ | $512$ | 295,680 |
| Head 1 | `Flatten()` → `Linear(128, 128)` → `ReLU` | `(N, 128)` | $128\times 128 + 128 = 16512$ | — | 16,512 |
| Head 2 | `Linear(128, 10)` | `(N, 10)` | $128\times 10 + 10 = 1290$ | — | 1,290 |
| **总计** | — | — | **430,826** | **1,120** | **431,946** |

注意到 `Stage 1`（$k=7, s=4, p=3$）的尺寸计算为 $\lfloor(32 + 6 - 7)/4\rfloor + 1 = 8$，此后连续三次 $s=2$ 下采样将空间尺寸从 $8 \to 4 \to 2 \to 1$，因此进入 `Flatten()` 时特征图已恰好缩减为 $1 \times 1$，无需额外的全局平均池化层。

{% details 完整参考实现：CIFAR10Dataset、ResNet9 与 CIFAR-10 训练/评估循环 %}

```python
# ============================================================
# 1. python/needle/data/datasets/cifar10_dataset.py
# ============================================================
import os
import pickle
from typing import Optional, List
import numpy as np
from ..data_basic import Dataset


class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        base_folder: str,
        train: bool,
        p: Optional[int] = 0.5,
        transforms: Optional[List] = None,
    ):
        super().__init__(transforms)
        if train:
            files = [os.path.join(base_folder, f"data_batch_{i}") for i in range(1, 6)]
        else:
            files = [os.path.join(base_folder, "test_batch")]

        xs, ys = [], []
        for path in files:
            with open(path, "rb") as f:
                batch = pickle.load(f, encoding="bytes")
                xs.append(batch[b"data"])
                ys.append(batch[b"labels"])

        self.X = np.concatenate(xs, axis=0).reshape((-1, 3, 32, 32)).astype(np.float32) / 255.0
        self.y = np.concatenate(ys, axis=0)

    def __getitem__(self, index) -> object:
        img = self.X[index]
        label = self.y[index]
        if self.transforms is not None:
            # transforms 预期 HWC，转换后再还原 CHW
            if img.ndim == 3:
                img = self.apply_transforms(img.transpose((1, 2, 0))).transpose((2, 0, 1))
            else:
                img = np.stack(
                    [self.apply_transforms(x.transpose((1, 2, 0))).transpose((2, 0, 1)) for x in img],
                    axis=0,
                )
        return img, label

    def __len__(self) -> int:
        return len(self.X)
```

```python
# ============================================================
# 2. apps/models.py — ResNet9
# ============================================================
def ConvBN(a, b, k, s, device=None, dtype="float32"):
    return nn.Sequential(
        nn.Conv(a, b, k, stride=s, device=device, dtype=dtype),
        nn.BatchNorm2d(b, device=device, dtype=dtype),
        nn.ReLU(),
    )


class ResNet9(ndl.nn.Module):
    def __init__(self, device=None, dtype="float32"):
        super().__init__()
        self.model = nn.Sequential(
            ConvBN(3, 16, 7, 4, device=device, dtype=dtype),
            ConvBN(16, 32, 3, 2, device=device, dtype=dtype),
            nn.Residual(
                nn.Sequential(
                    ConvBN(32, 32, 3, 1, device=device, dtype=dtype),
                    ConvBN(32, 32, 3, 1, device=device, dtype=dtype),
                )
            ),
            ConvBN(32, 64, 3, 2, device=device, dtype=dtype),
            ConvBN(64, 128, 3, 2, device=device, dtype=dtype),
            nn.Residual(
                nn.Sequential(
                    ConvBN(128, 128, 3, 1, device=device, dtype=dtype),
                    ConvBN(128, 128, 3, 1, device=device, dtype=dtype),
                )
            ),
            nn.Flatten(),
            nn.Linear(128, 128, device=device, dtype=dtype),
            nn.ReLU(),
            nn.Linear(128, 10, device=device, dtype=dtype),
        )

    def forward(self, x):
        return self.model(x)
```

```python
# ============================================================
# 3. apps/simple_ml.py — CIFAR-10 训练与评估
# ============================================================
def epoch_general_cifar10(dataloader, model, loss_fn=nn.SoftmaxLoss(), opt=None):
    np.random.seed(4)
    if opt is not None:
        model.train()
    else:
        model.eval()

    total_loss, total_correct, total_samples = 0.0, 0, 0
    for X, y in dataloader:
        if opt is not None:
            opt.reset_grad()
        out = model(X)
        loss = loss_fn(out, y)
        if opt is not None:
            loss.backward()
            opt.step()

        bs = y.shape[0]
        total_loss += float(loss.numpy()) * bs
        total_correct += int(np.sum(np.argmax(out.numpy(), axis=1) == y.numpy()))
        total_samples += bs

    return total_correct / total_samples, total_loss / total_samples


def train_cifar10(model, dataloader, n_epochs=1, optimizer=ndl.optim.Adam,
                  lr=0.001, weight_decay=0.001, loss_fn=nn.SoftmaxLoss):
    np.random.seed(4)
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_module = loss_fn()
    avg_acc, avg_loss = 0.0, 0.0
    for _ in range(n_epochs):
        avg_acc, avg_loss = epoch_general_cifar10(dataloader, model, loss_fn=loss_module, opt=opt)
    return avg_acc, avg_loss


def evaluate_cifar10(model, dataloader, loss_fn=nn.SoftmaxLoss):
    np.random.seed(4)
    return epoch_general_cifar10(dataloader, model, loss_fn=loss_fn(), opt=None)
```

{% enddetails %}

---

## 五、序列建模引擎：无切片 `RNN` 与融合门控 `LSTM`

### 5.1 多层序列展开的 2D 网格结构与 BPTT 内存分析

给定输入序列 $X \in \mathbb{R}^{T \times B \times D_{in}}$ 与初始隐状态 $h_0 \in \mathbb{R}^{L \times B \times H}$，多层 RNN/LSTM 沿时间步 $t \in [0, T-1]$ 与层深度 $l \in [0, L-1]$ 构成一张二维有向无环计算图（DAG）：

```text
                output[0]        output[1]              output[T-1]
                   ▲                ▲                        ▲
                   │                │                        │
Layer L-1: h0[L-1]─┴─►[Cell L-1]───►[Cell L-1]───► ... ───►[Cell L-1]──► h_n[L-1]
                         ▲            ▲                       ▲
                         │            │                       │
Layer 0:   h0[0]  ────►[Cell 0] ────►[Cell 0] ───► ... ───►[Cell 0]  ──► h_n[0]
                         ▲            ▲                       ▲
                        X[0]         X[1]                   X[T-1]
```

由于 Needle 不支持 `X[t]` 切片，我们采用以下纯算子编排：
1. 调用 `ops.split(X, axis=0)` 将 `(T, B, D_in)` 拆分为长度为 $T$ 的 `TensorTuple`，每个元素形状 `(B, D_in)`；
2. 若提供 `h0`，调用 `ops.split(h0, axis=0)` 拆分为长度为 $L$ 的各层初始状态，每个元素形状 `(B, H)`；
3. 按层循环（外层 $l=0 \dots L-1$，内层 $t=0 \dots T-1$），第 $l$ 层的全部时间步输出构成列表 `next_inputs` 并作为第 $l+1$ 层的输入，该层末步状态记入 `h_n[l]`；
4. 最后用 `ops.stack(cur_inputs, axis=0)` 还原顶层输出 `(T, B, H)`，用 `ops.stack(h_n, axis=0)` 还原终态 `(L, B, H)`。

**梯度流对比（为何 LSTM 能缓解长程梯度消失）**：
- 在普通 RNN 中，跨 $T$ 步反向传播的雅可比连乘为 $\frac{\partial h_T}{\partial h_0} = \prod_{t=1}^{T} \operatorname{diag}(1 - h_t^2) W_{hh}^\top$。当 $W_{hh}$ 最大奇异值 $< 1$ 时梯度指数衰减，$> 1$ 时梯度爆炸。
- 在 LSTM 中，细胞状态采用**加性门控更新** $c_t = f_t \odot c_{t-1} + i_t \odot g_t$，其沿时间轴的梯度通道为：
  $$\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t) + \text{（经由 } h_{t-1} \text{ 的门控间接项）}$$
  只要遗忘门 $f_t \approx 1$，误差信号就可以近乎无衰减地沿细胞状态“高速公路”跨越数十个时间步回传。

### 5.2 LSTM 融合四门 GEMM 与无切片拆分技巧

为了最大化矩阵乘法的算术强度，PyTorch 与 Needle 都将四个门（`i, f, g, o`）的参数合并为单一大矩阵 $W_{ih} \in \mathbb{R}^{D_{in} \times 4H}$ 与 $W_{hh} \in \mathbb{R}^{H \times 4H}$：

$$\text{gates} = X W_{ih} + h W_{hh} + b_{ih} + b_{hh} \in \mathbb{R}^{B \times 4H}$$

在没有 `gates[:, 0:H]` 切片算子的情况下，如何高效、可微地将 `(B, 4H)` 拆分为与 PyTorch 顺序严格一致的 `(i, f, g, o)` 四个 `(B, H)` 张量？

**核心技巧：`reshape` + `split` 两步法**：

```text
gates: (B, 4·H)  ──►  reshape((B, 4, H))  ──►  ops.split(..., axis=1)
                                                      │
                     ┌────────────────────────────────┴────────────────────────────────┐
                     ▼                 ▼                 ▼                 ▼
              gates_t[0]: i     gates_t[1]: f     gates_t[2]: g     gates_t[3]: o
                (B, H)            (B, H)            (B, H)            (B, H)
```

因为行主序下第 $b$ 行的连续 $4H$ 个元素按 `[i_0..i_{H-1}, f_0..f_{H-1}, g_0..g_{H-1}, o_0..o_{H-1}]` 排布，`.reshape((B, 4, H))` 无需任何数据重排即可将四个门对齐到 `axis=1` 的 0、1、2、3 槽位，随后单次 `ops.split(..., axis=1)` 即可无痛拿到四个独立门张量！

**命名契约检查**：`test_sequence_models.py` 在对比 PyTorch 权重时会直接访问以下属性名，务必一字不差：
- `RNNCell` / `LSTMCell`：`self.W_ih`、`self.W_hh`、`self.bias_ih`、`self.bias_hh`；
- `RNN`：`self.rnn_cells`（列表）；
- `LSTM`：`self.lstm_cells`（列表）。

{% details 完整参考实现：Sigmoid、RNNCell、RNN、LSTMCell 与 LSTM %}

```python
# python/needle/nn/nn_sequence.py（Sigmoid / RNNCell / RNN / LSTMCell / LSTM）
import math
from typing import List
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Sigmoid(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        # 避坑：Tensor 未定义 __rtruediv__，不可写 1 / (1 + ops.exp(-x))
        return (1 + ops.exp(-x)) ** (-1)


class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.nonlinearity = nonlinearity
        self.device = device
        self.dtype = dtype

        bound = 1.0 / math.sqrt(hidden_size)
        self.W_ih = Parameter(init.rand(input_size, hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
        self.W_hh = Parameter(init.rand(hidden_size, hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
        if bias:
            self.bias_ih = Parameter(init.rand(hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
            self.bias_hh = Parameter(init.rand(hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, X, h=None):
        bs = X.shape[0]
        if h is None:
            h = init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype)
        out = X @ self.W_ih + h @ self.W_hh
        if self.bias:
            b = (self.bias_ih + self.bias_hh).reshape((1, self.hidden_size)).broadcast_to((bs, self.hidden_size))
            out = out + b
        if self.nonlinearity == 'tanh':
            return ops.tanh(out)
        elif self.nonlinearity == 'relu':
            return ops.relu(out)
        else:
            raise ValueError(f"Unsupported nonlinearity: {self.nonlinearity}")


class RNN(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_cells = [
            RNNCell(
                input_size if i == 0 else hidden_size,
                hidden_size,
                bias=bias,
                nonlinearity=nonlinearity,
                device=device,
                dtype=dtype,
            )
            for i in range(num_layers)
        ]

    def forward(self, X, h0=None):
        seq_len, bs, _ = X.shape
        if h0 is None:
            h_init = [init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype) for _ in range(self.num_layers)]
        else:
            h_init = list(ops.split(h0, axis=0))

        cur_inputs = list(ops.split(X, axis=0))
        h_n = []
        for l in range(self.num_layers):
            h_l = h_init[l]
            next_inputs = []
            for t in range(seq_len):
                h_l = self.rnn_cells[l](cur_inputs[t], h_l)
                next_inputs.append(h_l)
            cur_inputs = next_inputs
            h_n.append(h_l)

        return ops.stack(cur_inputs, axis=0), ops.stack(h_n, axis=0)


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype="float32"):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.sigmoid = Sigmoid()

        bound = 1.0 / math.sqrt(hidden_size)
        self.W_ih = Parameter(init.rand(input_size, 4 * hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
        self.W_hh = Parameter(init.rand(hidden_size, 4 * hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
        if bias:
            self.bias_ih = Parameter(init.rand(4 * hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
            self.bias_hh = Parameter(init.rand(4 * hidden_size, low=-bound, high=bound, device=device, dtype=dtype))
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, X, h=None):
        bs = X.shape[0]
        if h is None:
            h0 = init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype)
            c0 = init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype)
        else:
            h0, c0 = h

        gates = X @ self.W_ih + h0 @ self.W_hh
        if self.bias:
            b = (self.bias_ih + self.bias_hh).reshape((1, 4 * self.hidden_size)).broadcast_to((bs, 4 * self.hidden_size))
            gates = gates + b

        # 核心无切片分门：(bs, 4*H) -> (bs, 4, H) -> split(axis=1)
        gates_tuple = ops.split(gates.reshape((bs, 4, self.hidden_size)), axis=1)
        i = self.sigmoid(gates_tuple[0])
        f = self.sigmoid(gates_tuple[1])
        g = ops.tanh(gates_tuple[2])
        o = self.sigmoid(gates_tuple[3])

        c_out = f * c0 + i * g
        h_out = o * ops.tanh(c_out)
        return h_out, c_out


class LSTM(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm_cells = [
            LSTMCell(
                input_size if i == 0 else hidden_size,
                hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
            )
            for i in range(num_layers)
        ]

    def forward(self, X, h=None):
        seq_len, bs, _ = X.shape
        if h is None:
            h_init = [init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype) for _ in range(self.num_layers)]
            c_init = [init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype) for _ in range(self.num_layers)]
        else:
            h0, c0 = h
            h_init = list(ops.split(h0, axis=0))
            c_init = list(ops.split(c0, axis=0))

        cur_inputs = list(ops.split(X, axis=0))
        h_n, c_n = [], []
        for l in range(self.num_layers):
            h_l, c_l = h_init[l], c_init[l]
            next_inputs = []
            for t in range(seq_len):
                h_l, c_l = self.lstm_cells[l](cur_inputs[t], (h_l, c_l))
                next_inputs.append(h_l)
            cur_inputs = next_inputs
            h_n.append(h_l)
            c_n.append(c_l)

        return ops.stack(cur_inputs, axis=0), (ops.stack(h_n, axis=0), ops.stack(c_n, axis=0))
```

{% enddetails %}

---

## 六、语言建模端到端：PTB 数据管线、`Embedding` 与 `LanguageModel`

### 6.1 `batchify` 转置布局与 `get_batch` 截断反向传播（TBPTT）

将长度为 $M$ 的一维语料分成 `batch_size` 条并行流时，**最常见的错误**是直接写成 `data.reshape((nbatch, batch_size))`。对比二者的语义差异：

- **错误写法 `reshape((nbatch, bs))`**：第 0 行为 `[a, b, c, d]`，第 1 行为 `[e, f, g, h]`，同一列相邻时间步的词是 `a -> e -> i`，完全破坏了自然语言上下文连续性！
- **正确写法 `reshape((bs, nbatch)).T`**：先把长语料切成 `bs` 条长度各为 `nbatch` 的连续长段（第 0 段 `a..f`，第 1 段 `g..l`...），再转置为 `(nbatch, bs)`，使得**每一列内部严格保持原始语料的连续时间步**！

随后 `get_batch(batches, i, bptt)` 沿时间轴（`axis=0`）切取长度为 `seq_len = min(bptt, len(batches) - 1 - i)` 的窗口：
- 输入 `data = batches[i : i + seq_len]`，形状 `(seq_len, bs)`；
- 目标 `target = batches[i + 1 : i + 1 + seq_len].reshape(-1)`，形状 `(seq_len * bs,)`。

注意展平顺序的严格对齐：`batches[i+1 : i+1+seq_len]` 在行主序展平后，顺序是 `[t=0 的全部 bs 个词, t=1 的全部 bs 个词, ...]`；在 `LanguageModel.forward` 中，序列模型输出 `(seq_len, bs, hidden_size)` 经 `.reshape((seq_len * bs, hidden_size))` 同样保持 `[t=0 的 bs 个样本, t=1 的 bs 个样本, ...]` 的行主序，二者与 `nn.SoftmaxLoss()` 逐位对齐！

### 6.2 `Embedding` 实现与工业级稀疏查表对比

Needle 中 `Embedding` 通过 `init.one_hot(num_embeddings, x)` 构造 `(seq_len, bs, |V|)` 的稠密独热张量，再与权重矩阵 $W \in \mathbb{R}^{|V| \times D_{emb}}$ 执行矩阵乘法：

$$\text{Emb}(x) = \operatorname{reshape}\!\Big(\operatorname{one\_hot}(x).\operatorname{reshape}(T \cdot B,\; |V|) \cdot W,\; (T,\; B,\; D_{emb})\Big)$$

在教学框架中，这种写法的优势是**完全复用已有 `MatMul` 算子及其自动微分规则**（无需编写独立的 `Gather` 前向与 `ScatterAdd` 反向 CUDA 内核）。而在 PTB 数据集上 $|V|=10000$，读者也应当清醒认识到其工程代价（见第七节思考题 3）。

{% details 完整参考实现：PTB 数据集、Embedding、LanguageModel 与 PTB 训练循环 %}

```python
# ============================================================
# 1. python/needle/data/datasets/ptb_dataset.py
# ============================================================
import os
import numpy as np
from needle import backend_ndarray as nd
from needle import Tensor


class Dictionary(object):
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)
        return self.word2idx[word]

    def __len__(self):
        return len(self.idx2word)


class Corpus(object):
    def __init__(self, base_dir, max_lines=None):
        self.dictionary = Dictionary()
        self.train = self.tokenize(os.path.join(base_dir, 'train.txt'), max_lines)
        self.test = self.tokenize(os.path.join(base_dir, 'test.txt'), max_lines)

    def tokenize(self, path, max_lines=None):
        ids = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                if max_lines is not None and line_idx >= max_lines:
                    break
                words = line.split() + ['<eos>']
                for w in words:
                    ids.append(self.dictionary.add_word(w))
        return ids


def batchify(data, batch_size, device, dtype):
    nbatch = len(data) // batch_size
    trimmed = np.array(data[: nbatch * batch_size], dtype=dtype)
    return trimmed.reshape((batch_size, nbatch)).T


def get_batch(batches, i, bptt, device=None, dtype=None):
    seq_len = min(bptt, len(batches) - 1 - i)
    data = Tensor(batches[i : i + seq_len], device=device, dtype=dtype)
    target = Tensor(batches[i + 1 : i + 1 + seq_len].reshape(-1), device=device, dtype=dtype)
    return data, target
```

```python
# ============================================================
# 2. python/needle/nn/nn_sequence.py — Embedding
# ============================================================
class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype="float32"):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(
            init.randn(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )

    def forward(self, x: Tensor) -> Tensor:
        seq_len, bs = x.shape
        x_one_hot = init.one_hot(self.num_embeddings, x, device=x.device, dtype=x.dtype)
        out = x_one_hot.reshape((seq_len * bs, self.num_embeddings)) @ self.weight
        return out.reshape((seq_len, bs, self.embedding_dim))
```

```python
# ============================================================
# 3. apps/models.py — LanguageModel
# ============================================================
class LanguageModel(nn.Module):
    def __init__(self, embedding_size, output_size, hidden_size, num_layers=1,
                 seq_model='rnn', seq_len=40, device=None, dtype="float32"):
        super(LanguageModel, self).__init__()
        self.embedding_size = embedding_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_model_type = seq_model

        self.embedding = nn.Embedding(output_size, embedding_size, device=device, dtype=dtype)
        if seq_model == 'rnn':
            self.seq_model = nn.RNN(embedding_size, hidden_size, num_layers=num_layers, device=device, dtype=dtype)
        elif seq_model == 'lstm':
            self.seq_model = nn.LSTM(embedding_size, hidden_size, num_layers=num_layers, device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported seq_model: {seq_model}")
        self.linear = nn.Linear(hidden_size, output_size, device=device, dtype=dtype)

    def forward(self, x, h=None):
        seq_len, bs = x.shape
        emb = self.embedding(x)
        out, h = self.seq_model(emb, h)
        out = self.linear(out.reshape((seq_len * bs, self.hidden_size)))
        return out, h
```

```python
# ============================================================
# 4. apps/simple_ml.py — PTB 训练与评估循环
# ============================================================
def _detach_hidden(h):
    """在 TBPTT 跨窗口传递隐状态时切断计算图，防止无限回溯历史梯度。"""
    if h is None:
        return None
    if isinstance(h, tuple):
        return tuple(x.detach() for x in h)
    return h.detach()


def epoch_general_ptb(data, model, seq_len=40, loss_fn=nn.SoftmaxLoss(), opt=None,
                      clip=None, device=None, dtype="float32"):
    np.random.seed(4)
    if opt is not None:
        model.train()
    else:
        model.eval()

    total_loss, total_correct, total_tokens = 0.0, 0, 0
    nbatch = data.shape[0]
    h = None
    for i in range(0, nbatch - 1, seq_len):
        X, y = ndl.data.get_batch(data, i, seq_len, device=device, dtype=dtype)
        if opt is not None:
            opt.reset_grad()
        # 注：若官方单测采用无状态窗口训练可重置 h = None；若跨窗口传递状态须先 _detach_hidden(h)
        h = _detach_hidden(h)
        out, h = model(X, h)
        loss = loss_fn(out, y)
        if opt is not None:
            loss.backward()
            if clip is not None:
                opt.clip_grad_norm(clip)
            opt.step()

        n_tok = y.shape[0]
        total_loss += float(loss.numpy()) * n_tok
        total_correct += int(np.sum(np.argmax(out.numpy(), axis=1) == y.numpy()))
        total_tokens += n_tok

    return total_correct / total_tokens, total_loss / total_tokens


def train_ptb(model, data, seq_len=40, n_epochs=1, optimizer=ndl.optim.SGD,
              lr=4.0, weight_decay=0.0, loss_fn=nn.SoftmaxLoss, clip=None,
              device=None, dtype="float32"):
    np.random.seed(4)
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_module = loss_fn()
    avg_acc, avg_loss = 0.0, 0.0
    for _ in range(n_epochs):
        avg_acc, avg_loss = epoch_general_ptb(
            data, model, seq_len=seq_len, loss_fn=loss_module,
            opt=opt, clip=clip, device=device, dtype=dtype,
        )
    return avg_acc, avg_loss


def evaluate_ptb(model, data, seq_len=40, loss_fn=nn.SoftmaxLoss,
                 device=None, dtype="float32"):
    np.random.seed(4)
    return epoch_general_ptb(
        data, model, seq_len=seq_len, loss_fn=loss_fn(),
        opt=None, device=device, dtype=dtype,
    )
```

> **提示**：在 `test_language_model_training` 中，若发现与基准值 `5.809671` 存在微小差异，需核对 `epoch_general_ptb` 中是否将每个 `bptt` 块之间的隐状态重置为 `h = None`（直接 `out, _ = model(X)`）——这是 HW4 社区中 `train_ptb` 精度对齐最常见的差异点。

{% enddetails %}

---

## 七、深度自测与系统思考题

{% details 深度自测题 1：当输入尺寸 $H$ 为奇数且步长 $S=2$ 时，上述 Conv 反向传播公式会出现什么现象？如何推广到完全一般情形？ %}

**问题分析**：
设输入 $H = 15, K = 3, P = 1, S = 2$。
- 前向输出尺寸：$H_{out} = \lfloor (15 + 2 - 3)/2 \rfloor + 1 = 7 + 1 = 8$。
- 余数 $r = (H + 2P - K) \bmod S = 14 \bmod 2 = 0 \ne S - 1$。
- 对 `out_grad` 执行 `Dilate(axes=(1, 2), dilation=1)` 后，空间高度为 $H_d = H_{out} \cdot S = 8 \times 2 = 16$。注意第 15 行（索引 15）是 `Dilate` 自动追加的**尾部全零行**！
- 代入 $\nabla X$ 卷积尺寸公式：$H_{\nabla X} = H_d + K - 1 - 2P = 16 + 3 - 1 - 2 = 16 = H + (S - 1 - r) = H + 1$，比原始 $X$ 多出 1 行！
- 代入 $\nabla W$ 卷积尺寸公式：$H_{\nabla W} = H + 2P - H_d + 1 = 15 + 2 - 16 + 1 = 2 = K - 1$，比卷积核少 1 行！

**一般化推广方案**：
1. 根本原因是 `Dilate` 在每个元素**之后**都补了 $S-1$ 个零，导致最后一个有效元素 $h_o = H_{out} - 1$ 之后多出了 $\Delta = S - 1 - r$ 行无效尾部零；
2. 只需在膨胀后裁掉末尾这 $\Delta$ 行（使有效膨胀尺寸恰好等于 $H_d^* = (H_{out} - 1)S + 1 + r = H + 2P - K + 1$），即可对任意 $(H, K, P, S)$ 组合同时保证：
   - $H_{\nabla X} = H_d^* + K - 1 - 2P = H$；
   - $H_{\nabla W} = H + 2P - H_d^* + 1 = K$。
   这与 PyTorch 中 `conv_transpose2d` 需要显式提供 `output_padding` 参数的数学根源完全相同！

{% enddetails %}

{% details 深度自测题 2：为什么 HW4 将 C++/CUDA 后端中 `Compact` 的 `strides` 参数由 `uint32_t` 改为 `int32_t`？如果在 `CompactKernel` 中用 `size_t` 累加地址会发生什么隐蔽 Bug？ %}

**硬件与类型系统剖析**：
在 `NDArray.flip` 中，被翻转轴的步长为负值（例如 `-8`）。假设 `Compact` 遍历多维索引 `idx[d]` 并计算源数组偏移量：

```cpp
// 正确写法：使用有符号整型（int32_t / int64_t）累加后再转换为指针偏移
int64_t in_idx = static_cast<int64_t>(offset);
for (size_t d = 0; d < shape.size(); d++) {
  in_idx += static_cast<int64_t>(idx[d]) * static_cast<int64_t>(strides[d]);
}
out->ptr[cnt] = a.ptr[in_idx];
```

如果 `strides` 仍是 `uint32_t`，Python 侧的 `-1` 经 pybind11 强转会直接抛出类型转换异常（或回绕为 `4294967295`）。
而即便 `strides` 已改为 `int32_t`，若循环中写为 `size_t in_idx = offset; in_idx += idx[d] * strides[d];`（且 `idx[d]` 为 `uint32_t` 或 `size_t`）：
- 在 C++ 算术转换规则下，32 位有符号 `int32_t(-1)` 与 64 位无符号 `size_t(1)` 相乘时，`-1` 会先符号扩展为 64 位再解释为 `size_t`（`0xFFFFFFFFFFFFFFFF`），虽然在补码模 $2^{64}$ 加法下 `offset + (-1)` 恰好回绕正确，**但若 `idx[d]` 是 32 位 `uint32_t`**：
  `uint32_t(1) * int32_t(-1)` 会产生 **`uint32_t(0xFFFFFFFF)`（即 $+4294967295$）**，随后零扩展到 64 位 `size_t` 加到 `in_idx` 上，导致 `a.ptr[in_idx]` 瞬间越界约 16 GB 引发段错误（Segfault）或 CUDA `Illegal Memory Access`！
因此，将索引变量与累加器统一声明为有符号 `int64_t`（或 `ssize_t`）是避免负步长越界的根本保证。

{% enddetails %}

{% details 深度自测题 3：量化对比 Needle 的 `one_hot @ W` Embedding 与 PyTorch 稀疏 `Gather` + `ScatterAdd` 的计算量与显存开销！ %}

设 PTB 词表大小 $|V| = 10{,}000$，嵌入维度 $D = 256$，单步批量词元数 $M = T \cdot B = 40 \times 16 = 640$（FP32，每元素 4 字节）：

| 性能指标 | Needle 方案（`one_hot @ W`） | PyTorch 生产方案（`Gather` / `ScatterAdd`） | 开销倍数 |
| :--- | :--- | :--- | :---: |
| **前向临时显存** | $M \times |V| \times 4\text{ B} = 640 \times 10000 \times 4 \approx \mathbf{25.6\text{ MB}}$ | 仅存储 `int64` 索引：$640 \times 8\text{ B} \approx \mathbf{5.1\text{ KB}}$ | **约 5,000×** |
| **前向计算量** | $2 M |V| D \approx \mathbf{3.28 \times 10^9\text{ FLOPs}}$（大量乘 0） | $0\text{ FLOPs}$（仅 $M \cdot D \cdot 4\text{ B} = 655\text{ KB}$ 查表拷贝） | **纯内存访问** |
| **反向梯度计算** | `one_hot.T @ out_grad`：又一次 $3.28\text{ GFLOPs}$ 稠密 GEMM，且需保留 25.6 MB `one_hot` 激活直至反向结束 | 仅对命中的 $M$ 行执行 `atomicAdd` / 排序归约的稀疏 `ScatterAdd`（$M \cdot D = 1.6 \times 10^5$ 次加法） | **约 20,000× FLOPs** |

**系统启示**：对于现代大语言模型（$|V| \ge 128{,}000$，$M \ge 32{,}768$），构造稠密 `one_hot` 矩阵仅单层就需要超过 **16 GB** 显存，完全不可行；因此生产级深度学习框架必须将 `Embedding` 作为一等原生算子（Primitive Op）实现专门的索引前向与稀疏梯度累加内核。

{% enddetails %}
