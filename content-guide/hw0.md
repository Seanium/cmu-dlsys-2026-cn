**HW0** 是 CMU 10-714 / 10-414 整套 Needle 深度学习系统课程的**工程基准校准实验**。在正式构建自动微分引擎（HW1）、模块化神经网络库（HW2）与高性能 C++/CUDA 算子后端（HW3）之前，HW0 要求我们亲手打通深度学习系统的四条核心链路：**二进制数据集解析 → 数值稳定损失与矩阵反向传播 → NumPy 向量化 BLAS 调用 → C++ 裸指针内存布局与 `pybind11` FFI**。

本精学导读将逐题展开幻灯片与作业说明中省略的**完整矩阵微积分推导、IEEE-754 浮点溢出界、行优先内存与 CPU 缓存命中率分析**，并在可折叠区块内提供**经过逐行校验的完整参考实现与高频 Bug 陷阱剖析**。

---

## 一、HW0 在深度学习系统栈中的定位与任务全景

在现代深度学习框架（PyTorch / JAX / Needle）中，用户只需调用 `loss.backward()` 和 `optimizer.step()` 即可完成模型训练。HW0 刻意剥离所有高层抽象，迫使我们在“裸机”层面直面深度学习系统的两个本质问题：
1. **数学可微性与手动求导的复杂性**：两层 MLP 的矩阵反向传播就已需要小心处理维度转置、逐元素掩码与更新顺序——这正是后续 **Lecture 04–05 / HW1 引入自动微分（Autograd）计算图**的直接动机。
2. **语言表层速度与底层算子性能的错位**：为何原生 C++ 手写的三重循环矩阵乘法反而比 Python/NumPy 慢约 **5 倍**？这直接引出 **Lecture 10–12 / HW3 的核心命题——Cache 分块（Tiling）、SIMD 向量化与 GPU Shared Memory 并行**。

```text
+-----------------------------------------------------------------------------+
|                         HW0 端到端系统调用栈全景                              |
+-----------------------------------------------------------------------------+
|  [数据层]  MNIST .gz 二进制文件 (大端序 IDX3 / IDX1)                          |
|               │  parse_mnist() : gzip + struct.unpack(">IIII")              |
|               ▼                                                             |
|  [张量层]  X: float32[60000, 784] ∈ [0,1],  y: uint8[60000] ∈ {0..9}        |
|               │                                                             |
|       ┌───────┴───────────────────────────────┐                             |
|       ▼                                       ▼                             |
|  [Python / NumPy 路径]                  [C++ / pybind11 扩展路径]           |
|  • softmax_loss(Z, y)                   • py::array_t<float, c_style>       |
|  • softmax_regression_epoch()             提取裸指针 X*, y*, theta*         |
|  • nn_epoch() (2-Layer ReLU MLP)        • softmax_regression_epoch_cpp()    |
|       │  底层委托 BLAS (OpenBLAS/MKL)         │  手写三重循环 GEMM          |
|       ▼  (AVX2/AVX-512 + Cache Tiling)        ▼  (易受 Cache Miss 拖累)     |
|  [硬件层]  CPU L1/L2/L3 Cache & 浮点 FMA 单元 (~3s vs ~15s on MNIST)        |
+-----------------------------------------------------------------------------+
```

| 题号 | 核心函数与文件 | 输入形状与 Dtype | 输出 / 副作用 | 核心知识点与工程考察点 |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | `add(x, y)` (`simple_ml.py`) | 标量或 `np.ndarray` | 返回 `x + y` | `pytest -k/-s` 调试、`mugrade` 本地执行评分机制 |
| **Q2** | `parse_mnist(img, lbl)` (`simple_ml.py`) | 两个 `.gz` 文件路径 | `(X: float32[m,784], y: uint8[m])` | 大端序（Big-Endian）IDX 协议、`float64` 隐式提升陷阱 |
| **Q3** | `softmax_loss(Z, y)` (`simple_ml.py`) | `Z: float32[B,k]`, `y: uint8[B]` | 标量平均交叉熵损失 | NumPy 花式索引向量化、Log-Sum-Exp 数值稳定性 |
| **Q4** | `softmax_regression_epoch(...)` | `X[m,n]`, `y[m]`, `theta[n,k]` | 原地更新 `theta`，返回 `None` | 批矩阵梯度 $\frac{1}{B}X^T(Z-I_y)$、尾批处理与原地修改 |
| **Q5** | `nn_epoch(...)` (`simple_ml.py`) | `W1[n,d]`, `W2[d,k]` | 原地更新 `W1, W2`，返回 `None` | 两层 ReLU 反向传播矩阵链式法则、严禁提前覆写 `W2` |
| **Q6** | `softmax_regression_epoch_cpp(...)` (`simple_ml_ext.cpp`) | 裸指针 `X*, y*, theta*` + `m,n,k` | 原地更新 `theta*` | Row-Major 线性寻址、`pybind11` 零拷贝、循环序与缓存局部性 |

---

## 二、MNIST IDX 二进制协议与大端序内存布局解析（问题 2）

MNIST 官方数据文件采用极简的 **IDX 二进制格式**（外层再用 `gzip` 压缩）。在编写解析器之前，必须精确掌握文件头的字节布局与**字节序（Endianness）**。

### 1. IDX3（图像）与 IDX1（标签）字节级内存布局

现代主流 x86-64 与 Apple Silicon（ARM64）处理器默认采用**小端序（Little-Endian）**（最低有效字节存放在低地址），而 MNIST 数据集最初生成于 Sun SPARC / Motorola 68k 等大端序工作站，因此协议规定所有 32 位整数头部字段均为**大端序（Big-Endian / MSB first）**。

```text
[图像文件：train-images-idx3-ubyte.gz 解压后的字节流]
字节偏移:  0       4       8       12      16      17      ...    16 + m*28*28 - 1
         +-------+-------+-------+-------+-------+-------+------+------------------+
字段含义: | Magic |  Num  | Rows  | Cols  | px(0) | px(1) | ...  | px(m*784 - 1)    |
类型:    | >u32  | >u32  | >u32  | >u32  |  u8   |  u8   | ...  | u8               |
典型值:  | 2051  | 60000 |  28   |  28   | 0..255| 0..255| ...  | 0..255           |
         +-------+-------+-------+-------+-------+-------+------+------------------+
         |<---------- 16 字节头部 -------->|<--------- 连续像素缓冲区 -------------->|
         struct.unpack(">IIII", header)     np.frombuffer(buf, dtype=np.uint8)

[标签文件：train-labels-idx1-ubyte.gz 解压后的字节流]
字节偏移:  0       4       8       9       ...    8 + m - 1
         +-------+-------+-------+-------+------+------------------+
字段含义: | Magic |  Num  | y[0]  | y[1]  | ...  | y[m - 1]         |
类型:    | >u32  | >u32  |  u8   |  u8   | ...  | u8               |
典型值:  | 2049  | 60000 | 0..9  | 0..9  | ...  | 0..9             |
         +-------+-------+-------+-------+------+------------------+
         |<--- 8 字节 --->|<----------- 连续标签缓冲区 ------------->|
         struct.unpack(">II", header)
```

关于魔数（Magic Number）的二进制编码含义：
- `2051 = 0x00000803`：第 3 字节 `0x08` 表示数据类型为 `unsigned byte (uint8)`，第 4 字节 `0x03` 表示张量维度数为 3（`num_images × rows × cols`）。
- `2049 = 0x00000801`：第 3 字节 `0x08` 表示 `uint8`，第 4 字节 `0x01` 表示张量维度数为 1（`num_labels`）。

### 2. 三个高频工程陷阱

1. **字节序错误**：如果误用 `struct.unpack("IIII", ...)`（本机字节序，在小端机上等同于 `<IIII`），魔数 `0x00000803` 会被错读为 `0x03080000 = 50855936`，样本数 `60000` 会变成数亿，直接触发内存爆炸或 `ValueError`。必须显式指定 `>` 前缀（`>IIII` 与 `>II`）。
2. **`float64` 隐式类型提升陷阱**：如果先对 `uint8` 数组做浮点除法 `raw / 255.0`，NumPy 会将 `uint8 / float` 提升为 **`np.float64`**（占用 2 倍内存，且无法通过 `assert X.dtype == np.float32` 断言，传入 C++ `py::array_t<float>` 时还会触发额外的隐式拷贝！）。正确顺序是**先 `.astype(np.float32)`，再除以 `np.float32(255.0)`（或 `255.0`）**。
3. **测试集规模硬编码陷阱**：`parse_mnist` 会同时用于加载训练集（60,000 张）与测试集（10,000 张），甚至任意合成的 IDX 测试文件，因此**绝不能将 `60000` 或 `784` 写死**，必须从头部解包出 `num_images, num_rows, num_cols` 并动态计算 `reshape(num_images, num_rows * num_cols)`。

{% details 完整验证参考实现：parse_mnist（含断言校验与零冗余拷贝） %}
```python
def parse_mnist(image_filename, label_filename):
    with gzip.open(image_filename, "rb") as f_img:
        magic, num_images, num_rows, num_cols = struct.unpack(">IIII", f_img.read(16))
        assert magic == 2051, f"Invalid MNIST image magic number: {magic}"
        raw_images = np.frombuffer(f_img.read(), dtype=np.uint8)
        X = (
            raw_images.reshape(num_images, num_rows * num_cols)
            .astype(np.float32)
            / np.float32(255.0)
        )

    with gzip.open(label_filename, "rb") as f_lbl:
        magic, num_labels = struct.unpack(">II", f_lbl.read(8))
        assert magic == 2049, f"Invalid MNIST label magic number: {magic}"
        assert num_labels == num_images, "Image/label count mismatch"
        y = np.frombuffer(f_lbl.read(), dtype=np.uint8).copy()

    return X, y
```
**要点核查：**
- `X.shape == (num_images, num_rows * num_cols)`，对 MNIST 为 `(60000, 784)` 或 `(10000, 784)`。
- `X.dtype == np.float32`，且像素值严格映射到 `[0.0, 1.0]`（`0 -> 0.0f`，`255 -> 1.0f`）。
- `y.shape == (num_labels,)`，`y.dtype == np.uint8`；末尾 `.copy()` 确保返回可写连续缓冲区，避免只读 `bytes` 视图在下游引发意外异常。
{% enddetails %}

---

## 三、数值稳定的 Softmax 交叉熵损失推导与向量化（问题 3）

### 1. 从概率建模到交叉熵损失公式

给定未归一化的类别打分（logits）向量 $z = (z_1, \dots, z_k)^T \in \mathbb{R}^k$，Softmax 函数将其映射为满足非负性与归一化的离散概率分布：

$$
p_j = \mathrm{softmax}(z)_j = \frac{\exp(z_j)}{\sum_{r=1}^k \exp(z_r)}, \quad \sum_{j=1}^k p_j = 1
$$

对于真实类别标签 $y \in \{0, \dots, k-1\}$（编码中采用 0-indexed 下标），最大似然估计等价于最小化负对数似然（Negative Log-Likelihood，即 one-hot 目标分布与预测分布之间的交叉熵）：

$$
\ell_{\mathrm{softmax}}(z, y) = -\log p_y = -\log\!\left(\frac{\exp(z_y)}{\sum_{r=1}^k \exp(z_r)}\right) = \log\!\left(\sum_{r=1}^k \exp(z_r)\right) - z_y
$$

对包含 $B$ 个样本的小批量矩阵 $Z \in \mathbb{R}^{B \times k}$ 与标签向量 $y \in \{0, \dots, k-1\}^B$，批平均损失为：

$$
\mathcal{L}(Z, y) = \frac{1}{B} \sum_{i=0}^{B-1} \left( \log \sum_{j=0}^{k-1} \exp(Z_{i,j}) - Z_{i, y_i} \right)
$$

### 2. IEEE-754 `float32` 溢出边界与 Log-Sum-Exp 技巧

尽管 HW0 说明中指出不做数值平移也能通过本题测试，但在真实深度学习系统（包括 HW1–HW4 的 Needle 算子）中，**直接计算 `np.exp(Z)` 极其危险**：
- IEEE-754 单精度浮点数 `float32` 的最大有限正数约为 $\mathrm{FLT\_MAX} \approx 3.4028 \times 10^{38}$。
- 由于 $\ln(\mathrm{FLT\_MAX}) \approx 88.7228$，只要任意一个 logit $z_j \ge 88.73$，就会立即触发指数上溢：$\exp(89.0\text{f}) = +\infty$，进而产生 $\log(+\infty) - z_y = +\infty$；在 Softmax 概率计算中更会直接导致 $\frac{+\infty}{+\infty} = \mathrm{NaN}$，瞬间污染整个网络参数。
- 反之，若所有 logits 均为极大的负数（如 $z_j = -100$），则所有 $\exp(z_j)$ 在 `float32` 下发生下溢（underflow）归零，产生 $\log(0) = -\infty$。

**Log-Sum-Exp（LSE）平移不变性证明**：对任意实数常数 $c \in \mathbb{R}$，有

$$
\log \sum_{j=1}^k \exp(z_j) = \log \left( e^c \sum_{j=1}^k \exp(z_j - c) \right) = c + \log \sum_{j=1}^k \exp(z_j - c)
$$

取每一行的最大值 $c_i = \max_{j} Z_{i,j}$，即可同时消除上溢与下溢：
- 对所有 $j$，都有 $Z_{i,j} - c_i \le 0 \implies \exp(Z_{i,j} - c_i) \in (0, 1]$，**绝对不会上溢**；
- 至少存在一个下标 $j^*$ 使得 $Z_{i,j^*} - c_i = 0 \implies \exp(0) = 1$，因此求和项 $\sum_j \exp(Z_{i,j} - c_i) \ge 1$，取对数后结果 $\ge 0$，**绝对不会出现 $\log(0)$ 下溢**。

### 3. NumPy 向量化高阶索引细节

要从二维矩阵 `Z`（形状 `(B, k)`）的第 `i` 行取出真实类别对应的元素 `Z[i, y[i]]`，切勿写 `Z[:, y]`（那会返回一个 `(B, B)` 的错误二维矩阵！），而应使用成对整数数组索引（Advanced Indexing）：

```python
Z[np.arange(Z.shape[0]), y]   # 形状严格为 (B,)
```

{% details 完整验证参考实现：softmax_loss（直写版与数值稳定版对比） %}
```python
def softmax_loss(Z, y):
    # 版本 A：直写单行版（满足 HW0 最小要求，但在 max(Z) >= 88.73 时 float32 会溢出）
    # return np.mean(np.log(np.sum(np.exp(Z), axis=1)) - Z[np.arange(Z.shape[0]), y])

    # 版本 B：工业级数值稳定 Log-Sum-Exp 向量化实现（推荐，与版本 A 数学完全等价）
    Z_max = np.max(Z, axis=1, keepdims=True)                      # shape: (B, 1)
    log_sum_exp = Z_max[:, 0] + np.log(np.sum(np.exp(Z - Z_max), axis=1))  # shape: (B,)
    return np.mean(log_sum_exp - Z[np.arange(Z.shape[0]), y])
```
**维度与类型核查：**
- `Z_max` 形状为 `(B, 1)`，借助 NumPy 广播机制执行 `Z - Z_max`（结果形状 `(B, k)`）；
- `Z_max[:, 0]` 显式取第 0 列得到 `(B,)`（即使 `B == 1` 也保持一维，避免裸 `np.squeeze()` 降成 0 维标量）；
- 最终 `np.mean(...)` 返回整个批次的平均损失标量。
{% enddetails %}

---

## 四、Softmax 回归的矩阵微积分推导与原地 SGD（问题 4）

### 1. 逐元素到批矩阵的完整梯度推导

**第一步：损失对 logits 向量 $z \in \mathbb{R}^k$ 的偏导**。回顾单样本损失 $\ell(z, y) = \log \sum_{r=1}^k e^{z_r} - z_y$，对第 $j$ 个分量求偏导：

$$
\frac{\partial \ell(z, y)}{\partial z_j}
= \frac{1}{\sum_{r=1}^k e^{z_r}} \cdot e^{z_j} - \mathbb{1}[j = y]
= p_j - e_{y, j}
$$

其中 $p = \operatorname{normalize}(\exp(z)) \in \mathbb{R}^k$ 为 Softmax 概率向量，$e_y \in \mathbb{R}^k$ 为第 $y$ 位为 $1$ 的 one-hot 向量。写成向量形式即：

$$
\nabla_z \ell(z, y) = p - e_y \in \mathbb{R}^k
$$

**第二步：由链式法则求对参数矩阵 $\Theta \in \mathbb{R}^{n \times k}$ 的偏导**。线性假设为 $z = \Theta^T x$，即 $z_b = \sum_{a=1}^n \Theta_{a,b} x_a$。固定任意元素 $\Theta_{a,b}$，它**只**影响第 $b$ 个 logit $z_b$，且 $\frac{\partial z_b}{\partial \Theta_{a,b}} = x_a$。因此：

$$
\frac{\partial \ell}{\partial \Theta_{a,b}}
= \frac{\partial \ell}{\partial z_b} \cdot \frac{\partial z_b}{\partial \Theta_{a,b}}
= (p_b - e_{y,b}) \cdot x_a
= \left( x (p - e_y)^T \right)_{a,b}
$$

于是单样本梯度为一个秩 1 外积矩阵：$\nabla_\Theta \ell(\Theta^T x, y) = x (p - e_y)^T \in \mathbb{R}^{n \times k}$。

**第三步：扩展至包含 $B$ 个样本的小批量矩阵形式**。设当前小批量输入矩阵 $X_B \in \mathbb{R}^{B \times n}$（第 $i$ 行为 $(x^{(i)})^T$），概率矩阵 $Z_B = \operatorname{normalize}(\exp(X_B \Theta)) \in \mathbb{R}^{B \times k}$（第 $i$ 行为 $(p^{(i)})^T$），one-hot 标签矩阵 $I_y \in \mathbb{R}^{B \times k}$。批平均损失关于 $\Theta$ 的梯度为各样本外积的均值：

$$
\nabla_\Theta \mathcal{L}_B(\Theta)
= \frac{1}{B} \sum_{i=1}^B x^{(i)} \left(p^{(i)} - e_{y^{(i)}}\right)^T
= \frac{1}{B} X_B^T (Z_B - I_y)
$$

通过**维度一致性校验（Shape Check）**可瞬间确认矩阵乘法的排布必然唯一：

$$
\underbrace{X_B^T}_{n \times B} \cdot \underbrace{(Z_B - I_y)}_{B \times k} \;\longrightarrow\; \underbrace{\nabla_\Theta \mathcal{L}_B}_{n \times k} \equiv \mathrm{shape}(\Theta)
$$

### 2. 实现中的三个隐蔽工程陷阱

1. **禁止构造稠密 one-hot 矩阵 `I_y`**：如果用 `np.eye(k)[y_b]` 构造 `I_y`，在类别数 $k$ 极大（如语言模型词表 $k = 50257$）时会瞬间消耗巨量显存/内存。由于我们需要的只是 $Z_B - I_y$，直接在概率矩阵 `Z` 的真实标签位置原地减 $1$ 即可：`Z[np.arange(B), y_b] -= 1.0`。
2. **原地更新（In-Place Mutation）陷阱**：`train_softmax()` 调用 `softmax_regression_epoch(X_tr, y_tr, theta, ...)` 且不接收返回值。如果写成 `theta = theta - lr * grad`，这只会将局部变量名 `theta` 重新绑定到一块新分配的内存上，**调用者持有的原始 `theta` 保持全零不变**！必须写成 `theta -= (lr / B) * (X_b.T @ Z)`。
3. **非整除尾批（Partial Last Batch）陷阱**：当样本总数 $m$ 不能被 `batch` 整除时（例如单元测试中 `m = 53, batch = 10`），最后一个 batch 的样本数是 `B = X_b.shape[0] = 3` 而非 `10`。梯度平均必须除以**实际当前批大小 `B`**，否则尾批梯度会被错误缩小 $\frac{3}{10}$。

{% details 完整验证参考实现：softmax_regression_epoch %}
```python
def softmax_regression_epoch(X, y, theta, lr=0.1, batch=100):
    m = X.shape[0]
    for start in range(0, m, batch):
        X_b = X[start : start + batch]               # shape: (B, n)
        y_b = y[start : start + batch]               # shape: (B,)
        B = X_b.shape[0]

        # 1. 前向计算 logits 并按行做数值稳定平移
        logits = X_b @ theta                         # shape: (B, k)
        logits -= np.max(logits, axis=1, keepdims=True)

        # 2. 按行 Softmax 归一化，并原地减去 one-hot 得到 (Z - I_y)
        exp_logits = np.exp(logits)
        Z = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        Z[np.arange(B), y_b] -= 1.0                  # 原地构造 Z - I_y

        # 3. 反向梯度计算并原地更新 theta
        grad = (X_b.T @ Z) / B                       # shape: (n, k)
        theta -= lr * grad
```
{% enddetails %}

---

## 五、两层 ReLU 神经网络反向传播矩阵推导（问题 5）

### 1. 前向计算图与张量形状流

两层无偏置 ReLU 网络的批前向计算为：

$$
H_1 = X W_1, \qquad Z_1 = \mathrm{ReLU}(H_1) = \max(H_1, 0), \qquad H_2 = Z_1 W_2, \qquad \mathcal{L} = \ell_{\mathrm{softmax}}(H_2, y)
$$

前向数据流与反向伴随量（adjoint / 梯度）传播路径如下：

```text
前向传播 (Forward) ──────────────────────────────────────────────────────────►
  X [B, n] ──(× W1[n,d])──► H1 [B, d] ──(ReLU)──► Z1 [B, d] ──(× W2[d,k])──► H2 [B, k] ──► L (scalar)
                  │                                    │                         │
                  ▼                                    ▼                         ▼
             ∇W1 = X^T G1 / B                 G1 = 1{Z1>0} ⊙ (G2 W2^T)      G2 = softmax(H2) - Iy
                                                   ▲                         │
                                                   └──(× W2^T [k,d])─────────┘
                                                       ∇W2 = Z1^T G2 / B
◄────────────────────────────────────────────────────────── 反向传播 (Backward)
```

### 2. 逐层矩阵链式法则严谨证明

为了记号简洁，定义缩放后的中间梯度（对批总损失 $B \cdot \mathcal{L}$ 求导，最后统一除以 $B$）：

1. **输出层 logits 梯度 $G_2$**：与问题 4 完全相同，直接套用 Softmax 损失对 logits 的梯度结论：

   $$
   G_2 \triangleq \frac{\partial (B \cdot \mathcal{L})}{\partial H_2} = \operatorname{normalize}(\exp(Z_1 W_2)) - I_y \in \mathbb{R}^{B \times k}
   $$

2. **第二层权重梯度 $\nabla_{W_2} \mathcal{L}$**：由于 $H_2 = Z_1 W_2$ 在形式上与 $H = X \Theta$ 完全同构（仅把 $X \to Z_1, \Theta \to W_2$），故立即得到：

   $$
   \nabla_{W_2} \mathcal{L} = \frac{1}{B} Z_1^T G_2 \in \mathbb{R}^{d \times k}
   $$

3. **误差反向传播至隐藏层激活 $Z_1$**：考察元素 $(H_2)_{i,c} = \sum_{r=1}^d (Z_1)_{i,r} (W_2)_{r,c}$。每个激活元素 $(Z_1)_{i,r}$ 参与该样本所有 $k$ 个输出类别的线性组合，按多变量链式法则求和：

   $$
   \frac{\partial (B \cdot \mathcal{L})}{\partial (Z_1)_{i,r}}
   = \sum_{c=1}^k \frac{\partial (B \cdot \mathcal{L})}{\partial (H_2)_{i,c}} \cdot \frac{\partial (H_2)_{i,c}}{\partial (Z_1)_{i,r}}
   = \sum_{c=1}^k (G_2)_{i,c} (W_2)_{r,c}
   = \left( G_2 W_2^T \right)_{i,r}
   $$

   矩阵形式为 $\frac{\partial (B \cdot \mathcal{L})}{\partial Z_1} = G_2 W_2^T \in \mathbb{R}^{B \times d}$。

4. **穿过 ReLU 非线性激活得到 $G_1$**：由于 $Z_1 = \max(H_1, 0)$ 是逐元素映射，其导数（在 $0$ 点取次梯度 $0$）为指示函数 $\frac{\partial (Z_1)_{i,r}}{\partial (H_1)_{i,r}} = \mathbb{1}[(H_1)_{i,r} > 0] = \mathbb{1}[(Z_1)_{i,r} > 0]$（注意 $Z_1 > 0 \iff H_1 > 0$，因此无需额外缓存 $H_1$！）。逐元素应用链式法则得：

   $$
   G_1 \triangleq \frac{\partial (B \cdot \mathcal{L})}{\partial H_1} = \mathbf{1}\{Z_1 > 0\} \circ \left( G_2 W_2^T \right) \in \mathbb{R}^{B \times d}
   $$

5. **第一层权重梯度 $\nabla_{W_1} \mathcal{L}$**：因为 $H_1 = X W_1$，同理由外积求和得：

   $$
   \nabla_{W_1} \mathcal{L} = \frac{1}{B} X^T G_1 \in \mathbb{R}^{n \times d}
   $$

<div class="callout" markdown="1">
**致命 Bug 警告：绝对不可在计算 `G1` 之前更新 `W2`！**
许多初学者习惯“算完一层梯度就立刻更新该层权重”：先算 `grad_W2`，紧接着执行 `W2 -= lr * grad_W2`，然后再用 `G2 @ W2.T` 计算 `G1`。这会导致 `G1` 错误地使用了**更新后的 $W_2^{(t+1)}$** 而非前向传播时对应的 $W_2^{(t)}$，破坏了精确的梯度计算（虽然训练仍可能“勉强下降”，但会彻底无法通过 `numdifftools` 数值梯度测试和 `mugrade` 校验！）。正确做法是**先完成所有层的梯度计算（或至少在 `G1` 算出之后），再统一执行 `W1 -= ...` 和 `W2 -= ...`**。
</div>

{% details 完整验证参考实现：nn_epoch %}
```python
def nn_epoch(X, y, W1, W2, lr=0.1, batch=100):
    m = X.shape[0]
    for start in range(0, m, batch):
        X_b = X[start : start + batch]               # shape: (B, n)
        y_b = y[start : start + batch]               # shape: (B,)
        B = X_b.shape[0]

        # 1. 前向传播
        Z1 = np.maximum(X_b @ W1, 0)                 # shape: (B, d)
        logits = Z1 @ W2                             # shape: (B, k)
        logits -= np.max(logits, axis=1, keepdims=True)

        # 2. 反向传播（必须在修改 W2 之前完成 G1 的计算！）
        exp_logits = np.exp(logits)
        G2 = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        G2[np.arange(B), y_b] -= 1.0                 # shape: (B, k)
        G1 = (Z1 > 0) * (G2 @ W2.T)                  # shape: (B, d)

        # 3. 计算参数梯度并统一原地更新
        grad_W1 = (X_b.T @ G1) / B                   # shape: (n, d)
        grad_W2 = (Z1.T @ G2) / B                    # shape: (d, k)
        W1 -= lr * grad_W1
        W2 -= lr * grad_W2
```
**浮点精度说明：** `(Z1 > 0)` 为 `bool` 掩码数组，与 `float32` 数组 `G2 @ W2.T` 相乘在 NumPy 中保持 `float32` 类型不变，无需显式转 `float64`。
{% enddetails %}

---

## 六、C++ 原始指针内存布局、`pybind11` FFI 与性能瓶颈解剖（问题 6）

### 1. Row-Major 行优先线性寻址与 `pybind11` 零拷贝机制

当 Python 调用 `simple_ml_ext.softmax_regression_epoch_cpp(X, y, theta, lr, batch)` 时，`pybind11` 通过 CPython 的 **Buffer Protocol（`Py_buffer`）** 直接获取 NumPy 数组底层的连续物理内存首地址：
- 模板参数 `py::array_t<float, py::array::c_style>` 确保传入数组既是 `float32` 又是 **C-contiguous（行优先连续无 padding）**。对于符合条件的 NumPy 数组，该过程是**完全零拷贝（Zero-Copy）**的，因此 C++ 中对 `theta` 指针的修改会直接反映在 Python 端的 NumPy 数组中。

在行优先一维线性内存中，矩阵 $X \in \mathbb{R}^{m \times n}$ 与 $\Theta \in \mathbb{R}^{n \times k}$ 的物理排布如下：

```text
逻辑二维矩阵 X (m × n)                 物理连续一维内存 (步长 stride = [n, 1])
+------------------------+             地址偏移 (单位: float = 4 Bytes):
| x[0,0] x[0,1] ... x[0,n-1] |  ──►    [ 0 .. n-1 ]       第 0 行: X + 0*n
| x[1,0] x[1,1] ... x[1,n-1] |  ──►    [ n .. 2n-1 ]      第 1 行: X + 1*n
|   ...                  |             ...
| x[i,0] ... x[i,p] ...  |  ──►        X[i * n + p]       第 i 行第 p 列
+------------------------+

批偏移技巧：处理第 start 个样本开始的 minibatch 时，无需拷贝子矩阵！
直接指针平移：const float *X_b = X + start * n;  const unsigned char *y_b = y + start;
```

### 2. 为什么朴素 C++ 比 Python/NumPy 慢约 5 倍？（硬件微架构定量剖析）

这是 HW0 最发人深省的系统现象。让我们从硬件计算量（FLOPs）与内存访问局部性（Cache Locality）两个维度精确解剖：

1. **MNIST 单轮计算量账本**（$m = 60000,\; n = 784,\; k = 10$）：
   - 前向矩阵乘 $X_B \Theta$：每样本 $2nk$ 次浮点运算（乘 + 加），全数据集 $2mnk = 2 \times 60000 \times 784 \times 10 \approx 9.41 \times 10^8\text{ FLOPs}$；
   - 反向矩阵乘 $X_B^T G$：同样为 $2mnk \approx 9.41 \times 10^8\text{ FLOPs}$；
   - 单 epoch 合计 $\approx 1.88\text{ GFLOPs}$，10 个 epoch 合计 $\approx 18.8\text{ GFLOPs}$。

2. **朴素三重循环的两大硬件硬伤**：
   - **硬伤 A：跨行跳跃访存导致严重的 L1/L2 Cache Miss**。在标准教科书式的 `i-j-p` 循环顺序写 $H = X_B \Theta$ 时，内层循环对 `p` 递增访问 `theta[p * k + j]`，每次迭代跨越 $k \times 4 = 40$ 字节（当矩阵更大时跨越数 KB），无法有效利用 64 字节（16 个 `float32`）的 CPU Cache Line。同理，若在计算 $\text{grad} = X_B^T G$ 时按 `p-j-i` 顺序遍历，内层 `X_b[i * n + p]` 每次跳跃 $784 \times 4 = 3136$ 字节（近 50 条 Cache Line！），几乎每次访存都发生 L1 Cache Miss！
   - **硬伤 B：缺失 SIMD 向量化、寄存器分块与多线程 BLAS 微内核**。NumPy 背后链接的 OpenBLAS / Intel MKL 针对 CPU 架构汇编级手写了 GEMM 微内核（Micro-Kernel）：利用 AVX2（8 路 `float32` FMA）或 AVX-512（16 路 FMA）、L1/L2/L3 三级 Cache Blocking、软件预取（Prefetching）以及多核线程池。而 `Makefile` 中若未开启 `-O3 -march=native` 且循环结构不利于编译器自动向量化，单核标量指令吞吐量与 BLAS 之间相差可达 **10×–50×**。

3. **仅通过循环重排（Loop Interchange）即可立竿见影地消除跨步访存**：
   将前向与反向 GEMM 的循环顺序统一调整为 **`i -> p -> j`**（最内层永远是列下标 `j`）：
   - 前向：`z_row[j] += x_ip * theta_row[j]` —— `z_row` 与 `theta_row` 均为 **stride-1 连续访问**，`x_ip` 驻留于标量寄存器！
   - 反向：`grad_row[j] += x_ip * g_row[j]` —— `grad_row` 与 `g_row` 同样均为 **stride-1 连续访问**，彻底消灭 $3136$ 字节大跨步跳读，且极易被编译器自动向量化为 SIMD FMA 指令！

{% details 完整验证参考实现：softmax_regression_epoch_cpp（含缓存友好循环序与零内存泄漏） %}
注意：在 `src/simple_ml_ext.cpp` 顶部添加 `#include <algorithm>` 与 `#include <vector>`（如严格不增头文件，亦可用 `new float[...]` / `delete[]` 替代 `std::vector<float>`）。

```cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace py = pybind11;

void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
                                  float *theta, size_t m, size_t n, size_t k,
                                  float lr, size_t batch)
{
    // 在批次循环外一次性分配工作区，避免每个 minibatch 重复 malloc/free
    std::vector<float> Z(batch * k);
    std::vector<float> grad(n * k);

    for (size_t start = 0; start < m; start += batch) {
        size_t cur_batch = std::min(batch, m - start);
        const float *X_b = X + start * n;
        const unsigned char *y_b = y + start;

        // 1. 前向 GEMM: Z = X_b @ theta  (形状: cur_batch × k)
        // 采用 i -> p -> j 循环序，确保内层 theta_row[j] 与 z_row[j] 均为 stride-1 连续访存
        std::fill(Z.begin(), Z.begin() + cur_batch * k, 0.0f);
        for (size_t i = 0; i < cur_batch; ++i) {
            const float *x_row = X_b + i * n;
            float *z_row = Z.data() + i * k;
            for (size_t p = 0; p < n; ++p) {
                float x_ip = x_row[p];
                const float *theta_row = theta + p * k;
                for (size_t j = 0; j < k; ++j) {
                    z_row[j] += x_ip * theta_row[j];
                }
            }
        }

        // 2. 按行数值稳定 Softmax 归一化，并原地减去 one-hot 构造 G = Z - I_y
        for (size_t i = 0; i < cur_batch; ++i) {
            float *z_row = Z.data() + i * k;
            float max_val = z_row[0];
            for (size_t j = 1; j < k; ++j) {
                if (z_row[j] > max_val) {
                    max_val = z_row[j];
                }
            }
            float row_sum = 0.0f;
            for (size_t j = 0; j < k; ++j) {
                z_row[j] = std::exp(z_row[j] - max_val);
                row_sum += z_row[j];
            }
            float inv_sum = 1.0f / row_sum;
            for (size_t j = 0; j < k; ++j) {
                z_row[j] *= inv_sum;
            }
            z_row[y_b[i]] -= 1.0f;
        }

        // 3. 反向 GEMM: grad = X_b^T @ G  (形状: n × k)
        // 同样采用 i -> p -> j 循环序，彻底消除 X_b 的跨行大步长访存
        std::fill(grad.begin(), grad.end(), 0.0f);
        for (size_t i = 0; i < cur_batch; ++i) {
            const float *x_row = X_b + i * n;
            const float *g_row = Z.data() + i * k;
            for (size_t p = 0; p < n; ++p) {
                float x_ip = x_row[p];
                float *grad_row = grad.data() + p * k;
                for (size_t j = 0; j < k; ++j) {
                    grad_row[j] += x_ip * g_row[j];
                }
            }
        }

        // 4. 原地更新 theta: theta -= (lr / cur_batch) * grad
        float step = lr / static_cast<float>(cur_batch);
        for (size_t idx = 0; idx < n * k; ++idx) {
            theta[idx] -= step * grad[idx];
        }
    }
}
```
**进一步工程优化提示：** 注意到第 3 步开始时 `theta` 在当前 minibatch 中已不再被读取，因此甚至可以将第 3、4 步融合，省去 `grad` 缓冲区，直接在 `i -> p -> j` 内层执行 `theta[p * k + j] -= (step * x_ip) * g_row[j]`（仅与标准写法存在约 $10^{-7}$ 量级的浮点加法结合律差异）。上述显式 `grad` 实现更利于精度对齐与清晰调试。
{% enddetails %}

---

## 七、深度推导与自测思考题

{% details 思考题 1：为什么 parse_mnist 中 raw_images / 255.0 与 raw_images.astype(np.float32) / 255.0 会引发跨语言性能与正确性差异？ %}
**解答与剖析：**
1. **类型推导差异**：`raw_images` 的类型是 `np.uint8`。在 NumPy 中，`uint8` 与 Python 浮点标量 `255.0` 做真除法 `/` 时，为了保证不丢失精度，运算结果会自动提升为 **`np.float64`**（每元素 8 字节）。MNIST 训练集 `(60000, 784)` 的内存占用会从 $188.16\text{ MB}$（`float32`）暴涨至 $376.32\text{ MB}$（`float64`），直接导致 `assert X.dtype == np.float32` 单元测试失败。
2. **`pybind11` 隐式拷贝开销**：即使忽略断言直接将该 `float64` 数组传入 `softmax_regression_epoch_cpp`，C++ 绑定签名 `py::array_t<float, py::array::c_style>` 默认带有 `py::array::forcecast` 语义——`pybind11` 会被迫在每次函数调用时**重新分配一块新的 `float32` 缓冲区并逐元素拷贝转换**！更严重的是，若对可写参数 `theta` 发生隐式类型转换，`theta` 的修改将全部写进临时副本中，**原地更新彻底失效**，Python 端 `theta` 纹丝不动。
{% enddetails %}

{% details 思考题 2：在两层网络 nn_epoch 中，若输入特征或权重发生全零初始化（W1 = 0, W2 = 0），训练会发生什么现象？这与 Softmax 回归的零初始化有何本质区别？ %}
**解答与剖析：**
1. **Softmax 回归（凸优化问题）**：在 `train_softmax()` 中 `theta` 被初始化为全零矩阵 `np.zeros((n, k))`。此时所有 logits 均为 $0$，Softmax 概率均匀为 $p_j = 1/k$，但梯度 $\nabla_\Theta \mathcal{L} = \frac{1}{B} X_B^T (Z_B - I_y)$ **并不为零**（真实类别对应项为 $1/k - 1 < 0$，其余类别为 $1/k > 0$）。并且 Softmax 回归目标是严格凸函数（加上正则或固定全局极小值），从全零出发照样能稳定收敛到全局最优解。
2. **两层 ReLU 神经网络（对称性破缺失效 + 死神经元）**：若将 `W1 = 0, W2 = 0`，则前向传播有 $Z_1 = \mathrm{ReLU}(X \cdot 0) = 0$。进而反向传播时：
   - $\nabla_{W_2} \mathcal{L} = \frac{1}{B} Z_1^T G_2 = 0$；
   - $G_1 = \mathbf{1}\{Z_1 > 0\} \circ (G_2 W_2^T) = 0 \circ 0 = 0 \implies \nabla_{W_1} \mathcal{L} = 0$。
   两层权重梯度**恒等于零**，网络将永远停留在初始点无法学习！即便 `W1` 非零但所有隐藏单元初始权重完全相同，各神经元收到的梯度也完全对称，等价于只有一个隐藏单元。这正是 `train_nn()` 必须使用高斯随机初始化 `randn / sqrt(dim)` 打破对称性的根本原因（详见 Lecture 06 Kaiming/Xavier 初始化方差分析）。
{% enddetails %}

{% details 思考题 3：在 C++ 反向 GEMM（grad = X_b^T @ G）中，定量比较 p-j-i 循环序与 i-p-j 循环序的 L1 Cache 访问行为 %}
**解答与剖析：**
设当前小批量 $B = 100$，MNIST 特征维度 $n = 784$，类别数 $k = 10$，`float32` 占 4 字节，CPU L1 Data Cache 为 32 KB，Cache Line 大小为 64 字节（可容纳 16 个 `float32`）。

- **朴素 `p -> j -> i` 循环序**（最内层累加 `grad[p*k + j] += X_b[i*n + p] * G[i*k + j]`）：
  - `X_b` 的总大小为 $100 \times 784 \times 4 \approx 313.6\text{ KB} \gg 32\text{ KB}$（远超 L1 容量）；
  - 内层循环 `i` 每加 1，`X_b[i*n + p]` 的访存地址跳跃 $n \times 4 = 3136$ 字节（跨越 49 条 Cache Line），读入一条 64 字节 Cache Line 后仅使用了其中 4 字节（利用率 **6.25%**），在回到同一行的 `p+1` 列之前该行早已被 L1 Cache 驱逐；
  - `G[i*k + j]` 每次也跨越 $k \times 4 = 40$ 字节，无法连续利用 SIMD 向量加载。

- **缓存友好 `i -> p -> j` 循环序**（最内层累加 `grad_row[j] += x_ip * g_row[j]`）：
  - `X_b` 按内存物理顺序线性扫过一遍，每条 64 字节 Cache Line 载入 16 个连续特征，**100% 满利用率**且硬件流预取器（Hardware Stream Prefetcher）可精准命中；
  - `g_row[0..k-1]` 仅占 $10 \times 4 = 40$ 字节（不到 1 条 Cache Line），在整个 `p = 0..783` 循环期间**常驻 L1 甚至直接驻留于 SIMD 向量寄存器**中；
  - `grad` 大小为 $784 \times 10 \times 4 = 31.36\text{ KB}$，恰好几乎完整装入 32 KB L1 Cache，且内层 `grad_row[j]` 连续 stride-1 读写，极易触发编译器自动向量化（如 AVX2 FMA）。

这一现象将在 **Lecture 10（线性代数硬件加速）与 HW3（C++ Aligned Tiled GEMM）** 中被进一步系统化为 **Register Tiling + L1/L2 Cache Blocking** 的标准方法论。
{% enddetails %}
