HW3 是整门 CMU 10-414/714 课程从“算法与自动微分前端”跨越到“底层硬件与高性能算子系统”的关键分水岭。在这份作业中，我们将完全剥离 NumPy 的黑盒封装，亲手打造一套由 **Python 元数据视图层 + C++ SIMD 向量化 CPU 后端 + CUDA Shared Memory / 寄存器分块 GPU 后端** 构成的完整张量计算引擎。本精学指南从硬件第一性原理（Cache Line、SIMD 向量寄存器、SIMT Warp 合并访存、Shared Memory Bank 冲突与 Roofline 算术强度）出发，逐层拆解 Parts 1–9 的数学推导、架构设计与完整参考实现。

## 全局架构：为什么现代深度学习框架严格分离“视图层”与“紧凑算子核”

在 PyTorch、JAX/XLA 与 Needle 中，张量（`NDArray`）并不是物理内存的直接拷贝，而是一个指向一维扁平设备缓冲区的**仿射寻址视图（Strided View）**：

```text
+-------------------------------------------------------------------------+
|  Layer 1: Needle Autograd Frontend (Tensor / Op / DAG)                  |
+-------------------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------------+
|  Layer 2: Python NDArray View Engine (ndarray.py)                       |
|  五元组元数据: (device, handle, shape, strides, offset)                   |
|  - 零拷贝结构变换: reshape / permute / broadcast_to / __getitem__        |
|  - 统一规约调度:   reduce_view_out (permute 末轴 -> compact -> reduce)   |
|  - 分块布局调度:   __matmul__ (as_strided 4D -> compact -> matmul_tiled) |
+-------------------------------------------------------------------------+
                         | pybind11 (C++ ABI) |
             +-----------+--------------------+-----------+
             v                                            v
+-----------------------------+            +------------------------------+
|  Layer 3A: Native CPU (.cc) |            |  Layer 3B: Native CUDA (.cu) |
|  - AlignedArray (256B 对齐) |            |  - CudaArray (cudaMalloc)    |
|  - Odometer 进位 Compact    |            |  - CudaVec 常量内存传参       |
|  - AlignedDot (8x8 AVX2)    |            |  - 无状态反向进制反解坐标     |
|  - 4D Tiled GEMM            |            |  - SharedMem + 2D Reg Tiling |
+-----------------------------+            +------------------------------+
```

这一分层架构直接解决了两个核心工程矛盾：

1. **零拷贝表达力**：转置（`permute`）、广播（`broadcast_to`）、切片（`__getitem__`）、甚至卷积的 6D `im2col` 滑窗（`as_strided`）均可在 $O(d)$ 的纯 Python 元数据时间复杂度内完成，不触发任何内存分配与带宽消耗。
2. **后端核函数极简化与极致吞吐**：所有数值算子（加减乘除、超越函数、归约、矩阵乘）在进入 C++/CUDA 前统一由 `.compact()` 规整为物理连续数组，从而使底层循环天然满足 **CPU 缓存行预取（Hardware Prefetching）+ SIMD 连续加载** 与 **GPU Warp 合并访存（Coalesced Global Memory Access）**，避免在每个内核中重复编写复杂的跨步解址逻辑。

下表总结了 HW3 中同一核心算子（$1024 \times 1024$ 单精度 GEMM）在不同硬件优化层级上的访存特征与性能边界（以单核 x86-64 AVX2 与 NVIDIA T4 GPU 为基准）：

| 后端与实现方案 | 主存 / HBM 访存量（每元素 $C_{ij}$） | 算术强度 $\text{AI}$ (FLOP/Byte) | 核心性能瓶颈 | 典型实测吞吐量级 |
| :--- | :---: | :---: | :--- | :---: |
| CPU Naive `ijk` 三重循环 | $\approx 8N$ B（列访 $B$ 严重 Cache Miss） | $\approx 0.25$ | L1/L2 Cache 缺失 + 标量执行 | $\sim 0.5\text{–}1.5$ GFLOP/s |
| CPU 4D `MatmulTiled` + `AlignedDot` | 块内 $8\times 8$ 常驻 L1d 与 `ymm` 寄存器 | $\gg 2$ | AVX2 FMA 发射端口与 L2 带宽 | $\sim 20\text{–}45$ GFLOP/s |
| CUDA Naive（1 线程 = 1 元素） | $8N$ B（每次内积无跨线程复用） | $0.25$ | HBM 显存带宽（T4 上限 $\sim 80$ GFLOP/s） | $\sim 50\text{–}80$ GFLOP/s |
| CUDA Shared Memory 分块（$L=16$） | $8N / L$ B（块内复用 $L$ 次） | $L/4 = 4.0$ | Shared Memory 带宽与指令发射 | $\sim 600\text{–}1200$ GFLOP/s |
| CUDA SharedMem + 2D Reg Tiling（$L=64, V=4$） | $8N / 64$ B，SMEM 访存再降 $V$ 倍 | $16.0$ | FP32 FMA 算力与 Occupancy | $\sim 2500\text{–}4500$ GFLOP/s |

## 一、Stride / Offset 视图数学引擎与交互实验（Part 1）

在写代码前，先通过下方交互式 Stride 实验台动态观察 `permute`、`broadcast_to`、`__getitem__` 切片与 `compact` 如何改变逻辑视图与物理一维数组的映射关系：

<div data-widget="dlsys-stride-lab"></div>

### 1.1 仿射寻址公式与 Compact 充要条件

设 $d$ 维 `NDArray` 的形状为 $\mathbf{n} = (n_0, n_1, \dots, n_{d-1})$，元素步长为 $\mathbf{s} = (s_0, s_1, \dots, s_{d-1})$，起始偏移为 $o$。任意逻辑坐标 $\mathbf{i} = (i_0, i_1, \dots, i_{d-1})$（满足 $0 \le i_k < n_k$）对应底层一维数组 `handle` 中的物理下标为：

$$\operatorname{addr}(\mathbf{i}) = o + \sum_{k=0}^{d-1} i_k \cdot s_k$$

注意此处步长 $s_k$ 的单位是**元素个数（`scalar_t` 数目）**，而 NumPy 的 `strides` 单位是**字节数（byte）**——这也是 `ndarray_backend_cpu.cc` 与 `ndarray_backend_cuda.cu` 的 `to_numpy` 绑定中必须执行 `c * ELEM_SIZE` 的根本原因。

对于行主序紧凑（C-contiguous）数组，其标准紧凑步长定义为后缀乘积：

$$s_{d-1}^{\text{compact}} = 1, \qquad s_k^{\text{compact}} = \prod_{j=k+1}^{d-1} n_j = n_{k+1} \cdot s_{k+1}^{\text{compact}}$$

观察 `ndarray.py` 中的 `is_compact()` 定义：

```python
return (
    self._strides == self.compact_strides(self._shape)
    and prod(self.shape) == self._handle.size
)
```

为何仅判断步长相等还不够，必须附加 `prod(self.shape) == self._handle.size`？考虑一个 $4 \times 4$ 的紧凑矩阵（`handle.size == 16`, `strides == (4, 1)`），切片取后两行 `A[2:4, :]`：新视图的 `shape = (2, 4)`、`strides = (4, 1) == compact_strides((2, 4))`，但其 `offset = 8 != 0`！由于底层 C++/CUDA 算子直接读取 `a.ptr[0 .. a.size-1]` 而不接收 `offset`，若没有第二项约束，`A[2:4, :]` 会被误判为紧凑数组并错误地读取前两行数据。通过要求 `prod(self.shape) == self._handle.size`（结合所有切片均为原内存合法子集），直接从数学上封死了 `offset > 0` 或尾部存在未用元素的可能性。

### 1.2 四大零拷贝视图算子的严格推导

1. **`reshape(new_shape)`**：
   - **前提检查**：必须满足 `self.is_compact()` 且 $\prod n_k = \prod n'_k$，否则抛出 **`ValueError`**（注意官方 docstring 明确规定异常类型为 `ValueError`，不要写成 `assert`！）。
   - **为什么非紧凑数组不能零拷贝 `reshape`？** 考虑一个 $2 \times 3$ 矩阵转置后变为 $3 \times 2$，步长为 `(1, 2)`。按逻辑行主序展开的物理地址序列是 $[0, 3, 1, 4, 2, 5]$——相邻元素的物理间距交替出现 $+3$ 和 $-2$，无法用任何单一常数步长表示成 $(6,)$ 一维向量。
   - **新元数据**：`shape = new_shape`，`strides = NDArray.compact_strides(new_shape)`，复用 `self._handle` 与 `self._offset`。

2. **`permute(new_axes)`**：
   - 设置换 $\pi = \text{new\_axes}$ 是 $(0, 1, \dots, d-1)$ 的一个双射。新数组在坐标 $\mathbf{i}'$ 处应等于原数组在坐标 $\mathbf{i}$ 处的值，其中 $i_{\pi(k)} = i'_k$。代入寻址公式：
     $$\operatorname{addr}(\mathbf{i}) = o + \sum_{k=0}^{d-1} i_{\pi(k)} \cdot s_{\pi(k)} = o + \sum_{k=0}^{d-1} i'_k \cdot s_{\pi(k)}$$
   - 因此只需同步重排形状与步长元组：
     $$n'_k = n_{\pi(k)}, \qquad s'_k = s_{\pi(k)}, \qquad o' = o$$

3. **`broadcast_to(new_shape)`**：
   - 要求维数相同（`len(new_shape) == self.ndim`），且对每一维 $k$，要么 $n'_k = n_k$，要么 $n_k = 1$。
   - 当 $n_k = 1$ 被扩展为 $n'_k > 1$ 时，逻辑坐标 $i'_k \in \{0, 1, \dots, n'_k - 1\}$ 必须全部映射到唯一元素 $i_k = 0$。令 $s'_k = 0$，则 $i'_k \cdot s'_k \equiv 0$，零拷贝实现广播！
   - **细节陷阱**：若某维本身满足 $n_k = 1$ 且 $n'_k = 1$（形状未变），应优先走 `if old_s == new_s: keep stride` 而非强行置零 `stride = 0`，否则会把原本紧凑的 `(1, 4)` 数组广播到 `(1, 4)` 时破坏其 `compact_strides = (4, 1)`，诱发后续不必要的 `.compact()` 拷贝。

4. **`__getitem__(slices)`**：
   - 起始代码已将任意切片、整数与负下标归一化为显式非负 `slice(start, stop, step)` 元组，满足 `0 <= start < stop <= shape[k]` 且 `step > 0`。
   - 新视图的第 $k$ 维有效下标集合为 $\{\text{start}_k + j \cdot \text{step}_k \mid \text{start}_k + j \cdot \text{step}_k < \text{stop}_k\}$，元素个数为向上取整：
     $$n'_k = \left\lceil \frac{\text{stop}_k - \text{start}_k}{\text{step}_k} \right\rceil = \frac{\text{stop}_k - \text{start}_k + \text{step}_k - 1}{\text{step}_k}$$
   - 将 $i_k = \text{start}_k + i'_k \cdot \text{step}_k$ 代入原寻址公式，按常数项与变量项拆分：
     $$\operatorname{addr}(\mathbf{i}') = o + \sum_{k=0}^{d-1} (\text{start}_k + i'_k \cdot \text{step}_k) s_k = \underbrace{\left(o + \sum_{k=0}^{d-1} \text{start}_k \cdot s_k\right)}_{o'} + \sum_{k=0}^{d-1} i'_k \cdot \underbrace{(\text{step}_k \cdot s_k)}_{s'_k}$$
   - **链式切片不变量**：务必在 `self._offset` 基础上**累加**偏移量（而非覆盖），这样 `A[1:, 2:][::2, 1:]` 的二次切片才能正确叠加偏移。

<div class="callout" markdown="1">
**工程避坑提醒（Part 1）**：切勿在 `__getitem__` 中调用 `self.as_strided(new_shape, new_strides)`！因为 `as_strided()` 固定沿用 `self._offset` 而不会更新 `offset`，必须直接调用 `NDArray.make(new_shape, strides=new_strides, device=self.device, handle=self._handle, offset=new_offset)`。
</div>

{% details Part 1 完整参考实现与边界校验解析（`python/needle/backend_ndarray/ndarray.py`） %}
```python
    def reshape(self, new_shape: tuple[int, ...]) -> "NDArray":
        if not self.is_compact() or prod(self.shape) != prod(new_shape):
            raise ValueError(
                f"Cannot reshape array of shape {self.shape} (compact={self.is_compact()}) "
                f"into shape {new_shape}"
            )
        return NDArray.make(
            new_shape,
            strides=NDArray.compact_strides(new_shape),
            device=self.device,
            handle=self._handle,
            offset=self._offset,
        )

    def permute(self, new_axes: tuple[int, ...]) -> "NDArray":
        assert len(new_axes) == self.ndim, "new_axes length must match ndim"
        assert sorted(new_axes) == list(range(self.ndim)), "new_axes must be a permutation of axes"
        new_shape = tuple(self._shape[i] for i in new_axes)
        new_strides = tuple(self._strides[i] for i in new_axes)
        return NDArray.make(
            new_shape,
            strides=new_strides,
            device=self.device,
            handle=self._handle,
            offset=self._offset,
        )

    def broadcast_to(self, new_shape: tuple[int, ...]) -> "NDArray":
        assert len(new_shape) == self.ndim, "broadcast_to requires same number of dimensions"
        new_strides = []
        for old_s, new_s, stride in zip(self._shape, new_shape, self._strides):
            if old_s == new_s:
                new_strides.append(stride)
            elif old_s == 1:
                new_strides.append(0)
            else:
                raise AssertionError(
                    f"Cannot broadcast dimension of size {old_s} to {new_s}"
                )
        return NDArray.make(
            new_shape,
            strides=tuple(new_strides),
            device=self.device,
            handle=self._handle,
            offset=self._offset,
        )

    def __getitem__(self, idxs: int | slice | tuple[int | slice, ...]) -> "NDArray":
        # (官方预处理代码：将所有索引统一转为非负显式 slice 元组)
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        idxs = tuple(
            s + self.shape[i] if isinstance(s, int) and s < 0 else s
            for i, s in enumerate(idxs)
        )
        slices = tuple(
            [
                self.process_slice(s, i) if isinstance(s, slice) else slice(s, s + 1, 1)
                for i, s in enumerate(idxs)
            ]
        )
        assert len(slices) == self.ndim, "Need indexes equal to number of dimensions"

        new_shape = tuple(
            (s.stop - s.start + s.step - 1) // s.step for s in slices
        )
        new_strides = tuple(
            stride * s.step for stride, s in zip(self._strides, slices)
        )
        new_offset = self._offset + sum(
            stride * s.start for stride, s in zip(self._strides, slices)
        )
        return NDArray.make(
            new_shape,
            strides=new_strides,
            device=self.device,
            handle=self._handle,
            offset=new_offset,
        )
```

**核心验证用例自查**：
- `A = NDArray(np.arange(16).reshape(4, 4))`：
  - `A[1:4:2, 0:4:3]`：归一化切片 `(slice(1,4,2), slice(0,4,3))`，`new_shape = ((4-1+1)//2, (4-0+2)//3) = (2, 2)`，`new_strides = (8, 3)`，`new_offset = 1*4 + 0*1 = 4`，对应物理下标 `[4, 7, 12, 15]`。
  - `A[2, 2]`：归一化为 `(slice(2,3,1), slice(2,3,1))`，`new_shape = (1, 1)`，维数仍保持 2D。
  - 切片后再切片：`A[1:, 1:][1::2, ::2]` 两次 `offset` 线性相加，步长相乘，完全不拷贝内存。
{% enddetails %}

## 二、CPU 后端：里程表进位算法、模板化算子与归约（Parts 2–4）

### 2.1 `Compact` 与 `Setitem` 的 CPU 硬件访存与 $O(1)$ 均摊步进

在 CPU 上遍历任意 $d$ 维跨步数组有两种经典算法：

1. **除法取模反解（Division-Modulo Decoding）**：对每个线性下标 `cnt`，用 $d$ 次整数除法 `/` 和取模 `%` 反算多维坐标再乘步长求和。在 x86-64 CPU 上，64 位整数除法指令 `div` 延迟高达 **20–40 个时钟周期**且不可完全流水化，当 $d=6$（如 `im2col`）时，仅地址计算就会吞噬上百周期。
2. **里程表增量进位法（Odometer Carry Increment）**：维护当前多维坐标向量 `idx[0..d-1]` 与当前跨步物理位置 `strided_pos`（初始值为 `offset`）。每次访问完后：
   - 末维 `idx[d-1]` 加 1，同时 `strided_pos += strides[d-1]`；
   - 若 `idx[d-1] < shape[d-1]`，立即 `break`（覆盖绝大多数迭代，无除法、仅 1 次整数加法！）；
   - 若发生溢出（`idx[k] == shape[k]`），将 `strided_pos` 回退 `shape[k] * strides[k]`，`idx[k]` 归零，继续向高位 `k - 1` 进位。

**均摊复杂度证明**：在遍历总计 $N = \prod_{k=0}^{d-1} n_k$ 个元素时，第 $k$ 维发生进位的次数为 $\prod_{j=0}^{k} n_j$。若最内维 $n_{d-1} \ge 2$，总进位步数满足几何级数上界 $< 2N$，即**每元素均摊指针步进次数严格为 $O(1)$**，完全消除了整数除法指令！

此外，由于 `Compact`（跨步读 $\to$ 连续写）、`EwiseSetitem`（连续读 $\to$ 跨步写）与 `ScalarSetitem`（常量 $\to$ 跨步写）共享完全相同的 `(cnt, strided_pos)` 遍历轨迹，只需编写一个内联模板辅助函数 `StridedLoop`，即可零开销复用全部三者。

### 2.2 逐元素、标量算子与归约的工程细节（Parts 3–4）

- **模板化 Functor 零抽象开销**：C++ 编译期模板实例化（`template <typename Op>`）会将每个 Functor 内联展开为与手写循环完全等价的机器码，并允许编译器对连续数组直接生成 AVX2/NEON 向量化指令（例如 `EwiseMul` 一次处理 8 个 `float32`）。
- **布尔比较返回值规范**：`EwiseEq`、`ScalarEq`、`EwiseGe`、`ScalarGe` 必须将 `bool` 结果显式转为 `scalar_t`（`1.0f` 或 `0.0f`），与 `ndarray_backend_numpy.py` 的 `.astype(np.float32)` 严格对齐。
- **`ReduceMax` 的经典全负数陷阱**：在 `ReduceMax(a, out, reduce_size)` 中，**严禁将局部最大值初始化为 `0.0f` 或 `INT_MIN`**！如果输入数组全部为负浮点数（例如 `[-3.5, -1.2, -9.8]`），初始化为 `0.0f` 会错误返回 `0.0f`。正确做法是以当前归约块的首元素 `scalar_t max_val = a.ptr[base]` 初始化，循环从 `j = 1` 开始比较。

{% details Parts 2–4 完整参考实现与 pybind11 绑定（`src/ndarray_backend_cpu.cc`） %}
```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace needle {
namespace cpu {

// 通用里程表增量进位遍历器：O(1) 均摊指针推进，支持任意维度（含 6D im2col）
template <typename Fn>
inline void StridedLoop(const std::vector<int32_t>& shape,
                        const std::vector<int32_t>& strides,
                        size_t offset, Fn fn) {
  const size_t ndim = shape.size();
  size_t total = 1;
  for (size_t d = 0; d < ndim; d++) {
    total *= static_cast<size_t>(shape[d]);
  }
  if (total == 0) return;

  std::vector<int32_t> idx(ndim, 0);
  int64_t strided_pos = static_cast<int64_t>(offset);

  for (size_t cnt = 0; cnt < total; cnt++) {
    fn(cnt, static_cast<size_t>(strided_pos));
    for (int d = static_cast<int>(ndim) - 1; d >= 0; d--) {
      idx[d]++;
      strided_pos += strides[d];
      if (idx[d] < shape[d]) {
        break;
      }
      strided_pos -= static_cast<int64_t>(shape[d]) * strides[d];
      idx[d] = 0;
    }
  }
}

void Compact(const AlignedArray& a, AlignedArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  StridedLoop(shape, strides, offset, [&](size_t cnt, size_t pos) {
    out->ptr[cnt] = a.ptr[pos];
  });
}

void EwiseSetitem(const AlignedArray& a, AlignedArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  StridedLoop(shape, strides, offset, [&](size_t cnt, size_t pos) {
    out->ptr[pos] = a.ptr[cnt];
  });
}

void ScalarSetitem(const size_t size, scalar_t val, AlignedArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  (void)size;  // 等于 prod(shape)
  StridedLoop(shape, strides, offset, [&](size_t /*cnt*/, size_t pos) {
    out->ptr[pos] = val;
  });
}

// ---------- Part 3: 模板化逐元素与标量算子 ----------

template <typename Fn>
inline void EwiseBinary(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, Fn fn) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = fn(a.ptr[i], b.ptr[i]);
  }
}

template <typename Fn>
inline void ScalarBinary(const AlignedArray& a, scalar_t val, AlignedArray* out, Fn fn) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = fn(a.ptr[i], val);
  }
}

template <typename Fn>
inline void EwiseUnary(const AlignedArray& a, AlignedArray* out, Fn fn) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = fn(a.ptr[i]);
  }
}

void EwiseMul(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  EwiseBinary(a, b, out, [](scalar_t x, scalar_t y) { return x * y; });
}
void ScalarMul(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  ScalarBinary(a, val, out, [](scalar_t x, scalar_t y) { return x * y; });
}
void EwiseDiv(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  EwiseBinary(a, b, out, [](scalar_t x, scalar_t y) { return x / y; });
}
void ScalarDiv(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  ScalarBinary(a, val, out, [](scalar_t x, scalar_t y) { return x / y; });
}
void ScalarPower(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  ScalarBinary(a, val, out, [](scalar_t x, scalar_t y) { return std::pow(x, y); });
}
void EwiseMaximum(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  EwiseBinary(a, b, out, [](scalar_t x, scalar_t y) { return std::max(x, y); });
}
void ScalarMaximum(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  ScalarBinary(a, val, out, [](scalar_t x, scalar_t y) { return std::max(x, y); });
}
void EwiseEq(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  EwiseBinary(a, b, out, [](scalar_t x, scalar_t y) -> scalar_t { return x == y ? 1.0f : 0.0f; });
}
void ScalarEq(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  ScalarBinary(a, val, out, [](scalar_t x, scalar_t y) -> scalar_t { return x == y ? 1.0f : 0.0f; });
}
void EwiseGe(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  EwiseBinary(a, b, out, [](scalar_t x, scalar_t y) -> scalar_t { return x >= y ? 1.0f : 0.0f; });
}
void ScalarGe(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  ScalarBinary(a, val, out, [](scalar_t x, scalar_t y) -> scalar_t { return x >= y ? 1.0f : 0.0f; });
}
void EwiseLog(const AlignedArray& a, AlignedArray* out) {
  EwiseUnary(a, out, [](scalar_t x) { return std::log(x); });
}
void EwiseExp(const AlignedArray& a, AlignedArray* out) {
  EwiseUnary(a, out, [](scalar_t x) { return std::exp(x); });
}
void EwiseTanh(const AlignedArray& a, AlignedArray* out) {
  EwiseUnary(a, out, [](scalar_t x) { return std::tanh(x); });
}

// ---------- Part 4: 连续块归约算子 ----------

void ReduceMax(const AlignedArray& a, AlignedArray* out, size_t reduce_size) {
  for (size_t i = 0; i < out->size; i++) {
    const size_t base = i * reduce_size;
    scalar_t max_val = a.ptr[base];
    for (size_t j = 1; j < reduce_size; j++) {
      if (a.ptr[base + j] > max_val) {
        max_val = a.ptr[base + j];
      }
    }
    out->ptr[i] = max_val;
  }
}

void ReduceSum(const AlignedArray& a, AlignedArray* out, size_t reduce_size) {
  for (size_t i = 0; i < out->size; i++) {
    const size_t base = i * reduce_size;
    scalar_t sum_val = 0.0f;
    for (size_t j = 0; j < reduce_size; j++) {
      sum_val += a.ptr[base + j];
    }
    out->ptr[i] = sum_val;
  }
}

}  // namespace cpu
}  // namespace needle
```

**提醒**：别忘了在 `PYBIND11_MODULE(ndarray_backend_cpu, m)` 末尾取消 `ewise_mul` 到 `reduce_sum` 的全部 `m.def(...)` 注释！
{% enddetails %}

## 三、CPU 矩阵乘法：4D 分块内存布局、对齐与 SIMD 向量化（Part 5）

### 3.1 为什么 4D 分块布局 + `AlignedDot` 能带来 20–40 倍加速？

先看朴素行主序矩阵乘法 $C = A B$（$A \in \mathbb{R}^{m \times n}, B \in \mathbb{R}^{n \times p}$）的经典 `i-j-k` 循环为什么慢如蜗牛：
- 内层循环按列访问 $B[k][j]$，每次步进 $p$ 个浮点数（当 $p=1024$ 时跨越 $4096$ 字节 = 整整一页内存！）。
- CPU 每次 Cache Miss 会拉取整条 **64 字节 Cache Line（16 个 `float32`）**，但内层循环只用掉其中 4 字节，另外 60 字节在被再次使用前就被逐出 L1d Cache——**有效带宽利用率暴跌至 $1/16$**！

在 `ndarray.py` 的 `__matmul__` 中，当 $m, n, p$ 均是 `TILE = 8` 的倍数时，框架巧妙利用零拷贝视图 + `compact()` 把矩阵重排为 **4D Tile-Major（块内连续）物理布局**：

```python
def tile(a, tile):
    return a.as_strided(
        (a.shape[0] // tile, a.shape[1] // tile, tile, tile),
        (a.shape[1] * tile, tile, a.shape[1], 1),
    )
```

对照一下重排前后的物理内存排布：

```text
传统 2D Row-Major (A: M x N)                    4D Tiled Contiguous (A: M/8 x N/8 x 8 x 8)
+--------+--------+--------+                    +-----------------------------------------+
| Row 0: | T(0,0) | T(0,1) | ... (跨度 N)       | Tile(0,0): 8x8=64 floats = 256B 严格连续 |
| Row 1: | T(0,0) | T(0,1) | ...                |   Row0(32B) Row1(32B) ... Row7(32B)     |
|  ...   |        |        |                    +-----------------------------------------+
| Row 7: | T(0,0) | T(0,1) | ...                | Tile(0,1): 8x8=64 floats = 256B 严格连续 |
+--------+--------+--------+                    +-----------------------------------------+
访问 8x8 子块需跳跨 8 条不相邻缓存行               每个 8x8 子块精确占据 4 条连续 64B 缓存行
                                                且由 posix_memalign 保证 256B 首地址对齐！
```

### 3.2 `AlignedDot` 的三大编译器/微架构协同机制

当 `TILE = 8` 且 `ELEM_SIZE = 4` 时，每行恰好为 $8 \times 4 = 32$ 字节 = **256 位**——这正好等于现代 x86-64 CPU 的一条 **AVX2 向量寄存器（`ymm0`–`ymm15`）**宽度（可同时装入 8 个 `float32`）！

`AlignedDot` 起始代码提供的三条编译提示缺一不可：

1. **`__restrict__` 消除指针别名（Pointer Aliasing）**：若没有 `__restrict__`，C++ 标准允许 `out` 与 `a`/`b` 在内存中重叠，编译器被迫在每次写入 `out[i][j]` 后重新从内存重载 `a` 和 `b`，完全无法将 `out` 的 8 行（8 个 `ymm` 寄存器）常驻寄存器文件。加上 `__restrict__` 后，编译器得以放心地把 `out` 的 $8 \times 8$ 累加器全程保留在 8 个 `ymm` 向量寄存器中，直到整个 `AlignedDot` 结束才写回一次！
2. **`__builtin_assume_aligned(ptr, TILE * ELEM_SIZE)`（32 字节对齐保证）**：因为每个 Tile 占 $64 \times 4 = 256$ 字节，而 `AlignedArray` 首地址由 `posix_memalign(..., 256, ...)` 分配，因此**每一个 Tile 的首地址及 Tile 内每一行的首地址都严格是 32 字节的整数倍**！编译器据此省去非对齐处理的标量前导/尾随循环（peeling/epilogue loop），直接生成对齐向量指令 `vmovaps` + `vbroadcastss` + `vfmadd231ps`。
3. **内层循环采用 `i-k-j` 序实现“标量广播 × 整行向量 FMA”**：
   - 固定 $i \in [0, 8)$、$k \in [0, 8)$，将标量 `a[i * 8 + k]` 广播到一条 `ymm` 寄存器（`vbroadcastss`）；
   - 将连续的整行 `b[k * 8 + 0..7]` 一次载入 `ymm`（`vmovaps`）；
   - 执行单条融合乘加 `vfmadd231ps` 更新 `out[i * 8 + 0..7]`。
   - 在 `clang++ -O3` 下，整个 $8 \times 8 \times 8$ 微内核会被完全展开（fully unrolled），**单次 `AlignedDot` 执行 512 次乘加（1024 FLOPs）只需 64 条 FMA 向量指令**，L1d 命中率接近 100%！

### 3.3 `MatmulTiled` 的 4D 块基址与输出清零陷阱

设分块网格尺寸为 $M_T = m / T, \; N_T = n / T, \; P_T = p / T$，单块元素数 $T^2 = \text{TILE} \times \text{TILE}$。在紧凑 4D 数组中，第 $(r, c)$ 个子块的一维首地址为 $(r \cdot C_{\text{tiles}} + c) \cdot T^2$：

- `A` 块 $(i, k)$ 基址：`a.ptr + (static_cast<size_t>(i) * N_T + k) * (TILE * TILE)`
- `B` 块 $(k, j)$ 基址：`b.ptr + (static_cast<size_t>(k) * P_T + j) * (TILE * TILE)`
- `out` 块 $(i, j)$ 基址：`out->ptr + (static_cast<size_t>(i) * P_T + j) * (TILE * TILE)`

<div class="callout" markdown="1">
**高频 Bug 排查（`test_matmul_tiled` 失败常见原因）**：
1. **忘记初始化 `out` 为 0**：`AlignedArray` 底层调用 `posix_memalign` 分配未清零的脏内存，而 `AlignedDot` 执行的是 `+=` 累加，若不在 `MatmulTiled` 开头执行 `std::fill(out->ptr, out->ptr + (size_t)m * p, 0.0f)`，结果必定包含随机垃圾值。
2. **非方阵分块网格写错行跨度**：当 $m \ne n \ne p$ 时，切勿把 `a` 的块步长 `N_T` 误写成 `P_T` 或 `M_T`！`test_matmul_tiled` 专门测试了非方阵网格。
</div>

{% details Part 5 完整参考实现：`Matmul`、`AlignedDot` 与 `MatmulTiled`（`src/ndarray_backend_cpu.cc`） %}
```cpp
void Matmul(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, uint32_t m, uint32_t n,
            uint32_t p) {
  std::fill(out->ptr, out->ptr + static_cast<size_t>(m) * p, 0.0f);
  // 采用 i-k-j 循环序：内层 j 同时连续访问 b[k, j] 与 out[i, j]，显著优于 i-j-k
  for (uint32_t i = 0; i < m; i++) {
    for (uint32_t k = 0; k < n; k++) {
      const scalar_t a_ik = a.ptr[static_cast<size_t>(i) * n + k];
      const scalar_t* b_row = b.ptr + static_cast<size_t>(k) * p;
      scalar_t* out_row = out->ptr + static_cast<size_t>(i) * p;
      for (uint32_t j = 0; j < p; j++) {
        out_row[j] += a_ik * b_row[j];
      }
    }
  }
}

inline void AlignedDot(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ out) {
  a = (const float*)__builtin_assume_aligned(a, TILE * ELEM_SIZE);
  b = (const float*)__builtin_assume_aligned(b, TILE * ELEM_SIZE);
  out = (float*)__builtin_assume_aligned(out, TILE * ELEM_SIZE);

  for (size_t i = 0; i < TILE; i++) {
    for (size_t k = 0; k < TILE; k++) {
      const float a_ik = a[i * TILE + k];
      for (size_t j = 0; j < TILE; j++) {
        out[i * TILE + j] += a_ik * b[k * TILE + j];
      }
    }
  }
}

void MatmulTiled(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, uint32_t m,
                 uint32_t n, uint32_t p) {
  std::fill(out->ptr, out->ptr + static_cast<size_t>(m) * p, 0.0f);
  const size_t M_T = m / TILE;
  const size_t N_T = n / TILE;
  const size_t P_T = p / TILE;
  const size_t tile_elems = TILE * TILE;

  for (size_t i = 0; i < M_T; i++) {
    for (size_t j = 0; j < P_T; j++) {
      float* out_tile = out->ptr + (i * P_T + j) * tile_elems;
      for (size_t k = 0; k < N_T; k++) {
        const float* a_tile = a.ptr + (i * N_T + k) * tile_elems;
        const float* b_tile = b.ptr + (k * P_T + j) * tile_elems;
        AlignedDot(a_tile, b_tile, out_tile);
      }
    }
  }
}
```
{% enddetails %}

## 四、CUDA 后端：无状态坐标反解、`CudaVec` 与并行原语（Parts 6–8）

### 4.1 SIMT 架构下的无状态跨步寻址（`CompactKernel` / `Setitem`）

在 GPU 的 SIMT（Single Instruction, Multiple Threads）执行模型中，数万个线程以 32 线程为一组（Warp）并发执行，彼此没有前后序依赖，因此无法像 CPU 那样靠里程表递推。每个线程必须仅凭自己的全局线性编号：

$$\text{gid} = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}$$

以**纯函数**形式直接还原出多维逻辑坐标 $(i_0, i_1, \dots, i_{d-1})$ 并计算跨步物理位置。由于紧凑数组按混合进制（Mixed-Radix）编码：

$$\text{gid} = i_0 (n_1 n_2 \cdots n_{d-1}) + i_1 (n_2 \cdots n_{d-1}) + \dots + i_{d-2} n_{d-1} + i_{d-1}$$

只需从最末维 $k = d-1$ 向第 $0$ 维逆序做取模与整除，即可一步提取出每一维坐标而**无需预计算紧凑步长数组**：

$$\text{rem} \leftarrow \text{gid}; \qquad \text{for } k = d-1 \text{ down to } 0:\quad i_k = \text{rem} \bmod n_k, \quad \text{rem} \leftarrow \lfloor \text{rem} / n_k \rfloor, \quad \text{pos} \mathrel{+}= i_k \cdot s_k$$

**数值手算验证**：设 3D 数组 `shape = (2, 3, 4)`、`strides = (12, 1, 3)`（转置后二三维）、`offset = 5`，求线程 `gid = 17` 的跨步偏移：
- $k = 2$: $i_2 = 17 \bmod 4 = 1$, $\text{rem} = \lfloor 17 / 4 \rfloor = 4$, $\text{pos} = 5 + 1 \times 3 = 8$
- $k = 1$: $i_1 = 4 \bmod 3 = 1$, $\text{rem} = \lfloor 4 / 3 \rfloor = 1$, $\text{pos} = 8 + 1 \times 1 = 9$
- $k = 0$: $i_0 = 1 \bmod 2 = 1$, $\text{rem} = 0$, $\text{pos} = 9 + 1 \times 12 = 21$
校验逻辑坐标 $(1, 1, 1)$ 对应的紧凑下标：$1 \times 12 + 1 \times 4 + 1 = 17$，完全吻合！

### 4.2 为什么 `CudaVec` 比 `cudaMalloc` 快几个数量级？

CUDA Kernel 的按值参数（如 36 字节的 `CudaVec` 结构体）由驱动直接打包写入硬件的 **Constant Memory（常量内存）参数区**，通过指令发射队列随 Kernel Launch 一并送入 GPU。当一个 Warp 内 32 个线程同时读取相同的 `shape.data[d]` 和 `strides.data[d]` 时，Constant Cache 在 **单周期内广播给全部 32 线程**，零显存延迟且彻底避免了 `cudaMalloc` / `cudaMemcpy` / `cudaFree` 引入的宿主-设备同步屏障！

### 4.3 Parts 7–8：CUDA 逐元素核函数与归约性能剖析

- **边界守卫 `if (gid < size)`**：`CudaOneDim(size)` 启动的线程总数为 $\lceil \text{size} / 256 \rceil \times 256$，最后一个 Block 必然包含多余线程。若遗漏 `if (gid < size)`，尾块线程越界访问非法显存，会触发异步 `cudaErrorIllegalAddress` 导致后续所有 CUDA 调用崩溃。
- **单精度设备数学函数**：在 CUDA 设备端，`powf`、`fmaxf`、`logf`、`expf`、`tanhf` 直接映射到 GPU 单精度 SFU（Special Function Unit）硬件流水线，避免无意提升为双精度 `double`（消费级与 T4 GPU 的 FP64 算力仅为 FP32 的 $1/32$！）。
- **归约（Part 8）的性能权衡**：按作业要求，每个输出元素由 1 个线程顺序循环 `reduce_size` 次即可完全通过测试。但从系统角度看，当执行 `A.sum(axis=None)` 时，`out->size == 1`，整个 GPU（例如 T4 的 40 个 SM、2560 个 CUDA Core）上**只有 1 个线程在工作**！生产级库（CUB / PyTorch）会采用两阶段树形归约：先在 Block 内通过 Shared Memory 与 Warp Shuffle 指令（`__shfl_down_sync(0xffffffff, val, offset)`）在 $O(\log B)$ 步内并行归约局部块，再用第二个 Kernel 聚合各 Block 的部分和。

{% details Parts 6–8 完整参考实现（`src/ndarray_backend_cuda.cu`） %}
```cpp
#include <cmath>

namespace needle {
namespace cuda {

// ---------- Part 6: 设备端无状态跨步索引映射 + Compact / Setitem ----------

__device__ inline size_t StridedIndex(size_t gid, const CudaVec& shape,
                                      const CudaVec& strides, size_t offset) {
  size_t pos = offset;
  size_t rem = gid;
  for (int d = static_cast<int>(shape.size) - 1; d >= 0; d--) {
    size_t coord = rem % static_cast<size_t>(shape.data[d]);
    rem /= static_cast<size_t>(shape.data[d]);
    pos += coord * static_cast<size_t>(strides.data[d]);
  }
  return pos;
}

__global__ void CompactKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                              CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    out[gid] = a[StridedIndex(gid, shape, strides, offset)];
  }
}

__global__ void EwiseSetitemKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                                   CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    out[StridedIndex(gid, shape, strides, offset)] = a[gid];
  }
}

void EwiseSetitem(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  CudaDims dim = CudaOneDim(a.size);
  EwiseSetitemKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, a.size, VecToCuda(shape),
                                              VecToCuda(strides), offset);
}

__global__ void ScalarSetitemKernel(size_t size, scalar_t val, scalar_t* out, CudaVec shape,
                                    CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    out[StridedIndex(gid, shape, strides, offset)] = val;
  }
}

void ScalarSetitem(size_t size, scalar_t val, CudaArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  CudaDims dim = CudaOneDim(size);
  ScalarSetitemKernel<<<dim.grid, dim.block>>>(size, val, out->ptr, VecToCuda(shape),
                                               VecToCuda(strides), offset);
}

// ---------- Part 7: Functor 模板化 CUDA Elementwise / Scalar 算子 ----------

template <typename Op>
__global__ void EwiseBinaryKernel(const scalar_t* a, const scalar_t* b, scalar_t* out,
                                  size_t size, Op op) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = op(a[gid], b[gid]);
}

template <typename Op>
__global__ void ScalarBinaryKernel(const scalar_t* a, scalar_t val, scalar_t* out,
                                   size_t size, Op op) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = op(a[gid], val);
}

template <typename Op>
__global__ void EwiseUnaryKernel(const scalar_t* a, scalar_t* out, size_t size, Op op) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = op(a[gid]);
}

struct MulOp { __device__ scalar_t operator()(scalar_t x, scalar_t y) const { return x * y; } };
struct DivOp { __device__ scalar_t operator()(scalar_t x, scalar_t y) const { return x / y; } };
struct PowOp { __device__ scalar_t operator()(scalar_t x, scalar_t y) const { return powf(x, y); } };
struct MaxOp { __device__ scalar_t operator()(scalar_t x, scalar_t y) const { return fmaxf(x, y); } };
struct EqOp  { __device__ scalar_t operator()(scalar_t x, scalar_t y) const { return x == y ? 1.0f : 0.0f; } };
struct GeOp  { __device__ scalar_t operator()(scalar_t x, scalar_t y) const { return x >= y ? 1.0f : 0.0f; } };
struct LogOp { __device__ scalar_t operator()(scalar_t x) const { return logf(x); } };
struct ExpOp { __device__ scalar_t operator()(scalar_t x) const { return expf(x); } };
struct TanhOp { __device__ scalar_t operator()(scalar_t x) const { return tanhf(x); } };

#define DEFINE_CUDA_EWISE_BINARY(NAME, OP)                                           \
  void NAME(const CudaArray& a, const CudaArray& b, CudaArray* out) {                \
    CudaDims dim = CudaOneDim(out->size);                                            \
    EwiseBinaryKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size, OP{}); \
  }

#define DEFINE_CUDA_SCALAR_BINARY(NAME, OP)                                          \
  void NAME(const CudaArray& a, scalar_t val, CudaArray* out) {                      \
    CudaDims dim = CudaOneDim(out->size);                                            \
    ScalarBinaryKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size, OP{}); \
  }

#define DEFINE_CUDA_EWISE_UNARY(NAME, OP)                                            \
  void NAME(const CudaArray& a, CudaArray* out) {                                    \
    CudaDims dim = CudaOneDim(out->size);                                            \
    EwiseUnaryKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, OP{});     \
  }

DEFINE_CUDA_EWISE_BINARY(EwiseMul, MulOp)
DEFINE_CUDA_SCALAR_BINARY(ScalarMul, MulOp)
DEFINE_CUDA_EWISE_BINARY(EwiseDiv, DivOp)
DEFINE_CUDA_SCALAR_BINARY(ScalarDiv, DivOp)
DEFINE_CUDA_SCALAR_BINARY(ScalarPower, PowOp)
DEFINE_CUDA_EWISE_BINARY(EwiseMaximum, MaxOp)
DEFINE_CUDA_SCALAR_BINARY(ScalarMaximum, MaxOp)
DEFINE_CUDA_EWISE_BINARY(EwiseEq, EqOp)
DEFINE_CUDA_SCALAR_BINARY(ScalarEq, EqOp)
DEFINE_CUDA_EWISE_BINARY(EwiseGe, GeOp)
DEFINE_CUDA_SCALAR_BINARY(ScalarGe, GeOp)
DEFINE_CUDA_EWISE_UNARY(EwiseLog, LogOp)
DEFINE_CUDA_EWISE_UNARY(EwiseExp, ExpOp)
DEFINE_CUDA_EWISE_UNARY(EwiseTanh, TanhOp)

// ---------- Part 8: CUDA 连续块归约算子 ----------

__global__ void ReduceMaxKernel(const scalar_t* a, scalar_t* out, size_t out_size,
                                size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < out_size) {
    size_t base = gid * reduce_size;
    scalar_t max_val = a[base];
    for (size_t j = 1; j < reduce_size; j++) {
      max_val = fmaxf(max_val, a[base + j]);
    }
    out[gid] = max_val;
  }
}

void ReduceMax(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  CudaDims dim = CudaOneDim(out->size);
  ReduceMaxKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
}

__global__ void ReduceSumKernel(const scalar_t* a, scalar_t* out, size_t out_size,
                                size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < out_size) {
    size_t base = gid * reduce_size;
    scalar_t sum_val = 0.0f;
    for (size_t j = 0; j < reduce_size; j++) {
      sum_val += a[base + j];
    }
    out[gid] = sum_val;
  }
}

void ReduceSum(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  CudaDims dim = CudaOneDim(out->size);
  ReduceSumKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
}

}  // namespace cuda
}  // namespace needle
```
{% enddetails %}

## 五、CUDA 高性能 GEMM：共享内存分块、协作搬运与 2D 寄存器分块（Part 9）

### 5.1 Roofline 算术强度推导：为什么必须三级内存层次协同？

以 Colab 标配的 **NVIDIA T4 GPU**（Turing 架构）为例：
- FP32 峰值算力：$P_{\text{peak}} = 8.1 \text{ TFLOP/s}$
- GDDR6 显存带宽：$B_{\text{HBM}} = 320 \text{ GB/s}$
- 硬件脊点（Ridge Point）：$\text{AI}^* = P_{\text{peak}} / B_{\text{HBM}} \approx 25.3 \text{ FLOP/Byte}$

现在逐级计算不同矩阵乘法算法的算术强度（$\text{AI} = \text{FLOPs} / \text{Bytes}$）：

1. **Level 1：朴素每线程算 1 个输出元素**
   每个线程沿 $N$ 维做内积：执行 $2N$ FLOPs，从 Global Memory 读取 $2N$ 个 `float32`（$8N$ 字节）：
   $$\text{AI}_{\text{naive}} = \frac{2N}{8N} = 0.25 \text{ FLOP/Byte} \implies P_{\max} = 0.25 \times 320 = 80 \text{ GFLOP/s}$$
   **99% 的 GPU 算力在等待显存数据中白白浪费！**

2. **Level 2：Block 级 Shared Memory 分块（块大小 $L \times L$，沿 $K$ 步长 $S$）**
   每个 Thread Block 负责计算输出矩阵 $C$ 的一个 $L \times L$ 子块。沿 $N$ 维每次推进 $S$ 步：
   - 协作搬入 $A$ 的 $L \times S$ 子块与 $B$ 的 $S \times L$ 子块到片上 Shared Memory，共读取 $4 \cdot 2LS = 8LS$ 字节；
   - 在片上完成 $2 L^2 S$ 次 FLOPs：
     $$\text{AI}_{\text{HBM}} = \frac{2 L^2 S}{8 L S} = \frac{L}{4} \text{ FLOP/Byte}$$
   当取 $L = 64$ 时，$\text{AI}_{\text{HBM}} = 16 \text{ FLOP/Byte}$，Global Memory 访存量直降 **64 倍**！

3. **Level 3：Thread 级 2D 寄存器分块（每线程计算 $V \times V$ 子块，取 $V = \text{TILE} = 4$）**
   若每线程只算 1 个输出元素，每做 1 次 FMA（2 FLOPs）仍需发射 2 条 Shared Memory 加载指令（`LDS`），指令吞吐会被 Shared Memory 带宽卡死。让每个线程在寄存器中维护一个 $V \times V$ 的微矩阵累加器 `c_reg[V][V]`：
   - 对当前切片内的每个 $k \in [0, S)$，只需从 Shared Memory 读取长度为 $V$ 的向量 `a_reg[V]` 和 `b_reg[V]`（共 $2V$ 次 `LDS`）；
   - 在寄存器内执行**外积（Outer Product）**更新全部 $V^2$ 个累加器（$V^2$ 条 `FFMA` 指令 = $2V^2$ FLOPs）：
     $$\frac{\text{FMA 指令数}}{\text{Shared Memory 加载指令数}} = \frac{V^2}{2V} = \frac{V}{2}$$
   当 $V = 4$ 时，Shared Memory 流量再降 **4 倍**，FMA 算术指令占比高达 $16 / (16 + 8) = 66.7\%$！

### 5.2 三级数据流、合并访存与零 Bank Conflict 布局

我们选取一组在几乎所有 NVIDIA GPU 上都极度平衡的超参数：
- Block 输出块尺寸：$L = 64$；沿 $K$ 维切片宽度：$S = 16$；每线程寄存器分块：$V = \text{TILE} = 4$。
- Block 线程排布：`dim3 block(L / V, L / V) = dim3(16, 16)`（共 **256 线程 = 8 Warps**）。
- 每 Block Shared Memory 占用：`sA[16][65]` + `sB[16][64]` $\approx 8.1 \text{ KB}$（远低于 T4 每 SM 64 KB 的上限，支持高并发多 Block 驻留）。

```text
Global Memory (HBM, ~400 cycles)
  A[M x N] (L x S = 64 x 16 = 1024 floats)        B[N x P] (S x L = 16 x 64 = 1024 floats)
        |                                                |
        | 256 线程协作搬运 (每线程搬 4 个元素)              | 256 线程协作搬运 (每线程搬 4 个元素)
        | 连续 tid 沿 K 读 A -> 合并访存                  | 连续 tid 沿 P 读 B -> 128B 全合并访存
        v (转置写入 +1 列 Padding 防写 Bank 冲突)          v
Shared Memory (片上 SRAM, ~25 cycles)
  sA[S=16][L+1=65]                                sB[S=16][L=64]
        |                                                |
        | 同一半 Warp (tx=0..15) 共享同一 ty              | 交错映射 p_local = tx + j*16
        | -> sA 硬件广播 (0 Bank Conflict!)              | -> tx=0..15 命中连续 Bank 0..15 (0 Conflict!)
        v                                                v
Registers (片上寄存器文件, 1 cycle)
  a_reg[4]  x  b_reg[4]  == Outer Product ==>  c_reg[4][4] (16 个 FP32 累加器常驻寄存器)
                                                     |
                                                     | 交错写回 out[block_row + ty + i*16][block_col + tx + j*16]
                                                     v -> 相邻 tx 连续写 16 个 float (全合并写回!)
Global Memory: out[M x P]
```

这里暗藏两处教科书级的微架构神技：
1. **`sA[S][L + 1]` 的 `+1` 列填充（Padding）**：协作搬运 `A` 时，线程 `tid = 0..15` 读取同一行 `m_local` 的 `k_local = 0..15` 并转置写入 `sA[0..15][m_local]`。若第二维宽度为 64（32 的倍数），相邻线程会撞在**同一个 Shared Memory Bank**上引发 16-way Bank Conflict；改为 `65` 后，行跨度 $65 \equiv 1 \pmod{32}$，16 个线程完美错开到 16 个不同 Bank！
2. **交错线程-输出映射 `m_local = ty + i * 16`、`p_local = tx + j * 16`**：相比直接块映射 `tx * 4 + j`，交错映射同时达成两个收益——从 `sB[k][tx + j * 16]` 读取时彻底消除 2-way Bank Conflict，并且最终写回 Global Memory `out` 时，相邻 `tx = 0..15` 写入 16 个物理连续的 `float32`，实现 **100% 合并写回（Coalesced Global Store）**！

### 5.3 任意矩阵尺寸（非整除 $M, N, P$）的无分支计算技巧

作业明确要求 CUDA 端单一 `Matmul()` 必须支持**任意正整数尺寸** $(M, N, P)$（例如 $1 \times 1$、$13 \times 37 \times 29$、$513 \times 513$）。处理非整除边界的最优雅策略是**“搬运时越界补零，计算时零分支，写回时裁剪边界”**：
- 协作加载 `sA` 和 `sB` 时，若全局坐标 `(g_row, g_col)` 超出 `(M, N)` 或 `(N, P)`，直接向 Shared Memory 写入 `0.0f`。
- 内层 $k \in [0, S)$ 外积循环无需任何 `if` 边界判断，不会破坏 Warp 执行效率，且多余零项对乘加结果严格贡献 $0$。
- `__syncthreads()` 必须位于所有线程均会到达的主循环体内（每轮两次：搬运后一次、算完后一次），严禁放在 `if (g_row < M)` 等可能导致线程分化的分支里，否则会触发 GPU 永久死锁（Deadlock）！
- 全部 $K$ 切片累加完毕后，写回 `out` 时再判断 `if (g_row < M && g_col < P)`。

{% details Part 9 完整参考实现：Shared Memory + 2D Register Tiling CUDA GEMM（`src/ndarray_backend_cuda.cu`） %}
```cpp
constexpr uint32_t BM = 64;   // Block 输出块高度 (L)
constexpr uint32_t BN = 64;   // Block 输出块宽度 (L)
constexpr uint32_t BK = 16;   // 沿 K 维每次载入 Shared Memory 的切片深度 (S)
constexpr uint32_t TM = TILE; // 每线程负责的输出行数 (4)
constexpr uint32_t TN = TILE; // 每线程负责的输出列数 (4)

__global__ void MatmulKernel(const scalar_t* __restrict__ a,
                             const scalar_t* __restrict__ b,
                             scalar_t* __restrict__ out,
                             uint32_t M, uint32_t N, uint32_t P) {
  // Block 线程维度: blockDim.x = BN / TN = 16, blockDim.y = BM / TM = 16 (共 256 线程)
  constexpr uint32_t TX_DIM = BN / TN;  // 16
  constexpr uint32_t TY_DIM = BM / TM;  // 16
  constexpr uint32_t NUM_THREADS = TX_DIM * TY_DIM;  // 256

  // +1 列填充彻底消除转置写入 sA 时的 16-way Shared Memory Bank Conflict
  __shared__ scalar_t sA[BK][BM + 1];
  __shared__ scalar_t sB[BK][BN];

  const uint32_t tx = threadIdx.x;
  const uint32_t ty = threadIdx.y;
  const uint32_t tid = ty * TX_DIM + tx;

  const uint32_t block_row = blockIdx.y * BM;
  const uint32_t block_col = blockIdx.x * BN;

  // 寄存器分块：每线程独占 4x4 = 16 个 FP32 累加器
  scalar_t c_reg[TM][TN];
  #pragma unroll
  for (uint32_t i = 0; i < TM; i++) {
    #pragma unroll
    for (uint32_t j = 0; j < TN; j++) {
      c_reg[i][j] = 0.0f;
    }
  }

  scalar_t a_reg[TM];
  scalar_t b_reg[TN];

  // 沿规约维 N 以步长 BK 滑动
  for (uint32_t k_base = 0; k_base < N; k_base += BK) {
    // 1. 协作搬运 A 的 [BM x BK] 子块（合并读取 A，转置写入 sA[k][m]）
    #pragma unroll
    for (uint32_t idx = tid; idx < BM * BK; idx += NUM_THREADS) {
      uint32_t m_local = idx / BK;
      uint32_t k_local = idx % BK;
      uint32_t g_row = block_row + m_local;
      uint32_t g_col = k_base + k_local;
      sA[k_local][m_local] = (g_row < M && g_col < N)
                                 ? a[static_cast<size_t>(g_row) * N + g_col]
                                 : 0.0f;
    }

    // 2. 协作搬运 B 的 [BK x BN] 子块（128B 全合并读取 B 并顺序写入 sB[k][p]）
    #pragma unroll
    for (uint32_t idx = tid; idx < BK * BN; idx += NUM_THREADS) {
      uint32_t k_local = idx / BN;
      uint32_t p_local = idx % BN;
      uint32_t g_row = k_base + k_local;
      uint32_t g_col = block_col + p_local;
      sB[k_local][p_local] = (g_row < N && g_col < P)
                                 ? b[static_cast<size_t>(g_row) * P + g_col]
                                 : 0.0f;
    }

    // 等待 Block 内所有线程完成当前切片搬运
    __syncthreads();

    // 3. 寄存器外积计算（交错映射：零 Bank Conflict + 无分支循环）
    #pragma unroll
    for (uint32_t k = 0; k < BK; k++) {
      #pragma unroll
      for (uint32_t i = 0; i < TM; i++) {
        a_reg[i] = sA[k][ty + i * TY_DIM];
      }
      #pragma unroll
      for (uint32_t j = 0; j < TN; j++) {
        b_reg[j] = sB[k][tx + j * TX_DIM];
      }
      #pragma unroll
      for (uint32_t i = 0; i < TM; i++) {
        #pragma unroll
        for (uint32_t j = 0; j < TN; j++) {
          c_reg[i][j] += a_reg[i] * b_reg[j];
        }
      }
    }

    // 等待所有线程读完当前 Shared Memory 切片，再进入下一轮覆写
    __syncthreads();
  }

  // 4. 合并写回结果矩阵 out（带任意尺寸边界裁剪）
  #pragma unroll
  for (uint32_t i = 0; i < TM; i++) {
    uint32_t g_row = block_row + ty + i * TY_DIM;
    if (g_row < M) {
      #pragma unroll
      for (uint32_t j = 0; j < TN; j++) {
        uint32_t g_col = block_col + tx + j * TX_DIM;
        if (g_col < P) {
          out[static_cast<size_t>(g_row) * P + g_col] = c_reg[i][j];
        }
      }
    }
  }
}

void Matmul(const CudaArray& a, const CudaArray& b, CudaArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  dim3 block(BN / TN, BM / TM, 1);  // (16, 16, 1)
  dim3 grid((P + BN - 1) / BN, (M + BM - 1) / BM, 1);
  MatmulKernel<<<grid, block>>>(a.ptr, b.ptr, out->ptr, M, N, P);
}
```

**下标覆盖完备性核验**：
- 任意输出坐标 $(r, c) \in [0, M) \times [0, P)$ 唯一落在 `blockIdx.y = r / 64`、`blockIdx.x = c / 64` 的 Block 内，局部坐标 $(r_l, c_l) = (r \bmod 64, c \bmod 64)$。
- 令 `ty = r_l % 16`、`i = r_l / 16`（$i \in \{0,1,2,3\}$），`tx = c_l % 16`、`j = c_l / 16`（$j \in \{0,1,2,3\}$），恰好由唯一线程 `(ty, tx)` 的 `c_reg[i][j]` 计算并写回。
- 极端边界测试（如 $M=1, N=1, P=1$ 或 $M=65, N=17, P=63$）：所有越界位置均在 Shared Memory 中填 `0.0f` 且写回阶段被 `if (g_row < M && g_col < P)` 安全屏蔽，无任何越界读写。
{% enddetails %}

## 六、深度思考与工程自测题

{% details 思考题 1：为什么 `A.permute((1, 0)).reshape((A.size,))` 会抛异常？6D `im2col` 视图调用 `.compact()` 实际发生了什么？ %}
**解答**：
1. 设二维紧凑矩阵 `A` 形状为 $(M, N)$（$M, N > 1$），步长为 $(N, 1)$。调用 `A.permute((1, 0))` 后形状为 $(N, M)$，步长为 $(1, N)$。此时 `self._strides = (1, N)` 不等于 `compact_strides((N, M)) = (M, 1)`，故 `is_compact()` 返回 `False`。因为转置后的逻辑行在物理内存中以步长 $N$ 跳跃分布，无法用一个一维常数步长描述展平后的序列，所以 `reshape` 必须抛出 `ValueError`；用户需显式调用 `A.permute((1, 0)).compact().reshape((A.size,))`。
2. 在卷积的 6D `im2col` 中，通过 `as_strided` 构造形状 $(N, H_{\text{out}}, W_{\text{out}}, K_h, K_w, C_{\text{in}})$ 的重叠滑窗视图时，多个滑窗逻辑坐标指向同一批输入像素（此时底层 `handle.size` 远小于 6D 视图的 `prod(shape)`，`is_compact()` 必为 `False`）。对该 6D 视图调用 `.compact()` 会触发 C++/CUDA 端按 6 维顺序将每个卷积核感受野的像素显式物化（materialize）拷贝为一块连续内存，随后即可零拷贝 `.reshape((N * H_out * W_out, K_h * K_w * C_in))` 送入高速 GEMM！
{% enddetails %}

{% details 思考题 2：在 CPU `AlignedDot` 中，如果去掉 `__restrict__` 或把内层循环从 `i-k-j` 改成 `i-j-k`，生成的 AVX2 汇编会退化在哪里？ %}
**解答**：
1. **去掉 `__restrict__`**：编译器无法排除 `out` 与 `a` 或 `b` 内存重叠的可能。在 `out[i*8 + j] += a[i*8 + k] * b[k*8 + j]` 中，编译器被迫将每次更新立刻写回内存（`vmovaps [out], ymm`），并在下一轮循环重新从内存加载 `a` 与 `b`，甚至不敢将内层循环向量化，彻底丧失寄存器驻留累加器的红利。
2. **改用 `i-j-k` 循环序**：内层沿 `k` 访问 `b[k*8 + j]` 时，每次步长是 `8` 个 float（32 字节），不是连续内存！编译器无法用单条 `vmovaps` 一次性载入 8 个连续元素，要么被迫退化为标量循环，要么生成高延迟的 `vgatherdps` 聚集指令加上昂贵的水平规约（`vhaddps`），吞吐率骤降 4–8 倍。而 `i-k-j` 序内层沿 `j` 连续访问 `b[k*8 + 0..7]` 与 `out[i*8 + 0..7]`，天然匹配 256-bit 对齐向量加载与单周期 FMA。
{% enddetails %}

{% details 思考题 3：在 CUDA GEMM 中，如果盲目把单线程寄存器分块从 $4 \times 4$ 增大到 $8 \times 8$（同时保持 256 线程/Block），对 SM 硬件资源与性能有何反作用？ %}
**解答**：
1. **寄存器压力暴增与 Register Spilling**：每线程仅 `c_reg[8][8]` 就独占 64 个 32 位寄存器，加上 `a_reg[8]`、`b_reg[8]`、循环计数器和地址指针，单线程寄存器需求会轻松超过 96–128 个。以 NVIDIA T4（Turing SM，每 SM 拥有 65,536 个 32 位寄存器）为例：
   - 当每线程占用 128 寄存器、每 Block 256 线程时，单个 Block 消耗 $256 \times 128 = 32,768$ 个寄存器，每个 SM 最多仅能驻留 2 个 Block（512 线程，Occupancy 降至 50%，延迟隐藏能力变弱）。
   - 若寄存器需求进一步突破编译器或硬件单线程上限（255 寄存器），或超过启动配置配额，NVCC 会触发 **Register Spilling（寄存器溢出）**——把本该在 1 周期寄存器中的累加器溢写到高延迟的 Local Memory（物理上位于 L1/L2/Global Memory），导致性能断崖式下跌！
2. **Shared Memory 容量倍增**：若保持 256 线程且 $V = 8$，Block 块尺寸变为 $L = 128$，`sA` + `sB` 翻倍至 16 KB，同时还会降低小矩阵上的 Grid 并行度（例如 $M=N=P=256$ 时全卡仅启动 $2 \times 2 = 4$ 个 Block，无法填满 T4 的 40 个 SM）。因此 $L=64, V=4$ 是在寄存器占用、Shared Memory 容量、算术强度与跨尺寸 Grid 并行度之间的最佳工程甜点。
{% enddetails %}
