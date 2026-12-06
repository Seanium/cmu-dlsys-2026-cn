在本次作业（Homework 3）中，我们将从零构建支撑绝大多数深度学习系统的核心底层数据结构——**多维数组（n-dimensional array，简称 `NDArray`）**。此前我们主要依赖 `numpy` 完成底层张量运算，而本次作业将引导你实现一个功能精简但架构完整的自研版 `numpy`，同时支持 **CPU（C++）** 与 **GPU（CUDA）** 双原生后端。更重要的是，与直接调用底层 BLAS 库的框架不同，你将亲手编写包括矩阵乘法在内的核心算子，并使其性能达到高度优化标准库的可比水平（仅慢约 2–3 倍，远胜动辄慢 100 倍以上的朴素实现）。该 `NDArray` 模块最终将集成进 `needle` 框架，但在本次作业中，所有测试均仅针对 `ndarray` 模块展开。

## 作业范围、环境配置与构建系统

**是否需要沿用 HW1/HW2 的代码？** 不需要。HW3 的测试仅覆盖 `NDArray` 后端（即 `python/needle/backend_ndarray/` 与 `src/`），因此你可以保留 `python/needle/` 中其余起始文件不变；HW4 将明确说明需要迁入哪些文件。**注意：** HW3 中的 [`python/needle/__init__.py`](https://github.com/dlsyscourse/hw3/blob/main/python/needle/__init__.py) 和 [`python/needle/autograd.py`](https://github.com/dlsyscourse/hw3/blob/main/python/needle/autograd.py) 引入了 HW2 所没有的**后端选择（backend-selection）**代码，请勿用 HW2 版本直接覆盖。

**CPU 与 GPU 运行时切换建议：** 为避免过早耗尽 Colab 有限的 GPU 配额，建议在 **Parts 1–5** 使用 CPU 运行时，完成 CPU 后端后再切换至 GPU 运行时（**Runtime → Change runtime type → T4 GPU**）完成 **Parts 6–9** 的 CUDA 部分。切换运行时会分配一台全新虚拟机，Part 6 之前的章节会指导你重新挂载环境并执行全量编译。

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714
%cd /content/drive/MyDrive/10714
# skip the clone if it's already there (e.g. when re-running setup after switching runtimes)
![ -d hw3 ] || git clone https://github.com/dlsys10714/hw3.git
%cd /content/drive/MyDrive/10714/hw3

!pip3 install --upgrade --no-deps git+https://github.com/dlsys10714/mugrade.git
!pip3 install pybind11
```

```python
# REQUIRED FOR MUGRADE
MY_API_KEY = "<FILL YOUR API KEY HERE>"
HW3_NAME = "hw3"
```

```python
!make
```

`make` 命令会读取当前目录下的 `Makefile`。`Makefile` 中定义了构建目标（可执行文件或共享库）的编译规则。对每个目标，`make` 会检查目标文件与其依赖文件（如 `.c`、`.cpp`、`.cc`、`.cu` 或 `.h`）的时间戳；若任意依赖发生更新，则重新编译该目标。

每当你修改了 `.cc` 或 `.cu` 源码后，都必须在运行测试前重新执行 `make`（下文每个 C++/CUDA 部分均在测试单元前附带了 `!make`）。仅修改 [`ndarray.py`](https://github.com/dlsyscourse/hw3/blob/main/python/needle/backend_ndarray/ndarray.py) 时则无需重新编译。

## 熟悉 `NDArray` 类

在开始编写代码前，请先通读官方提供的 `NDArray` 起始类（位于 [`python/needle/backend_ndarray/ndarray.py`](https://github.com/dlsyscourse/hw3/blob/main/python/needle/backend_ndarray/ndarray.py)）。整个文件约 500 行，其中包含大量详尽的文档注释与接口说明。

从本质上看，`NDArray` 是一个用于操作通用 $n$ 维数组的 Python 封装层。回顾我们在课程中讨论的核心原理：几乎所有多维数组在底层内存中都是以一维连续浮点数向量存储的：

```cpp
float data[size];
```

而对数组不同维度的逻辑索引访问，则完全由附加的元数据字段（形状 `shape`、步长 `strides`、偏移 `offset` 等）决定，用来描述这片“扁平”一维内存如何映射到 $n$ 维张量结构。为了获得足够高的执行效率，所有“底层原始运算”（如逐元素加法、二元运算以及矩阵乘法等结构化算子）都必须在 C++ / CUDA 等原生语言中实现；但大量结构变换类操作——例如转置（transposing）、广播（broadcasting）、子数组切片（subsetting）等——则完全只需调整数组的元数据（如 `strides`）即可完成。

`NDArray` 的核心设计哲学是：**将全部数组结构逻辑保留在 Python 层**，只在 C++/CUDA 层编写真正对扁平内存向量执行计算的底层原语（以及设备端显存/内存的分配与管理代码）。随着作业的推进，这种分层边界会愈发清晰：凡是能在 Python 层通过元数据完成的操作都在 Python 层完成；为了大幅简化 C++/CUDA 算子的实现，我们在调用底层算子前通常会主动调用 `.compact()`（产生一次内存紧凑拷贝），以换取后端代码的简洁与高效。

具体而言，`NDArray` 包含五个必须熟练掌握的核心字段（注：类内部实际属性名均带有前导下划线，如 `_handle`、`_strides` 等，部分通过 `@property` 暴露为只读属性；在你自己的实现中直接使用带下划线的内部成员即可）：

1. **`device`** —— `BackendDevice` 类型的对象，轻量封装了底层设备后端模块（如 CPU、CUDA 或 NumPy 参考后端）。
2. **`handle`** —— 持有底层物理内存的对象，类型为 `device.Array()`。所有内存分配均由起始代码中的 `NDArray.make` 统一完成，你无需手动实例化。
3. **`shape`** —— 整数元组，描述数组每一维的长度。
4. **`strides`** —— 整数元组，描述数组在每一维上索引加 1 时底层一维内存跨越的**元素个数**（注意：是以元素个数计，而非字节数）。
5. **`offset`** —— 整数，表示该视图的起始元素位于底层 `device.Array` 中的起始下标（借助 `offset` 可以轻松指向已有内存的任意子区域，而无需额外跟踪新分配的缓冲区）。

仅凭对这五个字段的操控，纯 Python 代码就能零拷贝地完成维度置换（转置）、广播、切片等关键操作；而真正的数值计算则委托给 `device` 对象中由 C++/CUDA 导出的底层方法执行。

以下几点细节值得特别注意：

- **可插拔的设备后端与 NumPy 参考实现**：`NDArray` 内部可以对接任意能高效处理扁平数组的“设备”后端。例如 [`ndarray_backend_numpy.py`](https://github.com/dlsyscourse/hw3/blob/main/python/needle/backend_ndarray/ndarray_backend_numpy.py) 并不直接使用 `numpy.ndarray` 的多维视图语义来替代 `NDArray`，而是仅将底层存储抽象为一个一维扁平 NumPy 数组，再调用 NumPy 方法实现所有底层原语，作为一个“参考桩（stub reference）”。你可以借助它对照调试自研的原生 CPU 与 GPU 后端。
- **`NDArray.make` 的零拷贝核心地位**：在编写 Python 端操作时，下面这个静态工厂方法至关重要：
  ```python
  def make(shape, strides=None, device=None, handle=None, offset=0):
  ```
  它根据给定的 `shape`、`strides`、`device`、`handle` 和 `offset` 构造一个新的 `NDArray`。若未传入 `handle`（即不引用已有内存），则自动申请新内存；若传入了已有的 `handle`，则**不会分配新内存**，新数组将与原数组共享同一块底层存储。为了确保高效实现，尽可能多的视图变换函数都应当通过复用 `handle` 来避免不必要的内存拷贝。
- **`.numpy()` 与 `cpu_numpy()` 的区别**：`NDArray.numpy()` 会将当前数组转换为标准的 `numpy.ndarray`（包含相同的维度、形状和数值，但步长未必完全一致，因为 pybind11 在返回数组时可能会重新分配内存）。这与将计算后端设为 `cpu_numpy()`（`numpy_device`）是两个完全不同的概念。

## Part 1：Python 端数组视图操作

作为本次作业的第一步，请在 [`python/needle/backend_ndarray/ndarray.py`](https://github.com/dlsyscourse/hw3/blob/main/python/needle/backend_ndarray/ndarray.py) 中实现以下四个方法：

- `reshape()`
- `permute()`
- `broadcast_to()`
- `__getitem__()`

每个方法的输入输出规范均已在函数桩的 docstring 中写明。务必注意：**这四个方法均不得重新分配或拷贝内存**，必须返回一个与 `self` 共享同一底层 `handle` 的新 `NDArray`，完全依靠对 `shape`、`strides` 与 `offset` 的巧妙变换实现目标视图。

你可以参考课程讲义中关于转置、广播与切片算子的步长变换提示。

需要特别留心的是：与 NumPy 不同，本作业中的 `__getitem__()` **永远不会改变数组的维数（`ndim`）**。例如，对于二维数组 `A`，`A[2, 2]` 依然返回一个形状为 `(1, 1)` 的二维 `NDArray`；`A[:4, 2]` 返回一个形状为 `(4, 1)` 的二维 `NDArray`。

`__getitem__()` 顶部提供的起始代码已经把所有传入索引（包括整数、缺省值以及 `A[-1, :]`、`A[:, -3:]` 等负索引）统一归一化为包含显式非负 `start`、`stop`、`step` 的 `slice` 元组，你的实现只需处理归一化后的 `slices` 即可。

本部分所有逻辑均可借助 `ndarray_backend_numpy.py` 运行验证，也可以对照等价的 NumPy 运算结果（测试用例已清晰展示了预期行为）。完成实现后，运行以下本地测试并提交至 mugrade（可每完成一个函数就逐步验证通过的用例数量）：

```python
!python3 -m pytest -v -k "(permute or reshape or broadcast or getitem) and cpu and not compact"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_python_ops"
```

## Part 2：CPU 后端 —— `Compact` 与 `Setitem`

在 `src/ndarray_backend_cpu.cc` 中实现以下三个函数：

- `Compact()`
- `EwiseSetitem()`
- `ScalarSetitem()`

为了理解为何将这三个函数归入同一部分，我们先考察 `Compact()` 的语义。回顾紧凑（compact）数组的定义：元素在内存中按**行主序（row-major，即高维广义行主序）**依次连续排列——最末维变化最快，其次为倒数第二维，以此类推直至第 0 维。在我们的实现中，还额外要求底层已分配缓冲区大小必须严格等于数组元素总数（即底层数组前后均无冗余数据，这也隐含着 `.offset == 0`）。

以三维数组为例，假设 `shape`、`strides` 和 `offset` 分别是待紧凑化输入数组 `a` 的形状、步长与偏移，则 `Compact()` 的逻辑等价于：

```cpp
cnt = 0;
for (size_t i = 0; i < shape[0]; i++)
    for (size_t j = 0; j < shape[1]; j++)
        for (size_t k = 0; k < shape[2]; k++)
            out[cnt++] = in[offset + strides[0]*i + strides[1]*j + strides[2]*k];
```

换言之，`Compact()` 将任意跨步表示的数组搬运为纯粹顺序排列的一维连续表示。

实现 `Compact()` 的难点在于：**它必须支持任意输入维度**。为固定维度写死多层 `for` 循环很简单，但对于通用实现，你需要思考如何完成“可变层数的嵌套循环”。一种经典思路是维护一个长度等于维数的多维索引向量，在单层主循环中手动递增末维索引，并在某维达到上限 `shape[d]` 时向高位执行“进位（carry）”操作。若实在受阻，也可利用“测试不会超过 6 维”这一事实（但注意：**6 维一定会被用到**，用于课程中讨论的 `im2col` 卷积展开操作）。

### 与 `Setitem` 的内在对偶关系

`__setitem__()` 表面上与 `Compact()` 截然不同，实则二者互为镜像。当执行如下切片赋值语句时，Python 会调用 `__setitem__()`：

```python
A[::2, 4:5, 9] = 0  # 或者赋值为另一个 NDArray
```

在 Part 1 的 `__getitem__()` 中，我们已实现了零拷贝地获取目标子视图。但如何向该子视图**写入**数据？在其他几乎所有算子中，我们都可以先调用 `.compact()` 再计算；但赋值场景绝不能对左值调用 `.compact()`——因为 `.compact()` 会分配新内存并复制数据，而 `__setitem__()` 的核心目的是**原地修改已有内存**。

稍加思考便会发现：`Setitem` 正是 `Compact()` 的**逆过程**。当把一个（已紧凑化的）右值数组写入 `__getitem__()` 得到的目标视图时，参数 `shape`、`strides`、`offset` 描述的是**输出数组 `out`** 的布局，三维示例如下：

```cpp
cnt = 0;
for (size_t i = 0; i < shape[0]; i++)
    for (size_t j = 0; j < shape[1]; j++)
        for (size_t k = 0; k < shape[2]; k++)
            out[offset + strides[0]*i + strides[1]*j + strides[2]*k] = in[cnt++]; // 或 "= val;"
```

正因这种高度对称性，只要将多维跨步索引遍历策略模块化，即可在 `Compact()`、`EwiseSetitem()` 与 `ScalarSetitem()` 之间直接复用。

**注意**：在运行测试前，务必先执行 `!make` 重新编译修改后的 C++ 源码。

```python
!make
```

```python
!python3 -m pytest -v -k "(compact or setitem) and cpu"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cpu_compact_setitem"
```

## Part 3：CPU 后端 —— 逐元素与标量运算

在 `src/ndarray_backend_cpu.cc` 中实现以下全部逐元素（elementwise）与标量（scalar）运算函数：

- `EwiseMul()`、`ScalarMul()`
- `EwiseDiv()`、`ScalarDiv()`
- `ScalarPower()`
- `EwiseMaximum()`、`ScalarMaximum()`
- `EwiseEq()`、`ScalarEq()`
- `EwiseGe()`、`ScalarGe()`
- `EwiseLog()`
- `EwiseExp()`
- `EwiseTanh()`

请参考文件中已实现的 `EwiseAdd()` 与 `ScalarAdd()`（以及 `NDArray` 中的调用方式与 `ndarray_backend_numpy.py` 中的参考语义）确认精确的函数签名与行为。

与前面函数不同，起始代码中并未为这些函数逐一写出空壳桩代码。若逐个手写会产生大量重复逻辑，因此鼓励在文件内部使用 C++ 模板（templates）或宏（macros）来精简实现（只需保证对外暴露的函数名与签名一致即可）。

**向 Python 暴露绑定函数：** 在 `src/ndarray_backend_cpu.cc` 文件底部的 `PYBIND11_MODULE` 块中，这些算子的绑定语句默认处于注释状态（例如 `// m.def("ewise_mul", EwiseMul);`）。实现每个函数后务必取消对应行的注释并用 `make` 重新编译；否则测试会报错 `AttributeError: module 'needle.backend_ndarray.ndarray_backend_cpu' has no attribute 'ewise_mul'`。Parts 4 与 5 中的归约和矩阵乘法绑定亦同。

```python
!make
```

```python
!python3 -m pytest -v -k "(ewise_fn or ewise_max or log or exp or tanh or (scalar and not setitem)) and cpu"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cpu_ops"
```

## Part 4：CPU 后端 —— 归约算子

在 `src/ndarray_backend_cpu.cc` 中实现以下两个归约函数：

- `ReduceMax()`
- `ReduceSum()`

一般而言，`NDArray` 的 `.max()` 和 `.sum()` 支持沿 `axis` 指定的单个轴归约（或在 `axis=None` 时对整个数组做全局归约）；本作业接口不要求支持同时对多轴集合归约。

由于即便对紧凑数组，直接沿任意中间轴归约的索引也较为繁琐，Python 层的 `reduce_view_out()` 已经提前将待归约轴通过 `permute()` 置换至最末维，随后调用 `.compact()` 使数据连续。因此，在 C++ 端实现 `ReduceMax()` 与 `ReduceSum()` 时，可以完全假定输入 `a` 和输出 `out` 在内存中均严格连续，只需对输入中每组长度为 `reduce_size` 的连续元素块分别求最大值或求和即可。

别忘了在 `ndarray_backend_cpu.cc` 底部取消 `reduce_max` 和 `reduce_sum` 的 pybind11 绑定注释。

```python
!make
```

```python
!python3 -m pytest -v -k "reduce and cpu"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cpu_reductions"
```

## Part 5：CPU 后端 —— 矩阵乘法与分块向量化

在 `src/ndarray_backend_cpu.cc` 中实现以下三个函数：

- `Matmul()`
- `MatmulTiled()`
- `AlignedDot()`

其中，`Matmul()` 可以采用标准朴素三层嵌套循环实现。而 `MatmulTiled()` 则在**分块内存布局（tiled form）**上执行矩阵乘法，此时输入与输出均为紧凑的 4D 数组：

```cpp
float[M/TILE][N/TILE][TILE][TILE];
```

**重要提示**：在执行矩阵乘法累加前，请务必先将输出矩阵初始化为零。

Python 层的 `__matmul__` 已经处理好了一切调度逻辑：当 $m, n, p$ 三个维度均能被 `TILE` 整除时，Python 端自动将输入重排为 4D 分块格式并调用 `matmul_tiled`，计算完毕后再将其置换并重塑回普通二维矩阵。为了获得极致 CPU 加速，你的 `MatmulTiled()` 应当调用已实现的 `AlignedDot()`，使编译器能够充分生成 SIMD 向量指令并最大化缓存命中率。

请记得取消 `ndarray_backend_cpu.cc` 底部 `matmul` 与 `matmul_tiled` 的绑定注释。下方测试包含 `test_matmul_tiled`，会直接针对多种分块网格（包括非方阵分块网格）调用 `MatmulTiled()`，mugrade 评测同样包含此类用例，请务必确保本地全部通过。

为了从分块版本中榨取最高加速比，在 Colab 环境中建议改用 `clang` 编译器而非默认的 `gcc`。运行下方第二个构建单元即可安装 `clang`（Colab 默认未预装，耗时约 1 分钟）并清理旧构建缓存（CMake 会缓存首次使用的编译器）。后续 `make` 调用将持续使用 `clang`，直到再次执行 `make clean`。

```python
!make
```

```python
!apt-get -qq update 2> /dev/null && apt-get -qq install -y clang > /dev/null && make clean && CXX=clang++ make
```

```python
!python3 -m pytest -v -k "matmul and (cpu or tiled)"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cpu_matmul"
```

## 切换至 GPU 运行时并重新构建

剩余部分（Parts 6–9）需要 GPU 运行时。请在 Colab 菜单选择 **Runtime → Change runtime type → T4 GPU**（或其他可用 GPU）。切换运行时会重启一台全新机器，因此需按以下步骤操作：

1. 重新运行本 Notebook 顶部的环境初始化单元（挂载 Google Drive、`%cd` 进入 `hw3` 目录并重新设置 `MY_API_KEY`）。由于源码保存在 Drive 中，修改不会丢失。
2. 运行下方命令执行全量重新构建，使 CMake 重新探测 CUDA 环境并同时编译 CPU 与 CUDA 后端。请确认编译输出中出现 `Found cuda, building cuda backend`。

若后续 CUDA 测试全部显示为 `SKIPPED`，说明 CUDA 后端未能成功编译或导入，具体原因请查看 pytest 输出的 skip 提示信息。

```python
!make clean && make
```

## Part 6：CUDA 后端 —— `Compact` 与 `Setitem`

在 `src/ndarray_backend_cuda.cu` 中实现以下三个函数及其对应的 CUDA Kernel：

- `Compact()`
- `EwiseSetitem()`
- `ScalarSetitem()`

CUDA 后端的 `Compact` 与 `Setitem` 语义与 C++ 版本相同，但根据实现方式的不同，底层写法存在若干关键差异：

1. **宿主函数与设备核函数的双层结构**：对于上述所有接口，实际都需要编写两个函数——供 Python/pybind11 调用的宿主（Host）封装函数，以及在 GPU 上并行执行的 `__global__` CUDA 核函数（Kernel）。大部分接口在起始代码中只给出了宿主函数原型，你需要自行定义核函数；为便于上手，`Compact()` 已经给出了完整的宿主端启动代码以及 `CompactKernel()` 原型。
2. **`CudaVec` 结构体传递元数据的原因**：在 C++ 后端中我们直接用 `std::vector<int32_t>` 传递 `shape` 和 `strides`，但 CUDA 核函数无法操作 STL 容器。尽管可以将向量拷入普通显存数组，但仅为传递区区几个维度的整数元组就执行 `cudaMalloc()`、传指针、再 `cudaFree()` 既繁琐又低效。因此起始代码定义了固定最大维度容量的定长结构体 `CudaVec` 与辅助函数 `VecToCuda()`，通过按值传参直接将小规模元数据随核函数启动传入 GPU。
3. **从顺序递推到无状态直接映射的观念转变**：在 C++ 中，你可以顺序遍历元素并借助里程表进位递推维护跨步偏移；但在 CUDA 中，数以万计的线程是并行独立执行的，无法依赖前序迭代状态。每个线程必须仅凭自己的全局线性下标 `gid`，直接计算该紧凑位置在跨步数组中的物理地址。

与 CPU 版本类似，建议将索引映射逻辑抽离为辅助函数，以便在 `Compact`、`EwiseSetitem` 与 `ScalarSetitem` 之间复用。提醒：若要从核函数内部调用另一个非核函数的 GPU 辅助函数，必须为其添加 `__device__` 修饰符。在 CUDA 中，`__global__` 声明由 CPU 宿主启动、在 GPU 上执行的核函数；`__device__` 声明只能在 GPU 上由其他 GPU 函数调用的设备端函数。

```python
!make
```

```python
!python3 -m pytest -v -k "(compact or setitem) and cuda"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cuda_compact_setitem"
```

## Part 7：CUDA 后端 —— 逐元素与标量运算

在 `src/ndarray_backend_cuda.cu` 中实现以下全部算子：

- `EwiseMul()`、`ScalarMul()`
- `EwiseDiv()`、`ScalarDiv()`
- `ScalarPower()`
- `EwiseMaximum()`、`ScalarMaximum()`
- `EwiseEq()`、`ScalarEq()`
- `EwiseGe()`、`ScalarGe()`
- `EwiseLog()`
- `EwiseExp()`
- `EwiseTanh()`

与 Part 3 一样，起始代码不提供单独的函数原型，鼓励使用 C++ 模板或宏来消除重复代码。每完成一个函数后，请务必在 `ndarray_backend_cuda.cu` 底部取消对应的 `m.def(...)` 绑定注释并重新编译。

```python
!make
```

```python
!python3 -m pytest -v -k "(ewise_fn or ewise_max or log or exp or tanh or (scalar and not setitem)) and cuda"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cuda_ops"
```

## Part 8：CUDA 后端 —— 归约算子

在 `src/ndarray_backend_cuda.cu` 中实现以下归约函数：

- `ReduceMax()`
- `ReduceSum()`

本部分允许采用简洁直观的策略：**为输出数组中的每个归约结果分配一个独立 CUDA 线程**。例如，对形状为 $100 \times 20$ 的数组沿第二维归约，可以启动 100 个线程，每个线程各自循环归约 20 个连续元素。这种方式在 `.max(axis=None)` 等全量归约场景下效率较低，但已足以通过全部测试。若希望追求工业级性能，则可采用多阶段分层归约（先在局部跨度内并行聚合，再对中间结果二次聚合），但作业评测不作强制要求。

请记得在 `ndarray_backend_cuda.cu` 底部取消 `reduce_max` 和 `reduce_sum` 的绑定注释。

```python
!make
```

```python
!python3 -m pytest -v -k "reduce and cuda"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cuda_reductions"
```

## Part 9：CUDA 后端 —— 矩阵乘法

在 `src/ndarray_backend_cuda.cu` 中实现：

- `Matmul()`

作为本次作业的压轴任务，你将在 GPU 上实现矩阵乘法。具体思路可参考课堂讲义中关于 GPU 线性代数加速的讲解。尽管朴素实现（每个线程独立负责输出矩阵中的一个 $(i, j)$ 元素）也能通过正确性测试，但要真正发挥 GPU 算力、显著超越 CPU 与 NumPy，就需要运用课上讲授的**协作加载（cooperative fetching）**、**线程块共享内存（shared memory）分块**以及**寄存器分块（register tiling）**等核心优化技术。同时请注意：与 CPU 后端拆分为 `Matmul` 和 `MatmulTiled` 不同，CUDA 端的单一 `Matmul()` 必须正确支持**任意尺寸**的矩阵（无论 $M, N, P$ 是否为分块大小的整数倍）。

请记得取消 `ndarray_backend_cuda.cu` 底部 `matmul` 的绑定注释。

```python
!make
```

```python
!python3 -m pytest -v -k "matmul and cuda"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW3_NAME" -k "ndarray_cuda_matmul"
```

## 代码打包与提交

上文各部分的 `mugrade submit` 单元负责分项评测。完成全部提交后，还需将完整代码归档上传至 [mugrade 的 Homework 3 作业页](https://mugrade.org/assignments/39)。

下方代码调用 [`make_archive.py`](https://github.com/dlsyscourse/hw3/blob/main/make_archive.py)，将 `python/` 和 `src/`（即本次作业中所有可能修改的源码目录）打包为 `hw3.tar.gz`，并自动排除体积庞大的 `build/` 目录和 `.so` 编译产物。归档文件同时会保存在 Drive 的 `hw3` 文件夹中。

```python
!python3 make_archive.py
from google.colab import files
files.download("hw3.tar.gz")
```

## HW3 仓库结构与官方起始源码

下表概览了 HW3 官方仓库中的所有文件，明确区分本次作业需要修改/依赖的核心文件与沿袭自 HW1/HW2 的占位文件：

| 文件路径 | 角色说明 | HW3 是否修改 |
| :--- | :--- | :---: |
| `python/needle/__init__.py` | 导出 `backend_selection` 等顶层符号（HW3 新增） | 保留官方版 |
| `python/needle/backend_selection.py` | 根据 `NEEDLE_BACKEND` 环境变量切换 `nd`/`np` 后端 | 保留官方版 |
| `python/needle/autograd.py` | 导入 `array_api, NDArray` 自 `backend_selection` | 保留官方版 |
| `python/needle/backend_ndarray/__init__.py` | 导出 `ndarray.py` 中的类与工厂函数 | 保留官方版 |
| `python/needle/backend_ndarray/ndarray.py` | **核心**：`BackendDevice` 与 `NDArray` 视图/调度实现 | **Part 1 修改** |
| `python/needle/backend_ndarray/ndarray_backend_numpy.py` | **核心**：基于一维 NumPy 数组的完整参考后端实现 | 参考对照 |
| `src/ndarray_backend_cpu.cc` | **核心**：C++ 原生 CPU 后端与 pybind11 绑定 | **Parts 2–5 修改** |
| `src/ndarray_backend_cuda.cu` | **核心**：CUDA 原生 GPU 后端与 pybind11 绑定 | **Parts 6–9 修改** |
| `python/needle/backend_numpy.py` | 旧版纯 NumPy `CPUDevice` 封装（供 `NEEDLE_BACKEND=np` 使用） | 不测试 |
| `python/needle/{data,init,nn,ops,optim}` | HW1/HW2 起始桩代码（HW3 单测不涉及，留待 HW4 整合） | 不测试 |

以下完整保留 HW3 全部关键起始源码，便于查阅对照每一行接口签名与 docstring 规范。

### `python/needle/__init__.py`

```python
from . import ops
from .ops import *
from .autograd import Tensor, cpu, all_devices

from . import init
from .init import ones, zeros, zeros_like, ones_like

from . import data
from . import nn
from . import optim
from .backend_selection import *
```

### `python/needle/backend_selection.py`

```python
"""Logic for backend selection"""
import os


BACKEND = os.environ.get("NEEDLE_BACKEND", "nd")


if BACKEND == "nd":
    print("Using needle backend")
    from . import backend_ndarray as array_api
    from .backend_ndarray import (
        all_devices,
        cuda,
        cpu,
        cpu_numpy,
        default_device,
        BackendDevice as Device,
    )

    NDArray = array_api.NDArray
elif BACKEND == "np":
    print("Using numpy backend")
    import numpy as array_api
    from .backend_numpy import all_devices, cpu, default_device, Device

    NDArray = array_api.ndarray
else:
    raise RuntimeError("Unknown needle array backend %s" % BACKEND)
```

### `python/needle/autograd.py`（HW3 后端桥接关键段落）

与 HW2 相比，`autograd.py` 最关键的变更是第 20 行从 `.backend_selection` 引入 `array_api` 与 `NDArray`，并在 `Tensor._array_from_numpy`、`Tensor.device`、`Tensor.numpy` 中兼容 `NDArray` 后端设备：

```python
from .backend_selection import array_api, NDArray

# ... (Op, TensorOp, TensorTupleOp, Value, TensorTuple 同 HW1/HW2) ...

class Tensor(Value):
    # ...
    @staticmethod
    def _array_from_numpy(numpy_array, device, dtype):
        if array_api is numpy:
            return numpy.array(numpy_array, dtype=dtype)
        return array_api.array(numpy_array, device=device, dtype=dtype)

    @property
    def device(self):
        data = self.realize_cached_data()
        # numpy array always sits on cpu
        if array_api is numpy:
            return cpu()
        return data.device

    def numpy(self):
        data = self.realize_cached_data()
        if array_api is numpy:
            return data
        return data.numpy()
```

### `python/needle/backend_ndarray/__init__.py`

```python
from .ndarray import *
```

### `python/needle/backend_ndarray/ndarray.py`

```python
import math
import operator
from functools import reduce
from typing import Any, Callable, Iterable, Union

import numpy as np

from . import ndarray_backend_numpy
from . import ndarray_backend_cpu  # type: ignore[attr-defined]


# math.prod not in Python 3.7
def prod(x: Iterable[int]) -> int:
    return reduce(operator.mul, x, 1)


class BackendDevice:
    """A backend device, wrapps the implementation module."""

    def __init__(self, name: str, mod: Any) -> None:
        self.name: str = name
        self.mod: Any = mod

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BackendDevice) and self.name == other.name

    def __repr__(self) -> str:
        return self.name + "()"

    def __getattr__(self, name: str) -> Any:
        return getattr(self.mod, name)

    def enabled(self) -> bool:
        return self.mod is not None

    def randn(self, *shape: int, dtype: str = "float32") -> "NDArray":
        # note: numpy doesn't support types within standard random routines, and
        # .astype("float32") does work if we're generating a singleton
        return NDArray(np.random.randn(*shape).astype(dtype), device=self)

    def rand(self, *shape: int, dtype: str = "float32") -> "NDArray":
        # note: numpy doesn't support types within standard random routines, and
        # .astype("float32") does work if we're generating a singleton
        return NDArray(np.random.rand(*shape).astype(dtype), device=self)

    def one_hot(self, n: int, i: int, dtype: str = "float32") -> "NDArray":
        return NDArray(np.eye(n, dtype=dtype)[i], device=self)

    def empty(self, shape: tuple[int, ...], dtype: str = "float32") -> "NDArray":
        dtype = "float32" if dtype is None else dtype
        assert dtype == "float32"
        return NDArray.make(shape, device=self)

    def full(self, shape: tuple[int, ...], fill_value: float, dtype: str = "float32") -> "NDArray":
        dtype = "float32" if dtype is None else dtype
        assert dtype == "float32"
        arr = self.empty(shape, dtype)
        arr.fill(fill_value)
        return arr


def cuda() -> BackendDevice:
    """Return cuda device"""
    try:
        from . import ndarray_backend_cuda  # type: ignore[attr-defined]

        return BackendDevice("cuda", ndarray_backend_cuda)
    except ImportError:
        return BackendDevice("cuda", None)


def cpu_numpy() -> BackendDevice:
    """Return numpy device"""
    return BackendDevice("cpu_numpy", ndarray_backend_numpy)


def cpu() -> BackendDevice:
    """Return cpu device"""
    return BackendDevice("cpu", ndarray_backend_cpu)


def default_device() -> BackendDevice:
    return cpu_numpy()


def all_devices() -> list[BackendDevice]:
    """return a list of all available devices"""
    return [cpu(), cuda(), cpu_numpy()]


class NDArray:
    """A generic ND array class that may contain multipe different backends
    i.e., a Numpy backend, a native CPU backend, or a GPU backend.

    This class will only contains those functions that you need to implement
    to actually get the desired functionality for the programming examples
    in the homework, and no more.

    For now, for simplicity the class only supports float32 types, though
    this can be extended if desired.
    """

    _shape: tuple[int, ...]
    _strides: tuple[int, ...]
    _offset: int
    _device: BackendDevice
    _handle: Any

    def __init__(self, other, device=None):
        """Create by copying another NDArray, or from numpy"""
        if isinstance(other, NDArray):
            # create a copy of existing NDArray
            if device is None:
                device = other.device
            self._init(other.to(device) + 0.0)  # this creates a copy
        elif isinstance(other, np.ndarray):
            # create copy from numpy array
            device = device if device is not None else default_device()
            array = self.make(other.shape, device=device)
            array.device.from_numpy(np.ascontiguousarray(other), array._handle)
            self._init(array)
        else:
            # see if we can create a numpy array from input
            array = NDArray(np.array(other), device=device)
            self._init(array)

    def _init(self, other: "NDArray") -> None:
        self._shape = other._shape
        self._strides = other._strides
        self._offset = other._offset
        self._device = other._device
        self._handle = other._handle

    @staticmethod
    def compact_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
        """Utility function to compute compact strides"""
        stride = 1
        res = []
        for i in range(1, len(shape) + 1):
            res.append(stride)
            stride *= shape[-i]
        return tuple(res[::-1])

    @staticmethod
    def make(
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None = None,
        device: BackendDevice | None = None,
        handle: Any = None,
        offset: int = 0,
    ) -> "NDArray":
        """Create a new NDArray with the given properties.  This will allocation the
        memory if handle=None, otherwise it will use the handle of an existing
        array."""
        array = NDArray.__new__(NDArray)
        array._shape = tuple(shape)
        array._strides = NDArray.compact_strides(shape) if strides is None else strides
        array._offset = offset
        array._device = device if device is not None else default_device()
        if handle is None:
            array._handle = array.device.Array(prod(shape))
        else:
            array._handle = handle
        return array

    ### Properies and string representations
    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def device(self) -> BackendDevice:
        return self._device

    @property
    def dtype(self) -> str:
        # only support float32 for now
        return "float32"

    @property
    def ndim(self) -> int:
        """Return number of dimensions."""
        return len(self._shape)

    @property
    def size(self) -> int:
        return prod(self._shape)

    def __repr__(self) -> str:
        return "NDArray(" + self.numpy().__str__() + f", device={self.device})"

    def __str__(self) -> str:
        return self.numpy().__str__()

    ### Basic array manipulation
    def fill(self, value: float) -> None:
        """Fill (in place) with a constant value."""
        self._device.fill(self._handle, value)

    def to(self, device: BackendDevice) -> "NDArray":
        """Convert between devices, using to/from numpy calls as the unifying bridge."""
        if device == self.device:
            return self
        else:
            return NDArray(self.numpy(), device=device)

    def numpy(self) -> np.ndarray:
        """convert to a numpy array"""
        return self.device.to_numpy(
            self._handle, self.shape, self.strides, self._offset
        )

    def is_compact(self) -> bool:
        """Return true if array is compact in memory and internal size equals product
        of the shape dimensions"""
        return (
            self._strides == self.compact_strides(self._shape)
            and prod(self.shape) == self._handle.size
        )

    def compact(self) -> "NDArray":
        """Convert a matrix to be compact"""
        if self.is_compact():
            return self
        else:
            out = NDArray.make(self.shape, device=self.device)
            self.device.compact(
                self._handle, out._handle, self.shape, self.strides, self._offset
            )
            return out

    def as_strided(self, shape: tuple[int, ...], strides: tuple[int, ...]) -> "NDArray":
        """Restride the matrix without copying memory."""
        assert len(shape) == len(strides)
        return NDArray.make(
            shape, strides=strides, device=self.device, handle=self._handle, offset=self._offset
        )

    @property
    def flat(self) -> "NDArray":
        return self.reshape((self.size,))

    def reshape(self, new_shape: tuple[int, ...]) -> "NDArray":
        """
        Reshape the matrix without copying memory.  This will return a matrix
        that corresponds to a reshaped array but points to the same memory as
        the original array.

        Raises:
            ValueError if product of current shape is not equal to the product
            of the new shape, or if the matrix is not compact.

        Args:
            new_shape (tuple): new shape of the array

        Returns:
            NDArray : reshaped array; this will point to the
        """

        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def permute(self, new_axes: tuple[int, ...]) -> "NDArray":
        """
        Permute order of the dimensions.  new_axes describes a permuation of the
        existing axes, so e.g.:
          - If we have an array with dimension "BHWC" then .permute((0,3,1,2))
            would convert this to "BCHW" order.
          - For a 2D array, .permute((1,0)) would transpose the array.
        Like reshape, this operation should not copy memory, but achieves the
        permuting by just adjusting the shape/strides of the array.  That is,
        it returns a new array that has the dimensions permuted as desired, but
        which points to the same memroy as the original array.

        Args:
            new_axes (tuple): permuation order of the dimensions

        Returns:
            NDarray : new NDArray object with permuted dimensions, pointing
            to the same memory as the original NDArray (i.e., just shape and
            strides changed).
        """

        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def broadcast_to(self, new_shape: tuple[int, ...]) -> "NDArray":
        """
        Broadcast an array to a new shape.  new_shape's elements must be the
        same as the original shape, except for dimensions in the self where
        the size = 1 (which can then be broadcast to any size).  As with the
        previous calls, this will not copy memory, and just achieves
        broadcasting by manipulating the strides.

        Raises:
            assertion error if new_shape[i] != shape[i] for all i where
            shape[i] != 1

        Args:
            new_shape (tuple): shape to broadcast to

        Returns:
            NDArray: the new NDArray object with the new broadcast shape; should
            point to the same memory as the original array.
        """

        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    ### Get and set elements

    def process_slice(self, sl: slice, dim: int) -> slice:
        """Convert a slice to an explicit start/stop/step"""
        start, stop, step = sl.start, sl.stop, sl.step
        if start is None:
            start = 0
        if start < 0:
            start = self.shape[dim] + start
        if stop is None:
            stop = self.shape[dim]
        if stop < 0:
            stop = self.shape[dim] + stop
        if step is None:
            step = 1

        # we're not gonna handle negative strides and that kind of thing
        assert stop > start, "Start must be less than stop"
        assert step > 0, "No support for  negative increments"
        return slice(start, stop, step)

    def __getitem__(self, idxs: int | slice | tuple[int | slice, ...]) -> "NDArray":
        """
        The __getitem__ operator in Python allows us to access elements of our
        array.  When passed notation such as a[1:5,:-1:2,4,:] etc, Python will
        convert this to a tuple of slices and integers (for singletons like the
        '4' in this example).  Slices can be a bit odd to work with (they have
        three elements .start .stop .step), which can be None or have negative
        entries, so for simplicity we wrote the code for you to convert these
        to always be a tuple of slices, one of each dimension.

        For this tuple of slices, return an array that subsets the desired
        elements.  As before, this can be done entirely through compute a new
        shape, stride, and offset for the new "view" into the original array,
        pointing to the same memory

        Raises:
            AssertionError if a slice has negative size or step, or if number
            of slices is not equal to the number of dimension (the stub code
            already raises all these errors.

        Args:
            idxs tuple: (after stub code processes), a tuple of slice elements
            coresponding to the subset of the matrix to get

        Returns:
            NDArray: a new NDArray object corresponding to the selected
            subset of elements.  As before, this should not copy memroy but just
            manipulate the shape/strides/offset of the new array, referecing
            the same array as the original one.
        """

        # handle singleton as tuple, everything as slices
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

        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __setitem__(self, idxs: int | slice | tuple[int | slice, ...], other: Union["NDArray", float]) -> None:
        """Set the values of a view into an array, using the same semantics
        as __getitem__()."""
        view = self.__getitem__(idxs)
        if isinstance(other, NDArray):
            assert prod(view.shape) == prod(other.shape)
            self.device.ewise_setitem(
                other.compact()._handle,
                view._handle,
                view.shape,
                view.strides,
                view._offset,
            )
        else:
            self.device.scalar_setitem(
                prod(view.shape),
                other,
                view._handle,
                view.shape,
                view.strides,
                view._offset,
            )

    ### Collection of elementwise and scalar function: add, multiply, boolean, etc

    def ewise_or_scalar(
        self,
        other: Union["NDArray", float],
        ewise_func: Callable[[Any, Any, Any], None],
        scalar_func: Callable[[Any, Any, Any], None],
    ) -> "NDArray":
        """Run either an elementwise or scalar version of a function,
        depending on whether "other" is an NDArray or scalar
        """
        out = NDArray.make(self.shape, device=self.device)
        if isinstance(other, NDArray):
            assert self.shape == other.shape, "operation needs two equal-sized arrays"
            ewise_func(self.compact()._handle, other.compact()._handle, out._handle)
        else:
            scalar_func(self.compact()._handle, other, out._handle)
        return out

    def __add__(self, other: Union["NDArray", float]) -> "NDArray":
        return self.ewise_or_scalar(
            other, self.device.ewise_add, self.device.scalar_add
        )

    __radd__ = __add__

    def __sub__(self, other: Union["NDArray", float]) -> "NDArray":
        return self + (-other)

    def __rsub__(self, other: Union["NDArray", float]) -> "NDArray":
        return other + (-self)

    def __mul__(self, other: Union["NDArray", float]) -> "NDArray":
        return self.ewise_or_scalar(
            other, self.device.ewise_mul, self.device.scalar_mul
        )

    __rmul__ = __mul__

    def __truediv__(self, other: Union["NDArray", float]) -> "NDArray":
        return self.ewise_or_scalar(
            other, self.device.ewise_div, self.device.scalar_div
        )

    def __neg__(self) -> "NDArray":
        return self * (-1)

    def __pow__(self, other: float) -> "NDArray":
        out = NDArray.make(self.shape, device=self.device)
        self.device.scalar_power(self.compact()._handle, other, out._handle)
        return out

    def maximum(self, other: Union["NDArray", float]) -> "NDArray":
        return self.ewise_or_scalar(
            other, self.device.ewise_maximum, self.device.scalar_maximum
        )

    ### Binary operators all return (0.0, 1.0) floating point values, could of course be optimized
    def __eq__(self, other: Any) -> "NDArray":  # type: ignore[override]
        return self.ewise_or_scalar(other, self.device.ewise_eq, self.device.scalar_eq)

    def __ge__(self, other: Any) -> "NDArray":
        return self.ewise_or_scalar(other, self.device.ewise_ge, self.device.scalar_ge)

    def __ne__(self, other: Any) -> "NDArray":  # type: ignore[override]
        return 1 - (self == other)

    def __gt__(self, other: Any) -> "NDArray":
        return (self >= other) * (self != other)

    def __lt__(self, other: Any) -> "NDArray":
        return 1 - (self >= other)

    def __le__(self, other: Any) -> "NDArray":
        return 1 - (self > other)

    ### Elementwise functions

    def log(self) -> "NDArray":
        out = NDArray.make(self.shape, device=self.device)
        self.device.ewise_log(self.compact()._handle, out._handle)
        return out

    def exp(self) -> "NDArray":
        out = NDArray.make(self.shape, device=self.device)
        self.device.ewise_exp(self.compact()._handle, out._handle)
        return out

    def tanh(self) -> "NDArray":
        out = NDArray.make(self.shape, device=self.device)
        self.device.ewise_tanh(self.compact()._handle, out._handle)
        return out

    ### Matrix multiplication
    def __matmul__(self, other: "NDArray") -> "NDArray":
        """Matrix multplication of two arrays.  This requires that both arrays
        be 2D (i.e., we don't handle batch matrix multiplication), and that the
        sizes match up properly for matrix multiplication.

        In the case of the CPU backend, you will implement an efficient "tiled"
        version of matrix multiplication for the case when all dimensions of
        the array are divisible by self.device.__tile_size__.  In this case,
        the code below will restride and compact the matrix into tiled form,
        and then pass to the relevant CPU backend.  For the CPU version we will
        just fall back to the naive CPU implementation if the array shape is not
        a multiple of the tile size

        The GPU (and numpy) versions don't have any tiled version (or rather,
        the GPU version will just work natively by tiling any input size).
        """

        assert self.ndim == 2 and other.ndim == 2
        assert self.shape[1] == other.shape[0]

        m, n, p = self.shape[0], self.shape[1], other.shape[1]

        # if the matrix is aligned, use tiled matrix multiplication
        if hasattr(self.device, "matmul_tiled") and all(
            d % self.device.__tile_size__ == 0 for d in (m, n, p)
        ):

            def tile(a, tile):
                return a.as_strided(
                    (a.shape[0] // tile, a.shape[1] // tile, tile, tile),
                    (a.shape[1] * tile, tile, a.shape[1], 1),
                )

            t = self.device.__tile_size__
            a = tile(self.compact(), t).compact()
            b = tile(other.compact(), t).compact()
            out = NDArray.make((a.shape[0], b.shape[1], t, t), device=self.device)
            self.device.matmul_tiled(a._handle, b._handle, out._handle, m, n, p)

            return (
                out.permute((0, 2, 1, 3))
                .compact()
                .reshape((self.shape[0], other.shape[1]))
            )

        else:
            out = NDArray.make((m, p), device=self.device)
            self.device.matmul(
                self.compact()._handle, other.compact()._handle, out._handle, m, n, p
            )
            return out

    ### Reductions, i.e., sum/max over all element or over given axis
    def reduce_view_out(self, axis: int | tuple[int, ...] | list[int] | None, keepdims: bool = False) -> tuple["NDArray", "NDArray"]:
        """ Return a view to the array set up for reduction functions and output array. """
        if isinstance(axis, tuple) and not axis:
            raise ValueError("Empty axis in reduce")

        if axis is None:
            view = self.compact().reshape((1,) * (self.ndim - 1) + (prod(self.shape),))
            #out = NDArray.make((1,) * self.ndim, device=self.device)
            out = NDArray.make((1,), device=self.device)

        else:
            if isinstance(axis, (tuple, list)):
                assert len(axis) == 1, "Only support reduction over a single axis"
                axis = axis[0]

            view = self.permute(
                tuple([a for a in range(self.ndim) if a != axis]) + (axis,)
            )
            out = NDArray.make(
                tuple([1 if i == axis else s for i, s in enumerate(self.shape)])
                if keepdims else
                tuple([s for i, s in enumerate(self.shape) if i != axis]),
                device=self.device,
            )
        return view, out

    def sum(self, axis: int | tuple[int, ...] | list[int] | None = None, keepdims: bool = False) -> "NDArray":
        view, out = self.reduce_view_out(axis, keepdims=keepdims)
        self.device.reduce_sum(view.compact()._handle, out._handle, view.shape[-1])
        return out

    def max(self, axis: int | tuple[int, ...] | list[int] | None = None, keepdims: bool = False) -> "NDArray":
        view, out = self.reduce_view_out(axis, keepdims=keepdims)
        self.device.reduce_max(view.compact()._handle, out._handle, view.shape[-1])
        return out


def array(a: Any, dtype: str = "float32", device: BackendDevice | None = None) -> NDArray:
    """Convenience methods to match numpy a bit more closely."""
    dtype = "float32" if dtype is None else dtype
    assert dtype == "float32"
    return NDArray(a, device=device)


def empty(shape: tuple[int, ...], dtype: str = "float32", device: BackendDevice | None = None) -> NDArray:
    device = device if device is not None else default_device()
    return device.empty(shape, dtype)


def full(shape: tuple[int, ...], fill_value: float, dtype: str = "float32", device: BackendDevice | None = None) -> NDArray:
    device = device if device is not None else default_device()
    return device.full(shape, fill_value, dtype)


def broadcast_to(array: NDArray, new_shape: tuple[int, ...]) -> NDArray:
    return array.broadcast_to(new_shape)


def reshape(array: NDArray, new_shape: tuple[int, ...]) -> NDArray:
    return array.reshape(new_shape)


def maximum(a: NDArray, b: NDArray | float) -> NDArray:
    return a.maximum(b)


def log(a: NDArray) -> NDArray:
    return a.log()


def exp(a: NDArray) -> NDArray:
    return a.exp()


def tanh(a: NDArray) -> NDArray:
    return a.tanh()


def sum(a: NDArray, axis: int | tuple[int] | list[int] | None = None, keepdims: bool = False) -> NDArray:
    return a.sum(axis=axis, keepdims=keepdims)
```

### `python/needle/backend_ndarray/ndarray_backend_numpy.py`

```python
import numpy as np


__device_name__ = "numpy"
_datatype = np.float32
_datetype_size = np.dtype(_datatype).itemsize


class Array:
    def __init__(self, size):
        self.array = np.empty(size, dtype=np.float32)

    @property
    def size(self):
        return self.array.size


def to_numpy(a, shape, strides, offset):
    return np.lib.stride_tricks.as_strided(
        a.array[offset:], shape, tuple([s * _datetype_size for s in strides])
    )


def from_numpy(a, out):
    out.array[:] = a.flatten()


def fill(out, val):
    out.array.fill(val)


def compact(a, out, shape, strides, offset):
    out.array[:] = to_numpy(a, shape, strides, offset).flatten()


def ewise_setitem(a, out, shape, strides, offset):
    to_numpy(out, shape, strides, offset)[:] = a.array.reshape(shape)


def scalar_setitem(size, val, out, shape, strides, offset):
    to_numpy(out, shape, strides, offset)[:] = val


def ewise_add(a, b, out):
    out.array[:] = a.array + b.array


def scalar_add(a, val, out):
    out.array[:] = a.array + val


def ewise_mul(a, b, out):
    out.array[:] = a.array * b.array


def scalar_mul(a, val, out):
    out.array[:] = a.array * val


def ewise_div(a, b, out):
    out.array[:] = a.array / b.array


def scalar_div(a, val, out):
    out.array[:] = a.array / val


def scalar_power(a, val, out):
    out.array[:] = a.array**val


def ewise_maximum(a, b, out):
    out.array[:] = np.maximum(a.array, b.array)


def scalar_maximum(a, val, out):
    out.array[:] = np.maximum(a.array, val)


def ewise_eq(a, b, out):
    out.array[:] = (a.array == b.array).astype(np.float32)


def scalar_eq(a, val, out):
    out.array[:] = (a.array == val).astype(np.float32)


def ewise_ge(a, b, out):
    out.array[:] = (a.array >= b.array).astype(np.float32)


def scalar_ge(a, val, out):
    out.array[:] = (a.array >= val).astype(np.float32)


def ewise_log(a, out):
    out.array[:] = np.log(a.array)


def ewise_exp(a, out):
    out.array[:] = np.exp(a.array)


def ewise_tanh(a, out):
    out.array[:] = np.tanh(a.array)


def matmul(a, b, out, m, n, p):
    out.array[:] = (a.array.reshape(m, n) @ b.array.reshape(n, p)).reshape(-1)


def reduce_max(a, out, reduce_size):
    out.array[:] = a.array[:].reshape(-1, reduce_size).max(axis=1)


def reduce_sum(a, out, reduce_size):
    out.array[:] = a.array[:].reshape(-1, reduce_size).sum(axis=1)
```

### `src/ndarray_backend_cpu.cc`

```cpp
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace needle {
namespace cpu {

#define ALIGNMENT 256
#define TILE 8
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);


/**
 * This is a utility structure for maintaining an array aligned to ALIGNMENT boundaries in
 * memory.  This alignment should be at least TILE * ELEM_SIZE, though we make it even larger
 * here by default.
 */
struct AlignedArray {
  AlignedArray(const size_t size) {
    int ret = posix_memalign((void**)&ptr, ALIGNMENT, size * ELEM_SIZE);
    if (ret != 0) throw std::bad_alloc();
    this->size = size;
  }
  ~AlignedArray() { free(ptr); }
  size_t ptr_as_int() {return (size_t)ptr; }
  scalar_t* ptr;
  size_t size;
};


void Fill(AlignedArray* out, scalar_t val) {
  /**
   * Fill the values of an aligned array with val
   */
  for (int i = 0; i < out->size; i++) {
    out->ptr[i] = val;
  }
}


void Compact(const AlignedArray& a, AlignedArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  /**
   * Compact an array in memory
   *
   * Args:
   *   a: non-compact representation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   *
   * Returns:
   *  void (you need to modify out directly, rather than returning anything; this is true for all the
   *  function will implement here, so we won't repeat this note.)
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void EwiseSetitem(const AlignedArray& a, AlignedArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array
   *
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void ScalarSetitem(const size_t size, scalar_t val, AlignedArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   *
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the
   *         product of items in shape, but convenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void EwiseAdd(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  /**
   * Set entries in out to be the sum of correspondings entires in a and b.
   */
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] + b.ptr[i];
  }
}

void ScalarAdd(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  /**
   * Set entries in out to be the sum of corresponding entry in a plus the scalar val.
   */
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] + val;
  }
}


/**
 * In the code the follows, use the above template to create analogous element-wise
 * and and scalar operators for the following functions.  See the numpy backend for
 * examples of how they should work.
 *   - EwiseMul, ScalarMul
 *   - EwiseDiv, ScalarDiv
 *   - ScalarPower
 *   - EwiseMaximum, ScalarMaximum
 *   - EwiseEq, ScalarEq
 *   - EwiseGe, ScalarGe
 *   - EwiseLog
 *   - EwiseExp
 *   - EwiseTanh
 *
 * If you implement all these naively, there will be a lot of repeated code, so
 * you are welcome (but not required), to use macros or templates to define these
 * functions (however you want to do so, as long as the functions match the proper)
 * signatures above.
 */


void Matmul(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, uint32_t m, uint32_t n,
            uint32_t p) {
  /**
   * Multiply two (compact) matrices into an output (also compact) matrix.  For this implementation
   * you can use the "naive" three-loop algorithm.
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: compact 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   m: rows of a / out
   *   n: columns of a / rows of b
   *   p: columns of b / out
   */

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

inline void AlignedDot(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ out) {

  /**
   * Multiply together two TILE x TILE matrices, and _add _the result to out (it is important to add
   * the result to the existing out, which you should not set to zero beforehand).  We are including
   * the compiler flags here that enable the compile to properly use vector operators to implement
   * this function.  Specifically, the __restrict__ keyword indicates to the compile that a, b, and
   * out don't have any overlapping memory (which is necessary in order for vector operations to be
   * equivalent to their non-vectorized counterparts (imagine what could happen otherwise if a, b,
   * and out had overlapping memory).  Similarly the __builtin_assume_aligned keyword tells the
   * compiler that the input array will be aligned to the appropriate blocks in memory, which also
   * helps the compiler vectorize the code.
   *
   * Args:
   *   a: compact 2D array of size TILE x TILE
   *   b: compact 2D array of size TILE x TILE
   *   out: compact 2D array of size TILE x TILE to write to
   */

  a = (const float*)__builtin_assume_aligned(a, TILE * ELEM_SIZE);
  b = (const float*)__builtin_assume_aligned(b, TILE * ELEM_SIZE);
  out = (float*)__builtin_assume_aligned(out, TILE * ELEM_SIZE);

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void MatmulTiled(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, uint32_t m,
                 uint32_t n, uint32_t p) {
  /**
   * Matrix multiplication on tiled representations of array.  In this setting, a, b, and out
   * are all *4D* compact arrays of the appropriate size, e.g. a is an array of size
   *   a[m/TILE][n/TILE][TILE][TILE]
   * You should do the multiplication tile-by-tile to improve performance of the array (i.e., this
   * function should call `AlignedDot()` implemented above).
   *
   * Note that this function will only be called when m, n, p are all multiples of TILE, so you can
   * assume that this division happens without any remainder.
   *
   * Args:
   *   a: compact 4D array of size m/TILE x n/TILE x TILE x TILE
   *   b: compact 4D array of size n/TILE x p/TILE x TILE x TILE
   *   out: compact 4D array of size m/TILE x p/TILE x TILE x TILE to write to
   *   m: rows of a / out
   *   n: columns of a / rows of b
   *   p: columns of b / out
   *
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void ReduceMax(const AlignedArray& a, AlignedArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   reduce_size: size of the dimension to reduce over
   */

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void ReduceSum(const AlignedArray& a, AlignedArray* out, size_t reduce_size) {
  /**
   * Reduce by taking sum over `reduce_size` contiguous blocks.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   reduce_size: size of the dimension to reduce over
   */

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

}  // namespace cpu
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cpu, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cpu;

  m.attr("__device_name__") = "cpu";
  m.attr("__tile_size__") = TILE;

  py::class_<AlignedArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def("ptr", &AlignedArray::ptr_as_int)
      .def_readonly("size", &AlignedArray::size);

  // return numpy array (with copying for simplicity, otherwise garbage
  // collection is a pain)
  m.def("to_numpy", [](const AlignedArray& a, std::vector<size_t> shape,
                       std::vector<size_t> strides, size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });
    return py::array_t<scalar_t>(shape, numpy_strides, a.ptr + offset);
  });

  // convert from numpy (with copying)
  m.def("from_numpy", [](py::array_t<scalar_t> a, AlignedArray* out) {
    std::memcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE);
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  // m.def("ewise_mul", EwiseMul);
  // m.def("scalar_mul", ScalarMul);
  // m.def("ewise_div", EwiseDiv);
  // m.def("scalar_div", ScalarDiv);
  // m.def("scalar_power", ScalarPower);

  // m.def("ewise_maximum", EwiseMaximum);
  // m.def("scalar_maximum", ScalarMaximum);
  // m.def("ewise_eq", EwiseEq);
  // m.def("scalar_eq", ScalarEq);
  // m.def("ewise_ge", EwiseGe);
  // m.def("scalar_ge", ScalarGe);

  // m.def("ewise_log", EwiseLog);
  // m.def("ewise_exp", EwiseExp);
  // m.def("ewise_tanh", EwiseTanh);

  // m.def("matmul", Matmul);
  // m.def("matmul_tiled", MatmulTiled);

  // m.def("reduce_max", ReduceMax);
  // m.def("reduce_sum", ReduceSum);
}
```

### `src/ndarray_backend_cuda.cu`

```cpp
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <iostream>
#include <sstream>

namespace needle {
namespace cuda {

#define BASE_THREAD_NUM 256

#define TILE 4
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);

struct CudaArray {
  CudaArray(const size_t size) {
    cudaError_t err = cudaMalloc(&ptr, size * ELEM_SIZE);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    this->size = size;
  }
  ~CudaArray() { cudaFree(ptr); }
  size_t ptr_as_int() { return (size_t)ptr; }

  scalar_t* ptr;
  size_t size;
};

struct CudaDims {
  dim3 block, grid;
};

CudaDims CudaOneDim(size_t size) {
  /**
   * Utility function to get cuda dimensions for 1D call
   */
  CudaDims dim;
  size_t num_blocks = (size + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM;
  dim.block = dim3(BASE_THREAD_NUM, 1, 1);
  dim.grid = dim3(num_blocks, 1, 1);
  return dim;
}

#define MAX_VEC_SIZE 8
struct CudaVec {
  uint32_t size;
  int32_t data[MAX_VEC_SIZE];
};

CudaVec VecToCuda(const std::vector<int32_t>& x) {
  CudaVec shape;
  if (x.size() > MAX_VEC_SIZE) throw std::runtime_error("Exceeded CUDA supported max dimesions");
  shape.size = x.size();
  for (size_t i = 0; i < x.size(); i++) {
    shape.data[i] = x[i];
  }
  return shape;
}

////////////////////////////////////////////////////////////////////////////////
// Fill call
////////////////////////////////////////////////////////////////////////////////

__global__ void FillKernel(scalar_t* out, scalar_t val, size_t size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = val;
}

void Fill(CudaArray* out, scalar_t val) {
  CudaDims dim = CudaOneDim(out->size);
  FillKernel<<<dim.grid, dim.block>>>(out->ptr, val, out->size);
}

////////////////////////////////////////////////////////////////////////////////
// Compact and setitem cals
////////////////////////////////////////////////////////////////////////////////

// Untility function to convert contiguous index i to memory location from strides


__global__ void CompactKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                              CudaVec strides, size_t offset) {
  /**
   * The CUDA kernel for the compact opeation.  This should effectively map a single entry in the
   * non-compact input a, to the corresponding item (at location gid) in the compact array out.
   *
   * Args:
   *   a: CUDA pointer to a array
   *   out: CUDA point to out array
   *   size: size of out array
   *   shape: vector of shapes of a and out arrays (of type CudaVec, for past passing to CUDA kernel)
   *   strides: vector of strides of a array
   *   offset: offset of a array
   */
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

void Compact(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  /**
   * Compact an array in memory.  Unlike the C++ version, in CUDA this will primarily call the
   * relevant CUDA kernel.  In this case, we illustrate how you should set this up (i.e., we give
   * you the code for this fuction, and also the prototype for the CompactKernel() function).  For
   * the functions after this, however, you'll need to define these kernels as you see fit to
   * execute the underlying function.
   *
   * Args:
   *   a: non-compact represntation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   */

  // Nothing needs to be added here
  CudaDims dim = CudaOneDim(out->size);
  CompactKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, VecToCuda(shape),
                                         VecToCuda(strides), offset);
}


void EwiseSetitem(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array using CUDA.  Yyou will most likely want to implement a
   * EwiseSetitemKernel() function, similar to those above, that will do the actual work.
   *
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}


void ScalarSetitem(size_t size, scalar_t val, CudaArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   *
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the
   *         product of items in shape, but covenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////


__global__ void EwiseAddKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + b[gid];
}

void EwiseAdd(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  /**
   * Add together two CUDA arrays.
   * Args:
   *   a: Input array 'a' to be added
   *   b: Input array 'b' to be added
   *   out: Output array to store the result of 'a + b'
   */
  CudaDims dim = CudaOneDim(out->size);

  // Kernel will execute on 'dim.grid' blocks, each containing 'dim.block' threads.
  EwiseAddKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarAddKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + val;
}

void ScalarAdd(const CudaArray& a, scalar_t val, CudaArray* out) {
  /**
   * Add a scalar value to every element of a CUDA array.
   * Args:
   *   a: Input array 'a' to be added
   *   val: Scalar value to be added
   *   out: Output array to store the result of 'a + val'
   */
  CudaDims dim = CudaOneDim(out->size);

  // Launch the ScalarAddKernel that will add the scalar 'val' to each element of array 'a',
  // and store the result in array 'out'.
  ScalarAddKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}

/**
 * In the code the follows, use the above template to create analogous elementise
 * and and scalar operators for the following functions.  See the numpy backend for
 * examples of how they should work.
 *   - EwiseMul, ScalarMul
 *   - EwiseDiv, ScalarDiv
 *   - ScalarPower
 *   - EwiseMaximum, ScalarMaximum
 *   - EwiseEq, ScalarEq
 *   - EwiseGe, ScalarGe
 *   - EwiseLog
 *   - EwiseExp
 *   - EwiseTanh
 *
 * If you implement all these naively, there will be a lot of repeated code, so
 * you are welcome (but not required), to use macros or templates to define these
 * functions (however you want to do so, as long as the functions match the proper)
 * signatures above.
 */


////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////


void Matmul(const CudaArray& a, const CudaArray& b, CudaArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  /**
   * Multiply two (compact) matrices into an output (also comapct) matrix.  You will want to look
   * at the lecture and notes on GPU-based linear algebra to see how to do this.  Since ultimately
   * mugrade is just evaluating correctness, you _can_ implement a version that simply parallelizes
   * over (i,j) entries in the output array.  However, to really get the full benefit of this
   * problem, we would encourage you to use cooperative fetching, shared memory register tiling,
   * and other ideas covered in the class notes.  Note that unlike the tiled matmul function in
   * the CPU backend, here you should implement a single function that works across all size
   * matrices, whether or not they are a multiple of a tile size.  As with previous CUDA
   * implementations, this function here will largely just set up the kernel call, and you should
   * implement the logic in a separate MatmulKernel() call.
   *
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: comapct 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   M: rows of a / out
   *   N: columns of a / rows of b
   *   P: columns of b / out
   */

  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Max and sum reductions
////////////////////////////////////////////////////////////////////////////////


void ReduceMax(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.  Even though it is inefficient,
   * for simplicity you can perform each reduction in a single CUDA thread.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}


void ReduceSum(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking summation over `reduce_size` contiguous blocks.  Again, for simplicity you
   * can perform each reduction in a single CUDA thread.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  assert(false && "Not Implemented");
  /// END SOLUTION
}

}  // namespace cuda
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cuda, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cuda;

  m.attr("__device_name__") = "cuda";
  m.attr("__tile_size__") = TILE;

  py::class_<CudaArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def_readonly("size", &CudaArray::size)
      .def("ptr", &CudaArray::ptr_as_int);

  // return numpy array, copying from CPU
  m.def("to_numpy", [](const CudaArray& a, std::vector<size_t> shape, std::vector<size_t> strides,
                       size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });

    // copy memory to host
    scalar_t* host_ptr = (scalar_t*)std::malloc(a.size * ELEM_SIZE);
    if (host_ptr == 0) throw std::bad_alloc();
    cudaError_t err = cudaMemcpy(host_ptr, a.ptr, a.size * ELEM_SIZE, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

    // return numpy array
    py::capsule deallocate_buffer(host_ptr, [](void* p) { free(p); });
    return py::array_t<scalar_t>(shape, numpy_strides, host_ptr + offset, deallocate_buffer);
  });

  // copy numpy array to GPU
  m.def("from_numpy", [](py::array_t<scalar_t> a, CudaArray* out) {
    cudaError_t err =
        cudaMemcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  // m.def("ewise_mul", EwiseMul);
  // m.def("scalar_mul", ScalarMul);
  // m.def("ewise_div", EwiseDiv);
  // m.def("scalar_div", ScalarDiv);
  // m.def("scalar_power", ScalarPower);

  // m.def("ewise_maximum", EwiseMaximum);
  // m.def("scalar_maximum", ScalarMaximum);
  // m.def("ewise_eq", EwiseEq);
  // m.def("scalar_eq", ScalarEq);
  // m.def("ewise_ge", EwiseGe);
  // m.def("scalar_ge", ScalarGe);

  // m.def("ewise_log", EwiseLog);
  // m.def("ewise_exp", EwiseExp);
  // m.def("ewise_tanh", EwiseTanh);

  // m.def("matmul", Matmul);

  // m.def("reduce_max", ReduceMax);
  // m.def("reduce_sum", ReduceSum);
}
```
