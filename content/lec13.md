本讲（10/6，Fall 2026，主讲：陈天奇 / Chen）基于实战编程笔记本 `L13_ipynb.ipynb`（对应课程仓库中的 `14_hardware_acceleration_architecture_overview.ipynb`），完整演示如何为深度学习框架 **Needle** 搭建基于 C++ 与 CUDA 的硬件加速后端脚手架（backend scaffolding），实现独立的加速多维数组库 `backend_ndarray`，并将其接入上层的 `needle.Tensor` 自动微分引擎。

> **实战笔记本（Implementation Notebook）**：`L13_ipynb.ipynb` — [Open In Colab (`14_hardware_acceleration_architecture_overview.ipynb`)](https://colab.research.google.com/github/dlsyscourse/lecture14/blob/main/14_hardware_acceleration_architecture_overview.ipynb)

---

## 选择 GPU 运行时环境（Select a GPU runtime type）

在本讲中，我们将使用 C++ 与 CUDA 构建加速线性代数库。为此，请确保在 Colab 中选择带有 GPU 的运行时类型（runtime type），并在需要时重新运行单元格：

- 点击顶部菜单栏中的 **"Runtime"** 选项卡；
- 点击 **"Change runtime type"**；
- 将硬件加速器选择为 **GPU**。

启动正确的运行时后，可以运行以下命令检查当前环境是否有可用的 GPU：

```python
!nvidia-smi
```

---

## 准备代码库与构建 CUDA 库（Prepare the codebase）

首先从 GitHub 克隆本讲对应的代码仓库，并在 Colab 环境中挂载 Google Drive、创建符号链接 `/content/needle`：

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714f23
%cd /content/drive/MyDrive/10714f23
# comment out the following line if you run it for the second time
# as you already have a local copy of lecture14
# !git clone https://github.com/dlsyscourse/lecture14
!rm -rf /content/needle
!ln -s /content/drive/MyDrive/10714f23/lecture14 /content/needle
```

安装 `pybind11`，用于将 C++/CUDA 后端函数绑定并暴露给 Python：

```python
!python3 -m pip install pybind11
```

### 编译 Needle CUDA 后端库（Build the needle cuda library）

我们借助 `pybind11` 构建用于硬件加速的 C++/CUDA 扩展库。在 `/content/needle` 目录下执行 `make` 即可完成清理与编译：

```python
%cd /content/needle
!make clean
!make
```

编译完成后，执行以下命令将 Needle Python 包路径注册到环境变量 `PYTHONPATH` 及当前 Python 解释器的 `sys.path` 中：

```python
%set_env PYTHONPATH /content/needle/python:/env/python
import sys
sys.path.append("/content/needle/python")
```

---

## 代码库结构导览（Codebase walkthrough）

打开左侧文件面板，可以看到构成硬件加速后端的核心文件分为 **Python 前端接口层** 与 **C++/CUDA 底层内核层** 两部分：

**Python 文件：**
- `needle/backend_ndarray/ndarray.py`
- `needle/backend_ndarray/ndarray_backend_numpy.py`

**C++/CUDA 文件：**
- `src/ndarray_backend_cpu.cc`
- `src/ndarray_backend_cuda.cu`

本讲的核心目标是构建一个独立的硬件加速多维数组库（`ndarray`）。因此，我们暂时不需要处理上层的 `needle.Tensor`，而是专注于 `backend_ndarray` 的实现。待该多维数组库构建完成后，便可以将其无缝接入 Needle，作为底层数组计算引擎驱动整个自动微分框架。

---

## 创建与操作 CUDA NDArray（Creating a CUDA NDArray）

导入 `backend_ndarray` 子模块，并分别在 CPU 与 CUDA 设备上创建 `NDArray`、执行标量加法与逐元素加法：

```python
from needle import backend_ndarray as nd
```

```python
x = nd.NDArray([1, 2, 3], device=nd.cpu())
```

```python
x = nd.NDArray([1, 2, 3], device=nd.cuda())
```

```python
x.device
```

```python
x = nd.NDArray([1,2,3], device=nd.cuda())
```

```python
y = x + 1
```

```python
y
```

```python
y = x + x
```

```python
y
```

我们可以通过指定 `device` 关键字参数，从原始数据直接创建 CUDA 张量，并随时查看其所在设备以及通过 `.numpy()` 将数据回传至主机端 NumPy 数组：

```python
x = nd.NDArray([1, 2, 3], device=nd.cuda())
```

```python
y = x + 1
```

```python
x.numpy()
```

```python
x.device
```

```python
y = x + 1
```

```python
y.device
```

```python
y.numpy()
```

### 核心数据结构（Key Data Structures）

`backend_ndarray` 中最核心的两个数据结构如下：

- **`NDArray`**：用于封装特定设备上的多维数组容器；
- **`BackendDevice`**：后端设备抽象类：
  - 其内部成员 `mod` 持有实际实现所有底层算子的后端模块（如 `ndarray_backend_cpu`、`ndarray_backend_cuda` 或 `ndarray_backend_numpy`）；
  - 可以查阅 `ndarray_backend_numpy.py` 作为 Python 侧的完整参考实现。

---

## 追踪 GPU 执行链路（Trace GPU execution）

接下来，让我们追踪执行下面两行代码时，底层究竟发生了哪些跨层调用：

```python
x = nd.NDArray([1, 2, 3], device=nd.cuda())
y = x + 1
```

分别检查 CUDA 设备与默认设备上的 `from_numpy` 绑定函数：

```python
x.device.from_numpy
```

```python
x = nd.NDArray([1, 2, 3])
```

```python
x.device.from_numpy
```

当执行 `y = x + 1` 时，调用栈遵循如下追踪路径（以 CPU/原生后端模块调用链为例，CUDA 后端通过同一 `BackendDevice` 分发接口进入 `ndarray_backend_cuda.cu:ScalarAdd`）：

- `backend_ndarray/ndarray.py`：
  - `NDArray.__add__`
  - `NDArray.ewise_or_scalar`
  - `ndarray_backend_cpu.cc:ScalarAdd`（CUDA 设备下对应 `ndarray_backend_cuda.cu:ScalarAdd`）

当调用 `.numpy()` 将数据转换回主机端 NumPy 数组时：

```python
y.numpy()
```

其调用栈追踪如下：

- `NDArray.numpy`
- `ndarray_backend_cpu.cc:to_numpy`（CUDA 设备下对应 `ndarray_backend_cuda.cu:to_numpy`）

---

## 阅读 C++/CUDA 相关文件的指南（Guidelines for Reading C++/CUDA related Files）

**必读文件（Read）：**
- `src/ndarray_backend_cpu.cc`
- `src/ndarray_backend_cuda.cu`

**可选文件（Optional）：**
- `CMakeLists.txt`：用于配置 C++/CUDA 扩展的编译构建流程，通常无需手动修改。

---

## NDArray 数据结构设计（NDArray Data Structure）

打开 `python/needle/backend_ndarray/ndarray.py`，可以看到一个 `NDArray` 对象包含以下 5 个核心字段：

- **`handle`**：后端内存句柄（backend handle），指向一块用于存储实际数据的扁平一维数组（flat array）；
- **`shape`**：多维数组的形状元组；
- **`strides`**：步长元组，描述在各个维度上每前进一个索引步长时，在底层一维数组中需要跨越的元素数目；
- **`offset`**：数组逻辑首元素在底层一维存储中的起始偏移量；
- **`device`**：承载实际计算的后端设备对象（`BackendDevice`）。

---

## 基于步长的零拷贝变换（Transformation as Strided Computation）

我们可以直接通过修改 `strides`、`shape` 与 `offset` 来实现多种多维数组变换与切片操作，而**完全不需要拷贝底层内存（zero copy）**：

- **广播（Broadcast）**：在被广播的维度上插入等于 `0` 的步长；
- **转置（Transpose）**：交换对应维度的步长（以及形状）；
- **切片（Slice）**：调整起始偏移量 `offset` 与形状 `shape`（以及对应维度的步长）。

不过，对于大多数数值计算算子（如逐元素运算、矩阵乘法、规约等），我们会先调用 `array.compact()`，将非连续视图物化为一块连续且内存对齐的扁平缓冲区，然后再执行底层计算内核。

以下交互演示展示了如何基于同一个底层 `_handle`，仅通过 `NDArray.make` 修改 `shape`、`strides` 与 `offset`，零拷贝地构造重塑、广播与切片视图：

```python
import numpy as np
x = nd.NDArray([0,1,2,3,4,5], device=nd.cpu_numpy())
```

```python
x.numpy()
```

将长度为 6 的一维数组 `[0, 1, 2, 3, 4, 5]` 以 `shape=(2, 3), strides=(3, 1)` 解释为 $2 \times 3$ 矩阵：

```python
z = nd.NDArray.make(shape=(2, 3),
                strides=(3, 1),
                device=x.device,
                handle=x._handle,
                offset=0)
z
```

在最后一维插入步长为 `0` 的广播维度，构造 `shape=(2, 3, 4), strides=(3, 1, 0)` 的三维广播视图（零内存拷贝）：

```python
b = nd.NDArray.make(shape=(2, 3, 4),
                    strides=(3, 1, 0),
                    device=z.device,
                    handle=z._handle,
                    offset=0)
b
```

同样可以构造 `shape=(3, 2, 2), strides=(2, 1, 0)` 的三维广播视图：

```python
y = nd.NDArray.make(shape=(3, 2, 2), strides=(2, 1, 0), device=x.device, handle=x._handle, offset=0)
y.numpy()
```

再看一组基于 `[1, 2, 3, 4]` 的视图示例：

```python
x = nd.NDArray([1, 2, 3, 4], device=nd.cpu_numpy())
```

```python
x.numpy()
```

我们可以通过操控步长与形状，为同一份底层数组创建不同的逻辑视图：

```python
y = nd.NDArray.make(shape=(2, 2), strides=(2, 1), device=x.device, handle=x._handle, offset=0)
```

```python
y.numpy()
```

通过设置 `offset=1`、`shape=(2, 1)`、`strides=(2, 1)`，零拷贝取出该 $2 \times 2$ 矩阵的第 1 列（即元素 `[2]` 与 `[4]`）：

```python
z = nd.NDArray.make(shape=(2, 1), strides=(2, 1), device=x.device, handle=x._handle, offset=1)
```

```python
z.numpy()
```

---

## CUDA 加速与新增算子开发流程（CUDA Acceleration）

打开 `src/ndarray_backend_cuda.cu`（原笔记中写作 `src/ndarray_cuda_backend.cu`），可以查看当前 GPU 算子的 CUDA 内核与主机启动函数实现。

### 添加一个新算子实现的标准步骤（Steps for adding a new operator implementation）

1. 在 `ndarray_backend_cuda.cu` 中编写 CUDA 内核与封装函数，并通过 `pybind11` 将其暴露给 Python 模块；
2. 在 `ndarray.py` 中调用该底层算子；
3. 编写对应的测试用例验证正确性与性能。

完成 C++/CUDA 修改后重新编译：

```python
!make
```

如果直接运行下面这段尚未实现乘法算子的代码，将会看到报错，因为逐元素/标量乘法（`ewise_mul` / `scalar_mul`）此时尚未实现：

```python
x = nd.NDArray([1,2,3], device=nd.cuda())
x * 2
```

在实现并编译后，可以使用 `nvprof` 对 CUDA 算子执行进行性能剖析（profiling）：

```python
!nvprof python test_mul.py
```

---

## 接回 Needle Tensor（Connect back to needle Tensor）

到目前为止，我们一直只操作自包含的 `backend_ndarray` 子包。现在可以将构建好的 `NDArray` 接入上层 `needle` 作为计算后端，直接驱动 `needle.Tensor` 在 GPU 上运行：

```python
import needle as ndl
```

```python
x = ndl.Tensor([1,2,3], device=nd.cuda(), dtype="float32")
y = ndl.Tensor([2,3,5], device=nd.cuda(), dtype="float32")
z = x + y
z
```

验证结果张量所在的设备及其内部缓存的底层数组类型（此时 `z.cached_data` 已是 `needle.backend_ndarray.ndarray.NDArray` 实例，而非 NumPy 数组）：

```python
z.device
```

```python
type(z.cached_data)
```

---

## 编写独立的 Python 测试脚本（Write Standalone Python Test Files）

引入 C++/CUDA 扩展库后，每次修改底层源码都需要重新执行 `make` 编译生成新的共享库文件：

```python
!make
```

由于 Colab / IPython 运行环境会在内存中缓存已加载的旧版共享库，直接在 Notebook 单元格中反复调试更新后的 C++/CUDA 扩展非常不便（旧版 `.so` 不会被自动重新加载）。

因此，**推荐编写独立的 Python 测试脚本并通过命令行调用执行**。例如新建 `tests/mytest.py` 编写本地测试，再用子进程方式运行。这也是涉及 Python 与 C++ FFI（外部函数接口）的大型系统工程中的通用开发实践：

```python
!python tests/mytest.py
```

完成扩展库编译后，如果需要将更新后的改动带入其他 Colab 会话，可以选择彻底重启运行时（factory reset runtime）。请注意在此之前务必将你的代码修改保存至 Google Drive 或私有的 GitHub 仓库中。
