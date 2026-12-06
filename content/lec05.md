本讲由陈天奇（Tianqi Chen）于 2026 年秋季学期（9 月 8 日）主讲，主题为**自动微分框架的实现（Automatic Differentiation Framework Implementation）**。本讲以实操演示 Notebook（`L05_ipynb.ipynb`，[在 Colab 中打开](https://colab.research.google.com/github/dlsyscourse/lecture5/blob/main/5_automatic_differentiation_implementation.ipynb)）为主线，系统拆解教学与实践框架 **Needle** 的核心设计要素与代码骨架。

> 注：本讲本身不会现场编写完整的自动微分反向传播代码（该部分属于课后作业 HW1 的核心任务），而是完整走读支撑整个自动微分框架运行的所有底层脚手架（scaffolds）。

## 环境准备与代码库获取

首先，在 Google Colab 环境中挂载 Google Drive、创建课程目录并克隆 `lecture5` 代码仓库，然后通过软链接将代码库映射至 `/content/needle`：

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714f26
%cd /content/drive/MyDrive/10714f26
# NOTE: Run the following line
# - uncomment the following line if you run this section for the first time
# - comment and skip the following line when you run this section for a second time
#   so you will have a local copy of lecture5 under 10714f25/lecture5 that you can
#   continue to edit and play with
# !git clone https://github.com/dlsyscourse/lecture5
!ln -s /content/drive/MyDrive/10714f26/lecture5 /content/needle
```

随后运行以下命令，使该 Python 包的路径同时对 Colab 环境变量与 `PYTHONPATH` 生效：

```python
%set_env PYTHONPATH /content/needle/python:/env/python
import sys
sys.path.append("/content/needle/python")
```

## Needle 代码库走读

点击左侧文件面板，可以看到如下目录与文件结构（注：原 Notebook 文本中 `autograd.py` 有一处拼写笔误 `auograd.py`）：

- `needle/python/needle`
  - `__init__.py`
  - `autograd.py`（原讲义列表作 `auograd.py`）
  - `backend_numpy.py`
  - `ops/`

我们的深度学习框架名为 **Needle**，它是 **ne**cessary **e**lements of **d**eep **le**arning（深度学习核心要素）的缩写。同时也可以将其形象地理解为一枚缝衣针（sewing needle）：它穿梭于“布料”之间编织出（神经）网络结构，并沿途留下用于自动微分的执行轨迹（traces）。

> 注：原 Notebook 此处内嵌了一张 Needle 架构与自动微分“穿针引线”示意图（抓取时内嵌图片未导出），其核心层次关系如下：

```text
+-------------------------------------------------------------------+
|  User API & Operator Overloading:  y = x + 1,  v4 = v2 * v3       |
+-------------------------------------------------------------------+
                                 |  穿针引线：动态记录计算图轨迹
                                 v
+-------------------------------------------------------------------+
|  needle/autograd.py                                               |
|    - Value / Tensor : 计算图节点 (op, inputs, cached_data, grad)  |
|    - Op / TensorOp  : 算子抽象 (compute 前向, gradient 反向)       |
+-------------------------------------------------------------------+
             |                                      |
             v                                      v
+---------------------------+          +----------------------------+
|  needle/ops/              |          |  needle/backend_numpy.py   |
|  EWiseAdd, AddScalar,     |  ----->  |  array_api (= numpy)       |
|  EWiseMul, Exp, MatMul... |  调用底层 |  (后续替换为自研 NDArray)  |
+---------------------------+          +----------------------------+
```

### 张量的创建与操作（Tensor Creation and Manipulation）

导入 `needle` 包：

```python
import needle as ndl
```

我们可以直接在 Needle 的 `Tensor` 上执行数组运算。下面的代码演示了如何创建张量 `x`，并通过给 `x` 加上一个常量标量来创建新的张量 `y`：

```python
x = ndl.Tensor([1,2,3], dtype="float32")
```

```python
x
```

课堂现场演示中依次执行了以下交互单元，测试 `Tensor` 构造、运算符重载、显式函数调用以及向 NumPy 数组的转换：

```python
import needle as ndl
```

```python
x = ndl.Tensor([1, 2, 3], dtype="float32")
```

```python
x
```

```python
y = x + 1
```

```python
y.numpy()
```

```python
y = ndl.add_scalar(x, 1)
```

```python
y
```

Needle 提供了常见的运算符重载（operator overloadings），因此可以直接书写 `+`，该调用会自动重定向至 `ndl.add_scalar`：

```python
y = x + 1
```

```python
y
```

我们可以调用 `y.numpy()` 将 Needle `Tensor` 显式转换为 `numpy.ndarray`。需要注意：对于当前的 NumPy 后端而言，Needle 张量底层直接由 `numpy.ndarray` 支撑，因此二者看起来差异不大；但在后续课程中，我们将实现基于不同硬件设备的非 NumPy 后端（自研 `NDArray`），届时 `.numpy()` 就会负责把设备端张量拷贝回主机端 NumPy 数组：

```python
y.numpy()
```

接下来检查张量 `y` 的继承关系以及其记录的算子对象与属性字典（`y` 是 `Value` 的实例，`y.op` 为 `AddScalar` 实例，`y.op.__dict__` 中保存着 `{'scalar': 1}`）：

```python
isinstance(y, ndl.autograd.Value)
```

```python
y.op
```

```python
y.op.__dict__
```

### 核心数据结构（Key Data Structures）

Needle 包含以下两个最核心的基础数据结构：

- **`Value`**：表示计算图中的一个值“节点（node）”。
  - `Tensor` 是 `Value` 的子类。
  - 未来我们还会引入其他类型的 `Value`（例如表示张量元组的 `TensorTuple`）。
- **`Op`**：表示我们在每个节点上所执行的计算（算子）类型。

## 计算图（Computational Graph）

在执行数组计算的过程中，Needle 不仅会完成实际的算术运算，还会沿途自动构建出一张**计算图（computational graph）**。

> 注：原 Notebook 此处内嵌了如下前向计算图示意图（抓取时内嵌图片未导出），对应 $v_1 \xrightarrow{\exp} v_2 \xrightarrow{+1} v_3$ 以及 $(v_2, v_3) \xrightarrow{\times} v_4$：

```text
        exp               AddScalar(1)
  [v1] ------> [v2] --------------------> [v3]
                 \                         /
                  \       EWiseMul        /
                   +--------> [v4] <-----+
```

下面通过代码构建该计算图，并验证节点间的指针引用关系（`v4.inputs[0]` 指向 `v2`，而 `v2.inputs[0]` 即指向 `v1`）：

```python
v1 = ndl.Tensor([0], dtype="float32")
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3

v4.inputs[0].inputs[0] is v1
```

定义一个辅助打印函数 `print_node`，观察 `v4` 与 `v3` 的对象内存标识 `id`、绑定的算子 `op` 以及输入节点列表 `inputs`：

```python
def print_node(node):
    print(f"id={id(node)}")
    print(f"op={node.op}")
    print(f"{[id(x) for x in node.inputs]}")

print("v4")
print_node(v4)
print("v3")
print_node(v3)

```

验证 `v4` 的第二个输入节点正是 `v3`：

```python
v4.inputs[1] is v3
```

> **提示（NOTE）**：在课堂初始代码库中，我们需要先打开 `ops/` 目录下的算子实现文件并补全 `exp` 算子的实现，才能让下面这段代码正常运行。

```python
v1 = ndl.Tensor([0], dtype="float32")
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

`v4.inputs` 中存放着该运算的输入值节点列表：

```python
v4.inputs
```

进一步确认 `v4.inputs == [v2, v3]`（按对象身份 `is` 比对，确保指向同一图节点对象）：

```python
v4.inputs[0] is v2 and v4.inputs[1] is v3
```

除了 `inputs` 字段外，`v4` 还包含一个 `op` 字段用于记录执行的算子。在此例中，该算子为逐元素乘法算子 `EWiseMul`（讲义中简述为 `EWiseMulOp`）：

```python
v4.op
```

`v3` 是一个标量加法（`AddScalar`）节点，表示对输入张量加上一个常量标量：

```python
v3.op
```

`v3` 仅包含一个张量输入节点（即 `v2`）：

```python
v3.inputs
```

而 `v3` 的 `op` 对象内部还包含一个属性字段，专门用于保存常量标量 `1`：

```python
v3.op.__dict__
```

## 执行计算（Executing the Computation）

现在，我们来深入剖析执行一次数组运算时底层究竟发生了什么，特别是运行 Needle 计算时的完整调用链以及计算图的生命周期管理。

首先构造两个标量张量并执行加法，查看结果张量的 `shape` 与底层缓存数据 `cached_data`：

```python
x1 = ndl.Tensor([3], dtype="float32")
x2 = ndl.Tensor([4], dtype="float32")
```

```python
y = x1 + x2
```

```python
y = x1 + x2
```

```python
y.shape
y.cached_data
```

接下来，课堂通过一个 100 步累加循环演示**计算图无限增长与内存泄漏陷阱**，以及如何使用 `.detach()` 截断计算图：

```python
x = ndl.Tensor([2], dtype="float32")
```

```python
sum_loss = ndl.Tensor([0], dtype="float32")
```

```python
for i in range(100):
    sum_loss = sum_loss + x * x
```

若不调用 `.detach()`，`sum_loss` 会通过 `.inputs` 链式持有全部 100 次迭代产生的所有中间计算图节点与张量数据：

```python
sum_loss.inputs[0].inputs
```

```python
sum_loss.inputs
```

现在改用 `(sum_loss + x * x).detach()`，每次迭代都将累加结果从计算图中剥离为新的叶节点：

```python
x = ndl.Tensor([3], dtype="float32")
```

```python
sum_loss = ndl.Tensor([0], dtype="float32")
```

```python
for i in range(100):
    sum_loss = (sum_loss + x * x).detach()
```

检查此时的 `sum_loss.inputs`，它变为空列表 `[]`，不再持有历史计算图：

```python
sum_loss.inputs
```

进一步验证 `detach()` 的行为：`y_detached` 共享底层数据，但其 `op` 属性为 `None`（即成为一个计算图叶节点）：

```python
y = x + 1
```

```python
y_detached = y.detach()
```

```python
y_detached.op is None
```

下面通过 `x3 = x1 * 2` 追踪一次运算从前端表达式到底层数值计算的完整调用路径：

```python
import needle as ndl
x1 = ndl.Tensor([3], dtype="float32")
x2 = ndl.Tensor([4], dtype="float32")
x3 = x1 * 2
x3.numpy()
```

打开代码浏览器，顺着以下调用链查看各个函数的实现：

1. `autograd.TensorOp.__call__` 调用：
2. `autograd.Tensor.make_from_op` 调用：
3. `autograd.Tensor.realize_cached_data` 调用：
4. `x3.op.compute`

这里有几个需要特别注意的关键点：

- `make_from_op` 负责构造计算图节点（绑定 `op` 和 `inputs`）。
- 真正的数值计算并不会在构造节点前发生，而是推迟到调用 `realize_cached_data` 时才触发 `op.compute`。

可以通过检查 `__code__` 属性来定位 `compute` 方法的源码位置：

```python
x3.op.compute.__code__
```

上述代码可以帮助我们快速找到算子 `compute` 的具体实现文件：

- 当前阶段，`array_api` 直接指向 `numpy`。
- 在后续课程中，我们将把 `array_api` 替换为我们自己实现的 `NDArray` 后端。

每个 `Value` 节点都保存着一个 `cached_data` 字段，用于存放已经计算完成的底层数组数据。由于当前使用 NumPy 作为 `array_api`，这里的 `cached_data` 就是一个 `numpy.ndarray`：

```python
type(x3.cached_data)
```

```python
x3.cached_data
```

### 惰性求值（Lazy Evaluation）

Needle 同样支持**惰性求值（lazy evaluation）**模式。在该模式下，构造计算图节点时不会立即计算 `cached_data`；只有当我们真正需要获取数值结果时（例如调用 `x3.data`、`x3.numpy()` 或其他读取数据的操作），才会触发底层计算。

开启全局标志 `ndl.autograd.LAZY_MODE = True` 并执行乘法：

```python
ndl.autograd.LAZY_MODE = True
x1 = ndl.Tensor([3], dtype="float32")
x2 = ndl.Tensor([4], dtype="float32")
x3 = x1 * x2
```

此时可以看到，`x3` 的 `cached_data` 字段尚未就绪（为 `None`）。但一旦我们调用 `x3.numpy()`，就会触发 `x3.realize_cached_data()`，递归求值并计算出实际数值：

```python
x3.cached_data is None
```

```python
x3.numpy()
```

```python
x.cached_data
```

默认情况下，Needle 使用**即时求值模式（eager evaluation mode，`LAZY_MODE = False`）**，即每次创建计算图节点后立即物化（realize）数值结果；但惰性求值在后续实现高级图优化（如算子融合、延迟编译等）时也会非常有用。

## 反向模式自动微分（Reverse Mode AD）

现在我们进入**反向模式自动微分（Reverse-Mode Automatic Differentiation）**的实现环节。回顾上一讲的内容：我们需要按**逆拓扑序（reverse topological order）**遍历前向计算图，并在遍历过程中构造出新的伴随梯度（adjoint）节点（它们同样是 `Tensor` 对象）。

> 注：原 Notebook 此处内嵌了前向图与反向伴随图的双层结构示意图（抓取时内嵌图片未导出），其完整拓扑与梯度流如下：

```text
前向计算图（Forward Graph）：
         exp               + 1
  [v1] ------> [v2] --------------> [v3]
                 \                   /
                  \        *        /
                   +----> [v4] <---+

反向伴随图（Adjoint Graph，按逆拓扑序 v4 -> v3 -> v2 -> v1 构造）：
                                     [v4_bar = 1]
                                     /          \
                  v2adj = v4_bar*v3 /            \ v3adj = v4_bar*v2
                                   v              v
  [v1_bar] <--- exp_grad <--- [v2_bar] <---(+)--- [v3_bar]
      (v2_bar * exp(v1))       (v2adj + v3_bar)
```

在课后作业中，你需要补全 `autograd.py` 中的相关实现以启用 `.backward()` 函数：该函数负责计算输出关于各节点的梯度，并将结果存入每个输入 `Tensor` 的 `.grad` 字段中。

下面先单独演示如何调用 `v4.op.gradient_as_tuple`，将输出伴随梯度 `out_grad`（此处为 `[1]`）反向传播一步，得到关于 `v4` 两个输入（`v2` 与 `v3`）的偏伴随梯度（partial adjoints）`v2adj` 与 `v3adj`：

```python
v2adj, v3adj = v4.op.gradient_as_tuple(
    ndl.Tensor([1], dtype="float32"),
    v4,
)
```

重新构建前向计算图，并调用 `v4.backward()` 触发完整的反向传播：

```python
v1 = ndl.Tensor([0], dtype="float32")
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

```python
v4.backward()
```

检查 `v2adj.inputs` 可以看到，伴随梯度 `v2adj` 本身也是一个计算图中的 `Tensor` 节点（它的输入包含了上游伴随梯度 `out_grad` 与前向节点 `v3`）：

```python
v2adj.inputs
```

每个算子（`Op`）都定义了一个 `gradient` 函数，用来规定如何把输出端的伴随梯度（output adjoint）反向传播为各个输入端的偏伴随梯度（partial adjoints）。可以通过检查 `__code__` 来定位 `v4.op`（即乘法算子 `EWiseMul`）的梯度实现代码：

```python
v4.op.gradient.__code__
```

```python
v4.op
```

概言之，`gradient` 函数定义了单步反向传播规则——将当前节点的输出伴随梯度映射为其所有输入节点的偏伴随梯度；而整个反向模式自动微分引擎，则是按逆拓扑序反复调用各节点的 `gradient_as_tuple` 并累加来自不同下游分支的偏伴随梯度。

## 补充说明（Additional Remarks）

尽管 Needle 被设计为一个极简框架，但它完整涵盖了现代标准深度学习框架（如 PyTorch、JAX）的核心机制与工程细节：

- 深入阅读并思考 `Tensor`、`array_api` 与底层 `NDArray` 之间的分层解耦关系。
- 深入思考各算子的 `gradient` 方法是如何借助 `Tensor` 运算而非直接操作底层数组来实现的（以及这一设计带来的高阶微分能力）。
