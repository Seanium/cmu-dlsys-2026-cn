上一讲从数学层面推导了反向模式自动微分（Reverse-Mode AD）的伴随图（Adjoint Graph）与向量-雅可比积（VJP）算法；本讲则完成从“纸面算法”到“系统代码”的关键一跃——系统拆解课程自研深度学习框架 **Needle**（**ne**cessary **e**lements of **d**eep **le**arning）的完整软件架构。透彻理解本讲的 `Value`/`Op`/`Tensor` 对象模型、惰性求值机制、拓扑排序反向引擎与图截断内存管理，不仅是高质量完成 HW1 的直接前提，更是看懂 PyTorch `autograd` 引擎底层设计与排查显存泄漏（OOM）的工程基石。

## 一、系统定位与学习地图

在 CMU 10-414/714 的全栈课程蓝图中，第 5 讲处于**前端表达与底层算子后端之间的枢纽层**：

```text
[高层模型层 (HW2)]   nn.Module / SoftmaxLoss / SGD / Adam (依赖 Tensor.data 原地更新)
        |
        v
[自动微分层 (Lec05 & HW1)]  needle/autograd.py  <--- 本讲核心焦点
  ├── Value / Tensor / TensorTuple : 动态计算图节点 + 惰性/即时缓存 (cached_data)
  ├── Op / TensorOp                : 算子契约 (compute 前向数值 + gradient 反向建图)
  └── Reverse-Mode AD Engine       : find_topo_sort + compute_gradient_of_variables
        |
        v
[算子注册层 (HW1/HW2)]  needle/ops/ops_mathematic.py (EWiseMul, AddScalar, Exp, MatMul...)
        |
        v
[数组后端层 (HW3/HW4)]  array_api: 初期为 numpy.ndarray -> 后期无缝替换为自研 C++/CUDA NDArray
```

<div class="callout" markdown="1">
<strong>核心架构洞察：两层抽象彻底解耦“求导逻辑”与“硬件执行”</strong><br/>
Needle 之所以能用不足 400 行核心代码就撑起现代深度学习框架的全部骨架，秘诀在于把**计算图追踪与微分规则**（`autograd.py` + `ops/`）和**底层硬件张量存储与算术计算**（`array_api` / `NDArray`）严格隔离。只要底层后端提供统一的 `array_api` 接口（初期是 NumPy，后期是自定义 CPU/GPU `NDArray`），整个自动微分引擎无需改动一行代码即可迁移至 GPU。
</div>

## 二、Needle 核心对象模型：`Value`、`Op` 与 `Tensor`

### 1. 类层次结构与字段剖析

在 `needle/python/needle/autograd.py` 中，计算图由两大类层次构成：**值节点（`Value` 家族）**与**算子（`Op` 家族）**。

```text
           Value (计算图节点基类)                       Op (计算算子基类)
         /                      \                     /                  \
      Tensor                 TensorTuple          TensorOp           TensorTupleOp
  (单张量节点 + 运算符重载)  (多输出张量元组)    (__call__ -> Tensor) (__call__ -> TensorTuple)
```

每一个 `Value` / `Tensor` 对象在内存中维护以下关键字段（以及两个模块级全局状态变量）：

| 字段 / 全局状态 | 类型 | 作用与工程语义 |
| :--- | :--- | :--- |
| `self.op` | `Optional[Op]` | 生成当前节点的算子实例（如 `AddScalar(1)`）；若为 `None`，说明该节点是**叶节点（Leaf Node）**，`is_leaf()` 返回 `True` |
| `self.inputs` | `List[Value]` | 指向前驱输入节点的引用列表（构成 DAG 的**反向有向边**，用于反向遍历与依赖追踪） |
| `self.cached_data` | `Optional[NDArray]` | 存放已经物化（realize）的底层数组（初期为 `np.ndarray`）；在 `LAZY_MODE=True` 且尚未读取时为 `None` |
| `self.requires_grad` | `bool` | 是否需要对该节点追踪梯度；非叶节点默认继承 `any(x.requires_grad for x in inputs)` |
| `self.grad` | `Tensor` | 反向传播结束后挂载的伴随梯度节点 $\bar{v} = \frac{\partial L}{\partial v}$（注意：`grad` 本身也是 `Tensor`！） |
| `LAZY_MODE`（全局） | `bool` | 控制建图时立即计算（`False`，默认 Eager）还是延迟到读取时计算（`True`，Lazy） |
| `TENSOR_COUNTER`（全局） | `int` | 在 `_init` 时 `+1`、在 `__del__` 时 `-1`，用于测试与审计是否存在计算图泄漏导致的张量未释放 |

### 2. 前向运算的完整调用栈

当用户在 Python 中写下 `x3 = x1 * 2` 时，Needle 并非直接做数组乘法，而是走完一条严谨的 5 级调用链：

```text
1. 用户表达式:        x3 = x1 * 2
                         |  (Python 触发运算符重载 Tensor.__mul__)
                         v
2. 算子实例化与调用:   needle.ops.MulScalar(2)(x1)
                         |  (MulScalar 继承自 TensorOp，触发 TensorOp.__call__)
                         v
3. 构造计算图节点:     Tensor.make_from_op(op=MulScalar(2), inputs=(x1,))
                         |  (分配 Tensor 实例，绑定 op/inputs，推导 requires_grad)
                         v
4. 触发数值物化:       tensor.realize_cached_data()   [仅当 LAZY_MODE=False 时立即执行]
                         |  (递归确保所有 inputs 已物化，提取其底层 cached_data)
                         v
5. 底层后端算术:       op.compute(*[x.realize_cached_data() for x in inputs])
                         |  (调用 array_api，如 numpy.multiply(a, self.scalar))
                         v
                      返回底层 NDArray 写入 x3.cached_data
```

注意算子内部的超参数保存方式：像 `y = x + 1`（`AddScalar(1)`）或 `v3 = v2 + 1` 这类含非张量常量参数的算子，其输入节点 `v3.inputs` 中**只包含张量 `[v2]`**，而常量 `1` 保存在算子对象自身属性 `v3.op.scalar`（即 `v3.op.__dict__ == {'scalar': 1}`）中。这样做保证 `inputs` 永远是纯净的 `Value` 节点列表，避免拓扑排序和梯度传播处理非张量常量。

### 3. 核心设计铁律：`Op.compute` 与 `Op.gradient` 的类型分离

这是理解 Needle（乃至 PyTorch/JAX）最容易被初学者忽略的架构分水岭：

| 维度 | `Op.compute(self, *args)` | `Op.gradient(self, out_grad, node)` |
| :--- | :--- | :--- |
| **输入类型** | 底层裸数组 `NDArray`（如 `np.ndarray`） | 计算图节点 `Value` / `Tensor` |
| **输出类型** | 底层裸数组 `NDArray` | 偏伴随梯度节点 `Tensor` 或 `Tuple[Tensor]` |
| **内部调用 API** | 仅调用 `array_api`（如 `array_api.exp(a)`） | **必须调用 Needle 的 `Tensor` 运算符 / `ops` 函数**（如 `out_grad * b`） |
| **是否建图** | **否**（纯底层数值核函数） | **是**（将反向传播本身构建为前向图的扩展计算图！） |

以逐元素乘法 `EWiseMul`（$v_4 = v_2 \cdot v_3$）为例：
- `compute(self, a, b)` 执行 `return array_api.multiply(a, b)`（输入输出都是 `np.ndarray`）。
- `gradient(self, out_grad, node)` 取出 `lhs, rhs = node.inputs`，返回 `(out_grad * rhs, out_grad * lhs)`——这里的 `*` 调用的是 `Tensor.__mul__`！

正因如此，当课堂 Notebook 中执行：
```python
v2adj, v3adj = v4.op.gradient_as_tuple(ndl.Tensor([1], dtype="float32"), v4)
v2adj.inputs  # 输出: (Tensor([1.]), v3)
```
你会发现 **`v2adj` 本身也带有 `op = EWiseMul()` 和 `inputs = [out_grad, v3]`**！这种“**用同一套 `Tensor` 图表达反向传播**”的统一设计，直接带来了**免费的高阶微分能力**（对 `v2adj` 或 `v1.grad` 再调用 `.backward()` 即可求二阶导数/Hessian-Vector Product），同时让反向计算也能直接复用 Lazy Mode 下的图优化通道。

## 三、即时求值（Eager）vs. 惰性求值（Lazy Evaluation）

Needle 在 `Tensor.make_from_op` 与 `Value.realize_cached_data` 中用不到 20 行代码同时支持了 Eager 与 Lazy 两种执行范式：

```python
# needle/autograd.py 核心机制提炼
@staticmethod
def make_from_op(op: Op, inputs: List["Value"]):
    tensor = Tensor.__new__(Tensor)
    tensor._init(op, inputs)
    if not LAZY_MODE:
        if not tensor.requires_grad:
            return tensor.detach()     # 推理剪枝：无需梯度时直接断开计算图！
        tensor.realize_cached_data()   # Eager 模式：立即计算 cached_data
    return tensor

def realize_cached_data(self):
    # 记忆化（Memoization）：防止菱形计算图中同一共享节点被重复计算！
    if self.cached_data is not None:
        return self.cached_data
    self.cached_data = self.op.compute(
        *[x.realize_cached_data() for x in self.inputs]
    )
    return self.cached_data
```

### 1. 惰性求值的递归触发与记忆化（Memoization）

当设置 `ndl.autograd.LAZY_MODE = True` 并执行：
```python
v1 = ndl.Tensor([0], dtype="float32")  # 叶节点：cached_data = array([0.])
v2 = ndl.exp(v1)                       # cached_data = None
v3 = v2 + 1                            # cached_data = None
v4 = v2 * v3                           # cached_data = None
```
此时**没有任何浮点运算被执行**，内存中仅存在 4 个极轻量的图节点。直到用户调用触发物化的“边界方法”（`.numpy()`、`.data`、`.detach()`、`.shape`、`.dtype`、`__repr__` 等）时：

```text
v4.numpy()
  └─> v4.realize_cached_data()          [cached_data is None -> 递归求 inputs]
        ├─> v2.realize_cached_data()    [cached_data is None -> 调 exp(v1) -> 写入 v2.cached_data = [1.]]
        └─> v3.realize_cached_data()    [cached_data is None -> 递归求 v2]
              └─> v2.realize_cached_data()  [命中缓存！直接返回 [1.]，绝不重复算 exp(v1)]
            -> 调 add_scalar([1.], 1) -> 写入 v3.cached_data = [2.]
      -> 调 multiply([1.], [2.]) -> 写入 v4.cached_data = [2.]
```

如果没有 `if self.cached_data is not None: return self.cached_data` 这一行记忆化守卫，在深度残差网络（ResNet）或 Transformer 的多分支共享结构中，递归求值复杂度会从 $O(|V|)$ 瞬间退化为指数级 $O(2^{|V|})$！

### 2. Eager vs. Lazy 工程权衡

| 对比维度 | 即时求值 Eager Mode（`LAZY_MODE=False`） | 惰性求值 Lazy Mode（`LAZY_MODE=True`） |
| :--- | :--- | :--- |
| **执行时机** | 建图节点的同时立刻调用 `op.compute` | 仅记录 DAG 拓扑；直到外部观测（`.numpy()` 等）才按需触发 |
| **调试体验** | 极佳：可在任意行打断点、打印 `shape`/数值，报错栈直指源码行 | 较难：错误延迟到最终物化时才暴露，堆栈远离构图位置 |
| **图级优化潜力** | 受限：框架一次只能看见单个算子，无法跨算子优化 | 极高：可先获取整张 DAG，实施**算子融合（Fusion）**、**死代码消除（DCE）**、**静态内存复用规划** |
| **工业界对应** | PyTorch 默认 Eager 模式、TensorFlow 2 Eager | XLA / JAX `jax.jit` / TVM Relay / PyTorch 2 `torch.compile` |

> **细节点睛**：仔细看 `make_from_op` 中的 `if not tensor.requires_grad: return tensor.detach()`。在 Eager 模式下，如果所有输入都不需要梯度（如模型推理阶段 `requires_grad=False`），`make_from_op` 会立刻触发计算并返回脱离图的叶节点——这相当于自动释放了整个推理过程的图边引用，防止推理阶段内存膨胀。

## 四、反向模式自动微分核心引擎：`find_topo_sort` 与 `compute_gradient_of_variables`

调用 `output_tensor.backward(out_grad=None)` 时，若未传入 `out_grad`，Needle 会默认构造与 `output_tensor` 同形状、同类型、同设备的全 1 张量（等价于对标量 $\sum \text{output\_tensor}$ 求导），随后将其交给 `compute_gradient_of_variables(self, out_grad)`。

### 1. 为什么后序 DFS 沿反向边遍历正好给出前向拓扑序？

Needle 的图节点只存了指向前驱的边 `node.inputs`（即**反向邻接表**），没有存指向后继的边 `outputs`。`find_topo_sort(node_list)` 利用**后序深度优先搜索（Post-order DFS）**巧妙解决这一问题：

- **图论不变量证明**：设存在前向依赖边 $u \to v$（即 $u \in v.\text{inputs}$）。考虑算法何时将 $u$ 和 $v$ 加入结果列表 `topo_order`：
  1. 若先从外层访问到 $v$：`topo_sort_dfs(v)` 在将 $v$ 追加到 `topo_order` 之前，必须先递归访问并完成所有 $x \in v.\text{inputs}$（包括 $u$）。因此 $u$ 必然先于 $v$ 被追加。
  2. 若先从外层访问到 $u$：因为图是有向无环图（DAG），从 $u$ 沿反向边（`inputs`）不可能到达 $v$；故 `topo_sort_dfs(u)` 会在访问 $v$ 之前就结束并将 $u$ 追加进 `topo_order`，仍然保证 $u$ 在 $v$ 之前。
- **因此**，`topo_order` 严格满足**前向拓扑序**（所有输入节点都在使用它的输出节点之前）。再对其调用 `list(reversed(topo_order))`，就得到反向传播所需的**逆拓扑序（Reverse Topological Order）**：在访问任意节点 $v_i$ 计算其完整伴随梯度 $\bar{v}_i$ 时，所有以 $v_i$ 为输入的下游节点 $v_k$ 均已被处理完毕，来自所有分支的偏伴随梯度 $\bar{v}_{i \to k}$ 已经全部到齐！
- **复杂度**：借助全局哈希集合 `visited = set()` 记录已访问节点（Python 中未重写 `__hash__` 的类实例默认按对象内存地址 `id` 哈希，天然支持 `Value` 放入 `set` / `dict`），每个节点和每条边恰好被遍历一次，时间与空间复杂度均为严格的 $O(|V| + |E|)$。

### 2. 逐步追踪讲义核心计算图

以讲义中的经典多分支汇聚图为例：
$$v_1 = [0], \quad v_2 = \exp(v_1), \quad v_3 = v_2 + 1, \quad v_4 = v_2 \cdot v_3$$

**步骤 1：前向求值与拓扑排序**
- 前向数值：$v_1 = 0,\; v_2 = e^0 = 1,\; v_3 = 1 + 1 = 2,\; v_4 = 1 \times 2 = 2$。
- `find_topo_sort([v4])` 返回前向拓扑序：$[v_1,\; v_2,\; v_3,\; v_4]$。
- 翻转得到逆拓扑序：$[v_4,\; v_3,\; v_2,\; v_1]$。

**步骤 2：维护 `node_to_output_grads_list` 字典并按逆拓扑序传播**

初始化：`node_to_output_grads_list[v4] = [Tensor([1.0])]`。

| 逆拓扑步骤 | 当前节点 | 汇总总伴随梯度 $\bar{v}_i = \text{sum\_node\_list}(\dots)$ | 算子 `gradient_as_tuple` 计算出的偏伴随梯度 | 写入上游列表 `node_to_output_grads_list` |
| :--- | :---: | :--- | :--- | :--- |
| **Step 1** | $v_4$ (`EWiseMul`) | $\bar{v}_4 = 1$ | $\bar{v}_{2\to 4} = \bar{v}_4 \cdot v_3 = 1 \times 2 = 2$<br/>$\bar{v}_{3\to 4} = \bar{v}_4 \cdot v_2 = 1 \times 1 = 1$ | `map[v2].append(2)`<br/>`map[v3].append(1)` |
| **Step 2** | $v_3$ (`AddScalar(1)`) | $\bar{v}_3 = 1$ | $\bar{v}_{2\to 3} = \bar{v}_3 \cdot 1 = 1$ | `map[v2].append(1)`<br/>（此时 `map[v2] = [2, 1]`） |
| **Step 3** | $v_2$ (`Exp`) | $\bar{v}_2 = \bar{v}_{2\to 4} + \bar{v}_{2\to 3} = 2 + 1 = 3$ | $\bar{v}_{1\to 2} = \bar{v}_2 \cdot \exp(v_1) = 3 \times 1 = 3$ | `map[v1].append(3)` |
| **Step 4** | $v_1$ (Leaf, `op=None`) | $\bar{v}_1 = 3$ | 叶节点无前驱，停止传播 | `v1.grad = Tensor([3.0])` |

解析验算：$f(v_1) = e^{v_1}(e^{v_1} + 1) = e^{2v_1} + e^{v_1}$，导数 $f'(v_1) = 2e^{2v_1} + e^{v_1}$，代入 $v_1 = 0$ 得 $f'(0) = 2 + 1 = 3$，完全一致！

### 3. 交互实验：实时观察多分支汇聚节点的伴随梯度累加

拖动下方滑块调节输入 $x_1, x_2$，观察双分支节点 $v_1$（同时流向 $v_3 = v_1 \cdot v_2$ 和 $v_4 = \ln(v_1 + 4)$）如何在逆拓扑序中分别接收两条分支的偏伴随贡献并汇总为 $\frac{\partial y}{\partial x_1}$：

<div data-widget="dlsys-autograd-sim"></div>

### 4. 为何必须使用 `sum_node_list` 而非 Python 内置 `sum()`？

Needle 在 `autograd.py` 末尾专门提供了一个看似不起眼的辅助函数：

```python
def sum_node_list(node_list):
    """Custom sum function in order to avoid create redundant nodes in Python sum implementation."""
    from operator import add
    from functools import reduce
    return reduce(add, node_list)
```

为什么不能直接写 `sum(node_list)`？因为 Python 内置的 `sum([g1, g2])` 等价于 `((0 + g1) + g2)`——它会把整数 `0` 作为累加初始值！在 Needle 中，`0 + g1` 会触发 `Tensor.__radd__`，强行在反向图中额外创建一个毫无意义的 `AddScalar(0)` 算子节点（当 `len(node_list) == 1` 时更是白白多出一次整张量加零拷贝！）。而 `reduce(operator.add, node_list)` 在 `len == 1` 时直接零开销返回 `node_list[0]`，在 `len >= 2` 时仅创建 $k-1$ 个 `EWiseAdd` 节点。

## 五、内存泄漏陷阱与图生命周期管理：`detach()` 与 `.data`

课堂 Notebook 用两段几乎一模一样的 100 步循环，精准揭示了深度学习训练中最隐蔽、最致命的系统级 Bug——**计算图滞留引发的内存/显存泄漏（Graph Retention Leak）**。

### 1. 错误写法 vs. 正确写法的内存引用链对比

```python
# ❌ 灾难写法：未截断计算图
sum_loss = ndl.Tensor([0], dtype="float32")
for i in range(100):
    sum_loss = sum_loss + x * x
```

在内存中，每一次迭代的 `sum_loss` 都通过 `.inputs` 强引用上一次迭代的 `sum_loss` 和本次产生的 `x * x` 中间节点：

```text
❌ 未调用 .detach() 时的内存引用链（100 次迭代全部存活，Python GC 无法回收任何节点！）：

  sum_loss(100) --inputs--> [sum_loss(99), mul(99)]
                                  |
                               inputs
                                  v
                            [sum_loss(98), mul(98)]
                                  |
                                 ...  (整条链持有 200+ 个中间 Tensor 及其庞大的 cached_data！)
                                  v
                            [sum_loss(0),  mul(0)]

✅ 调用 sum_loss = (sum_loss + x * x).detach() 时的内存状态：

  sum_loss(100)  [op=None, inputs=[], cached_data=array([900.])]
  (第 0~99 次迭代产生的所有中间 Tensor 引用计数归零 -> 立即触发 __del__，释放全部缓冲内存！)
```

如果这是一段真实神经网络训练日志代码（例如每个 mini-batch 执行 `total_loss += loss`，其中 `loss` 连接到整张前向激活图），**一次 epoch 下来，前面所有 batch 的全部中间层激活张量都会被死死锁在显存里，几步就会触发 CUDA OOM**！

### 2. 精准辨析 `detach()`、`.data`（getter）与 `.data`（setter）

在 Needle 的 `Tensor` 类中，这三个接口的实现仅数行，但工程用途截然不同：

```python
def detach(self):
    """Create a new tensor that shares the data but detaches from the graph."""
    return Tensor.make_const(self.realize_cached_data())

@property
def data(self):
    return self.detach()

@data.setter
def data(self, value):
    assert isinstance(value, Tensor)
    assert value.dtype == self.dtype
    self.cached_data = value.realize_cached_data()
```

| 操作 | 返回对象 / 身份变化 | `op` 与 `inputs` | `requires_grad` | 底层 `cached_data` | 典型工程使用场景 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `y = x.detach()` | **新建**叶节点 `Tensor`（`id(y) != id(x)`） | `op=None, inputs=[]` | `False` | **零拷贝共享**同一底层数组 | 统计累计 loss、切断 GAN/RL 中的梯度回传（Stop-Gradient） |
| `y = x.data` (getter) | 等价于 `x.detach()` | `op=None, inputs=[]` | `False` | **零拷贝共享**同一底层数组 | 在无图模式下读取当前参数数值参与运算 |
| `w.data = new_t` (setter) | **原地修改** `w` 本身（`id(w)` 不变！） | 保持 `w` 原叶节点状态 | 保持 `True` | 替换指向 `new_t.realize_cached_data()` | **优化器参数更新**（SGD / Adam） |

<div class="callout" markdown="1">
<strong>为什么优化器必须写 <code>w.data = w.data - lr * w.grad.data</code>？</strong><br/>
考虑两种错误写法：
<ol>
<li><strong>错误写法 A：<code>w = w - lr * w.grad</code></strong>。不仅会把第 $t$ 步的梯度图永久拼接到第 $t+1$ 步的权重节点上导致<strong>显存随训练步数线性爆炸</strong>，而且重绑定了局部变量 <code>w</code>，模型对象里保存的原始参数引用根本没被更新！</li>
<li><strong>错误写法 B：<code>w.data = w - lr * w.grad</code></strong>。虽然更新了 <code>w.cached_data</code>，但右侧 <code>w - lr * w.grad</code> 仍在构建临时计算图（且可能保留对 <code>w.grad</code> 图的引用，多消耗额外图节点与计算）。</li>
<li><strong>标准写法：<code>w.data = w.data - lr * w.grad.data</code></strong>。右侧所有操作数均为 <code>requires_grad=False</code> 的脱离叶节点，在 Eager 模式下 <code>make_from_op</code> 自动走 <code>detach()</code> 剪枝通道，<strong>零建图开销、零跨步引用滞留</strong>，同时完美保留 <code>w</code> 的对象身份与 <code>requires_grad=True</code> 属性（在 PyTorch 中对应 <code>with torch.no_grad(): w -= lr * w.grad</code>）。</li>
</ol>
</div>

## 六、深度推导与自测思考题

{% details 思考题 1（HW1 核心实现）：请写出 find_topo_sort、topo_sort_dfs 与 compute_gradient_of_variables 的完整参考实现，并列出 4 个最容易踩中的工程 Bug %}

### 完整参考实现

```python
def find_topo_sort(node_list: List[Value]) -> List[Value]:
    visited = set()
    topo_order = []
    for node in node_list:
        topo_sort_dfs(node, visited, topo_order)
    return topo_order


def topo_sort_dfs(node, visited, topo_order):
    """Post-order DFS along reversed edges (node.inputs)."""
    if node in visited:
        return
    visited.add(node)
    for inp in node.inputs:
        topo_sort_dfs(inp, visited, topo_order)
    topo_order.append(node)


def compute_gradient_of_variables(output_tensor, out_grad):
    node_to_output_grads_list: Dict[Tensor, List[Tensor]] = {}
    node_to_output_grads_list[output_tensor] = [out_grad]

    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    for node in reverse_topo_order:
        # 1. 若某分支未连接到 output_tensor（多根调用等边界情况），直接跳过
        if node not in node_to_output_grads_list:
            continue
        # 2. 聚合所有下游传回的偏伴随梯度（切忌用内置 sum()）
        adjoint = sum_node_list(node_to_output_grads_list[node])
        node.grad = adjoint

        # 3. 叶节点无需继续向 inputs 传播
        if node.is_leaf():
            continue

        # 4. 调用算子的 gradient_as_tuple（统一处理单输入返回 Tensor 与多输入返回 Tuple）
        partial_adjoints = node.op.gradient_as_tuple(adjoint, node)
        for inp, partial_adj in zip(node.inputs, partial_adjoints):
            if inp not in node_to_output_grads_list:
                node_to_output_grads_list[inp] = []
            node_to_output_grads_list[inp].append(partial_adj)
```

### 4 个最常见 HW1 踩坑排雷

1. **忘记先 `visited.add(node)` 再递归，或在 `for` 循环中未共享同一个 `visited` 集合**：若每个根节点各自新建 `visited`，公共祖先会被重复压入 `topo_order`，导致后续 `reverse_topo_order` 重复传播梯度，梯度值翻倍！
2. **用 `node.op.gradient(...)` 代替 `node.op.gradient_as_tuple(...)`**：一元算子（如 `Exp`、`AddScalar`、`Negate`）的 `gradient` 直接返回单个 `Tensor` 而非 1-tuple，直接 `zip(node.inputs, ...)` 会触发 `TypeError: 'Tensor' object is not iterable`。
3. **忘记判断 `if node.is_leaf(): continue`**：叶节点的 `node.op` 是 `None`，继续访问 `node.op.gradient_as_tuple` 会抛出 `AttributeError: 'NoneType' object has no attribute 'gradient_as_tuple'`。
4. **使用 Python 内置 `sum(node_to_output_grads_list[node])`**：引入多余 `AddScalar(0)` 节点，在需要严格校验计算图结构或 `TENSOR_COUNTER` 的单元测试中会直接失败。

{% enddetails %}

{% details 思考题 2（高阶自动微分）：为什么 Op.gradient 必须用 Tensor 运算构造新节点？请手动追踪讲义计算图的二阶反向传播并求 d²v₄/dv₁² %}

### 设计动机：高阶微分（Double Backpropagation）

在许多现代 ML 算法中——例如 WGAN-GP 的梯度惩罚项 $\|\nabla_x D(x)\|_2^2$、物理信息神经网络（PINN）中的偏微分方程残差 $\frac{\partial^2 u}{\partial x^2}$、以及 MAML 元学习——损失函数本身显式包含**一阶导数**，需要对一阶导数再求一次导数。

如果 `Op.gradient` 直接在 `array_api`（`np.ndarray`）层面硬算数值并返回脱离图的常量，那么一阶梯度 `v1.grad` 将成为没有 `op` 和 `inputs` 的孤立叶节点，**无法继续追踪它与前向输入 `v1` 之间的函数依赖关系**。

### 逐步追踪二阶求导（以讲义 $v_4 = e^{v_1}(e^{v_1} + 1)$ 为例）

在第一次 `v4.backward()` 结束后，因为每个算子的 `gradient` 都用 `Tensor` 算子构图，实际上已经动态拼接出了如下伴随子图（以符号表示）：
- $\bar{v}_4 = \mathbf{1}$
- $\bar{v}_{2 \to 4} = \bar{v}_4 \cdot v_3$（`EWiseMul`，其 `inputs = [v4_bar, v3]`）
- $\bar{v}_3 = \bar{v}_4 \cdot v_2$（`EWiseMul`，其 `inputs = [v4_bar, v2]`）
- $\bar{v}_{2 \to 3} = \bar{v}_3$
- $\bar{v}_2 = \bar{v}_{2 \to 4} + \bar{v}_{2 \to 3} = \bar{v}_4 \cdot v_3 + \bar{v}_4 \cdot v_2$
- $\bar{v}_1 = \text{v1.grad} = \bar{v}_2 \cdot v_2 = \big(\bar{v}_4 (v_2 + 1) + \bar{v}_4 v_2\big) \cdot v_2$

注意观察：`v1.grad` 通过 `v2` 和 `v3` **仍然完整地连接回原始叶节点 `v1`**！因此我们可以直接执行：
```python
grad1 = v1.grad          # Tensor([3.0])，且 grad1.op = EWiseMul()
grad1.backward()         # 对一阶导数计算图再次执行反向传播！
```
按链式法则求导（代入 $v_1 = 0, v_2 = 1, v_3 = 2, \bar{v}_4 = 1$）：
$$\frac{d(\text{grad}_1)}{d v_2} = \frac{d}{dv_2}\Big[(2 v_2 + 1) v_2\Big] = 4 v_2 + 1 = 5$$
$$\frac{d^2 v_4}{d v_1^2} = \frac{d(\text{grad}_1)}{d v_2} \cdot \frac{d v_2}{d v_1} = (4 v_2 + 1) \cdot e^{v_1}\Big|_{v_1=0} = 5 \times 1 = 5$$

验证解析二阶导：$f'(v_1) = 2 e^{2v_1} + e^{v_1} \implies f''(v_1) = 4 e^{2v_1} + e^{v_1}$，在 $v_1=0$ 处 $f''(0) = 4 + 1 = 5$。完全吻合！

{% enddetails %}

{% details 思考题 3（显存审计与 TENSOR_COUNTER）：量化对比 T 步训练循环中忘记 detach() 与错误参数更新的显存泄漏量 %}

### 场景设定

假设一个模型单步前向计算会产生 $M = 100$ 个中间激活张量，平均每个张量占 $4\text{ MB}$（总单步激活约 $400\text{ MB}$），模型权重参数 $W$ 占 $50\text{ MB}$。训练循环执行 $T = 1000$ 步。

### 情况 1：日志累加忘记 `.detach()`（`total_loss = total_loss + loss`）

- 第 $t$ 步生成的 `loss_t` 通过 `.inputs` 强引用本步全部 $M=100$ 个中间激活节点（$400\text{ MB}$）。
- `total_loss` 的累加节点同时持有 `total_loss_{t-1}` 与 `loss_t`，因此第 $1, 2, \dots, T$ 步的前向计算图全部被 `total_loss` 根引用锁死，无法被 Python 引用计数回收。
- 经过 $T = 1000$ 步后：
  - 滞留 `Tensor` 数量（反映在 `TENSOR_COUNTER` 上）：$\approx T \cdot (M + 2) \approx 102{,}000$ 个活跃对象。
  - 滞留激活显存：$1000 \times 400\text{ MB} = \mathbf{400\text{ GB}}$（单张 80 GB A100/H100 在第 200 步之前即触发 OOM）。
- **修复**：改为 `total_loss += loss.numpy()` 或 `total_loss = (total_loss + loss).detach()`，每步结束后旧图引用计数归零，常驻激活显存恒定为 $400\text{ MB}$（$O(1)$ 随步数不增长）。

### 情况 2：优化器更新写成 `w = w - lr * w.grad` 而非 `w.data = w.data - lr * w.grad.data`

- 不仅 `w_t` 会记住 `w_{t-1}`，更致命的是它同时持有了 `w_{t-1}.grad`——而由于 `Op.gradient` 是有图运算，`w_{t-1}.grad` 又连接着第 $t-1$ 步的整张反向图和前向激活图！
- 因此 `w` 会把历史上全部 $T$ 步的前向图 **与** 反向图串成一条超级 DAG，单步显存开销接近前向+反向的双倍（约 $800\text{ MB/step}$），$T$ 步累计滞留达 $\mathbf{800\text{ GB}}$；同时 `w` 的对象引用被替换，指向旧 `w` 的 `nn.Module` 参数列表甚至永远得不到更新。

### 零泄漏标准训练步范式

```python
for x_batch, y_batch in dataloader:
    # 1. 前向建图并求损失
    logits = model(x_batch)
    loss = loss_fn(logits, y_batch)

    # 2. 反向传播计算每个参数的 .grad
    loss.backward()

    # 3. 使用 .data 原地无图更新参数
    for param in model.parameters():
        param.data = param.data - lr * param.grad.data

    # 4. 标量统计务必 detach / numpy，绝不持有计算图引用
    epoch_loss += float(loss.numpy())
```

{% enddetails %}
