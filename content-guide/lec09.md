本讲是 **CMU 10-414 / 10-714** 从“底层自动微分引擎（HW1）”跃迁至“高层神经网络库（HW2）”的关键工程桥梁。如果说第 4–5 讲搭建了微分计算图的“发动机”，第 6–8 讲确立了初始化、优化器与归一化的数学规范，那么第 9 讲（Live Coding）则展示了如何用极简、正交的 Python 抽象（不到百行核心代码）将自动微分、参数管理、数值稳定损失函数、优化器与多输出融合算子装配为完整的 **Needle `nn` 框架**。

## 全局定位：Needle 神经网络库分层架构

在工业级深度学习框架（PyTorch / JAX+Flax / Needle）中，将底层张量计算与高层网络建模严格解耦是避免复杂度失控的核心原则。本讲实现的各个组件在 Needle 技术栈中的精确位置与数据/控制流如下：

```text
+=============================================================================+
|  Layer 4: Training Loop (应用层训练闭环)                                       |
|    opt.reset_grad() -> h = model(x) -> loss = loss_fn(h, y)                 |
|                     -> loss.backward() -> opt.step()                        |
+=============================================================================+
          |                          |                            |
          v                          v                            v
+---------------------+  +-----------------------+  +-------------------------+
| Layer 3A: nn.Module |  | Layer 3B: optim       |  | Layer 3C: init / data   |
| - Parameter(Tensor) |  | - Optimizer           |  | - kaiming_normal/uniform|
| - _unpack_params()  |  | - SGD / Adam          |  | - xavier_normal/uniform |
| - _child_modules()  |  | - w.data = w.data ... |  | - Dataset / DataLoader  |
| - Linear/ReLU/Loss  |  |   (严禁挂载计算图!)     |  |                         |
+---------------------+  +-----------------------+  +-------------------------+
          \                          |                           /
           \                         v                          /
+=============================================================================+
|  Layer 2: Autograd Engine (自动微分引擎: autograd.py & ops/)                  |
|    Value -> { Tensor, TensorTuple }    Op -> { TensorOp, TensorTupleOp }    |
|    反向拓扑排序 (compute_gradient_of_variables) & 融合算子 Tuple 拆包/打包      |
+=============================================================================+
                                     |
                                     v
+=============================================================================+
|  Layer 1: Array Backend (数值存储与算子后端: NumPy -> HW3 C++/CUDA NDArray)    |
+=============================================================================+
```

<div class="callout" markdown="1">
**本讲核心工程主线（4 大系统瓶颈与解法）**
1. **显存泄漏瓶颈**：在优化器更新权重时误用计算图算子导致无界 DAG 链条 $\implies$ 用 `Tensor.data` 分离视图实现 $O(1)$ 内存原地替换。
2. **FP32 数值崩溃瓶颈**：`exp` 在输入超过 $88.72$ 时上溢为 `inf`，而朴素 `log(softmax)` 在极端 logit 下因下溢触发 `log(0) = -inf` $\implies$ 融合 **LogSumExp** 实现无溢出前向与稳定反向梯度。
3. **参数与模式管理瓶颈**：深层嵌套模型包含数百层权重与训练/推理态模块 $\implies$ 基于 Python `__dict__` 反射的递归 `parameters()` 与 `_child_modules()` 树遍历架构。
4. **单输出 DAG 限制**：标准 `Op -> Tensor` 模型无法表达多输出融合算子 $\implies$ 引入 `TensorTuple`、`MakeTensorTuple` 与 `TupleGetItem` 维持单节点 DAG 不变式。
</div>

---

## 深度剖析一：`Tensor.data` 分离机制与优化器图泄漏陷阱

### 1.1 为什么 `w = w + (-lr) * grad` 会引发致命内存泄漏？

在 Needle 中，新创建的 `Tensor` 默认 `requires_grad = True`。当我们在循环中执行：

```python
for i in range(5):
    w = w + (-lr) * grad
```

每一次迭代并没有释放旧的权重节点，而是构建了如下的**有向无环图链条（Unbounded DAG Chain）**：

```text
Step 0: w_0 (cached_data=[1, 2, 3], op=None)
         |
         +--> [EWiseAdd] <--- [MulScalar(-0.1)] <--- grad
                  |
Step 1:          w_1 (cached_data=[0.9, 1.9, 2.9], op=EWiseAdd, inputs=[w_0, ...])
                  |
                  +--> [EWiseAdd] <--- [MulScalar(-0.1)] <--- grad
                           |
Step 5:                   w_5 (w_5.op = EWiseAdd, w_5.inputs[0].op = EWiseAdd, ...)
```

从 Python 垃圾回收（GC）与硬件内存视角审视，这会造成三重灾难：
- **空间复杂度从 $O(P)$ 退化为 $O(T \cdot P)$**：其中 $P$ 是模型参数量，$T$ 是训练总步数。只要当前权重 `w_T` 存活，其 `inputs` 引用链就会把过去 $T$ 步的所有历史权重副本、历史梯度张量以及中间前向激活图全部钉死在显存中无法释放，几十个 Step 内就会 OOM。
- **反向传播语义错误**：若下一个 Step 对 `loss` 调用 `backward()`，反传梯度会沿着 `w_T -> w_{T-1} -> ... -> w_0` 一路穿越整个历史训练轨迹，既耗时又算出跨步耦合的错误梯度。
- **参数对象身份（Object Identity）断裂**：`w = ...` 将局部或属性变量绑定到了一个**全新的 `Tensor` 实例**，优化器 `opt.params` 中原本持有的仍是旧的 `w_0` 引用，导致模型参数与优化器脱节！

### 1.2 `w.data` 的底层实现与现场代码的隐蔽细节

Needle 通过 `Tensor.data` 属性（getter / setter）彻底解决上述问题：
- **读取 `w.data`（getter）**：调用 `self.detach()`，返回一个**新的 `Tensor` 包装壳**，它与 `w` **零拷贝共享同一个底层 `cached_data` 数组**，但 `op = None`、`inputs = []`、`requires_grad = False`。
- **写入 `w.data = new_tensor`（setter）**：保持 `w` 对象自身的引用地址与 `requires_grad = True` 属性不变，仅将其底层 `w.cached_data` 替换为 `new_tensor.realize_cached_data()`。

<div class="callout" markdown="1">
**工程陷阱警告：对比 Lecture 9 现场代码中的两处写法**

仔细观察原 Notebook 中的两处更新语句：
- 第 2 节演示：`w.data = w.data + (-lr) * grad.data`（两侧均使用 `.data`）
- 第 3 节 `SGD.step()`：`w.data = w.data + (-self.lr) * w.grad`（**右侧直接用了 `w.grad` 而非 `w.grad.data`！**）

在 Needle 的高阶自动微分架构（HW1）中，`loss.backward()` 填充的 `w.grad` 本身是一个 **`requires_grad = True` 的 `Tensor`**（为了支持对梯度再次求导，即二阶导数）。如果写成 `(-self.lr) * w.grad`：
1. `MulScalar` 会构造一个带计算图追踪的新 `Tensor`，其 `inputs` 持有完整的反向传播子图引用；
2. 尽管 `w.data = ...` 的 setter 最终会调用 `realize_cached_data()` 剥离底层数组、避免长期挂在 `w` 上，但在 `SGD.step()` / `Adam.step()` 内部（特别是 Adam 维护动量状态 `self.m[w]`、`self.v[w]` 时），如果忘了取 `.data`，**动量字典 `self.m[w]` 就会把整个历史反向图永久保留下来导致 OOM！**
3. **黄金准则**：在所有优化器更新公式中，**一律显式使用 `w.grad.data`（或 `w.grad.detach()`）**，并且注意防止 Python 标量（默认为 `float64`）与 `float32` 张量混合运算时在 NumPy 后端触发意外的 `float64` 类型提升（在 HW2 中常通过 `dtype="float32"` 或保证标量算子保持原 `dtype` 来防御）。
</div>

### 1.3 课堂 10 轮 SGD 收敛轨迹的精确解析验证

在 Notebook 的端到端训练示例中，模型为：
$$
h(x) = (x \cdot s_0 + b_0) + (x \cdot s_1 + b_1)
$$
输入 $x = 2$，目标 $y = 2$，初始参数 $s_0 = s_1 = 1,\; b_0 = b_1 = 0$，损失 $L = (h - y)^2$，学习率 $\eta = 0.01$。记残差 $z_t = h_t - y$：
- 初始时刻 $h_0 = 2(1)+0 + 2(1)+0 = 4$，故 $z_0 = 2$，$L_0 = z_0^2 = 4.0$。
- 各参数梯度：$\frac{\partial L}{\partial s_0} = \frac{\partial L}{\partial s_1} = 2 z_t \cdot x = 4 z_t$；$\frac{\partial L}{\partial b_0} = \frac{\partial L}{\partial b_1} = 2 z_t$。
- 单步 SGD 更新后的预测值变化量：
$$
\Delta h_t = x \Delta s_0 + \Delta b_0 + x \Delta s_1 + \Delta b_1 = -\eta \left(2 \cdot 4 z_t + 2 z_t + 2 \cdot 4 z_t + 2 z_t\right) = -20 \eta z_t
$$
代入 $\eta = 0.01$，得到精确的线性递推关系：
$$
z_{t+1} = (1 - 20 \eta) z_t = 0.8 \, z_t \implies L_{t+1} = z_{t+1}^2 = 0.64 \, L_t
$$
核对 Notebook 实际运行输出：$L_0 = 4.0$，$L_1 = 4 \times 0.64 = 2.56$，$L_2 = 2.56 \times 0.64 = 1.6384$，$\dots$，$L_9 = 4 \times 0.64^9 \approx 0.07205759$，与实验输出的 `0.07205748`（FP32 舍入误差级别）完全吻合！同时可立即看出收敛稳定性边界：当 $1 - 20\eta < -1$ 即 $\eta > 0.1$ 时，SGD 将发生震荡发散。

---

## 深度剖析二：`SoftmaxLoss` 与 `LogSumExp` 的数值稳定性全推导

### 2.1 IEEE 754 FP32 边界与 `exp` 上溢/下溢物理极限

现代深度学习主力训练格式 **IEEE 754 binary32（FP32）** 由 1 位符号位、8 位指数位（偏置 127）和 23 位尾数位构成：

| 指标 | FP32 精确值 | FP16 (IEEE) 对比 | BF16 对比 |
| :--- | :--- | :--- | :--- |
| 最大有限正数 $\text{FLT\_MAX}$ | $(2 - 2^{-23}) \times 2^{127} \approx 3.4028 \times 10^{38}$ | $65504$ | $\approx 3.3895 \times 10^{38}$ |
| 最小正规正数 $\text{FLT\_MIN}$ | $2^{-126} \approx 1.1755 \times 10^{-38}$ | $6.1035 \times 10^{-5}$ | $1.1755 \times 10^{-38}$ |
| 最小次正规正数（Subnormal） | $2^{-149} \approx 1.4013 \times 10^{-45}$ | $5.9605 \times 10^{-8}$ | $9.1835 \times 10^{-41}$ |
| **$\exp(x)$ 上溢阈值 $\ln(\text{MAX})$** | **$88.7228$** | **$11.0899$** | **$88.7228$** |
| **$\exp(x)$ 下溢至 $0$ 阈值** | **$-103.2789$** | **$-16.6355$** | **$-92.1886$** |

因此，当 `softmax_naive` 遇到 `[100, 100, 101]` 时：
- $100 > 88.7228 \implies \exp(100) = +\infty$；
- 分子与分母均为 $+\infty$，执行 $\infty / \infty$ 在 IEEE 754 中触发无效运算异常，返回 `NaN`。

利用平移不变性令 $m = \max_k x_k$，将输入平移为 $\tilde{x}_i = x_i - m \le 0$：
1. **上溢彻底消除**：所有 $\tilde{x}_i \le 0 \implies \exp(\tilde{x}_i) \in [0, 1]$，绝不可能上溢。
2. **分母下溢彻底消除**：至少存在一个最大值索引 $i^*$ 满足 $\tilde{x}_{i^*} = 0 \implies \exp(\tilde{x}_{i^*}) = 1$，因此分母 $\sum_k \exp(\tilde{x}_k) \ge 1.0$，绝不可能出现 $0/0$。
3. **非最大项下溢是无害的**：对于极小的 $\tilde{x}_i < -103.28$，$\exp(\tilde{x}_i)$ 下溢为 `0.0`，对应的真实概率本就小于 $10^{-45}$，在 FP32 精度下精确等价于 `0.0`。

### 2.2 为什么 `log(softmax_stable(x))` 在交叉熵损失中依然会崩溃？

这是初学者在实现 HW2 `SoftmaxLoss` 时**最高频的数值陷阱**。假设某样本在训练初期预测极不准确，真实类别 $y$ 的 logit 为 $z_y = -20$，而某个错误类别的 logit 为 $z_j = 100$（此时 $m = 100$）：
- 如果你分两步计算 `p = softmax_stable(z)` 再计算 `-log(p[y])`：
  1. $z_y - m = -120 < -103.28$；
  2. $\exp(z_y - m)$ 在 FP32 中下溢为精确的 `0.0`，于是 $p_y = 0.0$；
  3. 取对数 $-\log(p_y) = -\log(0.0) = +\infty$！损失直接爆炸，随后的反向传播梯度乘以 $\frac{1}{p_y} = \frac{1}{0}$ 瞬间变成 **`NaN`**，整个网络权重一步崩盘。

### 2.3 融合 `LogSumExp` 与 `SoftmaxLoss` 的前向与反向全推导

将交叉熵损失（Softmax + Negative Log-Likelihood）代数合并，消除对真实类别 $z_y$ 的“先 $\exp$ 后 $\log$”操作：

$$
\ell_{\text{CE}}(z, y) = -\log \frac{\exp(z_y)}{\sum_{k=1}^{K} \exp(z_k)} = \underbrace{\log \sum_{k=1}^{K} \exp(z_k)}_{\operatorname{LogSumExp}(z)} - z_y
$$

对 $\operatorname{LogSumExp}(z)$ 应用最大值平移 $m = \max_k z_k$：

$$
\operatorname{LogSumExp}(z) = \log \left( \exp(m) \sum_{k=1}^{K} \exp(z_k - m) \right) = \log \sum_{k=1}^{K} \exp(z_k - m) + m
$$

因此，数值完全稳定的单样本与批量 `SoftmaxLoss` 公式为（设批大小为 $N$，类别数为 $K$，logits 矩阵 $Z \in \mathbb{R}^{N \times K}$，标签向量 $y \in \{0, \dots, K-1\}^N$）：

$$
\mathcal{L}(Z, y) = \frac{1}{N} \sum_{n=1}^{N} \left[ \operatorname{LogSumExp}(Z_{n,:}) - Z_{n, y_n} \right]
$$

验证上面的极端案例（$z_y = -20,\; m = 100$）：
- $\sum_k \exp(z_k - m) \approx \exp(0) = 1.0 \implies \log(1.0) + m = 100.0$；
- $\ell_{\text{CE}}(z, y) = 100.0 - (-20.0) = 120.0$，完全有限、无上溢、无下溢、无 `NaN`！

#### `LogSumExp` 算子反向传播与 Needle 广播形状对齐

设 $L = \operatorname{LogSumExp}(Z)$ 沿指定轴 `axes` 归约。逐元素求偏导：

$$
\frac{\partial \operatorname{LogSumExp}(Z)}{\partial Z_i} = \frac{1}{\sum_k \exp(Z_k)} \cdot \exp(Z_i) = \frac{\exp(Z_i - m)}{\sum_k \exp(Z_k - m)} = \operatorname{softmax}(Z)_i
$$

结合上游伴随梯度 $\bar{L} = \text{out\_grad}$（形状为归约后的张量，例如当 `Z.shape = (N, K)`、`axes = (1,)` 时，`out_grad.shape = (N,)`），由链式法则：

$$
\bar{Z} = \operatorname{broadcast\_to}\!\left(\operatorname{reshape}(\bar{L},\; S_{\text{keepdim}}),\; Z.\text{shape}\right) \odot \frac{\exp(Z - m)}{\operatorname{broadcast\_to}\!\left(\operatorname{reshape}(\sum \exp(Z - m),\; S_{\text{keepdim}}),\; Z.\text{shape}\right)}
$$

> **Needle 工程实现细节**：
> 1. 在 `LogSumExp.compute(Z)` 中，`max_z` 必须使用 `keepdims=True` 参与 `Z - max_z` 广播，而最终外层加上的是与输出同形状的 `max_z_reduced`（`keepdims=False`）。
> 2. 在 `LogSumExp.gradient(out_grad, node)` 中，因为 Needle 的 `summation` 不保留被归约维度（即无 `keepdims` 参数），必须构造目标形状 `shape = [1 if i in axes else Z.shape[i] for i in range(len(Z.shape))]`，先 `reshape` 再 `broadcast_to(Z.shape)`，否则自动微分反向传播会因维度不匹配直接报错！
> 3. `SoftmaxLoss.forward(logits, y)` 的梯度在组合上述 `LogSumExp` 与 `one_hot` 点乘后由 Autograd 自动推导出经典形式：
>    $$\frac{\partial \mathcal{L}}{\partial Z_{n, k}} = \frac{1}{N} \left( \operatorname{softmax}(Z_{n,:})_k - \mathbb{I}[k = y_n] \right)$$

```python
# HW2 SoftmaxLoss 标准实现模式（全部经由 Needle 可微算子组合）
class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        batch_size, num_classes = logits.shape
        y_one_hot = init.one_hot(num_classes, y, device=logits.device, dtype=logits.dtype)
        # z_y = sum_k logits_{n,k} * one_hot(y_n)_k，再对 batch 求和
        z_y = ops.summation(logits * y_one_hot, axes=(1,))
        lse = ops.logsumexp(logits, axes=(1,))
        return ops.summation(lse - z_y) / batch_size
```

---

## 深度剖析三：递归 `parameters()` 发现机制与 Needle `nn.Module` 架构模式

### 3.1 Python `__dict__` 反射与递归参数树遍历

当用户构建包含数十层嵌套模块的神经网络时，无需手动维护全局参数表。Needle 借鉴 PyTorch 的核心元编程技巧：**以 `Parameter` 作为 `Tensor` 的空标记子类（Marker Subclass）**，通过遍历对象属性字典 `self.__dict__` 自动发现整棵模块树中的所有可训练参数。

追踪本讲 `MultiPathScaleAdd` 的递归调用树：

```text
mpath.parameters()
  └─ _get_params(mpath.__dict__)
       │  {'path0': ScaleAdd(...), 'path1': ScaleAdd(...)}
       ├─ key='path0': isinstance(v, Module) -> path0.parameters()
       │    └─ _get_params(path0.__dict__)
       │         │  {'s': Parameter([1.]), 'b': Parameter([0.])}
       │         ├─ key='s': isinstance(v, Parameter) -> [Parameter([1.])]
       │         └─ key='b': isinstance(v, Parameter) -> [Parameter([0.])]
       └─ key='path1': isinstance(v, Module) -> path1.parameters()
            └─ _get_params(path1.__dict__)
                 │  {'s': Parameter([1.]), 'b': Parameter([0.])}
                 ├─ key='s': isinstance(v, Parameter) -> [Parameter([1.])]
                 └─ key='b': isinstance(v, Parameter) -> [Parameter([0.])]

返回扁平列表: [path0.s, path0.b, path1.s, path1.b]
```

### 3.2 现场简化版 `_get_params` vs HW2 生产版 `_unpack_params` 与 `_child_modules`

对比 Lecture 9 课堂演示与 HW2 正式代码库（`needle/nn/nn_basic.py`），可以看到三个关键的系统演进：

| 维度 | Lecture 9 课堂简化版 | HW2 生产版 (`nn_basic.py`) | 解决的核心架构问题 |
| :--- | :--- | :--- | :--- |
| **容器支持** | 仅支持 `Parameter`、`dict`、`Module` | 新增 `(list, tuple)` 递归解包 | 支撑 `Sequential(*modules)`（其 `self.modules` 是 **`tuple`**！）以及用户自定义层列表 `self.layers = [...]` |
| **状态切换** | 无 `training` 标志 | `self.training = True` + `_child_modules()` + `train()`/`eval()` | `BatchNorm` 与 `Dropout` 在训练与推理时计算图截然不同，需要一键递归切换整棵子模块树 |
| **子类构造约定** | 未显式调用 `super().__init__()` | 子类必须调用 `super().__init__()` | 确保每个模块实例都正确初始化 `self.training = True` |

生产版的核心递归框架如下：

```python
def _unpack_params(value: object) -> list[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []

def _child_modules(value: object) -> list["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []
```

### 3.3 `nn.Module` 工程设计的四大核心模式

1. **可训练参数（`Parameter`）与不可训练缓冲区（Plain `Tensor`）的严格区分**：
   - 在 `BatchNorm1d` 中，`weight`（$\gamma$）与 `bias`（$\beta$）必须包装为 `Parameter(...)`，这样它们会被 `parameters()` 收集并交由 `Optimizer` 按梯度更新；
   - 而 `running_mean` 与 `running_var` 必须是**普通的 `Tensor`（而非 `Parameter`）**！因为 `_unpack_params` 只匹配 `isinstance(value, Parameter)`，所以普通 `Tensor` 不会被优化器错误地做梯度下降，而是仅在 `forward()` 的训练分支中通过指数滑动平均（EMA）使用 `.data` 原地更新。
2. **统一可调用约定（`__call__` 分派至 `forward`）**：
   - 用户代码始终调用 `model(x)` 而非 `model.forward(x)`。这种模板方法模式（Template Method Pattern）为框架预留了统一的钩子（Hooks）挂载点——例如 PyTorch 的 `register_forward_pre_hook` / `register_forward_hook`、AMP 自动混合精度上下文、性能 Profiler 埋点均注入在 `__call__` 中。
3. **损失函数作为 `Module`（Loss-as-Module）**：
   - 将 `L2Loss`、`SoftmaxLoss` 同样设计为 `Module` 的子类，使“网络层”与“目标函数”共享统一的接口契约；对于包含可学习参数的复杂损失（如度量学习中的 ArcFace / CenterLoss），也能无缝通过 `loss_fn.parameters()` 纳入同一个优化器。
4. **参数初始化的方差保持定律（Kaiming vs Xavier 完整推导）**：
   考虑无偏置线性层 $y_i^{(l)} = \sum_{j=1}^{n_{\text{in}}} x_j^{(l-1)} W_{i,j}$，其中权重各元素 $W_{i,j}$ 独立同分布，满足 $\mathbb{E}[W_{i,j}] = 0$、$\operatorname{Var}[W_{i,j}] = \sigma^2$，且与输入 $x^{(l-1)}$ 相互独立。利用独立随机变量乘积的方差恒等式：
   $$\operatorname{Var}[x_j W_{i,j}] = \mathbb{E}[x_j^2]\mathbb{E}[W_{i,j}^2] - (\mathbb{E}[x_j]\mathbb{E}[W_{i,j}])^2 = \mathbb{E}[x_j^2]\operatorname{Var}[W_{i,j}]$$
   （**关键细节**：这里绝不能误写为 $\operatorname{Var}[x_j]\operatorname{Var}[W_{i,j}]$，因为经过 ReLU 后的 $x_j = \max(y_j^{(l-1)}, 0) \ge 0$ 均值**不为零**！必须保留二阶原点矩 $\mathbb{E}[x_j^2]$。）
   对 $n_{\text{in}}$ 个相互独立的加项求和：
   $$\operatorname{Var}[y_i^{(l)}] = n_{\text{in}} \cdot \mathbb{E}\!\left[\left(x_0^{(l-1)}\right)^2\right] \cdot \sigma^2$$
   若上一层线性输出 $y_0^{(l-1)}$ 零均值且概率密度关于 0 对称（$p(u) = p(-u)$），则 ReLU 截断负半轴后二阶矩恰好折半：
   $$\mathbb{E}\!\left[\left(\max(y_0^{(l-1)}, 0)\right)^2\right] = \int_0^{+\infty} u^2 p(u)\,\mathrm{d}u = \frac{1}{2} \int_{-\infty}^{+\infty} u^2 p(u)\,\mathrm{d}u = \frac{1}{2}\operatorname{Var}\!\left[y_0^{(l-1)}\right]$$
   令 $\operatorname{Var}[y^{(l)}] = \operatorname{Var}[y^{(l-1)}]$，立得 $\frac{1}{2} n_{\text{in}} \sigma^2 = 1 \implies \sigma = \sqrt{\frac{2}{n_{\text{in}}}}$。对于均匀分布 $\mathcal{U}(-b, b)$，由方差公式 $\operatorname{Var}[\mathcal{U}(-b, b)] = \frac{b^2}{3} = \sigma^2$，即得半宽 $b = \sqrt{3}\sigma = \sqrt{\frac{6}{n_{\text{in}}}}$。

| 初始化方法 | 适用激活函数 | 分布类型 | 关键参数（$\text{fan\_in}=n_{\text{in}},\;\text{fan\_out}=n_{\text{out}}$） | 方差保持目标 |
| :--- | :--- | :--- | :--- | :--- |
| **Xavier Normal** | Linear / Tanh / Sigmoid | $\mathcal{N}(0, \sigma^2)$ | $\sigma = \text{gain} \times \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$ | 前向与反向方差折衷 |
| **Xavier Uniform** | Linear / Tanh / Sigmoid | $\mathcal{U}(-a, a)$ | $a = \text{gain} \times \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$ | 前向与反向方差折衷 |
| **Kaiming Normal** | ReLU | $\mathcal{N}(0, \sigma^2)$ | $\sigma = \sqrt{\frac{2}{n_{\text{in}}}}$（`fan_in` 模式） | 前向 ReLU 激活方差恒定 |
| **Kaiming Uniform** | ReLU | $\mathcal{U}(-b, b)$ | $b = \sqrt{\frac{6}{n_{\text{in}}}}$（`fan_in` 模式） | 前向 ReLU 激活方差恒定 |

---

## 深度剖析四：多输出融合算子与 `TensorTuple` 自动微分架构

### 4.1 为什么多输出融合算子需要引入 `TensorTuple`？

在硬件系统优化中，**算子融合（Operator Fusion）** 往往会在单次内核扫描（Single-Pass Kernel）中同时产出多个结果，以节省 HBM 访存带宽：
- `split` / `chunk`：将单个大张量沿某维切分为 $k$ 个子张量（如 Transformer 将融合 QKV 投影输出切分为 $Q, K, V$ 三个张量）；
- `fused_add_scalars(x, c0, c1)`：一次读取 `x` 同时输出 `(x + c0, x + c1)`；
- 融合归一化 / RNN 单元：单次内核同时返回 `(output, mean, rstd)` 或 `(h_t, c_t)`。

然而，Needle 的自动微分拓扑排序引擎建立在一个简洁的不变式之上：**计算图中的每个算子节点（`Op`）恰好产生唯一一个 `Value` 输出节点**。如果强行允许 `Op` 返回多个独立节点，拓扑排序、`node_to_output_grads_list` 字典与反向图构建将全面复杂化。

Needle 采用了与 TVM / Relay 编译器一脉相承的优雅设计——**将元组提升为计算图中的一等公民 `TensorTuple(Value)`**：

```text
               前向计算图 (Forward DAG)                   反向伴随流 (Backward Adjoints)
              ========================                  ==============================

                    x (Tensor)                             bar_x = bar_v0 + bar_v1
                        |                                             ^
                        v                                             | FusedAddScalars.gradient:
              [FusedAddScalars(1,2)]                                  |   out_grad[0] + out_grad[1]
                        |                                             |
                        v                                    bar_z (TensorTuple)
                 z (TensorTuple)                         = MakeTensorTuple(bar_v0, bar_v1)
                  /           \                                 ^                ^
                 v             v                                |                |
       [TupleGetItem(0)] [TupleGetItem(1)]         TupleGetItem(0).grad    TupleGetItem(1).grad
               |               |                     (bar_v0, zeros)         (zeros, bar_v1)
               v               v                                |                |
          v0 (Tensor)     v1 (Tensor)                        bar_v0           bar_v1
```

### 4.2 `MakeTensorTuple` 与 `TupleGetItem` 的对偶性与常量折叠

剖析 `ops/ops_tuple.py` 中的核心实现，可以发现一对极其工整的数学对偶（Projection vs Injection）：
1. **`TupleGetItem(index)`（投影解包算子）**：
   - **前向**：`compute(a)` 返回 `a[index]`；
   - **常量折叠优化**：若输入 `a` 本身恰好由 `MakeTensorTuple` 构造（`isinstance(a.op, MakeTensorTuple)`），则直接返回原始输入 `a.inputs[index]`，避免无意义的打包再拆包节点！
   - **反向**：将标量/张量梯度 `out_grad` 注入到第 `index` 个槽位，其余槽位填充 `zeros_like`，并用 `MakeTensorTuple` 打包为 `TensorTuple` 传回上游。
2. **`MakeTensorTuple`（打包算子）**：
   - **前向**：`compute(*args)` 返回 `tuple(args)`；
   - **反向**：从上游传来的 `out_grad`（是一个 `TensorTuple`）中依次提取每个槽位 `[out_grad[i] for i in range(len(out_grad))]` 分发给各个输入分支。
3. **多分支伴随累加**：当上游 `z` 同时被 `v0 = z[0]` 和 `v1 = z[1]` 使用时，自动微分引擎对来自两条支路的 `TensorTuple` 梯度执行逐槽相加：
   `MakeTensorTuple(bar_v0, 0) + MakeTensorTuple(0, bar_v1) = MakeTensorTuple(bar_v0, bar_v1)`，
   最终送入 `FusedAddScalars.gradient` 汇合为 `bar_x = out_grad[0] + out_grad[1]`。

通过下面的交互模拟器，你可以直观验证反向模式自动微分中**双分支汇合节点的伴随梯度累加机制**（这与 `FusedAddScalars` 反向传播时 `out_grad[0] + out_grad[1]` 遵循完全相同的图论法则）：

<div data-widget="dlsys-autograd-sim"></div>

---

## 深度推导与工程自测题

{% details 深度推导 1：验证极端 Logit 下 `log(softmax_stable)` 的崩溃与 `LogSumExp` 的反向梯度稳定性 %}
**问题**：假设二分类样本的 logits 为 $z = [120.0,\; 0.0]$（FP32），真实标签为 $y = 1$（即真实类 logit 为 $0.0$）。
1. 分别计算 `softmax_stable(z)`、`-log(softmax_stable(z)[1])` 以及融合 `SoftmaxLoss(z, y) = LogSumExp(z) - z[1]` 在 FP32 下的数值结果。
2. 推导并计算融合 `SoftmaxLoss` 对 $z_0$ 与 $z_1$ 的反向传播梯度，说明反向传播过程中为何不会出现 `NaN` 或 `inf`。

**完整解答**：
1. **前向数值对比**：
   - 最大值 $m = \max(120.0, 0.0) = 120.0$。
   - 平移后 $\tilde{z} = [0.0,\; -120.0]$。
   - 在 FP32 下，$\exp(0.0) = 1.0$；由于 $-120.0 < -103.2789$（FP32 次正规数下溢阈值），$\exp(-120.0)$ 精确下溢为 `0.0`。
   - 因此 `softmax_stable(z)` 输出 `[1.0, 0.0]`。
   - 若直接计算 `-log(softmax_stable(z)[1]) = -log(0.0)`，结果为 **`+inf`**，梯度计算中出现 `1/0.0` 直接污染为 **`NaN`**。
   - 若使用融合公式：`LogSumExp(z) = log(exp(0.0) + exp(-120.0)) + 120.0 = log(1.0 + 0.0) + 120.0 = 120.0`，再减去 $z_1 = 0.0$，得到精确有限损失 $\mathcal{L} = 120.0$！
2. **反向传播梯度分析**：
   - 对 $\mathcal{L} = \operatorname{LogSumExp}(z) - z_1$ 求偏导：
     $$\frac{\partial \mathcal{L}}{\partial z_0} = \operatorname{softmax}(z)_0 - 0 = 1.0 - 0 = 1.0$$
     $$\frac{\partial \mathcal{L}}{\partial z_1} = \operatorname{softmax}(z)_1 - 1 = 0.0 - 1 = -1.0$$
   - 注意到 `LogSumExp` 的梯度直接等于稳定 Softmax 概率（值域严格位于 $[0, 1]$），**完全不存在除以 $p_y$ 的操作**！因此即使预测错得离谱，梯度依然有界（$\nabla_z \mathcal{L} = [1.0, -1.0]$），推动 $z_0$ 下降、$z_1$ 上升，训练过程完全稳定。
{% enddetails %}

{% details 工程自测 2：递归 `parameters()` 的边界陷阱（`Sequential`、权重共享与循环引用） %}
**问题**：观察 Lecture 9 课堂代码中的 `_get_params(value)`：
```python
def _get_params(value):
    if isinstance(value, Parameter):
        return [value]
    if isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _get_params(v)
        return params
    if isinstance(value, Module):
        return value.parameters()
    return []
```
请指出该实现面对以下三种真实深度学习架构时会发生什么问题，并给出修复方案：
1. `nn.Sequential(Linear(10, 20), ReLU(), Linear(20, 5))`（内部以 `self.modules = modules` 保存元组）；
2. 语言模型中的 **Weight Tying**（输入 Embedding 矩阵与输出 LM Head 共享同一个 `Parameter` 对象 `self.emb.weight = self.head.weight`）；
3. 某模块意外保留了指向父模块的引用 `child.parent = self`。

**完整解答**：
1. **`Sequential` 参数全部丢失**：`self.modules` 是 Python `tuple`，原 `_get_params` 没有 `isinstance(value, (list, tuple))` 分支，导致直接落入 `return []`，优化器拿到的参数列表为空，网络完全无法训练！修复方式：增加 `(list, tuple)` 递归分支（即 HW2 `_unpack_params` 的做法）。
2. **Weight Tying 导致单步双倍梯度更新**：若两个子模块指向同一个 `Parameter` 实例 `W`，无去重的列表拼接会返回 `[W, W]`。在 `SGD.step()` 中循环遍历 `self.params` 时，同一份 `W.grad` 会对 `W.data` **连续扣减两次**（等价于学习率翻倍，且在 Adam 中会造成一阶/二阶动量状态错乱与重复步进！）。修复方式：在递归遍历中维护一个 `visited: set[int]`（基于 `id(param)`）进行对象级去重（与 PyTorch `Module.named_parameters(remove_duplicate=True)` 机制一致）。
3. **循环引用触发 `RecursionError`**：如果 `child.parent = self` 形成对象引用环，无状态 DFS 会无限递归直至栈溢出。同样可以通过在递归参数中传递 `seen_modules: set[int]`（记录已访问模块的 `id`）彻底消除循环递归风险。
{% enddetails %}

{% details 深度推导 3：将 Kaiming 初始化推广至 LeakyReLU 激活函数 %}
**问题**：本讲推导了 ReLU 激活函数下的 Kaiming Normal 初始化标准差 $\sigma = \sqrt{\frac{2}{n_{\text{in}}}}$。现将激活函数替换为斜率为 $a \ge 0$ 的 **LeakyReLU**：
$$
\operatorname{LeakyReLU}_a(u) = \begin{cases} u, & u \ge 0 \\ a u, & u < 0 \end{cases}
$$
假设前一层线性输出 $y^{(l-1)}$ 零均值且分布关于 0 对称，请从头推导保持前向方差恒定（$\operatorname{Var}[y^{(l)}] = \operatorname{Var}[y^{(l-1)}]$）的权重标准差 $\sigma$，并检验 $a = 0$ 与 $a = 1$ 两个特例。

**完整解答**：
1. 计算经过 $\operatorname{LeakyReLU}_a$ 后的输入二阶原点矩 $\mathbb{E}[x^2]$：
   $$\mathbb{E}\!\left[\left(\operatorname{LeakyReLU}_a(y)\right)^2\right] = \int_{0}^{+\infty} u^2 p(u)\,\mathrm{d}u + \int_{-\infty}^{0} (a u)^2 p(u)\,\mathrm{d}u$$
2. 利用 $p(u) = p(-u)$（对称性）以及 $\mathbb{E}[y] = 0 \implies \operatorname{Var}[y] = \int_{-\infty}^{+\infty} u^2 p(u)\,\mathrm{d}u$，正负半轴各贡献一半积分：
   $$\int_{0}^{+\infty} u^2 p(u)\,\mathrm{d}u = \int_{-\infty}^{0} u^2 p(u)\,\mathrm{d}u = \frac{1}{2}\operatorname{Var}[y]$$
   代入上式得：
   $$\mathbb{E}[x^2] = \frac{1}{2}\operatorname{Var}\!\left[y^{(l-1)}\right] + \frac{a^2}{2}\operatorname{Var}\!\left[y^{(l-1)}\right] = \frac{1 + a^2}{2}\operatorname{Var}\!\left[y^{(l-1)}\right]$$
3. 代入线性层方差传播方程 $\operatorname{Var}[y^{(l)}] = n_{\text{in}} \cdot \mathbb{E}[x^2] \cdot \sigma^2$：
   $$\operatorname{Var}[y^{(l)}] = n_{\text{in}} \cdot \frac{1 + a^2}{2} \sigma^2 \cdot \operatorname{Var}\!\left[y^{(l-1)}\right]$$
4. 令增益系数等于 $1$，解得广义 Kaiming Normal 标准差（对应 PyTorch `torch.nn.init.kaiming_normal_(w, a=a)` 的精确公式）：
   $$\sigma = \sqrt{\frac{2}{(1 + a^2)\, n_{\text{in}}}}$$
5. **特例校验**：
   - 当 $a = 0$（标准 ReLU）时，$\sigma = \sqrt{\frac{2}{n_{\text{in}}}}$，与本讲公式完全一致；
   - 当 $a = 1$（纯线性恒等映射）时，$\sigma = \sqrt{\frac{1}{n_{\text{in}}}}$，退化为 LeCun / 单向 Xavier 初始化标准差。
{% enddetails %}
