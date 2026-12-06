本讲为 CMU 10-414/714《Deep Learning Systems: Algorithms and Implementation》（2026 年秋季学期，9 月 15 日，主讲人：Tianqi Chen，联合授课：Tim Dettmers）第 7 讲的完整中文讲义。本讲围绕**神经网络库抽象（Neural Network Library Abstractions）**展开，分为两大核心部分：第一部分回顾深度学习框架**编程抽象**的演进脉络；第二部分系统拆解现代深度学习库的**高层模块化组件**，并最终回到双层抽象解耦的系统架构视角。

---

## 一、编程抽象（Programming Abstractions）

### 1.1 为什么研究编程抽象？

深度学习框架的**编程抽象（Programming Abstraction）**定义了开发者实现（implement）、扩展（extend）与执行（execute）模型计算的通用方式。

很多设计决策在事后看来似乎理所当然，但回顾并理解其背后的思考过程具有重要的工程价值：
- 理解现有主流框架的抽象**为何如此设计**；
- 汲取架构演进的经验教训，为未来**设计新的抽象**奠定基础。

### 1.2 案例研究与演进时间线

在深度学习系统的发展历程中，先后涌现了众多框架（除重点剖析的三个代表外，还有 Theano、Torch7、MXNet、Caffe2、Chainer、JAX 等，本讲因篇幅所限不逐一展开）。本讲选取三个具有里程碑意义的典型范式作为案例研究：

- **2014 年**：Caffe 1.0（前向/反向层接口范式）
- **2015 年**：TensorFlow 1.0（计算图与声明式编程范式）
- **2016 年**：PyTorch（命令式自动微分范式）

![Lecture 7 Slide 5：深度学习框架案例研究时间线——Caffe 1.0（2014）、TensorFlow 1.0（2015）与 PyTorch（2016），以及同期发展的 Theano、Torch7、MXNet、Caffe2、Chainer、JAX 等框架](/assets/images/lec07_s05.png)

---

### 1.3 范式一：前向与反向层接口（Caffe 1.0）

- **代表框架**：Caffe 1.0
- **早期先驱**：`cuda-convnet`（用于训练 AlexNet 的经典框架）

考虑一个包含如下运算链的计算示例：
$$v_2 = \exp(v_1), \qquad v_3 = v_2 + 1, \qquad v_4 = v_2 \times v_3$$

在 Caffe 1.0 的抽象中，核心接口是 `Layer` 类，开发者需要为每一类层显式定义**前向计算（`forward`）**与**反向梯度传播（`backward`）**两个操作：

```python
class Layer:
    def forward(bottom, top):
        pass

    def backward(top,
                 propagate_down,
                 bottom):
        pass
```

其中：
- `bottom` 表示该层的输入张量（Blob），`top` 表示该层的输出张量；
- `propagate_down` 指示是否需要将梯度继续向下传播到对应的输入 `bottom`；
- 每个层必须同时手写前向逻辑和对应的反向梯度求导逻辑。

---

### 1.4 范式二：计算图与声明式编程（TensorFlow 1.0）

- **代表框架**：TensorFlow 1.0
- **早期先驱**：Theano

同样实现上述计算图（$v_2 = \exp(v_1)$，$v_3 = v_2 + 1$，$v_4 = v_2 \times v_3$），声明式编程（Declarative Programming）将**图的构建**与**图的执行**严格分离：

```python
import tensorflow as tf

v1 = tf.Variable()
v2 = tf.exp(v1)
v3 = v2 + 1
v4 = v2 * v3

sess = tf.Session()
value4 = sess.run(v4, feed_dict={v1: numpy.array([1])})
```

核心工作流程为两阶段：
1. **声明阶段**：首先使用符号变量与算子声明完整的计算图（此时并不执行真实数值计算）；
2. **执行阶段**：创建会话（`tf.Session`），通过 `feed_dict` 喂入具体输入数值并触发图执行（同时框架可基于完整计算图自动构造反向求导子图）。

---

### 1.5 范式三：命令式自动微分（PyTorch / Needle）

- **代表框架**：PyTorch（以及本课程构建的 `needle` 框架）
- **早期先驱**：Chainer

同样以 $v_1 \to v_2 \to v_3 \to v_4$ 为基础，并引入依赖中间张量数值的动态条件分支：

```python
import needle as ndl

v1 = ndl.Tensor([1])
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3

if v4.numpy() > 0.5:
    v5 = v4 * 2
else:
    v5 = v4

v5.backward()
```

命令式自动微分（Imperative Automatic Differentiation）的核心特性：
- **边构图边执行**：在构建计算图节点的同时立即执行数值计算；
- **原生融合宿主语言控制流**：允许轻松混合 Python 原生控制流（如 `if`/`else`、循环）与计算图构建，随后直接调用 `v5.backward()` 沿本次动态执行生成的计算图反向求导。

---

### 1.6 课堂讨论：三种编程抽象的权衡

**讨论问题**：上述三种编程抽象（层接口、声明式计算图、命令式自动微分）各自的优点和缺点是什么？

从系统工程角度概括：
- **前向/反向层接口（Caffe 1.0）**：结构直观，早期针对特定粗粒度层易于手写极致优化的底层内核；但每新增一个层都必须手动推导并实现反向传播，难以灵活组合细粒度算子。
- **声明式计算图（TensorFlow 1.0）**：在执行前即可获得全局静态图，便于执行图级优化（算子融合、常量折叠、内存静态复用）与跨语言/跨端部署；但难以自然表达动态控制流，且图构建与运行时分离导致调试困难。
- **命令式自动微分（PyTorch / Needle）**：与 Python 原生控制流无缝结合，所见即所得、极易调试和科研迭代；但在纯即时执行（Eager）模式下难以提前洞察全局图结构，图级全局优化与部署需要借助额外的追踪/编译机制。

---

## 二、高层模块化库组件（High-Level Modular Library Components）

### 2.1 机器学习三要素到代码组件的映射

回顾机器学习的三大基本要素：
1. **假设类（The hypothesis class）**：将输入 $x$ 映射为预测输出 $h_\theta(x)$（例如卷积神经网络接收图像 $x$ 并输出类别打分向量 $h_\theta(x)$）；
2. **损失函数（The loss function）**：以 Softmax 交叉熵损失为例，
   $$\ell(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^{k} \exp\big(h_j(x)\big)$$
3. **优化方法（An optimization method）**：以小批量随机梯度下降为例，
   $$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

![Lecture 7 Slide 11：机器学习的三大基本要素——假设类 $h_\theta(x)$、交叉熵损失函数 $\ell(h_\theta(x), y)$ 与小批量梯度下降优化方法](/assets/images/lec07_s11.png)

**核心问题**：这三个数学要素应当如何转化为代码中的模块化组件？

---

### 2.2 深度学习天然的模块化特性

现代深度神经网络呈现出清晰的多级层次化组合结构：
- **顶层网络（Multi-layer Residual Net）**：输入 $x$ 依次经过多个 `Residual Block`、最后的 `Linear` 层与 `Softmax CrossEntropy` 损失模块；
- **中层子模块（Residual Block）**：输入 $h_1$ 经过 `Linear -> ReLU -> Linear`，并与来自 $h_1$ 的恒等跳跃连接（Skip Connection）相加得到输出 $h_2$；
- **基础算子模块（Primitive Modules）**：
  - `Linear` 模块：包含输入 $h_1$ 与可训练权重参数 $w_1$，先对 $w_1$ 执行 `transpose` 得到 $h_2$，再将 $h_1$ 与 $h_2$ 执行 `matmul` 得到输出 $h_3$；
  - `ReLU` 模块：对输入 $h_1$ 与常量 $0$ 执行逐元素 `max` 运算得到输出 $h_2$。

![Lecture 7 Slide 12：深度学习的层次化模块化分解——从多层残差网络，展开至 Residual Block，再到 Linear（含权重 $w_1$、transpose 与 matmul）与 ReLU（max 运算）的底层计算图](/assets/images/lec07_s12.png)

本讲以**残差连接（Residual Connections）**为例，展示了深度学习领域被引用最广泛的经典文献：
- **ResNet（2015）**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *Deep Residual Learning for Image Recognition*（arXiv:1512.03385v1）。论文揭示了随着网络加深（如 CIFAR-10 上 56 层普通网络相较 20 层网络训练误差与测试误差均更高）出现的退化问题，并提出残差学习框架。
- **ResNetV2（2016）**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *Identity Mappings in Deep Residual Networks*（arXiv:1603.05027v3）。论文进一步分析残差单元的前向与反向信号传播公式，提出以恒等映射作为跳跃连接的改进残差块（成功训练 1001 层网络）。

![Lecture 7 Slide 13：残差连接的两篇奠基性论文——左侧为 ResNet 原论文（2015，含 20 层与 56 层普通网络退化对比图），右侧为 ResNetV2 论文《Identity Mappings in Deep Residual Networks》（2016）](/assets/images/lec07_s13.png)

---

### 2.3 `nn.Module`：将组件组合在一起

`nn.Module` 是用于组合神经网络各层次组件的核心抽象，其外部接口契约是**张量输入、张量输出（Tensor in, tensor out）**。

设计 `nn.Module` 时需要考虑三个关键问题：
1. **前向计算**：对于给定的输入张量，如何计算输出张量（例如 `Linear` 执行矩阵乘法，`ResidualBlock` 组合内部多个子模块并执行残差相加）；
2. **参数收集**：如何递归获取模块及其所有子模块中的**可训练参数列表（trainable parameters）**；
3. **参数初始化**：如何管理与触发模块内部参数的初始化方式。

---

### 2.4 损失函数作为特殊模块

损失函数同样可以抽象为一种特殊的 `nn.Module`，其接口契约是**张量输入、标量输出（Tensor in, scalar out）**。

以 `Softmax CrossEntropy` 为例，它接收模型预测输出 $h(x)$ 与真实标签 $y$，输出单个标量损失值 $\ell$：
$$\ell(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^{k} \exp\big(h_j(x)\big)$$

**需要思考的设计问题**：
- 如何将多个目标函数（多任务损失、辅助损失等）组合在一起？
- 训练完成后进入**推理阶段（inference time）**时会发生什么？（推理阶段往往不再需要计算交叉熵损失模块，只需执行模型前向输出 $h_\theta(x)$，有时也需将模型切换至评估模式。）

---

### 2.5 优化器（Optimizer）

**优化器（Optimizer）**负责驱动模型参数的迭代更新，其核心职责包括：
1. 从模型中接收一组待优化的参数（权重列表 $w_1, w_2, w_3, w_4, \dots$），依据对应的梯度 $g_i$ 执行单步参数更新；
2. 维护跨迭代步的**辅助状态（auxiliary states）**，例如动量缓冲区（momentum）和二阶矩估计。

以下是三类典型优化器的更新规则（其中 $\alpha$ 为学习率，$g_i$ 为参数 $w_i$ 的当前梯度）：

- **SGD（随机梯度下降）**：
  $$w_i \leftarrow w_i - \alpha g_i$$

- **SGD with Momentum（带动量的随机梯度下降）**：
  $$u_i \leftarrow \beta u_i + (1 - \beta) g_i$$
  $$w_i \leftarrow w_i - \alpha u_i$$

- **Adam（自适应矩估计）**：
  $$u_i \leftarrow \beta_1 u_i + (1 - \beta_1) g_i$$
  $$v_i \leftarrow \beta_2 v_i + (1 - \beta_2) g_i^2$$
  $$w_i \leftarrow w_i - \frac{\alpha u_i}{v_i^{1/2} + \epsilon}$$

---

### 2.6 正则化与优化器

在深度学习库中，将**正则化（Regularization）**引入训练流程主要有两种实现途径：
1. **作为损失函数的一部分实现**：在目标函数中显式加上正则项（如 $\frac{\lambda}{2}\sum_i \|w_i\|_2^2$），再经由自动微分求导进入梯度；
2. **直接集成到优化器更新规则中**：在优化器执行 `step()` 时直接对权重施加衰减项。

以带权重衰减（Weight Decay / $\ell_2$ 正则化）的 SGD 为例，其参数更新公式为：
$$w_i \leftarrow (1 - \alpha \lambda) w_i - \alpha g_i$$

---

### 2.7 参数初始化（Initialization）

参数初始化策略取决于**所涉及的具体模块**以及**参数的角色类型**。绝大多数神经网络库都会提供一组通用的初始化例程（initialization routines）：
- **权重（weights）**：例如均匀分布（uniform）等随机初始化，其数值量级取决于层的输入维度与输出维度（fan-in / fan-out）；
- **偏置（bias）**：通常初始化为零（zero）；
- **方差滑动统计量（running sum / estimate of variance）**：通常初始化为一（one，例如归一化层中的 `running_var`）。

在工程组织上，**参数初始化可以直接折叠进 `nn.Module` 的构造阶段（`__init__`）中完成**。

---

### 2.8 数据加载与预处理（Data Loader and Preprocessing）

深度学习的数据输入同样构成一条清晰的**数据加载与增强流水线（Data loading and augmentation pipeline）**：
$$\text{Dataset} \longrightarrow \text{Random Rotate} \longrightarrow \text{Random Resize and Crop} \longrightarrow \text{Model}$$

核心要点：
- 训练前通常会对数据集进行**随机打乱（shuffle）**与**随机变换（transform / data augmentation）**；
- 在深度学习实践中，**数据增强（Data Augmentation）**往往对模型预测精度的提升贡献了相当大的比例；
- 与神经网络层类似，**数据加载与数据增强同样天然具有可组合性（compositional in nature）**，可以通过串联多个独立的变换算子来灵活构建复杂预处理管线。

---

### 2.9 深度学习模块化架构全景与讨论

综合上述所有组件，一个完整的深度学习训练系统由相互解耦、接口清晰的模块化组件协作而成：

```text
  [ Initialization ]
          |
          v
[ Data loader & preprocessing ] --(data)--> [ nn.Module: 组合模型 ] --(hypothesis)--> [ nn.Module: 损失函数 ] --(loss)
                                                    ^    |
                                                    |    | Parameters & Gradients
                                                    |    v
                                                [ Optimizer ]
```

- **数据加载与预处理**产出批次数据（`data`），送入由 `nn.Module` 组合构建的**模型**；
- **初始化例程**在构造期为模型参数赋初值；
- 模型输出预测假设（`hypothesis`），传入由 `nn.Module` 构建的**损失函数**，得到标量损失（`loss`）并触发反向传播；
- 模型将**参数与梯度（Parameters and gradients）**暴露给**优化器（Optimizer）**，由优化器更新权重。

**课堂讨论（Slide 21）**：除了上述组件外，深度学习系统中还有哪些可能的模块化组件示例？
（例如：学习率调度器 `LRScheduler`、评估指标 `Metric`、分布式通信封装 `DistributedDataParallel`、混合精度缩放器 `GradScaler`、模型序列化与检查点管理器 `Checkpoint` / `state_dict` 等。）

---

## 三、重新审视编程抽象：双层解耦设计

在理解了高层模块化库组件之后，我们可以重新审视本讲开篇提出的编程抽象问题，看清为何现代框架最终收敛于双层抽象架构。

### 3.1 回顾 Caffe 1.0 的耦合设计

```python
class Layer:
    def forward(bottom, top):
        pass

    def backward(top,
                 propagate_down,
                 bottom):
        pass
```

在 Caffe 1.0 的设计中，`Layer` 将**梯度计算（反向传播实现）**与**模块组合（高层网络结构构建）**强耦合在同一个抽象层级里。每当用户想要定义一个新的复合模块（哪怕只是几个基本运算的简单组合），都必须同时操心其反向梯度逻辑。

### 3.2 PyTorch 与 Needle 的双层抽象解耦

```python
import needle as ndl

v1 = ndl.Tensor([0])
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

PyTorch 与 `needle` 将深度学习框架明确拆分为**两个正交的抽象层级（Two levels of abstractions）**：
1. **底层——张量上的计算图抽象（Computational graph abstraction on `Tensor`s）**：在细粒度张量算子层面自动记录依赖关系，**统一负责自动微分（AD）**；
2. **高层——模块化组合抽象（High-level `nn.Module` abstraction）**：基于底层可微张量，专注于**参数管理、初始化与层级结构组合**，开发者在编写新的 `nn.Module` 时无需再手动编写 `backward()`。

---

## 本讲小结

1. **编程抽象**：对比了 Caffe 1.0（显式前向/反向层接口）、TensorFlow 1.0（声明式静态计算图）与 PyTorch / Needle（命令式动态自动微分）三种范式的设计动机与权衡。
2. **高层模块化库组件**：将机器学习三要素（假设类、损失函数、优化方法）连同参数初始化与数据增强管线，系统拆解为 `nn.Module`、Loss Module、`Optimizer`、`Initialization` 与 `DataLoader`/`Transform` 等正交可组合组件。
3. **双层抽象原则**：现代深度学习框架成功的关键在于将**底层自动微分（Tensor DAG）**与**高层模块组合（`nn.Module`）**解耦，兼顾了极高的开发表达力与清晰的底层执行边界。
