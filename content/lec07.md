本讲为卡内基梅隆大学（CMU）**10-414/714：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现，2026 年秋季学期）**第 7 讲的完整中文讲义，由 **Tianqi Chen（陈天奇）** 主讲（与 **Tim Dettmers** 联合授课）。本讲围绕**神经网络库抽象（Neural Network Library Abstractions）**展开，分为两大核心部分：第一部分回顾深度学习框架**编程抽象**的演进脉络；第二部分系统拆解现代深度学习库的**高层模块化组件**，并最终回到双层抽象解耦的系统架构视角。

---

## 课程导入与内容大纲（Slides 1–3）

### Slide 01 · 课程标题与本讲主题

![Slide 01：10-414/714 深度学习系统第 7 讲封面——神经网络库抽象（Neural Network Library Abstractions）](/assets/slides/lec07/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Neural Network Library Abstractions（神经网络库抽象）
- **学期与主讲人**：2026 年秋季学期（Fall 2026），本讲由 **Tianqi Chen** 主讲（与 **Tim Dettmers** 联合开设），Carnegie Mellon University（卡内基梅隆大学）。

---

### Slide 02 · 本讲大纲总览

![Slide 02：本讲大纲——编程抽象（Programming abstractions）与高层模块化库组件（High level modular library components）](/assets/slides/lec07/slide-02.jpg)

本讲围绕以下两大主题展开：
1. **编程抽象（Programming abstractions）**
2. **高层模块化库组件（High level modular library components）**

---

### Slide 03 · 第一部分导引：编程抽象

![Slide 03：大纲高亮进入第一部分——编程抽象（Programming abstractions）](/assets/slides/lec07/slide-03.jpg)

本页大纲将**编程抽象（Programming abstractions）**高亮标出，标志着课程正式进入第一部分的探讨：从编程接口与执行范式的角度，剖析深度学习框架的核心抽象是如何演进的。

---

## 一、编程抽象（Programming Abstractions，Slides 4–9）

### Slide 04 · 为什么研究编程抽象？

![Slide 04：编程抽象的定义与研究动机](/assets/slides/lec07/slide-04.jpg)

框架的**编程抽象（Programming abstraction）**定义了开发者实现（implement）、扩展（extend）与执行（execute）模型计算的通用方式。

尽管这些设计选择在事后看来往往显得顺理成章，但深入回顾并理解其背后的思考过程具有重要的工程价值，这样我们才能：
- **理解这些抽象为何被设计成如今的样子**（Know why the abstractions are designed in this way）；
- **从中汲取设计经验，为将来设计新的系统抽象打下基础**（Learn lessons to design new abstractions）。

---

### Slide 05 · 深度学习框架案例研究时间线

![Slide 05：深度学习框架案例研究时间线——Caffe 1.0（2014）、TensorFlow 1.0（2015）与 PyTorch（2016），以及同期发展的 Theano、Torch7、MXNet、Caffe2、Chainer、JAX 等框架](/assets/slides/lec07/slide-05.jpg)

在深度学习系统的发展历程中，沿途涌现了许多因篇幅所限无法逐一深入剖析的框架，例如 **Theano**、**Torch7**、**MXNet**、**Caffe2**、**Chainer**、**JAX** 等。本讲选取三个具有里程碑意义的代表性框架作为案例研究时间线：
- **2014 年**：**Caffe 1.0**（前向/反向层接口范式）
- **2015 年**：**TensorFlow 1.0**（计算图与声明式编程范式）
- **2016 年**：**PyTorch**（命令式自动微分范式）

---

### Slide 06 · 范式一：前向与反向层接口（Caffe 1.0）

![Slide 06：Caffe 1.0 的前向与反向层接口——包含 v1 到 v4 的前向黑色箭头与反向红色梯度箭头、Layer 类定义及早期先驱 cuda-convnet](/assets/slides/lec07/slide-06.jpg)

- **示例框架**：Caffe 1.0
- **早期先驱（Early pioneer）**：`cuda-convnet`（用于训练 AlexNet 的经典框架；幻灯片中写作 `cuda-convenet (the AlexNet framework)`）

左侧计算图展示了一条包含前向传播（黑色箭头）与反向梯度传播（红色箭头）的计算链：

$$v_2 = \exp(v_1), \qquad v_3 = v_2 + 1, \qquad v_4 = v_2 \times v_3$$

在红色反向路径中，梯度自底部输出端向上回传，沿计算图每条边分别流向 $v_3 \to 1$、$v_3 \to v_2$、$v_4 \to v_2 \to v_1$。

右侧展示了 Caffe 1.0 的核心 `Layer` 接口抽象：

```python
class Layer:
    def forward(bottom, top):
        pass

    def backward(top,
                 propagate_down,
                 bottom):
        pass
```

该接口的核心特点如下：
- **同时定义前向计算与反向（梯度）操作**：`bottom` 表示该层的输入张量（Blob），`top` 表示该层的输出张量，`propagate_down` 指示是否需要将梯度继续向下传播到对应的输入 `bottom`；
- 每个层都必须由开发者显式手写前向计算逻辑以及对应的反向梯度求导逻辑；
- 这种接口范式曾在 `cuda-convnet`（AlexNet 所使用的框架）中得到采用。

---

### Slide 07 · 范式二：计算图与声明式编程（TensorFlow 1.0）

![Slide 07：TensorFlow 1.0 的计算图与声明式编程——计算图定义、tf.Session 执行代码示例与早期先驱 Theano](/assets/slides/lec07/slide-07.jpg)

- **示例框架**：TensorFlow 1.0
- **早期先驱（Early pioneer）**：Theano

左侧计算图同样描述 $v_1 \xrightarrow{\exp} v_2$、$v_2 + 1 \to v_3$、$v_2 \times v_3 \to v_4$ 的前向计算依赖结构；右侧展示了声明式编程（Declarative programming）的典型代码风格（注：幻灯片原图末尾括号处笔误写作 `numpy.array([1})}`，实际 Python 语法应为 `numpy.array([1])`）：

```python
import tensorflow as tf

v1 = tf.Variable()
v2 = tf.exp(v1)
v3 = v2 + 1
v4 = v2 * v3

sess = tf.Session()
value4 = sess.run(v4, feed_dict={v1: numpy.array([1])})
```

核心工作流程分为严格分离的两阶段：
1. **先声明计算图（First declare the computational graph）**：使用符号变量与算子构建完整的计算图结构，此时并不执行真实的数值计算；
2. **再喂入输入数值执行图（Then execute the graph by feeding input value）**：创建 `tf.Session()` 会话对象，通过 `feed_dict` 传入具体数值并触发图执行（框架可基于完整静态图自动推导并构造反向求导子图）。

---

### Slide 08 · 范式三：命令式自动微分（PyTorch / Needle）

![Slide 08：PyTorch 与 needle 的命令式自动微分——边构图边执行、混合 Python 控制流与早期先驱 Chainer](/assets/slides/lec07/slide-08.jpg)

- **示例框架**：PyTorch（以及本课程构建的 `needle` 框架）
- **早期先驱（Early pioneer）**：Chainer

左侧为相同的计算图（$v_1 \to v_2 \to v_3 \to v_4$），右侧演示了命令式自动微分（Imperative automatic differentiation）的编程方式：

```python
import needle as ndl

v1 = ndl.Tensor([1])
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

随后可以直接在计算图构建过程中穿插条件判断并触发反向传播：

```python
if v4.numpy() > 0.5:
    v5 = v4 * 2
else:
    v5 = v4
v5.backward()
```

命令式自动微分的核心特性：
- **在构建计算图的同时执行计算（Executes computation as we construct the computational graph）**：每一行算子调用都会立刻算出张量数值，并同步记录计算图依赖边；
- **允许轻松混合 Python 控制流与图构建（Allow easy mixing of python control flow and construction）**：可以根据中间张量的运行时数值（如 `v4.numpy() > 0.5`）动态决定分支走向，随后直接调用 `v5.backward()` 沿本次动态执行生成的计算图完成反向求导。

---

### Slide 09 · 课堂讨论：三种编程抽象的优缺点

![Slide 09：课堂讨论——每种编程抽象各自的优点与缺点是什么？](/assets/slides/lec07/slide-09.jpg)

**讨论问题**：上述每种编程抽象各自的优点和缺点是什么？（What are the pros and cons of each programming abstraction?）

从系统工程与框架设计的角度可以概括如下：
- **前向/反向层接口（Caffe 1.0）**：
  - **优点**：抽象边界直白，针对固定粗粒度层（如卷积+激活）极易手写高度优化的底层 CUDA/C++ 内核，运行时几乎没有额外调度开销。
  - **缺点**：每引入一个新算子或复合层都必须手动推导并实现 `backward()`，组合新结构繁琐且容易出错。
- **计算图与声明式编程（TensorFlow 1.0）**：
  - **优点**：在执行前即可掌握全局静态计算图，便于开展跨算子图优化（算子融合、常量折叠、静态内存规划）以及脱离 Python 环境的跨平台部署。
  - **缺点**：难以自然表达依赖运行时数值的动态控制流（需引入特殊的 `tf.cond` / `tf.while_loop` 原语），且构图与执行分离导致断点调试困难。
- **命令式自动微分（PyTorch / Needle）**：
  - **优点**：与宿主语言（Python）的控制流和调试工具无缝融合，所见即所得，极大加速科研原型迭代。
  - **缺点**：在纯即时执行（Eager）模式下系统难以提前窥见全局图全貌，全局图优化与独立部署往往需要额外借助追踪（Tracing）或即时编译（JIT/Compile）机制。

---

## 二、高层模块化库组件（High-Level Modular Library Components，Slides 10–21）

### Slide 10 · 第二部分导引：高层模块化库组件

![Slide 10：大纲高亮进入第二部分——高层模块化库组件（High level modular library components）](/assets/slides/lec07/slide-10.jpg)

本页大纲将**高层模块化库组件（High level modular library components）**高亮标出，标志着课程进入第二部分：探讨如何将机器学习算法中的核心数学概念映射到可复用、可组合的工程代码模块中。

---

### Slide 11 · 机器学习的要素与代码映射问题

![Slide 11：机器学习的三大基本要素——假设类、交叉熵损失函数与小批量梯度下降优化方法](/assets/slides/lec07/slide-11.jpg)

回顾机器学习的三大核心要素（Elements of Machine Learning）：

1. **假设类（The hypothesis class）**：图示将一张小狗的输入图像 $x$ 送入卷积神经网络，经过特征提取后输出预测向量 $h_\theta(x)$。
2. **损失函数（The loss function）**：以多分类 Softmax 交叉熵损失为例，

$$l(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^{k} \exp\big(h_j(x)\big)$$

3. **优化方法（An optimization method）**：以小批量随机梯度下降为例，

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

**核心问题（Question）**：这些数学要素应当如何转化为代码中的模块化组件？（how do they translate to modular components in code?）

---

### Slide 12 · 深度学习天然具有模块化特性

![Slide 12：深度学习的层次化模块化分解——从多层残差网络，展开至 Residual Block，再到 Linear 与 ReLU 的底层算子计算图](/assets/slides/lec07/slide-12.jpg)

现代深度神经网络在结构上天然呈现多级层次化组合（Deep learning is modular in nature）：

- **顶层网络——多层残差网络（Multi-layer Residual Net）**：

$$x \longrightarrow \text{Residual Block} \longrightarrow \text{Residual Block} \longrightarrow \text{Residual Block} \longrightarrow \text{Linear} \longrightarrow \text{Softmax CrossEntropy}$$

- **中层复合模块——残差块（Residual block）**：输入 $h_1$ 依次经过 `Linear` $\to$ `ReLU` $\to$ `Linear`，同时通过一条恒等跳跃连接（Skip Connection）从 $h_1$ 直接绕过中间层与输出端执行相加（`+`），得到输出 $h_2$。
- **底层基础模块——`Linear` 与 `ReLU`**：
  - **`Linear` 模块**：接收输入 $h_1$，内部包含绿色标注的可训练权重参数 $w_1$；先对 $w_1$ 执行 `transpose` 得到 $h_2$，再将 $h_1$ 与 $h_2$ 执行 `matmul` 得到输出 $h_3$。
  - **`ReLU` 模块**：接收输入 $h_1$ 与常量节点 `0`，执行逐元素 `max` 运算得到输出 $h_2$。

---

### Slide 13 · 案例延伸：残差连接（Residual Connections）

![Slide 13：残差连接的两篇奠基性论文——左侧为 ResNet 原论文（2015），右侧为 ResNetV2 论文《Identity Mappings in Deep Residual Networks》（2016）](/assets/slides/lec07/slide-13.jpg)

幻灯片展示了深度学习领域被引用最广泛的经典文献之一（"One of the most well-cited paper"）：
- **左侧论文——ResNet（2015）**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun（Microsoft Research），*Deep Residual Learning for Image Recognition*（`arXiv:1512.03385v1 [cs.CV] 10 Dec 2015`）。论文中的 Figure 1 揭示了普通深层网络在 CIFAR-10 上出现的退化问题（56 层普通网络相比 20 层网络在训练误差与测试误差上反而更高），并提出残差学习框架以极高效地训练更深的网络。
- **右侧论文——ResNetV2（2016）**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun（Microsoft Research），*Identity Mappings in Deep Residual Networks*（`arXiv:1603.05027v3 [cs.CV] 25 Jul 2016`）。论文深入分析了残差构建块背后的前向与反向信号传播公式，提出采用恒等映射作为跳跃连接的改进残差单元，并在 CIFAR-10（4.62% 误差）与 CIFAR-100 上成功训练了 1001 层 ResNet、在 ImageNet 上训练了 200 层 ResNet。

---

### Slide 14 · `nn.Module`：将组件组合在一起

![Slide 14：nn.Module 抽象——张量输入与张量输出契约，以及前向计算、参数列表获取与参数初始化三大核心考量](/assets/slides/lec07/slide-14.jpg)

`nn.Module` 是用于将各类神经网络组件组合在一起的核心抽象，图中以 `Residual block` 和 `Linear` 的层次结构为例展示了它的统一对外接口契约：**张量输入，张量输出（Tensor in, tensor out）**。

设计 `nn.Module` 时需要重点考虑以下三个问题（Key things to consider）：
1. **前向计算（For given inputs, how to compute outputs）**：给定输入张量时，如何定义并计算输出张量（如 `Linear` 内部执行 `transpose` 与 `matmul`，`Residual block` 依次组合子模块并叠加跳跃连接）；
2. **获取可训练参数列表（Get the list of (trainable) parameters）**：如何递归遍历模块及其嵌套子模块，收集所有需要被优化的可训练参数（如图中绿色的 $w_1$）；
3. **参数初始化方式（Ways to initialize the parameters）**：如何为模块所拥有的参数选择合适的初始值。

---

### Slide 15 · 将损失函数视为一种特殊模块

![Slide 15：损失函数作为特殊模块——张量输入、标量输出（Tensor in, scalar out），以及多目标组合与推理阶段行为的思考问题](/assets/slides/lec07/slide-15.jpg)

损失函数（如 `Softmax CrossEntropy`）同样可以抽象为一种特殊的 `nn.Module`。图示中，模块接收模型预测输出 $h(x)$ 与真实标签 $y$，输出单个**标量值（Scalar value）** $l$，体现了**张量输入、标量输出（Tensor in, scalar out）**的接口契约：

$$l(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^{k} \exp\big(h_j(x)\big)$$

值得深入思考的两个工程设计问题（Questions）：
1. **如何将多个目标函数组合在一起？（How to compose multiple objective functions together?）**——例如在多任务学习、对比学习或包含辅助损失的场景中，需要将多个标量损失模块加权组合。
2. **训练完成后的推理阶段会发生什么？（What happens during inference time after training?）**——在推理阶段，通常只需运行模型主体得到预测输出 $h_\theta(x)$，无需再执行交叉熵等训练期损失函数模块，且部分具有训练/推理差异的模块（如 Dropout、BatchNorm）需要切换运行模式。

---

### Slide 16 · 优化器（Optimizer）

![Slide 16：优化器抽象——从模型提取权重列表并维护辅助状态，对比 SGD、SGD with momentum 与 Adam 更新规则](/assets/slides/lec07/slide-16.jpg)

上方模型示意框展示了包含三个 `Residual Block`、一个 `Linear` 层与 `Softmax CrossEntropy` 的完整 `Model`，其中绿色的权重参数 $w_1, w_2, w_3, w_4$ 分布在各个模型层中。

**优化器（Optimizer）**的核心职责包括：
- **从模型中接收一组权重列表并执行优化更新步**（Takes a list of weights from the model perform steps of optimization）；
- **跟踪维护跨迭代步的辅助状态**，例如动量缓冲区（Keep tracks of auxiliary states (momentum)）。

幻灯片底部列出了三种经典优化器的更新公式（其中 $\alpha$ 为学习率，$g_i$ 为参数 $w_i$ 对应的当前梯度）：

- **SGD**：

$$w_i \leftarrow w_i - \alpha g_i$$

- **SGD with momentum（带动量的随机梯度下降）**：

$$u_i \leftarrow \beta u_i + (1 - \beta) g_i$$

$$w_i \leftarrow w_i - \alpha u_i$$

- **Adam**：

$$u_i \leftarrow \beta_1 u_i + (1 - \beta_1) g_i$$

$$v_i \leftarrow \beta_2 v_i + (1 - \beta_2) g_i^2$$

$$w_i \leftarrow w_i - \alpha u_i / (v_i^{1/2} + \epsilon)$$

---

### Slide 17 · 正则化与优化器

![Slide 17：正则化的两种实现路径与带权重衰减的 SGD 更新公式](/assets/slides/lec07/slide-17.jpg)

在神经网络库中，将**正则化（Regularization）**引入训练流程有两种典型做法（Two ways to incorporate regularization）：
1. **作为损失函数的一部分实现（Implement as part of loss function）**：在目标函数中显式叠加正则化惩罚项，经由自动微分进入参数梯度；
2. **直接集成到优化器的更新步中（Directly incorporate as part of optimizer update）**：在优化器更新权重时直接施加衰减项。

幻灯片给出**带权重衰减（$\ell_2$ 正则化）的 SGD** 更新公式（SGD with weight decay ($l_2$ regularization)）：

$$w_i \leftarrow (1 - \alpha \lambda) w_i - \alpha g_i$$

---

### Slide 18 · 参数初始化（Initialization）

![Slide 18：参数初始化策略与常见默认初始化例程](/assets/slides/lec07/slide-18.jpg)

参数的**初始化策略（Initialization strategy）**取决于**所涉及的模块**以及**参数自身的类型（role）**。大多数神经网络库都提供了一组通用的初始化例程（common initialization routines）：
- **权重（weights）**：通常采用均匀分布（uniform）等随机初始化，其数值量级取决于输入与输出维度（order of magnitude depends on input/output，如 Xavier / Kaiming 初始化中的 fan-in 与 fan-out）；
- **偏置（bias）**：通常初始化为零（zero）；
- **方差滑动累加量 / 估计值（Running sum of variance）**：通常初始化为一（one，常见于 BatchNorm 等归一化层的初始方差统计量）。

在代码设计上，**初始化过程可以直接折叠进 `nn.Module` 的构造阶段（`__init__`）中完成**（Initialization can be folded into the construction phase of a `nn.module`）。

---

### Slide 19 · 数据加载器与预处理（Data Loader and Preprocessing）

![Slide 19：数据加载与数据增强流水线——Dataset 经过 Random Rotate 与 Random Resize and Crop 后输入 Model](/assets/slides/lec07/slide-19.jpg)

图示展示了一条典型的数据加载与增强流水线（Data loading and augmentation pipeline）：

$$\text{Dataset} \longrightarrow \text{Random Rotate} \longrightarrow \text{Random Resize and Crop} \longrightarrow \text{Model}$$

核心要点：
- 训练前我们经常通过**随机打乱（randomly shuffle）**与**随机变换（transform）**输入样本来对数据集进行预处理与增强（augment）；
- 在深度学习模型中，**数据增强（Data augmentation）往往对预测精度的提升贡献了相当大的比例**；
- 与神经网络层类似，**数据加载与数据增强在本质上同样具有可组合性（compositional in nature）**，可以将多个独立变换算子串联组合。

---

### Slide 20 · 模块化深度学习系统全景图

![Slide 20：深度学习模块化组件协作全景图——Data loader、Initialization、Model nn.Module、Loss nn.Module 与 Optimizer 的数据流向](/assets/slides/lec07/slide-20.jpg)

将前述所有高层组件拼合在一起，现代深度学习库的训练系统构成了一幅清晰协作的模块化架构图：

```text
                        [ Initialization ]
                                |
                                v
[ Data loader and ] --(data)--> [ nn.Module to    ] --(hypothesis)--> [ nn.Module to build ] --(loss)-->
[ preprocessing   ]             [ compose the model ]                 [ loss functions     ]
                                       |
                                       | Parameters and gradients
                                       v
                                [ Optimizer ]
```

各组件之间通过明确的数据契约衔接：
- **Data loader and preprocessing** 输出批次样本 `data`，传入由 `nn.Module` 组合而成的**模型**；
- **Initialization** 在模型构造阶段完成参数初值设定；
- 模型计算并输出预测假设 `hypothesis`，送入由 `nn.Module` 构建的**损失函数**，最终产出标量 `loss`；
- 模型将**参数与梯度（Parameters and gradients）**提供给**Optimizer**，完成参数迭代更新。

---

### Slide 21 · 课堂讨论：还有哪些模块化组件？

![Slide 21：课堂讨论——深度学习系统中还有哪些可能的模块化组件示例？](/assets/slides/lec07/slide-21.jpg)

**讨论问题**：除了上述五大核心组件之外，深度学习系统中还有哪些可能的模块化组件示例？（What are other possible examples of modular components?）

结合现代深度学习工程实践，常见的扩展模块化组件包括：
- **学习率调度器（Learning Rate Scheduler）**：根据训练轮次或验证指标动态调整优化器中的学习率（如 Cosine Annealing、Warmup）；
- **评估指标（Metrics）**：独立于训练损失之外的评估组件（如 Accuracy、F1、BLEU、困惑度 Perplexity）；
- **梯度裁剪与混合精度缩放器（Gradient Clipper / `GradScaler`）**：在反向传播后、优化器 `step()` 前对梯度进行范数裁剪或动态损失缩放；
- **模型状态序列化与检查点管理（Checkpoint / `state_dict`）**：统一保存与恢复模型权重和优化器辅助状态；
- **分布式通信与并行包装器（Distributed Wrapper）**：如 DataParallel / DDP / FSDP，在模块边界注入梯度同步与参数切分逻辑；
- **回调与日志记录器（Callbacks / Logger）**：在训练循环的关键节点解耦地挂接指标上报与早停逻辑。

---

## 三、重新审视编程抽象：双层解耦设计（Slides 22–24）

### Slide 22 · 重新审视 Caffe 1.0：耦合的抽象设计

![Slide 22：重新审视 Caffe 1.0 的编程抽象——将梯度计算与模块组合强耦合在同一层接口中](/assets/slides/lec07/slide-22.jpg)

- **示例框架**：Caffe 1.0

在走完高层模块化组件的拆解后，我们回过头来重新审视开篇讨论的编程抽象（Revisit programming abstraction）。结合左侧带红黑双向箭头的计算图与右侧 `Layer` 类定义：

```python
class Layer:
    def forward(bottom, top):
        pass

    def backward(top,
                 propagate_down,
                 bottom):
        pass
```

Caffe 1.0 范式的本质局限在于：**它将梯度计算（`backward`）与模块组合（module composition）耦合在了一起（Couples gradient computation with the module composition）**。只要开发者想组合出一个新的网络模块，就必须同时操心并手写相应的反向梯度传播规则。

---

### Slide 23 · 重新审视 PyTorch 与 Needle：双层抽象解耦

![Slide 23：重新审视 PyTorch（needle）的编程抽象——底层 Tensor 计算图负责自动微分，高层 nn.Module 负责模块化组合](/assets/slides/lec07/slide-23.jpg)

- **示例框架**：PyTorch（`needle`）

左侧为前向计算图（$v_1 \xrightarrow{\exp} v_2$、$v_2 + 1 \to v_3$、$v_2 \times v_3 \to v_4$），右侧展示了 `needle` 的张量计算代码：

```python
import needle as ndl

v1 = ndl.Tensor([0])
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

现代框架（PyTorch 与 `needle`）之所以能够兼顾灵活性与可扩展性，关键在于确立了**两个正交的抽象层级（Two levels of abstractions）**：
1. **底层——张量上的计算图抽象，负责自动微分（Computational graph abstraction on Tensors, handles AD）**：在基础张量算子粒度上自动构建有向无环图并完成反向传播求导；
2. **高层——用于处理模块化组合的抽象（High level abstraction to handle modular composition）**：即 `nn.Module`、`Optimizer` 等高层组件，专注于网络层级搭建、参数管理与初始化，彻底摆脱手写 `backward()` 的负担。

---

### Slide 24 · 全讲总结与大纲回顾

![Slide 24：第 7 讲结束大纲回顾——编程抽象与高层模块化库组件](/assets/slides/lec07/slide-24.jpg)

最后回到本讲的整体大纲，总结两大核心脉络：
1. **编程抽象（Programming abstractions）**：从 Caffe 1.0 的前向/反向层接口、TensorFlow 1.0 的声明式静态计算图，演进到 PyTorch / Needle 的命令式自动微分；
2. **高层模块化库组件（High level modular library components）**：基于底层可微张量图，通过 `nn.Module`（模型与损失函数）、`Optimizer`、`Initialization` 以及可组合的 `Data loader & preprocessing` 流水线实现清晰解耦的深度学习系统架构。
