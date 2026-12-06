本讲对应 CMU 10-414/714（2026 年秋季学期）第 7 讲 **Neural Network Library Abstractions**（神经网络库抽象），由 Tianqi Chen（陈天奇）主讲。全讲围绕两条主线展开：一是回顾深度学习框架编程抽象从层接口、静态声明式图到命令式自动微分的演进脉络；二是将机器学习三要素系统拆解为 `nn.Module`、损失模块、优化器、初始化与数据流水线等高层模块化组件，并落脚到“底层张量计算图 + 高层模块组合”的双层解耦架构。

## 课程导言与内容大纲（Slides 1–3）

### Slide 01 · 课程标题与本讲主题

![Slide 01：10-414/714 深度学习系统第 7 讲封面——神经网络库抽象](/assets/slides/lec07/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Neural Network Library Abstractions（神经网络库抽象）
- **学期**：Fall 2026（2026 年秋季学期）
- **主讲教师**：Tianqi Chen（本讲主讲，原文标注 *this time*）与 Tim Dettmers
- **所属院校**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 本讲大纲

![Slide 02：本讲大纲总览——编程抽象与高层模块化库组件](/assets/slides/lec07/slide-02.jpg)

**Outline（大纲）**：

1. **编程抽象**（Programming abstractions）
2. **高层模块化库组件**（High level modular library components）

---

### Slide 03 · 第一部分导引：编程抽象

![Slide 03：大纲高亮进入第一部分——编程抽象](/assets/slides/lec07/slide-03.jpg)

**Outline（大纲）**：

- **编程抽象**（Programming abstractions）——*当前高亮部分*
- 高层模块化库组件（High level modular library components）——*灰显，后续展开*

---

## 一、编程抽象（Slides 4–9）

### Slide 04 · 编程抽象的定义与研究动机

![Slide 04：编程抽象的定义及回顾其设计演进过程的原因](/assets/slides/lec07/slide-04.jpg)

框架的**编程抽象**（Programming abstraction）定义了实现（implement）、扩展（extend）以及执行（execute）模型计算的通用方式。

尽管这些设计选择在事后看来似乎显而易见，但了解其背后的思考过程依然很有价值，使我们能够：

- **理解为何这些抽象会被设计成如今的样子**（We know why the abstractions are designed in this way）
- **总结经验教训，用于设计未来的新抽象**（Learn lessons to design new abstractions）

---

### Slide 05 · 案例研究时间线

![Slide 05：深度学习框架案例研究时间线——Caffe 1.0、TensorFlow 1.0 与 PyTorch](/assets/slides/lec07/slide-05.jpg)

幻灯片以一条从左向右的时间轴列出了本讲重点剖析的三个代表性框架：

- **2014 年**：**Caffe 1.0**
- **2015 年**：**TensorFlow 1.0**
- **2016 年**：**PyTorch**

页面底部补充说明：在发展历程中还涌现了大量受限于篇幅无法逐一研究的框架，包括 `theano`、`torch7`、`mxnet`、`caffe2`、`chainer`、`jax` 等。

---

### Slide 06 · 前向与反向层接口（Caffe 1.0）

![Slide 06：Caffe 1.0 的前向与反向层接口、计算图红黑双向箭头与 Layer 类定义](/assets/slides/lec07/slide-06.jpg)

- **示例框架**（Example framework）：Caffe 1.0
- **早期先驱**（Early pioneer）：`cuda-convnet`

**左侧图示解析**：图中使用黑色箭头表示前向计算流，红色箭头表示反向梯度回传流。前向计算关系为：

$$v_2 = \exp(v_1), \qquad v_3 = v_2 + 1, \qquad v_4 = v_2 \times v_3$$

前向黑色箭头依次沿 $v_1 \to v_2$、$v_2 \to v_3$、$1 \to v_3$、$v_2 \to v_4$、$v_3 \to v_4$ 向下流动并从 $v_4$ 输出；反向红色箭头从底部输出端指回 $v_4$，再分别沿 $v_4 \to v_3$、$v_4 \to v_2$、$v_3 \to 1$ 与 $v_2 \to v_1$ 向上回传梯度（图中示意了层与层之间同时携带前向与反向传递逻辑的双向数据流）。

**右侧核心接口定义**：

```python
class Layer:
    def forward(bottom, top):
        pass

    def backward(top,
                 propagate_down,
                 bottom):
        pass
```

**核心要点**：

- **同时定义前向计算与反向梯度操作**（Defines the forward computation and backward(gradient) operations）：在 Caffe 的术语中，`bottom` 代表当前层的输入张量（Blob），`top` 代表输出张量，`propagate_down` 标志控制是否需要继续向对应的 `bottom` 输入反向传播梯度。
- **曾用于 `cuda-convnet`（AlexNet 训练框架）**：原文写作 `Used in cuda-convenet (the AlexNet framework)`，即训练 AlexNet 的早期框架 `cuda-convnet`。

---

### Slide 07 · 计算图与声明式编程（TensorFlow 1.0）

![Slide 07：TensorFlow 1.0 的计算图与声明式编程——先构图后通过 Session 喂数执行](/assets/slides/lec07/slide-07.jpg)

- **示例框架**（Example framework）：TensorFlow 1.0
- **早期先驱**（Early pioneer）：Theano

**左侧图示解析**：展示同一组运算的前向有向计算图（仅黑色箭头，不再需要在每个算子层手动绘制双向回传接口）：$v_1 \xrightarrow{\exp} v_2$，$v_2$ 与常量 $1$ 经 `+` 运算得到 $v_3$，$v_2$ 与 $v_3$ 经 $\times$ 运算得到 $v_4$ 并向下输出。

**右侧声明式编程代码示例**（注：原图末行存在一处小括号笔误 `numpy.array([1]})`，标准 Python 语法应将圆括号闭合在花括号内侧）：

```python
import tensorflow as tf

v1 = tf.Variable()
v2 = tf.exp(v1)
v3 = v2 + 1
v4 = v2 * v3

sess = tf.Session()
value4 = sess.run(v4, feed_dict={v1: numpy.array([1])})
```

**核心要点**：

- **先声明计算图**（First declare the computational graph）：通过符号变量和张量算子完整描述图结构，此阶段不产生实际数值结果。
- **再喂入输入值执行计算图**（Then execute the graph by feeding input value）：创建 `tf.Session()` 会话，通过 `feed_dict` 将具体数组绑定到符号节点 `v1` 并驱动图执行（反向求导子图由框架自动基于计算图推导）。

---

### Slide 08 · 命令式自动微分（PyTorch / Needle）

![Slide 08：PyTorch 与 needle 的命令式自动微分——边构图边执行与 Python 原生控制流混用](/assets/slides/lec07/slide-08.jpg)

- **示例框架**（Example framework）：PyTorch（`needle :)`）
- **早期先驱**（Early pioneer）：Chainer

**左侧图示解析**：同样为 $v_1 \xrightarrow{\exp} v_2$、$v_2 + 1 \to v_3$、$v_2 \times v_3 \to v_4$ 的前向计算图。

**右侧代码示例（第一段：构图即执行）**：

```python
import needle as ndl

v1 = ndl.Tensor([1])
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

**核心要点**：

- **在构建计算图的同时执行计算**（Executes computation as we construct the computational graph）
- **允许轻松混合 Python 控制流与图构建**（Allow easy mixing of python control flow and construction）

**右侧代码示例（第二段：混合原生条件分支并触发反向传播）**：

```python
if v4.numpy() > 0.5:
    v5 = v4 * 2
else:
    v5 = v4
v5.backward()
```

由于 `v4` 在构造时已实时算出数值，程序可以直接通过 `v4.numpy() > 0.5` 使用原生 Python `if/else` 控制流决定下一步计算，最后调用 `v5.backward()` 沿本次实际执行路径自动求导。

---

### Slide 09 · 课堂讨论：三种编程抽象的优缺点

![Slide 09：课堂讨论——三种编程抽象各自的优点与缺点是什么](/assets/slides/lec07/slide-09.jpg)

**Discussions（课堂讨论）**：

> 每种编程抽象各自的优点和缺点是什么？（What are the pros and cons of each programming abstraction?）

从深度学习系统实现的工程权衡来看，三类抽象的对比可归纳如下：

| 编程抽象范式 | 代表框架 | 核心优点 | 主要局限 |
| --- | --- | --- | --- |
| **前向/反向层接口** | Caffe 1.0、`cuda-convnet` | 粗粒度层边界直观，便于针对固定层手写高度优化的底层 C++/CUDA 内核，运行时调度开销极小 | 每新增或组合一个层都需要手动推导并编写 `backward`，开发繁琐且易引入梯度错误 |
| **静态计算图与声明式编程** | TensorFlow 1.0、Theano | 执行前掌握全局计算图，易于做跨算子图优化（算子融合、死代码消除、静态内存复用）及脱离 Python 的独立部署 | 构图与执行分离导致调试困难；难以直接利用宿主语言控制流表达依赖运行时数值的动态分支 |
| **命令式自动微分** | PyTorch、Chainer、`needle` | 与 Python 控制流及调试器无缝结合，所见即所得，极大提升模型研发与实验迭代效率 | 纯即时执行模式下难以提前获取全局图结构，全局编译优化与跨平台部署需借助追踪或编译机制（如 JIT / `torch.compile`） |

---

## 二、高层模块化库组件（Slides 10–21）

### Slide 10 · 第二部分导引：高层模块化库组件

![Slide 10：大纲高亮进入第二部分——高层模块化库组件](/assets/slides/lec07/slide-10.jpg)

**Outline（大纲）**：

- 编程抽象（Programming abstractions）——*灰显，已完成*
- **高层模块化库组件**（High level modular library components）——*当前高亮部分*

---

### Slide 11 · 机器学习的基本要素

![Slide 11：机器学习的三大基本要素——假设类、损失函数与优化方法](/assets/slides/lec07/slide-11.jpg)

**Elements of Machine Learning（机器学习的要素）**：

1. **假设类**（The hypothesis class）：图示输入一张小狗图像 $x$，送入多层神经网络结构，前向计算后得到预测输出 $h_\theta(x)$。
2. **损失函数**（The loss function）：以多分类 Softmax 交叉熵损失为例，

$$l(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^{k} \exp\big(h_j(x)\big)$$

3. **优化方法**（An optimization method）：以小批量随机梯度下降为例，

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

**核心问题**（Question）：这些机器学习要素应当如何转化为代码中的模块化组件？（how do they translate to modular components in code?）

---

### Slide 12 · 深度学习天然具有模块化特性

![Slide 12：多层残差网络的层次化拆解——从网络到 Residual Block，再到 Linear 与 ReLU 的张量计算图](/assets/slides/lec07/slide-12.jpg)

**Deep learning is modular in nature（深度学习本质上是模块化的）**。幻灯片自顶向下展示了三个层级的嵌套拆解：

1. **多层残差网络**（Multi-layer Residual Net）：

$$x \longrightarrow \text{Residual Block} \longrightarrow \text{Residual Block} \longrightarrow \text{Residual Block} \longrightarrow \text{Linear} \longrightarrow \text{Softmax CrossEntropy}$$

2. **残差块**（Residual block，虚线框封装）：输入节点 $h_1$ 依次经过 `Linear`、`ReLU`、`Linear`，同时有一条恒等跳跃连接从 $h_1$ 直接跨越中间层，在输出端通过 `+` 与主支路结果相加，生成输出节点 $h_2$。
3. **底层基础模块**（各自以虚线框封装为底层张量算子图）：
   - **Linear 模块**：接收输入 $h_1$，内部包含绿色标注的参数张量 $w_1$；先对 $w_1$ 执行 `transpose` 得到 $h_2$，再对 $h_1$ 与 $h_2$ 执行 `matmul` 得到输出 $h_3$。
   - **ReLU 模块**：接收输入 $h_1$ 与常量节点 $0$，通过逐元素 `max` 运算生成输出 $h_2$。

---

### Slide 13 · 残差连接（Residual Connections）

![Slide 13：残差连接的两篇经典论文——ResNet 原论文与 ResNetV2 论文首页](/assets/slides/lec07/slide-13.jpg)

幻灯片展示了深度学习领域被引用最多的代表性工作之一（底部标注：*One of the most well-cited paper*）：

- **左侧论文——ResNet（2015）**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun（Microsoft Research），*Deep Residual Learning for Image Recognition*（`arXiv:1512.03385v1 [cs.CV] 10 Dec 2015`）。
  - 摘要提出将网络层重新表述为学习相对于层输入的残差函数（residual functions），使更深的网络显著更易优化，并在 ImageNet 上评估了深达 152 层的残差网络（集成测试误差 3.57%，夺得 ILSVRC 2015 分类第一名）。
  - 论文 Figure 1 展示了 CIFAR-10 上 20 层与 56 层普通网络（plain networks）的训练误差（左）与测试误差（右）：更深的 56 层普通网络反而同时拥有更高的训练误差与测试误差，暴露了深层网络的退化问题（degradation problem）。
- **右侧论文——ResNetV2（2016）**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun（Microsoft Research），*Identity Mappings in Deep Residual Networks*（`arXiv:1603.05027v3 [cs.CV] 25 Jul 2016`）。
  - 摘要分析了残差构建块背后的传播公式，指出当采用恒等映射作为跳跃连接并配合相加后激活（after-addition activation）时，前向与反向信号都可以直接从一个块传播到任意其他块；据此提出改进的残差单元，在 CIFAR-10 上用 1001 层 ResNet 取得 4.62% 误差，并在 CIFAR-100（1001 层）与 ImageNet（200 层）上取得改进效果（附开源地址 `https://github.com/KaimingHe/resnet-1k-layers`）。

---

### Slide 14 · `nn.Module`：组合网络组件

![Slide 14：nn.Module 核心抽象——张量输入张量输出接口及三大设计要点](/assets/slides/lec07/slide-14.jpg)

**`nn.Module`: Compose Things Together（将各类组件组合在一起）**。左侧复用 `Residual block` 与 `Linear` 两个虚线框模块图，说明无论复合模块还是基础层，对外都遵循统一的数据接口：**张量输入，张量输出**（Tensor in, tensor out）。

设计 `nn.Module` 时需要重点考虑三个核心问题（Key things to consider）：

- **给定输入，如何计算输出**（For given inputs, how to compute outputs）：定义模块的前向计算逻辑。
- **如何获取（可训练）参数列表**（Get the list of (trainable) parameters）：递归收集当前模块及其所有子模块持有的参数（如图中绿色的 $w_1$），以便交给优化器更新。
- **如何初始化这些参数**（Ways to initialize the parameters）：为不同类型的参数配置合适的初始化方法。

---

### Slide 15 · 将损失函数视为一种特殊模块

![Slide 15：损失函数作为特殊模块——张量输入标量输出与两个思考问题](/assets/slides/lec07/slide-15.jpg)

**Loss functions as a special kind of module（将损失函数作为一类特殊模块）**。

- **图示解析**：`Softmax CrossEntropy` 模块接收模型预测张量 $h(x)$ 与真实标签 $y$，输出单个节点 $l$，红色箭头醒目标注其为**标量值**（Scalar value）。
- **接口契约与公式**：与普通网络层的“张量进、张量出”不同，损失模块的接口是**张量输入，标量输出**（Tensor in, scalar out）：

$$l(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^{k} \exp\big(h_j(x)\big)$$

- **思考问题**（Questions）：
  1. **如何将多个目标函数组合在一起？**（How to compose multiple objective functions together?）——由于每个损失模块都输出标量张量，只要保留在同一个自动微分计算图中，就可以通过加权求和等方式直接组合成联合目标。
  2. **训练完成后的推理阶段会发生什么？**（What happens during inference time after training?）——推理时只需执行模型主体输出 $h_\theta(x)$，无需计算训练损失模块；同时某些在训练与推理阶段行为不同的模块（如 Dropout、BatchNorm）需要切换到评估模式。

---

### Slide 16 · 优化器（Optimizer）

![Slide 16：优化器抽象——接收模型权重列表、维护动量等辅助状态以及 SGD、Momentum 与 Adam 公式](/assets/slides/lec07/slide-16.jpg)

**图示解析**：顶部虚线框 `Model` 包含三个 `Residual Block`、一个 `Linear` 层以及 `Softmax CrossEntropy`，各含参模块下方分别以绿色圆圈标出其权重参数 $w_1, w_2, w_3, w_4$。

**优化器的核心职责**：

- **从模型中接收一组权重列表，并执行优化迭代步**（Takes a list of weights from the model perform steps of optimization）
- **跟踪维护辅助状态，例如动量**（Keep tracks of auxiliary states (momentum)）

**三种常见优化器的参数更新规则**（其中 $\alpha$ 为学习率，$g_i$ 为参数 $w_i$ 的梯度）：

- **SGD**：

$$w_i \leftarrow w_i - \alpha g_i$$

- **SGD with momentum（带动量的 SGD）**：

$$u_i \leftarrow \beta u_i + (1 - \beta) g_i$$

$$w_i \leftarrow w_i - \alpha u_i$$

- **Adam**：

$$u_i \leftarrow \beta_1 u_i + (1 - \beta_1) g_i$$

$$v_i \leftarrow \beta_2 v_i + (1 - \beta_2) g_i^2$$

$$w_i \leftarrow w_i - \alpha u_i / (v_i^{1/2} + \epsilon)$$

---

### Slide 17 · 正则化与优化器

![Slide 17：正则化的两种融入方式与带权重衰减的 SGD 更新公式](/assets/slides/lec07/slide-17.jpg)

**Regularization and optimizer（正则化与优化器）**。在框架实现中，有两种常见方式引入正则化（Two ways to incorporate regularization）：

- **作为损失函数的一部分实现**（Implement as part of loss function）：在标量目标函数中显式加上正则化惩罚项，通过反向传播自动进入梯度。
- **直接集成到优化器的更新步中**（Directly incorporate as part of optimizer update）：在优化器更新参数时直接施加衰减操作。

**带权重衰减（$l_2$ 正则化）的 SGD**（SGD with weight decay ($l_2$ regularization)）更新公式如下：

$$w_i \leftarrow (1 - \alpha \lambda) w_i - \alpha g_i$$

其中 $\lambda$ 为权重衰减系数，$\alpha$ 为学习率。

---

### Slide 18 · 参数初始化（Initialization）

![Slide 18：参数初始化策略、常见参数默认初始化例程及与模块构造阶段的结合](/assets/slides/lec07/slide-18.jpg)

**Initialization（初始化）**。参数的初始化策略取决于所涉及的模块以及参数本身的类型（Initialization strategy depends on the module being involved and the type of the parameter）。大多数神经网络库都会提供一组常用的初始化例程（common initialization routines）：

- **权重**（weights）：采用均匀分布（uniform）等随机初始化，其数值量级取决于输入/输出维度（order of magnitude depends on input/output，例如依据 fan-in 与 fan-out 缩放的 Xavier / Kaiming 初始化）。
- **偏置**（bias）：初始化为零（zero）。
- **方差滑动累加量**（Running sum of variance）：初始化为一（one，典型如归一化层维护的方差统计量初始值）。

在工程实现上，**初始化可以直接折叠进 `nn.Module` 的构造阶段**（Initialization can be folded into the construction phase of a `nn.module`）。

---

### Slide 19 · 数据加载器与预处理

![Slide 19：数据加载与数据增强流水线——Dataset 经 Random Rotate、Random Resize and Crop 送入 Model](/assets/slides/lec07/slide-19.jpg)

**Data loader and preprocessing（数据加载器与预处理）**。

**图示解析**：虚线框标出一条**数据加载与增强流水线**（Data loading and augmentation pipeline），数据流向为：

$$\text{Dataset} \longrightarrow \text{Random Rotate} \longrightarrow \text{Random Resize and Crop} \longrightarrow \text{Model}$$

**核心要点**：

- **随机打乱与输入变换**：我们经常通过对输入样本进行随机打乱（randomly shuffle）和变换（transform）来对数据集进行预处理与增强（We often preprocess (augment) the dataset by randomly shuffle and transform the input）。
- **显著提升预测精度**：在深度学习模型中，数据增强往往能贡献相当大比例的预测准确率提升（Data augmentation can account for significant portion of prediction accuracy boost in deep learning models）。
- **本质上同样可组合**：数据加载与数据增强在本质上也是可组合的（Data loading and augmentation is also compositional in nature），可以将多个独立的数据变换算子串联封装为统一的数据流水线。

---

### Slide 20 · 模块化深度学习系统全景图

![Slide 20：深度学习模块化组件协作架构图——数据、初始化、模型、损失函数与优化器的数据流](/assets/slides/lec07/slide-20.jpg)

**Deep learning is modular in nature（深度学习的模块化全景）**。幻灯片用一张系统框图将前面拆解出的五大高层组件串联为完整的训练架构：

```text
                       +----------------+
                       | Initialization |
                       +----------------+
                               |
                               v
+-----------------+  data   +---------------------+  hypothesis  +-------------------+  loss
| Data loader and | ------> | nn.Module to        | -----------> | nn.Module to build| ------>
| preprocessing   |         | compose the model   |              | loss functions    |
+-----------------+         +---------------------+              +-------------------+
                                     |
                                     | Parameters and gradients
                                     v
                              +-------------+
                              |  Optimizer  |
                              +-------------+
```

组件间的数据与控制流契约清晰解耦：

- **Data loader and preprocessing** 产出批次输入 `data`，送入由 `nn.Module` 组合而成的模型；
- **Initialization** 在构造阶段为模型参数赋初值；
- 模型计算输出预测假设 `hypothesis`，送入由 `nn.Module` 构建的损失函数模块，产出标量 `loss`；
- 反向传播计算梯度后，模型将**参数与梯度**（Parameters and gradients）提供给 **Optimizer** 完成参数更新。

---

### Slide 21 · 课堂讨论：其他模块化组件示例

![Slide 21：课堂讨论——还有哪些可能的模块化组件示例](/assets/slides/lec07/slide-21.jpg)

**Discussions（课堂讨论）**：

> 还有哪些其他可能的模块化组件示例？（What are other possible examples of modular components?）

在完整的深度学习库生态中，除上述五大基础组件外，常见的高层模块化抽象还包括：

- **学习率调度器**（LR Scheduler）：按训练步数、轮次或验证指标动态调整优化器学习率（如 Warmup、Cosine Annealing）。
- **评估指标模块**（Metrics）：与训练损失解耦的评价指标计算组件（如 Top-k Accuracy、F1、BLEU、Perplexity）。
- **梯度后处理与混合精度缩放器**（Gradient Clipper / `GradScaler`）：在反向传播与优化器更新之间执行梯度范数裁剪与动态损失缩放。
- **序列化与检查点管理**（Checkpointing / `state_dict`）：统一打包保存和加载模型参数、缓冲区与优化器状态。
- **分布式并行封装组件**（Distributed Wrappers）：如 DDP、FSDP、张量并行层，在模块边界透明注入通信与切分逻辑。
- **训练回调与日志系统**（Callbacks / Loggers）：在迭代周期钩子上插件化挂载指标记录、早停与模型导出逻辑。

---

## 三、重新审视编程抽象与总结（Slides 22–24）

### Slide 22 · 重新审视 Caffe 1.0 的编程抽象

![Slide 22：重新审视 Caffe 1.0——将梯度计算与模块组合强耦合在一起](/assets/slides/lec07/slide-22.jpg)

**Revisit programming abstraction（重新审视编程抽象）**——示例框架：Caffe 1.0。

结合左侧红黑双向箭头的计算图与右侧 `Layer` 接口定义：

```python
class Layer:
    def forward(bottom, top):
        pass

    def backward(top,
                 propagate_down,
                 bottom):
        pass
```

**核心结论**：这种抽象**将梯度计算与模块组合耦合在了一起**（Couples gradient computation with the module composition）。开发者每定义一个复合网络模块，都必须同时维护其对应的反向求导实现，难以灵活叠加任意层次的新结构。

---

### Slide 23 · 重新审视 PyTorch（Needle）的双层抽象

![Slide 23：重新审视 PyTorch 与 needle——张量级计算图自动微分与高层模块化组合的双层抽象](/assets/slides/lec07/slide-23.jpg)

**Revisit programming abstraction（重新审视编程抽象）**——示例框架：PyTorch（`needle :)`）。

左侧为前向计算图（$v_1 \xrightarrow{\exp} v_2$、$v_2 + 1 \to v_3$、$v_2 \times v_3 \to v_4$），右侧为 `needle` 代码示例（本页输入张量初值为 `0`）：

```python
import needle as ndl

v1 = ndl.Tensor([0])
v2 = ndl.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
```

**核心结论——两个层级的抽象**（Two levels of abstractions）：

1. **底层：张量上的计算图抽象，负责自动微分**（Computational graph abstraction on Tensors, handles AD）。
2. **高层：用于处理模块化组合的抽象**（High level abstraction to handle modular composition）。

通过将自动微分下沉到基础张量计算图，高层 `nn.Module` 只需关注前向组合、参数收集与初始化，无需手写任何 `backward` 方法，从而实现了自动微分与模块化组合的彻底解耦。

---

### Slide 24 · 全讲大纲回顾

![Slide 24：第 7 讲结束页——编程抽象与高层模块化库组件大纲回顾](/assets/slides/lec07/slide-24.jpg)

**Outline（大纲回顾）**：

1. **编程抽象**（Programming abstractions）：理解从 Caffe 1.0 层接口、TensorFlow 1.0 静态计算图到 PyTorch / `needle` 命令式自动微分的演进逻辑，以及双层抽象解耦的设计本质。
2. **高层模块化库组件**（High level modular library components）：将机器学习的假设类、损失函数、优化算法、参数初始化与数据增强流水线分别抽象为正交、可组合的工程模块。
