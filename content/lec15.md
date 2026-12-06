本讲（Lecture 15）由 CMU 10-414 / 10-714（Deep Learning Systems）课程团队讲授（核心幻灯片源自 J. Zico Kolter 与 Tianqi Chen），正式开启课程第三模块——**序列建模与循环神经网络（Sequence Modeling and Recurrent Networks）**。此前课程所讨论的视觉与全连接模型默认样本独立同分布（i.i.d.），而本讲系统引入了具有时间与顺序依赖的数据建模范式，涵盖序列建模典型任务、标准循环神经网络（RNN）及其随时间反向传播（BPTT）训练机制、深层堆叠与梯度爆炸/消失的数学根源、长短期记忆网络（LSTM）的门控状态设计，以及序列到序列（Seq2Seq）与双向循环网络（Bidirectional RNN）等扩展架构。

---

## 课程开篇与全讲大纲

### Slide 01 · 课程主题与讲者信息

![Slide 01：课程标题页——Sequence Modeling and Recurrent Networks](/assets/slides/lec15/slide-01.jpg)

本页为 Lecture 15 标题页：

- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Sequence Modeling and Recurrent Networks（序列建模与循环神经网络）
- **核心讲师与学期**：Fall 2022，J. Zico Kolter（本讲主讲）与 Tianqi Chen，Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 全讲课程大纲（Outline）

![Slide 02：全讲课程大纲（Outline）](/assets/slides/lec15/slide-02.jpg)

本讲围绕以下四个部分展开：

1. **序列建模（Sequence modeling）**：打破独立同分布假设，梳理词性标注、语音转文本与自回归预测等典型序列任务。
2. **循环神经网络（Recurrent neural networks）**：隐状态递推公式、随时间反向传播（BPTT）、多层堆叠，以及长序列训练中的激活/梯度爆炸与消失困境。
3. **长短期记忆网络（LSTMs）**：隐状态与细胞状态分离、四门控更新方程、LSTM 缓解梯度消失的核心机制，以及经典的字符级代码与 LaTeX 生成实例。
4. **超越“简单”序列模型（Beyond "simple" sequential models）**：序列到序列（Seq2Seq）编码器-解码器架构与双向循环神经网络（Bidirectional RNN）。

---

## 一、序列建模任务（Sequence Modeling Tasks）

### Slide 03 · 第一部分导览：Sequence Modeling

![Slide 03：大纲高亮第一部分——Sequence modeling](/assets/slides/lec15/slide-03.jpg)

进入本讲第一部分：**序列建模（Sequence modeling）**。我们将从传统监督学习的独立同分布（i.i.d.）假设出发，阐明为何实际序列问题必须引入上下文状态依赖，并剖析三类典型任务形态。

---

### Slide 04 · 序列建模任务：从独立同分布到序列依赖

![Slide 04：从独立同分布样本到按时间步排列的序列建模任务](/assets/slides/lec15/slide-04.jpg)

在课程此前讨论的大多数示例中，我们在做预测时都隐含了一个核心假设：每一对输入与输出 $(x^{(i)}, y^{(i)})$ 都是**独立同分布（independent and identically distributed, i.i.d.）**的。

然而在实际工程与科学场景中，大量任务的输入/输出对是以**特定顺序（sequence）**给出的，我们必须利用关于这一序列的上下文信息来辅助预测：

$$(x^{(1)}, y^{(1)}),\; (x^{(2)}, y^{(2)}),\; (x^{(3)}, y^{(3)}),\; \dots$$

或采用序列领域更常见的记法，将整个时间步 $t$ 的输入记为完整向量 $x_t$（例如词嵌入向量或音频帧描述符）：

$$(x_1, y_1),\; (x_2, y_2),\; (x_3, y_3),\; \dots$$

幻灯片底部的箭头图示对比了这两种等价记法（左侧使用上标 $(1), (2), (3)$，经蓝色箭头过渡到右侧更常用的下标 $x_1, x_2, x_3$ 与 $y_1, y_2, y_3$），并体现了输入沿序列方向横向传递、每个时间步产生对应输出的依存结构。

---

### Slide 05 · 示例一：词性标注（Part of Speech Tagging）

![Slide 05：词性标注（Part of speech tagging）示例图](/assets/slides/lec15/slide-05.jpg)

给定一个由单词组成的句子序列，目标是为序列中的每一个单词判定其对应的**词性（Part of Speech, POS）**。

同一个单词在不同语境下可能具有截然不同的词性（例如作动词或作名词），因此**一个词的词性取决于它所处的上下文语境，而不仅仅取决于该词本身**。幻灯片图示给出了句子 `"The quick brown fox jumped"` 的逐词标注结果：

| 时间步 $t$ | $t=1$ | $t=2$ | $t=3$ | $t=4$ | $t=5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **输入词** $x_t$ | `The` | `quick` | `brown` | `fox` | `jumped` |
| **输出词性** $y_t$ | `DT`（限定词） | `JJ`（形容词） | `JJ`（形容词） | `NN`（单数名词） | `VBD`（动词过去式） |

---

### Slide 06 · 示例二：语音转文本（Speech to Text）

![Slide 06：语音转文本（Speech to text）波形切分与转录示例](/assets/slides/lec15/slide-06.jpg)

给定一段连续的音频信号（即便先做一个简化假设：我们已经知道每个单词的起止边界，并将每个音频片段映射为一个固定长度的特征向量描述符），目标是确定其对应的文字转录结果（Transcription）。

幻灯片中部展示了一段语音波形图，由虚线按词边界切分为 6 段，分别对应课程名称的文本转录：`Deep` | `Learning` | `Systems` | `Algorithms` | `and` | `Implementation`。

同样地，单词之间的上下文语境在语音识别中极其重要。如果缺乏强有力的序列语言上下文建模，糟糕的语音识别系统很容易把发音极其相近的 `"recognize speech"` 误识别为 `"wreck a nice beach"`（毁掉一个美丽的海滩）。

---

### Slide 07 · 示例三：自回归预测（Autoregressive Prediction）

![Slide 07：自回归预测（Autoregressive prediction）错位预测示意图](/assets/slides/lec15/slide-07.jpg)

**自回归预测（Autoregressive Prediction）**是序列预测中一种尤为重要的特例：在每个时间步 $t$，模型要预测的目标输出正是**序列中的下一个元素**（即 $y_t^\star = x_{t+1}$）。

自回归范式广泛应用于**时间序列预测（Time Series Forecasting）**、**语言建模（Language Modeling）**以及其他各类序列生成场景。幻灯片图示展示了逐词语言建模中输入序列与目标预测之间的错位一步关系：

| 时间步 $t$ | $t=1$ | $t=2$ | $t=3$ | $t=4$ | $t=5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **输入序列** $x_t$ | `The` | `quick` | `brown` | `fox` | `jumped` |
| **目标输出** $y_t^\star$ | `quick` | `brown` | `fox` | `jumped` | `over` |

---

## 二、循环神经网络（Recurrent Neural Networks, RNNs）

### Slide 08 · 第二部分导览：Recurrent Neural Networks

![Slide 08：大纲高亮第二部分——Recurrent neural networks](/assets/slides/lec15/slide-08.jpg)

进入本讲第二部分：**循环神经网络（Recurrent Neural Networks）**。本部分将给出 RNN 的标准数学形式、随时间反向传播（BPTT）训练算法、深层堆叠结构，以及长序列下激活值与梯度爆炸/消失的实验与理论剖析。

---

### Slide 09 · 循环神经网络（RNN）的数学定义

![Slide 09：循环神经网络（RNN）时间展开图与状态更新方程](/assets/slides/lec15/slide-09.jpg)

**循环神经网络（Recurrent Neural Networks, RNNs）**在时间维度上维护一个**隐状态（Hidden State）** $h_t$，它是当前时刻输入 $x_t$ 与上一时刻隐状态 $h_{t-1}$ 的函数；同时基于当前隐状态计算输出 $y_t$：

$$h_t = f\!\left(W_{hh} h_{t-1} + W_{hx} x_t + b_h\right)$$

$$y_t = g\!\left(W_{yh} h_t + b_y\right)$$

其中：

- $f$ 与 $g$ 分别为隐层激活函数与输出激活函数；
- $W_{hh}$、$W_{hx}$、$W_{yh}$ 为跨所有时间步共享的权重矩阵（Weights）；
- $b_h$、$b_y$ 为对应的偏置项（Bias Terms）。

幻灯片左侧展示了按时间步展开的 RNN 计算图：初始隐状态 $h_0$ 传入 $h_1$，在每个时间步 $t$，$h_t$ 同时接收来自左侧的 $h_{t-1}$ 与来自下方的输入 $x_t$，并向上输出 $y_t$，同时将更新后的隐状态继续向右传递给下一时间步。

---

### Slide 10 · 如何训练 RNN：随时间反向传播（BPTT）

![Slide 10：通过时间展开与自动微分训练 RNN 的 BPTT 伪代码](/assets/slides/lec15/slide-10.jpg)

给定长度为 $T$ 的输入序列与目标输出序列 $(x_1, \dots, x_T,\; y_1^\star, \dots, y_T^\star)$，我们可以使用**随时间反向传播（Backpropagation Through Time, BPTT）**来训练 RNN。

在现代深度学习系统中，BPTT 的实现非常直接：只需将 RNN 沿着序列长度 $T$ **展开（unroll）**为一个前向计算图，累加每个时间步的损失，然后主要依赖**自动微分（autodiff）**引擎即可自动完成对所有共享参数的梯度计算。幻灯片给出的训练伪代码如下：

```python
opt = Optimizer(params = (W_hh, W_hx, W_yh, b_h, b_y))
h[0] = 0
l = 0
for t = 1,...,T:
    h[t] = f(W_hh * h[t-1] + W_hx * x[t] + b_h)
    y[t] = g(W_yh * h[t] + b_y)
    l += Loss(y[t], y_star[t])
l.backward()
opt.step()
```

---

### Slide 11 · 堆叠多层 RNN（Stacking RNNs）

![Slide 11：多层堆叠 RNN 结构图——时间维度与网络深度二维展开](/assets/slides/lec15/slide-11.jpg)

正如普通前馈神经网络可以通过堆叠线性层增加深度一样，多个 RNN 层也可以在纵向上堆叠在一起：将一层的隐单元输出作为下一层的输入，从而构成**“深层”RNN（Deep RNNs）**。

如幻灯片右侧示意图所示：

- 底层输入序列 $x_1, x_2, x_3$ 送入第 1 层 RNN（隐状态沿时间递推 $h_0^{(1)} \to h_1^{(1)} \to h_2^{(1)} \to h_3^{(1)} \to \dots$）；
- 第 1 层每个时间步的隐状态 $h_t^{(1)}$ 向上作为第 2 层对应时间步的输入，第 2 层自身也沿时间递推（$h_0^{(2)} \to h_1^{(2)} \to h_2^{(2)} \to h_3^{(2)} \to \dots$）；
- 经过若干堆叠层（图中以垂直省略号表示）后，最终输出序列 $y_1, y_2, y_3$（注：幻灯片右上角节点文字把 $y_3$ 误印为 $y_2$）。

> **实践经验备注**：从实际应用来看，构建“非常深”（Very Deep）的 RNN 所带来的收益，往往不如在其他架构（如深层卷积网络或 Transformer）中那样显著。

---

### Slide 12 · 激活与梯度爆炸（Exploding Activations / Gradients）

![Slide 12：ReLU RNN 在略大方差初始化下隐状态范数随时间步指数爆炸曲线](/assets/slides/lec15/slide-12.jpg)

训练 RNN 面临的核心困难，与训练深层多层感知机（Deep MLP）非常相似。由于我们在长序列上展开并训练 RNN，如果权重或激活的尺度缩放不当，隐藏层激活值（以及反向传播中的梯度）将会随着序列长度**无界地指数级增长**。

幻灯片左侧的对数坐标曲线与右侧实验说明展示了一组单层 ReLU RNN 的数值现象：

- **实验设置**：单层 ReLU 激活 RNN，循环权重初始化为 $W_{hh} \sim \mathcal{N}(0, 3/n)$。回顾此前课程（Lec 06），对于 ReLU 激活函数，保持前向方差稳定的“恰当（proper）”初始化方差为 $\sigma^2 = 2/n$。
- **曲线现象**：横轴为时间步 $t \in [0, 200]$，纵轴为隐单元向量的二范数 $\|h_t\|_2$（对数坐标）。尽管初始化方差仅略高于 $2/n$，随着时间步推进，$\|h_t\|_2$ 仍单调攀升，迅速突破 $10^2$、$10^4$ 直至超过 $10^6$，产生剧烈的激活与梯度爆炸。

---

### Slide 13 · 激活与梯度消失（Vanishing Activation / Gradients）

![Slide 13：ReLU RNN 在偏小方差初始化下早期输入信息随时间步指数衰减曲线](/assets/slides/lec15/slide-13.jpg)

同理，如果循环权重稍微偏小，来自早期输入的信息就会随着时间推移迅速衰减——而**“长程依赖（long range dependencies）”**恰恰是我们在序列建模中最希望捕捉的核心规律。

幻灯片展示了对应的另一组数值实验结果：

- **实验设置**：单层 ReLU 激活 RNN，循环权重初始化为 $W_{hh} \sim \mathcal{N}(0, 1.5/n)$；**仅在时间步 $t=1$ 处提供非零输入**，后续时间步输入为零，以此观察初始输入信息随时间的衰减过程。
- **曲线现象**：横轴为时间步 $t \in [0, 200]$，纵轴为隐单元二范数 $\|h_t\|_2$（对数坐标）。曲线呈直线下降（即指数级衰减），从 $10^1$ 依次跌破 $10^{-4}$、$10^{-9}$、$10^{-14}$，在 $t \approx 185$ 至 $200$ 处降至 $10^{-19}$ 量级以下，早期输入信息几乎完全消逝。

---

### Slide 14 · 替代激活函数能解决问题吗？（Alternative Activations）

![Slide 14：Sigmoid 与 Tanh 有界激活函数曲线及其饱和区梯度消失困境](/assets/slides/lec15/slide-14.jpg)

ReLU 的一个明显问题是它的输出可以无界增长；那么，改用**有界激活函数（Bounded Activations）**（如 $\mathrm{sigmoid}$ 或 $\tanh$）能否“修复”上述问题呢？

幻灯片展示了两个常见有界激活函数在 $x \in [-5, 5]$ 上的函数图像与定义：

$$\mathrm{sigmoid}(x) = \frac{1}{1 + e^{-x}}, \qquad \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

其中 $\mathrm{sigmoid}(x) \in (0, 1)$，而 $\tanh(x) \in (-1, 1)$，两端均趋于平缓。

**结论是否定的（No）**：为了不让激活值和梯度随时间迅速消失，我们必须把权重设置得足够大；而较大的权重又必然将预激活值推入 $\mathrm{sigmoid}$ 或 $\tanh$ 的**饱和区（"saturating" regions）**。在饱和区内，激活函数的导数非常接近于 $0$，因此反向传播时**仍然会遭遇梯度消失（still have vanishing gradients）**。

---

## 三、长短期记忆网络（Long Short-Term Memory, LSTMs）

### Slide 15 · 第三部分导览：LSTMs

![Slide 15：大纲高亮第三部分——LSTMs](/assets/slides/lec15/slide-15.jpg)

进入本讲第三部分：**长短期记忆网络（LSTMs）**。本部分将分两步拆解 LSTM 单元的构造，揭示其缓解梯度消失的本质原因，并回顾其在字符级序列生成中的经典成果。

---

### Slide 16 · LSTM 第一步：拆分隐状态与细胞状态

![Slide 16：LSTM 状态拆分示意图——从单一隐状态拆分为隐状态 h_t 与细胞状态 c_t](/assets/slides/lec15/slide-16.jpg)

**长短期记忆（Long Short-Term Memory, LSTM）**单元是一种特殊形式的隐单元更新结构，旨在规避标准 RNN 的部分训练难题（原幻灯片文字误印为 "vanilla LSTMs"，实际意指 vanilla RNNs）。

**第一步（Step 1）**：将原本单一的隐单元拆分为两个分量——它们在术语上（有些令人困惑地）分别被称为**隐状态（hidden state, $h_t$）**与**细胞状态（cell state, $c_t$）**。

幻灯片底部的对比图示清晰展示了这一结构演进：

- 左侧为标准 RNN，时间步间仅传递单一状态 $h_0 \to h_1 \to h_2 \to h_3 \to \dots$；
- 经蓝色箭头变换后，右侧 LSTM 的每个时间步状态单元内部用虚线上下分隔为两部分（上为 $h_t$、下为 $c_t$），构成 $(h_0, c_0) \to (h_1, c_1) \to (h_2, c_2) \to (h_3, c_3) \to \dots$ 的双分量状态传递链。

---

### Slide 17 · LSTM 第二步：四门控更新方程

![Slide 17：LSTM 四门控更新方程与隐状态/细胞状态计算图](/assets/slides/lec15/slide-17.jpg)

**第二步（Step 2）**：采用一组非常特定的公式来更新隐状态 $h_t$ 和细胞状态 $c_t$（并顺带引入了诸如“遗忘门（forget gate）”、“输入门（input gate）”、“输出门（output gate）”等命名）：

$$\begin{bmatrix} i_t \\ f_t \\ g_t \\ o_t \end{bmatrix} = \begin{pmatrix} \mathrm{sigmoid} \\ \mathrm{sigmoid} \\ \tanh \\ \mathrm{sigmoid} \end{pmatrix} \!\left( W_{hh} h_{t-1} + W_{hx} x_t + b_h \right)$$

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t$$

$$h_t = \tanh(c_t) \circ o_t$$

其中：

- $i_t$ 为**输入门（Input Gate）**，$f_t$ 为**遗忘门（Forget Gate）**，$g_t$ 为候选细胞更新（Cell Gate / Candidate），$o_t$ 为**输出门（Output Gate）**；
- 符号 $\circ$ 表示逐元素乘积（Hadamard 积）；
- 四个门控的线性变换合并为一次矩阵运算 $W_{hh} h_{t-1} + W_{hx} x_t + b_h$，再按通道块分别施加 $\mathrm{sigmoid}$ 或 $\tanh$ 非线性激活。

对于初次接触这些公式的读者而言，这组设计乍看之下显得繁复且令人困惑（正如幻灯片右下角特意标出的 `?????`）。

---

### Slide 18 · 为什么 LSTM 能够奏效？（Why Do LSTMs Work?）

![Slide 18：红框标出细胞状态加法更新公式并解释为何 LSTM 不易发生梯度消失](/assets/slides/lec15/slide-18.jpg)

围绕“如何理解 LSTM 的工作原理”，学界和社区曾涌现出数不清的论文与博客文章（主讲人坦言，他认为其中绝大多数直觉解释并没有真正帮到理解）。

事实上，LSTM 之所以有效的关键完全集中在幻灯片中**用红框高亮标出的这一行公式**上：

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t$$

其核心机制如下：

1. **缩放叠加构造**：我们首先用 $f_t \in [0, 1]^n$ 对上一时刻的细胞状态 $c_{t-1}$ 进行按元素缩放，然后再向其**加上**一个新的增量项 $i_t \circ g_t$，以此形成当前的细胞状态 $c_t$。
2. **饱和区反而无损透传**：最为关键的是，当遗忘门 $f_t$ 的 $\mathrm{sigmoid}$ 激活进入“饱和区”并趋近于 $1$ 时，非但不会阻碍信息传播，反而会将 $c_{t-1}$ **原封不动地直接传递下去**（前向信息无损保留，反向梯度也近乎以恒等路径直接穿过）。
3. **结论**：在比传统激活 RNN **宽得多（wider）的权重范围内**，LSTM 都不会遭受严重的梯度消失问题。

---

### Slide 19 · 著名的 LSTM 历史节点：Karpathy 博客与引用量跃升

![Slide 19：Andrej Karpathy 2015 年经典博客链接与 Sepp Hochreiter 年度引用量曲线](/assets/slides/lec15/slide-19.jpg)

本页回顾了 LSTM 发展史上一篇极具影响力的著名博客文章：

- **博客链接**：[`http://karpathy.github.io/2015/05/21/rnn-effectiveness/`](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)（Andrej Karpathy 撰写于 2015 年 5 月的 *The Unreasonable Effectiveness of Recurrent Neural Networks*）。

幻灯片下方展示了 LSTM 提出者之一 **Sepp Hochreiter**（Johannes Kepler University 机器学习研究所）的 Google Scholar 年度引用量柱状图（2012–2022 年，2021 年峰值接近每年 24,000 次引用），并用箭头标出 `"Andrej's blog post"` 指向 **2015 年**的柱条——直观呈现了 2015 年这篇博客发表之后，社区对 RNN/LSTM 的关注度与相关研究引用量迎来爆发式增长的拐点。

---

### Slide 20 · 著名的 LSTM 生成案例：Linux 源码与 LaTeX 论文

![Slide 20：字符级自回归 LSTM 在 Linux 内核源码与 LaTeX 数学论文上的生成样本](/assets/slides/lec15/slide-20.jpg)

本页展示了上述博客中两个广为人知的字符级（character-by-character）自回归 LSTM 生成案例：

1. **在 Linux 内核源代码上训练的逐字符自回归模型（左图）**：模型逐字符预测下一个字符，不仅学会了英文注释语法、C 语言函数签名与变量声明，还自发掌握了缩进对齐与成对大括号的嵌套闭合。幻灯片左侧展示的生成样本原文如下：

```c
/*
 * Increment the size file of the new incorrect
 * UI_FILTER group information
 * of the size generatively.
 */
static int indicate_policy(void)
{
    int error;
    if (fd == MARN_EPT) {
        /*
         * The kernel blank will coeld it to userspace.
         */
        if (ss->segment < mem_total)
            unblock_graph_and_set_blocked();
        else
            ret = 1;
        goto bail;
    }
    segaddr = in_SB(in.addr);
    selector = seg / 16;
    setup_works = true;
    ...
```

2. **在 LaTeX 源代码上训练的模型（右图）**：右图展示了由 LSTM 逐字符生成并经 LaTeX 编译后的两页数学论文样张，包含格式工整的 `Lemma 0.1`、`Lemma 0.2`、`Lemma 0.3`、推导证明（`Proof`）环境与复杂的代数几何公式排版。

---

## 四、超越“简单”序列模型（Beyond "Simple" Sequential Models）

### Slide 21 · 第四部分导览：Beyond "Simple" Sequential Models

![Slide 21：大纲高亮第四部分——Beyond "simple" sequential models](/assets/slides/lec15/slide-21.jpg)

进入本讲第四部分：**超越“简单”序列模型（Beyond "simple" sequential models）**。在标准逐帧对齐预测之外，我们将了解如何组合多个 RNN/LSTM 模块来应对不等长翻译与全局上下文建模任务。

---

### Slide 22 · 序列到序列模型（Sequence-to-Sequence Models）

![Slide 22：用于机器翻译的序列到序列（Seq2Seq）编码器-解码器架构图](/assets/slides/lec15/slide-22.jpg)

为了直观展示 RNN/LSTM 在“简单”对齐序列预测之外的能力，考虑**跨语言机器翻译（Language Translation）**任务——源语言句子和目标语言句子的长度往往不同，词序也不一一对应。

我们可以将**两个 RNN 串联在一起**，构成经典的**序列到序列（Sequence-to-Sequence, Seq2Seq）**架构：

- **编码器（Encoder）RNN**：仅负责逐词读取源语言序列并更新隐状态，最终生成一个概括整句语义的最终隐状态（此阶段**不计算损失函数**）；
- **解码器（Decoder）RNN**：接收编码器的最终隐状态作为自身的初始隐状态，随后仅负责自回归地逐步生成目标语言序列，直至生成终止符 `<STOP>`。

幻灯片右侧示意图展示了英语到西班牙语的翻译流程（源句 5 步隐状态 $h_1 \to \dots \to h_5$，其中 $h_5$ 传递给解码器初始状态 $h_6$，再逐步递推至 $h_{11}$ 生成 6 个输出单元）：

| 阶段 | 角色与隐状态流 | 序列内容 |
| :--- | :--- | :--- |
| **编码阶段（Encoder）** | 输入推进隐状态 $h_1 \to h_2 \to h_3 \to h_4 \to h_5$（无损失） | `Translating` $\to$ `language` $\to$ `is` $\to$ `difficult` $\to$ `<STOP>` |
| **解码阶段（Decoder）** | 以 $h_5$ 初始化 $h_6$，递推 $h_6 \to \dots \to h_{11}$ 自回归输出 | `Traducir` $\to$ `un` $\to$ `idioma` $\to$ `es` $\to$ `difícil` $\to$ `<STOP>` |

---

### Slide 23 · 双向循环神经网络（Bidirectional RNNs）

![Slide 23：双向循环神经网络（Bidirectional RNN）正向与反向双层传播示意图](/assets/slides/lec15/slide-23.jpg)

标准单向 RNN 在时间步 $t$ 预测 $y_t$ 时，**只能利用截至时刻 $t$ 为止的序列信息**（即 $x_1, \dots, x_t$）：

- **有时这是理想的**：例如自回归语言模型，模型在生成当前词时绝不能提前看到未来的词；
- **但有时这是不理想的**：例如机器翻译的源句编码（以及词性标注、离线语音识别等），我们希望在每个位置都能利用**整个（"whole"）**输入序列的前后文信息。

**双向循环神经网络（Bidirectional RNNs）**通过将一个**正向运行的 RNN** 与一个**反向运行的 RNN** 堆叠组合在一起，使来自整个输入序列（过去与未来）的信息都能传播并汇聚到隐状态中。

如幻灯片左侧结构图所示：

- 第 1 层沿时间正向传递隐状态：$h_0^{(1)} \to h_1^{(1)} \to h_2^{(1)} \to h_3^{(1)} \to \dots$，逐个读取输入 $x_1, x_2, x_3$；
- 第 2 层从序列末尾的初始状态 $h_{T+1}^{(2)}$ 出发，沿时间**反向**传递隐状态：$\dots \to h_3^{(2)} \to h_2^{(2)} \to h_1^{(2)}$；
- 两路信息融合后继续向上传递（经垂直省略号）输出 $y_1, y_2, y_3$（注：幻灯片左上角节点文字同样将 $y_3$ 误印为 $y_2$），从而让任意时间步的预测都能融合全局上下文。
