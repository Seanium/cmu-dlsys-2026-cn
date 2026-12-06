本讲为 CMU 10-414 / 10-714（Deep Learning Systems: Algorithms and Implementation）第 15 讲——**序列建模与循环神经网络**（Sequence Modeling and Recurrent Networks），基于 Fall 2022 课程讲义（J. Zico Kolter 主讲，与 Tianqi Chen 联合授课）。课程此前讨论的模型均基于样本独立同分布（i.i.d.）假设；本讲正式引入具有时间与顺序依赖的序列建模范式，依次覆盖典型序列任务、循环神经网络（RNN）及其随时间反向传播（BPTT）训练算法、深层堆叠与激活/梯度爆炸和消失问题、长短期记忆网络（LSTM）的门控机制与历史实例，以及序列到序列（Seq2Seq）与双向循环网络（Bidirectional RNN）等扩展架构。

---

## 课程开篇与大纲

### Slide 01 · 课程标题页

![Slide 01：课程标题页](/assets/slides/lec15/slide-01.jpg)

- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Sequence Modeling and Recurrent Networks（序列建模与循环神经网络）
- **学期与讲师**：Fall 2022，J. Zico Kolter（本讲主讲，原文标注 "this time"）与 Tianqi Chen，Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 课程大纲（Outline）

![Slide 02：课程大纲](/assets/slides/lec15/slide-02.jpg)

本讲大纲包含四个部分：

1. **序列建模**（Sequence modeling）
2. **循环神经网络**（Recurrent neural networks）
3. **长短期记忆网络**（LSTMs）
4. **超越“简单”序列模型**（Beyond "simple" sequential models）

---

## 一、序列建模（Sequence Modeling）

### Slide 03 · 章节导览：序列建模

![Slide 03：大纲——序列建模](/assets/slides/lec15/slide-03.jpg)

大纲高亮第一部分：**序列建模**（Sequence modeling），其余三部分（Recurrent neural networks、LSTMs、Beyond "simple" sequential models）呈浅灰色置灰。本部分引入序列依赖问题，并结合词性标注、语音转文本和自回归预测三类任务说明上下文信息的作用。

---

### Slide 04 · 序列建模任务（Sequence Modeling Tasks）

![Slide 04：序列建模任务](/assets/slides/lec15/slide-04.jpg)

- 在课程此前讨论的示例中，我们做预测时都假设每一组输入-输出对 $(x^{(i)}, y^{(i)})$ 是**独立同分布**（independent identically distributed, i.i.d.）的。
- 但在实际应用中，许多任务的输入/输出对是以特定**顺序**（*sequence*）给出的，我们必须利用关于这一序列的上下文信息来辅助预测。

幻灯片底部的图示展示了序列建模的两种常见数学记法，并以蓝色向右箭头表示两者的等价转换（箭头下方注释：`or more commonly, denoting x_t as a whole vector`，即“或更常见地，将 $x_t$ 表示为一个完整向量”）：

- **左侧上标记法**：底部输入节点沿序列顺序横向相连 $x^{(1)} \to x^{(2)} \to x^{(3)} \to \dots$，每个输入节点向上分别指向对应输出 $y^{(1)}, y^{(2)}, y^{(3)}$。
- **右侧下标记法**：更常采用时间步下标表示单个时间步的完整输入向量与对应输出，即 $x_1 \to x_2 \to x_3 \to \dots$，每个时间步分别向上输出 $y_1, y_2, y_3$。

---

### Slide 05 · 示例：词性标注（Part of Speech Tagging）

![Slide 05：词性标注示例](/assets/slides/lec15/slide-05.jpg)

给定一个单词序列，判定序列中每一个单词的**词性**（part of speech）。

幻灯片中部图示给出了英文句子 `The quick brown fox jumped` 的序列标注结构：底部五个单词节点按顺序依次向右相连（`The` $\to$ `quick` $\to$ `brown` $\to$ `fox` $\to$ `jumped`），每个单词节点向上指向对应的 Penn Treebank 词性标签：

| 时间步 $t$ | $1$ | $2$ | $3$ | $4$ | $5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **输入单词** $x_t$ | `The` | `quick` | `brown` | `fox` | `jumped` |
| **输出词性** $y_t$ | `DT`（限定词） | `JJ`（形容词） | `JJ`（形容词） | `NN`（单数名词） | `VBD`（动词过去式） |

- 一个单词的词性取决于它所处的**上下文语境**（context），而不仅仅取决于该单词本身。

---

### Slide 06 · 示例：语音转文本（Speech to Text）

![Slide 06：语音转文本示例](/assets/slides/lec15/slide-06.jpg)

给定一段音频信号（甚至假设我们已经预先知道单词边界，并将每一段音频映射为一个固定长度的向量描述符），确定其对应的**文字转录**（transcription）。

幻灯片中部展示了一段位于灰色背景上的蓝色语音波形图，由 5 条黑色竖直虚线按词边界切分为 6 个音频片段，上方依次标出每个片段对应的转录单词：`Deep` | `Learning` | `Systems` | `Algorithms` | `and` | `Implementation`。

- 同样地，单词所处的上下文语境在语音识别中极其重要（例如，任何糟糕的语音识别系统都可能把发音相近的 `"recognize speech"` 错听成 `"wreck a nice beach"`——“毁掉一片美丽的海滩”）。

---

### Slide 07 · 示例：自回归预测（Autoregressive Prediction）

![Slide 07：自回归预测示例](/assets/slides/lec15/slide-07.jpg)

**自回归预测**（Autoregressive prediction）是序列预测中的一种特殊情形：在每个时间步，模型要预测的目标元素正是**序列中的下一个元素**（即 $y_t^\star = x_{t+1}$）。

幻灯片中部图示展示了自回归语言建模的错位一步预测结构：底部输入单词按序列向右相连（`The` $\to$ `quick` $\to$ `brown` $\to$ `fox` $\to$ `jumped`），每个节点向上指向其下一个词的预测目标：

| 时间步 $t$ | $1$ | $2$ | $3$ | $4$ | $5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **输入序列** $x_t$ | `The` | `quick` | `brown` | `fox` | `jumped` |
| **预测目标** $y_t^\star$ | `quick` | `brown` | `fox` | `jumped` | `over` |

- 这种建模范式在**时间序列预测**（time series forecasting）、**语言建模**（language modeling）以及其他诸多序列生成任务中极为常见。

---

## 二、循环神经网络（Recurrent Neural Networks）

### Slide 08 · 章节导览：循环神经网络

![Slide 08：大纲——循环神经网络](/assets/slides/lec15/slide-08.jpg)

大纲高亮第二部分：**循环神经网络**（Recurrent neural networks），其余三部分置灰。本部分给出 RNN 的递推公式、BPTT 训练流程、深层堆叠结构，以及长序列下激活值与梯度的爆炸/消失分析。

---

### Slide 09 · 循环神经网络（Recurrent Neural Networks）

![Slide 09：循环神经网络结构与公式](/assets/slides/lec15/slide-09.jpg)

**循环神经网络**（Recurrent neural networks, RNNs）随时间维护一个**隐状态**（hidden state），该隐状态是当前时刻输入与上一时刻隐状态的函数：

$$h_t = f(W_{hh} h_{t-1} + W_{hx} x_t + b_h)$$

$$y_t = g(W_{yh} h_t + b_y)$$

其中：

- $f$ 与 $g$ 为**激活函数**（activation functions）；
- $W_{hh}$、$W_{hx}$、$W_{yh}$ 为跨时间步共享的**权重矩阵**（weights）；
- $b_h$、$b_y$ 为**偏置项**（bias terms）。

幻灯片左侧给出了按时间步展开的 RNN 计算图：初始隐状态 $h_0$ 向右传入 $h_1$，随后隐状态沿时间轴依次递推 $h_1 \to h_2 \to h_3 \to \dots$；在每个时间步 $t \in \{1, 2, 3, \dots\}$，隐状态 $h_t$ 从下方接收当前输入 $x_t$，并向上计算输出 $y_t$。

---

### Slide 10 · 如何训练 RNN（How to Train Your RNN）

![Slide 10：通过 BPTT 训练 RNN](/assets/slides/lec15/slide-10.jpg)

给定一组长度为 $T$ 的输入序列与目标输出序列 $(x_1, \dots, x_T, y_1^\star, \dots, y_T^\star)$，我们可以使用**随时间反向传播**（backpropagation through time, BPTT）来训练 RNN。在现代深度学习框架中，这一过程本质上只是沿着序列长度将 RNN 展开（unrolling）为前向计算图，然后主要依赖**自动微分**（autodiff）完成反向传播求导。

幻灯片给出的训练伪代码如下：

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

由于所有时间步共享同一组参数 `(W_hh, W_hx, W_yh, b_h, b_y)`，调用 `l.backward()` 后，自动微分引擎会自动沿展开的计算图反向累积每个时间步对共享参数的梯度，最后由 `opt.step()` 执行参数更新。

---

### Slide 11 · 堆叠多层 RNN（Stacking RNNs）

![Slide 11：堆叠多层 RNN](/assets/slides/lec15/slide-11.jpg)

- 与普通前馈神经网络一样，可以将多个 RNN 层堆叠在一起，把一层的隐单元输出作为下一层的输入，从而构成“**深层**”RNN（"deep" RNNs）。
- 从实践角度来看，构建“**非常深**”（"very deep"）的 RNN 往往不如在其他架构中那样具有显著价值。

幻灯片右侧的多层堆叠 RNN 结构图展示了时间维度与网络深度的二维展开：

- 底部输入序列 $x_1, x_2, x_3$ 分别向上进入第 1 层隐状态 $h_1^{(1)}, h_2^{(1)}, h_3^{(1)}$，第 1 层自身从 $h_0^{(1)}$ 起沿时间横向递推：$h_0^{(1)} \to h_1^{(1)} \to h_2^{(1)} \to h_3^{(1)} \to \dots$；
- 第 1 层各时刻的隐状态 $h_t^{(1)}$ 向上作为第 2 层对应时刻的输入，第 2 层同样从 $h_0^{(2)}$ 起沿时间横向递推：$h_0^{(2)} \to h_1^{(2)} \to h_2^{(2)} \to h_3^{(2)} \to \dots$；
- 再向上经竖直省略号表示其余堆叠层，最终输出 $y_1, y_2, y_3$（注：原幻灯片右上角将第 3 个输出节点 $y_3$ 误印为 $y_2$）。

---

### Slide 12 · 激活与梯度爆炸（Exploding Activations/Gradients）

![Slide 12：激活与梯度爆炸](/assets/slides/lec15/slide-12.jpg)

- 训练 RNN 所面临的挑战与训练深层多层感知机（deep MLP）非常相似。
- 由于我们在长序列上训练 RNN，如果 RNN 的权重或激活尺度设置不当，隐藏层激活值（以及相应的反向传播梯度）就会随序列长度**无界增长**（grow unboundedly）。

幻灯片下方展示了单层 ReLU RNN 的数值实验与曲线：

- **右侧实验配置**：使用 ReLU 激活函数的单层 RNN，循环权重初始化为 $W_{hh} \sim \mathcal{N}(0, 3/n)$。回顾前序课程（初始化分析），对于 ReLU 激活函数，维持前向方差稳定的“恰当”（"proper"）初始化方差应为 $\sigma^2 = 2/n$。
- **左侧曲线现象**：横轴为时间步 `Time step t`（$0$ 至 $200$），纵轴为隐单元二范数 `Norm of hidden unit` $\|h_t\|_2$（对数刻度，标注 $10^2$、$10^4$、$10^6$）。即便初始化方差仅略高于 $2/n$，$\|h_t\|_2$ 仍随时间步近似呈指数级单调飙升，至 $t = 200$ 时超过 $10^6$，引发严重的激活与梯度爆炸。

---

### Slide 13 · 激活与梯度消失（Vanishing Activation/Gradients）

![Slide 13：激活与梯度消失](/assets/slides/lec15/slide-13.jpg)

同理，如果权重过小，来自早期输入的信息就会随时间迅速衰减——而**长程依赖**（"long range" dependencies）恰恰是我们使用序列模型最希望建模的核心关系。

幻灯片下方展示了权重偏小情形下的对比实验：

- **右侧实验配置**：使用 ReLU 激活函数的单层 RNN，循环权重初始化为 $W_{hh} \sim \mathcal{N}(0, 1.5/n)$；此处**仅在时间步 $1$ 提供非零输入**，以观测关于该初始输入的信息如何随时间衰减。
- **左侧曲线现象**：横轴为时间步 `Time step t`（$0$ 至 $200$），纵轴为隐单元二范数 $\|h_t\|_2$（对数刻度，标注 $10^1$、$10^{-4}$、$10^{-9}$、$10^{-14}$、$10^{-19}$）。曲线在对数坐标下几乎呈一条直线向下衰减，至 $t \approx 185$ 时已跌破 $10^{-19}$ 并触底消失，早期输入携带的信息在长序列中几乎完全丢失。

---

### Slide 14 · 替代激活函数（Alternative Activations）

![Slide 14：替代激活函数](/assets/slides/lec15/slide-14.jpg)

ReLU 的一个显而易见的问题是其输出可以无界增长；那么，改用**有界激活函数**（bounded activations）能否“修复”上述问题？

幻灯片中部并排展示了两种经典有界激活函数在 $x \in [-5, 5]$ 上的函数曲线与数学定义：

$$\mathrm{sigmoid}(x) = \frac{1}{1 + e^{-x}}, \qquad \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

- **左图**：$\mathrm{sigmoid}(x)$ 的值域为 $(0, 1)$，在 $x = 0$ 处取 $0.5$，在 $x \to \pm 5$ 处曲线趋于平缓。
- **右图**：$\tanh(x)$ 的值域为 $(-1, 1)$，过原点 $(0, 0)$，在 $x \to \pm 5$ 处同样迅速趋于平缓。

**结论是否定的（No）**：为了构造足够大的权重以避免激活值和梯度消失，预激活值必然会落入激活函数的**饱和区**（"saturating" regions），而在饱和区内激活函数的导数极其微小 $\Longrightarrow$ **仍然会遭遇梯度消失**（still have vanishing gradients）。

---

## 三、长短期记忆网络（LSTMs）

### Slide 15 · 章节导览：LSTMs

![Slide 15：大纲——LSTMs](/assets/slides/lec15/slide-15.jpg)

大纲高亮第三部分：**长短期记忆网络**（LSTMs），其余三部分置灰。本部分拆解 LSTM 单元的状态划分与门控更新方程，说明其缓解梯度消失的本质机制，并展示经典的字符级序列生成案例。

---

### Slide 16 · 长短期记忆网络：第一步（拆分隐状态与细胞状态）

![Slide 16：LSTM 第一步——拆分隐状态与细胞状态](/assets/slides/lec15/slide-16.jpg)

**长短期记忆**（Long short term memory, LSTM）单元是一种特殊形式的隐单元更新方式，可以规避标准 RNN 的（部分）训练问题（注：原幻灯片将 "vanilla RNNs" 笔误写作 "vanilla LSTMs"）。

- **第一步（Step 1）**：将隐单元拆分为两个分量，它们被（有些令人困惑地）分别称为**隐状态**（*hidden state*）与**细胞状态**（*cell state*）。

幻灯片底部图示通过蓝色向右箭头对比了标准 RNN 与 LSTM 的状态结构：

- **左侧标准 RNN**：时间步之间仅传递单一隐状态 $h_0 \to h_1 \to h_2 \to h_3 \to \dots$，接收输入 $x_1, x_2, x_3$ 并输出 $y_1, y_2, y_3$。
- **右侧 LSTM**：每个时间步的状态单元由一条水平虚线划分为上下两部分，上方为隐状态 $h_t$，下方为细胞状态 $c_t$，沿时间步共同传递 $(h_0, c_0) \to (h_1, c_1) \to (h_2, c_2) \to (h_3, c_3) \to \dots$。

---

### Slide 17 · 长短期记忆网络：第二步（门控更新方程）

![Slide 17：LSTM 第二步——门控更新方程](/assets/slides/lec15/slide-17.jpg)

- **第二步（Step 2）**：采用一组非常特定的公式来更新隐状态 $h_t$ 和细胞状态 $c_t$（并顺带引入了诸如“遗忘门（forget gate）”、“输入门（input gate）”、“输出门（output gate）”等名称）：

$$\begin{bmatrix} i_t \\ f_t \\ g_t \\ o_t \end{bmatrix} = \begin{pmatrix} \mathrm{sigmoid} \\ \mathrm{sigmoid} \\ \tanh \\ \mathrm{sigmoid} \end{pmatrix} \!\left( W_{hh} h_{t-1} + W_{hx} x_t + b_h \right)$$

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t$$

$$h_t = \tanh(c_t) \circ o_t$$

其中：

- $i_t$ 为**输入门**（input gate），$f_t$ 为**遗忘门**（forget gate），$g_t$ 为候选细胞更新项（gate / candidate），$o_t$ 为**输出门**（output gate）；
- 符号 $\circ$ 表示逐元素乘积（Hadamard 积）；
- 四个门控的线性投影合并在同一次矩阵乘法 $W_{hh} h_{t-1} + W_{hx} x_t + b_h$ 中完成，再按块分别施加 $\mathrm{sigmoid}$ 或 $\tanh$ 激活。

幻灯片左侧延续了 Slide 16 的 LSTM 时间展开示意图（每步传递 $(h_t, c_t)$、接收 $x_t$、输出 $y_t$），右侧公式下方特意标出 `?????`，形象反映初次接触这组复杂门控方程时的直觉困惑。

---

### Slide 18 · 为什么 LSTM 有效？（Why Do LSTMs Work?）

![Slide 18：LSTM 有效性的核心原因](/assets/slides/lec15/slide-18.jpg)

关于“理解 LSTM 如何工作”的论文和博客文章似乎无穷无尽（主讲人坦言，他认为其中大多数并没有多大帮助）。

幻灯片左侧重新列出 LSTM 的三行更新公式，并用**红色方框**高亮圈出第二行细胞状态更新方程，右侧文本以黑色箭头直指这一红框：

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t$$

**关键就在于这一行**（The key is this line here）：

- 我们先对上一时刻的细胞状态 $c_{t-1}$ 进行缩放（记住 $f_t \in [0, 1]^n$），再向其**加上**一个增量项 $i_t \circ g_t$，以此构造 $c_t$；
- 最为关键的是，当遗忘门 $f_t$ 的 $\mathrm{sigmoid}$ 激活在 $1$ 处进入“饱和”状态时，它不会扼杀信号，反而会将 $c_{t-1}$ **原封不动地直接传递过去**（pass through $c_{t-1}$ untouched）；
- $\Longrightarrow$ 因此，在比传统 RNN **更宽范围**（wide(r) range）的权重取值下，LSTM 都不会遭受梯度消失问题。

---

### Slide 19 · 著名的 LSTM 案例：Karpathy 博客与引用拐点

![Slide 19：Karpathy 博客与 Sepp Hochreiter 年度引用量](/assets/slides/lec15/slide-19.jpg)

本页回顾了 LSTM 发展史上一篇极具影响力的著名博客文章：

- **博客链接**：[`http://karpathy.github.io/2015/05/21/rnn-effectiveness/`](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)（Andrej Karpathy 于 2015 年 5 月发表的 *The Unreasonable Effectiveness of Recurrent Neural Networks*）。

幻灯片下方展示了 LSTM 共同提出者 **Sepp Hochreiter**（Johannes Kepler University, Institute for Machine Learning，研究领域标注为 Machine Learning、Deep Learning、Artificial Intelligence）的 Google Scholar 个人主页与年度引用量柱状图（`Citations per year`，横轴涵盖 2012–2022 年，纵轴刻度 0 至 24,000，2021 年峰值接近 24,000 次）。图中用黑色箭头将文字 `"Andrej's blog post"` 指向 **2015 年**对应的柱条——直观呈现了 2015 年这篇博客发布后，LSTM 的研究热度与引用量随时间爆发式增长的历史拐点。

---

### Slide 20 · 著名的 LSTM 生成样本：Linux 源码与 LaTeX 论文

![Slide 20：字符级 LSTM 生成的 Linux 源码与 LaTeX 论文](/assets/slides/lec15/slide-20.jpg)

本页展示了上述博客中两个经典的**逐字符自回归模型**（character-by-character autoregressive model）生成样本：

1. **在 Linux 源代码上训练的逐字符自回归模型生成结果（左图蓝色代码框）**：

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

尽管代码注释与函数逻辑并不具备真实的内核含义，但模型仅通过逐字符预测，就自发学会了 C 语言块注释语法、函数声明、嵌套 `if`/`else` 分支、`goto` 语句、结构体指针访问、代码缩进以及成对大括号的正确闭合。

2. **在 LaTeX 源代码上训练的模型生成结果（右图两页论文截图，底部注释：`... trained on Latex source code`）**：

右图展示了由逐字符 LSTM 生成并可直接编译排版的代数几何风格数学论文样张，包含结构工整的 `Lemma 0.1`、`Lemma 0.2`、`Lemma 0.3`、证明环境（`Proof.` 与证毕符号 $\square$）、居中数学公式（如 $S = \mathrm{Spec}(R) = U \times_X U \times_X U$、$U = \bigcup U_i \times_{S_i} U_i$、$D(\mathcal{O}_{X'}) = \mathcal{O}_X(D)$）以及未定义标签产生的交叉引用占位符（如 `Lemma ??`）。

---

## 四、超越“简单”序列模型（Beyond "Simple" Sequential Models）

### Slide 21 · 章节导览：超越“简单”序列模型

![Slide 21：大纲——超越“简单”序列模型](/assets/slides/lec15/slide-21.jpg)

大纲高亮第四部分：**超越“简单”序列模型**（Beyond "simple" sequential models），前三部分置灰。本部分介绍如何通过组合多个 RNN/LSTM 模块来解决不等长序列翻译与双向上下文建模问题。

---

### Slide 22 · 序列到序列模型（Sequence-to-Sequence Models）

![Slide 22：序列到序列模型](/assets/slides/lec15/slide-22.jpg)

- 为了简要展示 RNN/LSTM 在“简单”对齐序列预测之外还能完成哪些任务，考虑**跨语言机器翻译**（translate between languages）任务。
- 我们可以将**两个 RNN 串联在一起**：第一个 RNN “仅”负责处理输入序列并生成一个最终隐状态（即该阶段没有损失函数）；随后第二部分接收该隐状态作为自身的初始隐状态，并“仅”负责生成目标序列。

幻灯片右侧架构图展示了英语翻译为西班牙语的**序列到序列**（Sequence-to-Sequence, Seq2Seq）前向流程：

- **下半部（编码阶段）**：逐词输入源句及终止标记，依次向上传入并横向递推隐状态 $h_1 \to h_2 \to h_3 \to h_4 \to h_5$（无输出与损失计算）。
- **状态桥接**：一条折线箭头从编码器最终隐状态 $h_5$ 的顶部引出，连接到解码器首个隐状态 $h_6$ 的底部，将整句源语言语义传入解码阶段。
- **上半部（解码阶段）**：解码器隐状态沿 $h_6 \to h_7 \to h_8 \to h_9 \to h_{10} \to h_{11}$ 递推，并分别向上输出目标译文单词直至 `<STOP>`。

| 阶段 | 隐状态递推路径 | 序列内容 |
| :--- | :--- | :--- |
| **编码器（输入序列，5 步）** | $h_1 \to h_2 \to h_3 \to h_4 \to h_5$（无损失） | `Translating` $\to$ `language` $\to$ `is` $\to$ `difficult` $\to$ `<STOP>` |
| **解码器（输出序列，6 步）** | $h_5$ 传入 $h_6$，递推 $h_6 \to h_7 \to h_8 \to h_9 \to h_{10} \to h_{11}$ | `Traducir` $\to$ `un` $\to$ `idioma` $\to$ `es` $\to$ `difícil` $\to$ `<STOP>` |

---

### Slide 23 · 双向循环神经网络（Bidirectional RNNs）

![Slide 23：双向循环神经网络](/assets/slides/lec15/slide-23.jpg)

标准 RNN 在预测 $y_t$ 时**只能**（*only*）利用截至时刻 $t$ 为止的序列信息：

- **有时这是合乎预期的**：例如自回归模型（autoregressive models），预测当前元素时不能提前看到未来信息；
- **但有时这是不合乎预期的**：例如语言翻译（language translation），在编码阶段我们希望利用“**整个**”（"whole"）输入序列的上下文信息。

**双向循环神经网络**（Bi-directional RNNs）：将一个**正向运行的 RNN** 与一个**反向运行的 RNN** 堆叠在一起，使来自整个序列的信息都能传播到隐状态中。

幻灯片左侧结构图展示了双向堆叠的计算流：

- **第 1 层（正向 RNN）**：底部输入 $x_1, x_2, x_3$ 向上进入第 1 层，隐状态从初始状态 $h_0^{(1)}$ 出发沿时间正向传递：$h_0^{(1)} \to h_1^{(1)} \to h_2^{(1)} \to h_3^{(1)} \to \dots$；
- **第 2 层（反向 RNN）**：接收来自第 1 层各时间步的隐状态 $h_t^{(1)}$，同时其自身隐状态从序列末端初始状态 $h_{T+1}^{(2)}$ 出发沿时间**反向**传递：$h_{T+1}^{(2)} \to \dots \to h_3^{(2)} \to h_2^{(2)} \to h_1^{(2)}$；
- **输出层**：第 2 层隐状态再向上经竖直省略号传入后续层，最终输出 $y_1, y_2, y_3$（注：原幻灯片左上角同样将第 3 个输出节点 $y_3$ 误印为 $y_2$），从而使每个时间步的表示都能聚合来自整个序列的前后文信息。
