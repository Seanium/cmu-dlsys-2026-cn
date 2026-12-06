本讲（Lecture 15）由 CMU 10-414 / 10-714（Deep Learning Systems）课程团队讲授（2026 秋季由 Tim Dettmers 授课，核心幻灯片源自 J. Zico Kolter 与 Tianqi Chen），正式开启课程第三模块——**序列建模与循环神经网络（Sequence Modeling and Recurrent Networks）**。此前课程所讨论的视觉与全连接模型默认样本独立同分布（i.i.d.），而本讲系统引入了具有时间/顺序依赖的数据建模范式，涵盖序列建模典型任务、标准循环神经网络（RNN）及其随时间反向传播（BPTT）训练机制、深层堆叠与梯度爆炸/消失的数学根源、长短期记忆网络（LSTM）的门控状态设计，以及序列到序列（Seq2Seq）与双向循环网络（Bidirectional RNN）等扩展架构。

---

## 课程大纲

本讲围绕以下四个部分展开（对应 Slides 1–3）：

1. **序列建模（Sequence Modeling）**：打破独立同分布假设，梳理词性标注、语音转文本与自回归预测等典型任务。
2. **循环神经网络（Recurrent Neural Networks, RNNs）**：隐状态递推公式、随时间反向传播（BPTT）、多层堆叠，以及长序列训练中的激活/梯度爆炸与消失困境。
3. **长短期记忆网络（Long Short-Term Memory, LSTMs）**：隐状态与细胞状态分离、四门控更新方程、为何 LSTM 能缓解梯度消失，以及经典的字符级代码/文档生成实例。
4. **超越“简单”序列模型（Beyond "Simple" Sequential Models）**：序列到序列（Seq2Seq）编码器-解码器框架与双向循环神经网络（Bidirectional RNN）。

---

## 一、序列建模任务（Sequence Modeling Tasks）

### 1.1 从独立同分布到序列依赖（Slide 4）

在课程此前讨论的大多数示例中，我们在做预测时都隐含了一个核心假设：每一对输入与输出 $(x_i, y_i)$ 都是**独立同分布（independent and identically distributed, i.i.d.）**的。

然而在实际工程与科学场景中，大量任务的输入/输出对是以**特定顺序（sequence）**给出的：

$$(x_1, y_1),\; (x_2, y_2),\; \dots,\; (x_T, y_T)$$

其中每个时间步的输入 $x_t$ 通常表示为一个完整的特征向量（例如词嵌入向量或音频帧描述符）。在这类任务中，不能孤立地仅凭当前输入 $x_t$ 预测 $y_t$，而必须利用序列上下文信息辅助当前时刻的预测。

### 1.2 典型任务示例一：词性标注（Part of Speech Tagging，Slide 5）

给定一个由单词组成的句子序列，目标是为序列中的每一个单词判定其对应的**词性（Part of Speech, POS）**。

同一个单词在不同语境下可能具有截然不同的词性（例如动词或名词），因此一个词的词性不仅取决于该词本身，还高度依赖其所处的上下文语境。例如对句子 `"The quick brown fox jumped"` 进行逐词标注：

| 时间步 $t$ | $t=1$ | $t=2$ | $t=3$ | $t=4$ | $t=5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **输入词 $x_t$** | `The` | `quick` | `brown` | `fox` | `jumped` |
| **输出词性 $y_t$** | `DT`（限定词） | `JJ`（形容词） | `JJ`（形容词） | `NN`（单数名词） | `VBD`（动词过去式） |

### 1.3 典型任务示例二：语音转文本（Speech to Text，Slide 6）

给定一段连续的音频信号（即便先做一个简化假设：我们已经知道每个单词的起止边界，并将每个音频片段映射为一个固定长度的特征向量描述符），目标是输出对应的文字转录结果。

![Lecture 15 Slide 6：语音转文本（Speech to Text）示例——将连续语音波形按词边界切分并映射为“Deep Learning Systems Algorithms and Implementation”的序列转录，并说明语境对消歧的重要性](/assets/images/lec15_s06.png)

同样地，单词之间的上下文语境在语音识别中至关重要。如果缺乏强有力的序列语言上下文建模，糟糕的语音识别系统很容易把发音极其相近的 `"recognize speech"` 误识别为 `"wreck a nice beach"`。

### 1.4 典型任务示例三：自回归预测（Autoregressive Prediction，Slide 7）

**自回归预测（Autoregressive Prediction）**是序列预测中一种尤为重要的特例：在每个时间步 $t$，模型要预测的目标输出正是**序列中的下一个元素**（即 $y_t^\star = x_{t+1}$）。

自回归范式广泛应用于时间序列预测（Time Series Forecasting）、语言建模（Language Modeling）以及其他各类序列生成场景。例如在逐词语言建模中，输入与目标预测之间形成错位一步的对应关系：

| 时间步 $t$ | $t=1$ | $t=2$ | $t=3$ | $t=4$ | $t=5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **输入序列 $x_t$** | `The` | `quick` | `brown` | `fox` | `jumped` |
| **目标输出 $y_t^\star$** | `quick` | `brown` | `fox` | `jumped` | `over` |

---

## 二、循环神经网络（Recurrent Neural Networks, RNNs）

### 2.1 RNN 的数学定义（Slides 8–9）

**循环神经网络（Recurrent Neural Network, RNN）**通过在时间维度上维护一个**隐状态（Hidden State）** $h_t$ 来聚合历史序列信息。当前时刻的隐状态 $h_t$ 是上一时刻隐状态 $h_{t-1}$ 与当前时刻输入 $x_t$ 的函数；而当前时刻的输出预测 $y_t$ 则由当前隐状态 $h_t$ 变换得到：

$$h_t = f\!\left(W_{hh} h_{t-1} + W_{hx} x_t + b_h\right)$$

$$y_t = g\!\left(W_{yh} h_t + b_y\right)$$

其中：

- $f$ 与 $g$ 分别为隐层激活函数与输出激活函数；
- $W_{hh}$、$W_{hx}$、$W_{yh}$ 为跨所有时间步共享的权重矩阵；
- $b_h$、$b_y$ 为对应的偏置项（Bias Terms）。

### 2.2 如何训练 RNN：随时间反向传播（BPTT，Slide 10）

给定长度为 $T$ 的输入序列与目标输出序列 $(x_1, \dots, x_T,\; y_1^\star, \dots, y_T^\star)$，我们可以使用**随时间反向传播（Backpropagation Through Time, BPTT）**来训练 RNN。

在现代深度学习系统（如 Needle、PyTorch）中，BPTT 的实现本质上非常直接：只需将 RNN 沿着序列长度 $T$ **展开（unroll）**为一个前向计算图，累加每个时间步的损失，然后主要依赖**自动微分（autodiff）**引擎即可自动完成对共享参数的梯度计算。幻灯片给出的完整训练伪代码如下：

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

### 2.3 堆叠多层 RNN（Stacking RNNs，Slide 11）

正如普通前馈神经网络可以通过堆叠线性层增加深度一样，多个 RNN 层也可以在纵向上堆叠在一起：将第 $\ell$ 层在每个时间步的隐单元输出 $h_t^{(\ell)}$ 作为第 $\ell+1$ 层在对应时间步的输入，从而构成**“深层”RNN（Deep RNNs）**。

![Lecture 15 Slide 11：多层堆叠 RNN 结构图——底层输入序列 $x_1, x_2, x_3$ 经由第 1 层隐状态 $h_t^{(1)}$ 传递至第 2 层隐状态 $h_t^{(2)}$ 直至输出层 $y_t$，形成时间与深度二维展开的计算网络](/assets/images/lec15_s11.png)

> **实践经验备注**：从工程实践来看，构建“非常深”（Very Deep）的 RNN 所带来的收益，往往不如在其他架构（如深层卷积网络或 Transformer）中那样显著。

### 2.4 激活与梯度爆炸（Exploding Activations / Gradients，Slide 12）

训练 RNN 面临的核心困难，与训练极深的多层感知机（Deep MLP）本质上是相似的：由于我们需要在很长的序列上展开并训练 RNN，相当于构造了一个深度高达 $T$ 的网络（且每层重复乘以同一个循环权重 $W_{hh}$）。

如果 RNN 的权重或激活缩放不当，隐藏层激活值（以及反向传播中的梯度）将会随着序列长度 $T$ **无界地指数级增长**。

幻灯片展示了一组单层 ReLU RNN 的数值实验结果：

- **实验设置**：单层 ReLU 激活 RNN，循环权重初始化为 $W_{hh} \sim \mathcal{N}(0, 3/n)$（回顾 Lec 06：ReLU 激活下保持方差不变的“恰当”初始化方差为 Kaiming 初始化 $\sigma^2 = 2/n$）。
- **实验现象**：在时间步 $t \in [0, 200]$ 上观察隐状态向量的二范数 $\|h_t\|_2$，尽管权重方差仅略高于 $2/n$，隐状态范数依然随着时间步迅速突破 $10^2$、$10^4$ 直至超过 $10^6$，发生剧烈的激活与梯度爆炸。

### 2.5 激活与梯度消失（Vanishing Activations / Gradients，Slide 13）

相反地，如果循环权重的尺度稍微偏小，来自早期输入的信息就会随着时间推移迅速衰减——而**长程依赖（Long-Range Dependencies）**恰恰是我们在序列建模中最希望捕捉的核心信息。

幻灯片展示了对应的另一组 ReLU RNN 数值实验结果：

- **实验设置**：单层 ReLU 激活 RNN，循环权重初始化为 $W_{hh} \sim \mathcal{N}(0, 1.5/n)$；**仅在时间步 $t=1$ 处提供非零输入**，后续时间步输入为零，以此观察初始输入信息随时间的衰减过程。
- **实验现象**：在时间步 $t \in [0, 200]$ 上，隐状态范数 $\|h_t\|_2$ 从 $10^1$ 一路指数衰减，依次跌破 $10^{-4}$、$10^{-9}$、$10^{-14}$，到 $t=200$ 时降至 $10^{-19}$ 量级，早期输入的信息几乎完全湮灭。

### 2.6 替代激活函数能解决问题吗？（Alternative Activations，Slide 14）

一个很自然的想法是：ReLU 的一个明显缺陷是它在正半轴无界，可能导致激活无限增长；那么改用**有界激活函数**（例如 $\tanh$ 或 $\mathrm{sigmoid}$）能否“修复”这个问题？

$$\mathrm{sigmoid}(x) = \frac{1}{1 + e^{-x}}, \qquad \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

其中在 $x \in [-5, 5]$ 区间内，$\mathrm{sigmoid}(x) \in (0, 1)$ 而 $\tanh(x) \in (-1, 1)$，两端均趋于水平饱和。

**结论是否定的（No）**：尽管有界激活阻止了前向激活值的无界爆炸，但为了避免激活和梯度在时间步间迅速衰减，我们不得不把权重设置得足够大；而较大的权重又会把激活前的数值推入 $\tanh$ 或 $\mathrm{sigmoid}$ 的**饱和区（Saturating Regions）**。在饱和区内，激活函数的导数极其接近于 $0$，因此在反向传播时**仍然会遭遇严重的梯度消失问题**。

---

## 三、长短期记忆网络（Long Short-Term Memory, LSTMs）

### 3.1 步骤一：拆分隐状态与细胞状态（Slides 15–16）

**长短期记忆网络（Long Short-Term Memory, LSTM）**单元是一种特殊形式的隐单元更新机制，旨在规避标准（Vanilla）RNN 的部分训练难题（原幻灯片文字误印为 "vanilla LSTMs"，实际指 vanilla RNNs）。

**第一步**：将原本单一的隐单元拆分为两个分量——它们在术语上（有些令人困惑地）分别被称为**隐状态（Hidden State, $h_t$）**与**细胞状态（Cell State, $c_t$）**。

![Lecture 15 Slide 16：LSTM 状态拆分示意图——将标准 RNN 中单一的隐状态传递 $h_0 \to h_1 \to h_2 \to h_3$ 拆分为由隐状态 $h_t$ 与细胞状态 $c_t$ 共同组成的双轨循环状态](/assets/images/lec15_s16.png)

### 3.2 步骤二：四门控更新方程（Slide 17）

**第二步**：采用一组非常特定的公式来更新隐状态 $h_t$ 和细胞状态 $c_t$（并顺带引入了诸如“输入门”、“遗忘门”、“输出门”等形象名称）：

$$\begin{bmatrix} i_t \\ f_t \\ g_t \\ o_t \end{bmatrix} = \begin{bmatrix} \mathrm{sigmoid} \\ \mathrm{sigmoid} \\ \tanh \\ \mathrm{sigmoid} \end{bmatrix} \!\left( W_{hh} h_{t-1} + W_{hx} x_t + b_h \right)$$

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t$$

$$h_t = \tanh(c_t) \circ o_t$$

其中：

- $i_t$ 为**输入门（Input Gate）**，$f_t$ 为**遗忘门（Forget Gate）**，$g_t$ 为候选细胞更新（Cell Gate / Candidate），$o_t$ 为**输出门（Output Gate）**；
- 符号 $\circ$ 表示逐元素乘积（Hadamard 积）；
- 四个门控的线性变换在形式上可以合并为一次拼接的矩阵乘法 $W_{hh} h_{t-1} + W_{hx} x_t + b_h$，再按行切分分别施加 $\mathrm{sigmoid}$ 或 $\tanh$ 激活。

初次见到这组公式时，往往会觉得结构繁复且充满疑问（幻灯片末尾特意标出 `?????`）。

### 3.3 为什么 LSTM 能够奏效？（Why Do LSTMs Work?，Slide 18）

围绕“如何直观理解 LSTM 的工作原理”，学界和社区曾涌现出数不清的论文与博客文章（主讲人 Zico Kolter 坦言，他认为其中绝大多数直觉比喻并没有真正帮到理解）。

事实上，LSTM 之所以有效的核心秘密完全聚焦在**细胞状态的加法更新这一行**：

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t$$

其关键数学机制在于：

1. 我们通过 $f_t \in (0, 1)^n$ 对上一时刻的细胞状态 $c_{t-1}$ 进行按元素缩放，然后再**加上**一个新的有界项 $i_t \circ g_t$，以此构造当前的细胞状态 $c_t$。
2. 最为关键的一点是：**将遗忘门 $f_t$ 的 $\mathrm{sigmoid}$ 激活推向 $1$ 附近的饱和区时，并不会杀死历史信息，反而会将 $c_{t-1}$ 原封不动地直接传递下去**（前向几乎无损保留，反向梯度也直接穿过）。
3. **推论**：在比标准 RNN **宽得多（wider）的权重尺度范围内**，LSTM 都不会遭受严重的梯度消失问题。

### 3.4 著名的 LSTM 实践案例（Slides 19–20）

在深度学习发展史上，Andrej Karpathy 于 2015 年撰写的著名博客文章 [*The Unreasonable Effectiveness of Recurrent Neural Networks*](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)（`http://karpathy.github.io/2015/05/21/rnn-effectiveness/`）生动展示了多层 LSTM 在字符级自回归语言建模上的惊人能力。

幻灯片展示了两个经典生成案例：

1. **在 Linux 内核 C 语言源码上训练的逐字符自回归 LSTM**：仅通过逐字符预测下一个字符，模型就自发学会了多行注释格式、函数定义、变量声明、条件分支、缩进以及成对大括号的闭合结构。幻灯片中给出的真实生成样本如下：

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

2. **在 LaTeX 数学论文源码上训练的逐字符自回归 LSTM**：模型同样学会了生成结构逼真的定理、引理、证明环境、数学公式乃至交换图（经过极少量语法修补即可通过 LaTeX 编译排版）。

---

## 四、超越“简单”序列模型（Beyond "Simple" Sequential Models）

在掌握了单向逐时间步映射的基本 RNN/LSTM 后，可以通过灵活组合多个循环模块来解决更复杂的序列问题（Slide 21）。

### 4.1 序列到序列模型（Sequence-to-Sequence Models，Slide 22）

为了直观了解 RNN/LSTM 在“简单”对齐序列预测之外的能力，考虑**机器翻译（Machine Translation）**任务——输入序列和输出序列的长度往往不一致，词序也并非一一对齐。

我们可以将**两个 RNN 串联在一起**构成序列到序列（Seq2Seq）架构：

- **编码器（Encoder）RNN**：仅负责逐词读取源语言序列，将其语义压缩为一个最终隐状态（在此阶段**不计算损失函数**）；
- **解码器（Decoder）RNN**：以编码器的最终隐状态作为自身的初始隐状态，然后以自回归方式逐步生成目标语言序列，直至输出终止符 `<STOP>`。

幻灯片给出了英语到西班牙语的翻译示例：

| 阶段 | 角色 | 序列内容 |
| :--- | :--- | :--- |
| **编码阶段（Encoder）** | 仅处理输入并生成最终隐状态 | `Translating` $\to$ `language` $\to$ `is` $\to$ `difficult` $\to$ `<STOP>` |
| **解码阶段（Decoder）** | 接收编码器隐状态并自回归生成 | `Traducir` $\to$ `un` $\to$ `idioma` $\to$ `es` $\to$ `difícil` $\to$ `<STOP>` |

### 4.2 双向循环神经网络（Bidirectional RNNs，Slide 23）

标准单向 RNN 在时间步 $t$ 预测 $y_t$ 时，**只能利用截至时刻 $t$ 的历史序列信息**（$x_1, \dots, x_t$）：

- 在某些任务中，这种因果限制是**必须且理想的**（例如自回归语言建模、在线实时预测，不能偷看未来信息）；
- 但在另一些任务中，这种限制是**不理想的**（例如机器翻译的源句编码、词性标注、离线语音识别等，我们希望利用**整个**输入序列的前后文信息）。

**双向循环神经网络（Bidirectional RNNs）**通过将一个**正向运行的 RNN** 与一个**反向运行的 RNN** 组合（例如在幻灯片图示中，底层隐状态从 $h_0^{(1)}$ 正向递推至 $h_1^{(1)}, h_2^{(1)}, h_3^{(1)}, \dots$，而上层隐状态从序列末尾的 $h_{T+1}^{(2)}$ 反向递推至 $\dots, h_3^{(2)}, h_2^{(2)}, h_1^{(2)}$），使得来自整个输入序列（过去与未来）的信息都能传播并汇聚到每个时间步的隐状态中。

![Lecture 15 Slide 23：双向循环神经网络（Bidirectional RNN）示意图——第 1 层沿时间正向传递 $h_0^{(1)} \to h_1^{(1)} \to h_2^{(1)} \to h_3^{(1)}$，第 2 层沿时间反向传递 $h_{T+1}^{(2)} \to \dots \to h_3^{(2)} \to h_2^{(2)} \to h_1^{(2)}$，使任意时刻都能融合全序列上下文](/assets/images/lec15_s23.png)
