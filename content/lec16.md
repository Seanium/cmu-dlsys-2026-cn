本讲为 **Lecture 16：序列建模代码实现（Sequence Modeling Implementation）** 的完整讲义与现场编码笔记本（`L16_ipynb.ipynb`）中文逐段全译版，授课日期为 Fall 2026（10/22），主讲人 Tim Dettmers。本讲从零实现单步 LSTM 单元出发，逐步推进至序列迭代、面向内存局部性的 TNC 批量矩阵化、变长压缩序列（Packed Sequences），以及基于自动微分的截断随时间反向传播（Truncated BPTT）与隐状态重打包（Hidden Repackaging）。

## 实现循环神经网络（Implementing Recurrent Networks）

与卷积神经网络（需要我们实现一种全新的底层算子）不同，循环神经网络在理论上非常直接就能实现：尽管像 LSTM 这类更复杂的循环网络中“单元（cell）”的具体细节看起来略显繁琐，但归根结底它只是若干常规算子的组合，在自动微分工具中很容易串联起来。然而，为了**高效**实现循环神经网络，我们**确实**需要考虑一系列系统层面的问题，其中大多数都源于它们本质上是**时序模型（sequential models）**。这意味着，与“常规”深度网络（我们可以把所有运算“轻松地”在一个数据批次上并行化）不同，输入给 LSTM 的数据必须按时间步逐个送入：在处理完序列中的第一个元素之前，我们无法处理第二个元素，依此类推。

## 实现 LSTM 单元（Implementing the LSTM Cell）

我们在上一讲讲义中指出并在此特别强调的一点是：LSTM 单元背后的矩阵运算并不像表面看起来那么复杂。让我们先看看文档或论文中通常写出的典型 LSTM 单元方程，以下公式取自 PyTorch 官方文档（`https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html`）：

$$
\begin{aligned}
i_t &= \sigma(W_{ii} x_t + b_{ii} + W_{hi} h_{t-1} + b_{hi}) \\
f_t &= \sigma(W_{if} x_t + b_{if} + W_{hf} h_{t-1} + b_{hf}) \\
g_t &= \tanh(W_{ig} x_t + b_{ig} + W_{hg} h_{t-1} + b_{hg}) \\
o_t &= \sigma(W_{io} x_t + b_{io} + W_{ho} h_{t-1} + b_{ho}) \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

这些方程看起来非常令人困惑（此外，其中 $W$ 项的下标索引方向写反了）。但首先必须意识到——正如我们在笔记中所强调的——这里实际上并不是 8 个不同的权重矩阵，而只有 **2 个不同的权重矩阵**。你不应该把向量

$$
\begin{bmatrix}
i \\ f \\ g \\ o
\end{bmatrix}
$$

看作四个独立的向量，而应将其视为**一个长度恰好为隐状态维度 4 倍的单一向量**。也就是说，我们真正的更新方程是：

$$
\begin{bmatrix}
i \\ f \\ g \\ o
\end{bmatrix}
= \begin{pmatrix} \sigma \\ \sigma \\ \tanh \\ \sigma \end{pmatrix} (W_{hi} x + W_{hh} h + b)
$$

（在这里，我们主动去掉了设置两个冗余偏置项这一古怪做法，并重新规范了 $W$ 的下标顺序。）

无论如何，这正是 PyTorch 内部的实际实现方式；只要检查一下对应类的属性就能一眼看出：

```python
import torch
import torch.nn as nn
model = nn.LSTMCell(20,100)
print(cell.weight_hh.shape)
print(cell.weight_ih.shape)
```

> **译注**：原现场编码笔记本此处保留了 `model = nn.LSTMCell(20,100)` 与 `cell.weight_hh.shape` 的命名笔误；实际运行时将 `cell` 替换为 `model` 即可看到 `weight_hh` 形状为 `torch.Size([400, 100])`，`weight_ih` 形状为 `torch.Size([400, 20])`，印证了 4 个门控权重已合并存储。

我们可以用类似下面的函数定义自己的 LSTM 单元：

```python
import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def lstm_cell(x, h, c, W_hh, W_ih, b):
    i,f,g,o = np.split(W_ih@x + W_hh@h + b, 4)
    i,f,g,o = sigmoid(i), sigmoid(f), np.tanh(g), sigmoid(o)
    c_out = f*c + i*g, 
    h_out = o * np.tanh(c_out)
    return h_out, c_out
```

> **译注**：以上代码原样保留自 `L16_ipynb.ipynb`。注意 `c_out = f*c + i*g,` 行尾的逗号是现场演示时的笔误（会生成单元素元组，在 NumPy 广播下恰好未报错）；精学版将深入拆解这一隐式广播细节。

下面让我们验证该实现能否得到与 PyTorch 版本一致的结果：

```python
x = np.random.randn(1,20).astype(np.float32)
h0 = np.random.randn(1,100).astype(np.float32)
c0 = np.random.randn(1,100).astype(np.float32)

h_, c_ = model(torch.tensor(x), (torch.tensor(h0), torch.tensor(c0)))
```

```python
h, c = lstm_cell(x[0], h0[0], c0[0], 
                 model.weight_hh.detach().numpy(), 
                 model.weight_ih.detach().numpy(), 
                 (model.bias_hh + model.bias_ih).detach().numpy())

print(np.linalg.norm(h_.detach().numpy() - h), 
      np.linalg.norm(c_.detach().numpy() - c))
```

### 在序列上迭代（Iterating over a Sequence）

只需循环调用该单元函数，我们就能在整个序列上运行 LSTM：

```python
model = nn.LSTM(20, 100, num_layers = 1)
```

```python
X = np.random.randn(50,20).astype(np.float32)
h0 = np.random.randn(1,100).astype(np.float32)
c0 = np.random.randn(1,100).astype(np.float32)
H_, (hn_, cn_) = model(torch.tensor(X)[:,None,:], 
                       (torch.tensor(h0)[:,None,:], 
                        torch.tensor(c0)[:,None,:]))
```

```python
def lstm(X, h, c, W_hh, W_ih, b):
    H = np.zeros((X.shape[0], h.shape[0]))
    for t in range(X.shape[0]):
        h, c = lstm_cell(X[t], h, c, W_hh, W_ih, b)
        H[t,:] = h
    return H, c
        
```

```python
H, cn = lstm(X, h0[0], c0[0], 
             model.weight_hh_l0.detach().numpy(), 
             model.weight_ih_l0.detach().numpy(), 
             (model.bias_hh_l0 + model.bias_ih_l0).detach().numpy())
```

```python
print(np.linalg.norm(H - H_[:,0,:].detach().numpy()),
      np.linalg.norm(cn - cn_[0,0,:].detach().numpy()))
```

## 高效批处理（Batching Efficiently）

上面的代码都能正常运行，但如果你仔细观察刚才的例子，可能会注意到一些相当奇怪的张量尺寸：为了得到与我们自己写的（看起来更直观的？）函数相同的结果，我们不得不向 PyTorch 的 `nn.LSTM` 传入形状为 `(50, 1, 20)` 的张量。这背后到底发生了什么？

根本问题在于，正如前面提到的，我们在自定义函数中实现的 LSTM 本质上是串行的：必须先执行完时间步 $t=1$ 的 `lstm_cell` 调用，才能进入 $t=2$，再到 $t=3$，依此类推，因为 $t=1$ 算出的隐状态是 $t=2$ 的输入。然而，上面每次 `lstm_cell` 调用从本质上讲都是**矩阵-向量乘法（matrix-vector operation）**；正如我们此前多次看到的，理想情况下我们希望将其转化为**矩阵-矩阵乘法（matrix-matrix operation）**，以实现更高的计算效率。

因此，就像在多层感知机（MLP）中的做法一样，我们要借助**小批量（mini-batches）**来获得这种计算效率。但这里的关键在于：同一个小批量中的样本**不能**来自同一条序列的相邻时间步，它们必须来自**多条不同的序列**（在实践中，也常常截取自同一条超长序列中相距很远的不同位置）。

### LSTM 批量样本的张量格式（The Form of Batched Samples for LSTMs）

一旦引入包含多个样本的小批量，且每个样本都包含若干时间步（这里暂且假设每个样本具有相同的时间步数，变长情况稍后处理），我们就需要存储同时包含批次（batch）、时间（time）和输入特征（input）三个维度的张量。最自然的排布形式看起来像这样：

```text
X[NUM_BATCHES][NUM_TIMESTEPS][INPUT_SIZE]
```

我们可以将其称为 **NTC 格式**（这一叫法在 LSTM 领域并不算常见，但它与我们在图像卷积中讨论过的 NHWC 格式完全类似）。然而，PyTorch 对 LSTM 原生采用的是 **TNC 格式**，也就是说，它按以下顺序存储张量：

```text
X[NUM_TIMESTEPS][NUM_BATCHES][INPUT_SIZE]
```

PyTorch 为什么要这样做？在其他所有场景下，批次维度在 PyTorch 中**总是**排在第一位；事实上现在 PyTorch 也提供了 `batch_first` 选项来允许 LSTM 使用“批次优先”格式，但它并不是默认设置。

背后的原因在于**内存局部性（memory locality）**。为了有效地将 LSTM 的运算批处理为矩阵-矩阵乘法形式，我们希望执行如下矩阵乘运算：

$$
\begin{bmatrix}
I \\ F \\ G \\ O
\end{bmatrix}
= \begin{pmatrix} \sigma \\ \sigma \\ \tanh \\ \sigma \end{pmatrix} (X W_{hi} + H W_{hh} + b)
$$

在这里，我们把 $X$ 看作一个 $N \times C$ 的矩阵，将 $H, I, F, G, O$ 看作 $N \times K$ 的矩阵，其中 $K$ 是隐状态维度（同时我们也隐式地对上述权重矩阵做了转置——这也是为什么 PyTorch 文档把它们记作 $W_{ih}$，尽管这与其文档中展示的列向量公式其实并不严格匹配；在代码实现中，四个门控矩阵沿列维水平拼接为一个 $N \times 4K$ 矩阵）。

但是，为了让单个时间步下覆盖整个批次的矩阵 $X$ 和 $H$ 在物理内存中保持**连续存储（contiguous）**，我们必须采用 **TNC 排布**（原文笔误作 THC，即时间-批次-通道顺序），然后直接通过切片 `X[t]` 和 `H[t]` 取出当前时间步对应的连续二维矩阵。来看看这在实际代码中长什么样：

```python
def lstm_cell(x, h, c, W_hh, W_ih, b):
    i,f,g,o = np.split(x@W_ih + h@W_hh + b[None,:], 4, axis=1)
    i,f,g,o = sigmoid(i), sigmoid(f), np.tanh(g), sigmoid(o)
    c_out = f*c + i*g
    h_out = o * np.tanh(c_out)
    return h_out, c_out

def lstm(X, h, c, W_hh, W_ih, b):
    H = np.zeros((X.shape[0], X.shape[1], h.shape[1]))
    for t in range(X.shape[0]):
        h, c = lstm_cell(X[t], h, c, W_hh, W_ih, b)
        H[t,:,:] = h
    return H, c
```

```python
X = np.random.randn(50,80,20).astype(np.float32)
h0 = np.random.randn(80,100).astype(np.float32)
c0 = np.random.randn(80,100).astype(np.float32)
```

```python
H_, (hn_, cn_) = model(torch.tensor(X), 
                       (torch.tensor(h0)[None,:,:], 
                        torch.tensor(c0)[None,:,:]))
```

```python
H, cn = lstm(X, h0, c0,
             model.weight_hh_l0.detach().numpy().T, 
             model.weight_ih_l0.detach().numpy().T, 
             (model.bias_hh_l0 + model.bias_ih_l0).detach().numpy())
```

```python
print(np.linalg.norm(H - H_.detach().numpy()),
      np.linalg.norm(cn - cn_[0].detach().numpy()))
```

如果我们采用 **NTC** 排布存储矩阵，并且例如使用我们在 Homework 3 中实现的矩阵乘法（要求参与乘法的矩阵在内存中必须先满足紧凑连续 `compact`），那么在每次时间步更新时，我们就不得不反复执行内存拷贝来重排数据。**TNC 格式**彻底消除了这一开销（而且即使我们开发了更复杂的矩阵乘策略、能够直接处理带步长 `strided` 的非连续矩阵，NTC 格式依然会牺牲内存局部性）。因此，PyTorch（以及你将在 Homework 4 中实现的 Needle）都选择了 TNC 路线，宁可让初学者第一次使用 LSTM 时略感困惑。

### 压缩序列（Packed Sequences）

上述方案仍然存在一个相当严重的问题：规整的三维张量形式要求同一个批次中的每条序列都具有相同的长度。但在 RNN 的典型应用场景中往往并非如此——例如，我们可能希望用 RNN 处理单个文本句子或一段段独立的音频信号。RNN 在这些场景下的一大**优势**正是它可以以统一方式处理任意不同长度的序列。因此，同一个小批量中包含长度各异的序列是非常普遍的情况。

一种“简单”的处理办法是直接对输入序列进行**零填充（zero-pad）**，将其补齐到该批次中最长序列的长度。也就是说，把所有序列放入一个统一的 `X[MAX_TIMESTEPS][BATCH][DIMENSION]` 张量中，将每条序列结束之后的所有输入位置填零，计算完成后再根据每条序列的实际有效长度提取其终点处（或所有有效时间点上）的隐状态表示。由于这种方法在每一步都能利用“完整、统一尺寸”的矩阵乘法，因其简洁性不失为一种合理的方案。

然而，如果一个批次中不同序列的长度差异**非常悬殊**，就必须承认这种做法最终会很低效：LSTM 不得不对大量毫无意义的纯零填充数据执行全部门控运算。为了规避这种浪费，另一种替代方案是支持**压缩序列（packed sequences）**。它将输入表示为一个二维张量：

```text
X[sum_batch TIMESTEPS(batch)][DIMENSION]
```

从而将批次维度与时间维度紧凑地合并在一起。

为了依然能够利用连续内存，我们仍然希望按时间步对元素进行分组：因此该格式首先连续存放所有序列在 $t=1$ 时刻的输入（所有样本在此处都存在），紧接着存放所有序列在 $t=2$ 时刻的输入（仅包含长度 $\ge 2$、确实存在该时刻的样本），依此类推。此外，还需要额外维护一个索引数组：

```c
int time_indexes[MAX_TIMESTEPS]
```

用来指向每个时间步对应的批次切片在二维压缩张量中的起始下标。

我们不在这里给出具体实现代码，因为它涉及不少用于维护映射关系的簿记逻辑（bookkeeping），但道理显而易见：以增加少量索引开销为代价，你就可以让 LSTM **只**在序列真实存在的部分上运行。这种方案最终是否划算，取决于在序列后半段较“稀疏”（有效样本数减少）的阶段，你还能在多大程度上打满硬件计算单元的吞吐量。

## 训练 LSTM：截断 BPTT 与隐状态重打包（Training LSTMs: Truncated BPTT and Hidden Repackaging）

在掌握了 LSTM 前向构造的基础之后，我们来简要讨论如何在实践中训练这类系统。由于训练涉及在自动微分工具中运行 LSTM 代码，这里我们仅通过伪代码展示核心思想，而你将在期末作业（HW4）的 Needle 框架中亲手完整实现它们。

首先，我们需要强调一个核心观点：实现循环神经网络训练的绝大部分工作，“仅仅”是在自动微分工具下运行前向 RNN，然后调用自动微分求出损失函数对所有参数的梯度。沿用上文的记号（即借助能在整批序列上运行的 `lstm` 函数），我们可以将训练流程概括如下：

```python
def train_lstm(X, Y, h0, c0, parameters)
    H, cn = lstm(X, h0, c0, parameters)
    l = loss(H, Y)
    l.backward()
    opt.step()
```

对于**多层 LSTM**，我们在决定运行“顺序”时实际上有两种选择：是先跑完完整的一层（遍历所有时间步），再沿深度方向迭代下一层？还是先针对单个时间步跑完所有层（遍历深度），再沿时间方向迭代下一时刻？虽然两种方案都可行，但从概念和代码复用角度看，遵循第一种方案要简洁得多——我们只需直接复用上面的单层 `lstm` 函数，让每一层跑完整个序列，再外层循环遍历各层即可：

```python
def train_lstm(X, Y, h0, c0, parameters)
    H = X
    for i in range(depth):
        H, cn = lstm(H, h0[i], c0[i], parameters[i])
    l = loss(H, Y)
    l.backward()
    opt.step()
```

这种训练过程（无论是单层还是多层情形）被称为**随时间反向传播（Backpropagation Through Time, BPTT）**，因为我们本质上是在序列的每一个时间步上展开并执行反向传播（只不过是由自动微分框架自动完成的）。

### 长序列与截断 BPTT（Long Sequences and Truncated BPTT）

上述流程在概念上完全成立，但当我们面对一条**极长的序列**时会发生什么？例如，在许多语言建模任务中，真实的底层序列可能是一篇包含数千词的文档，或一段持续数分钟的音频信号。试图在“单次” BPTT 中完成整条序列的训练会带来两大严重问题：

1. **计算与显存上不可行**：因为我们必须在内存中保留贯穿整条序列的完整计算图及所有中间激活值。
2. **学习效率低下**：正如全批量梯度下降（Batch Gradient Descent）在学习效率上远不如随机梯度下降（SGD）一样，对整条超长序列才执行一次梯度更新在优化角度极其低效——我们付出了海量计算，却只换来一次参数更新。

因此，最直接的解决办法是将长序列切分为多个较短的数据块（blocks），即在完整序列的分段上训练 LSTM。代码大致如下所示：

```python
for i in range(0,X.shape[0],BLOCK_SIZE):
    h0, c0 = zeros()
    train_lstm(X[i:i+BLOCK_SIZE], Y[i:i+BLOCK_SIZE], 
               h0, c0, parameters)
```

这种方法可以运行，也“解决”了长序列长度问题。但它并不令人满意：我们只是靠把长序列硬生生砍成短序列来逃避长序列。而这样做恰恰忽略了一个事实——超过 `BLOCK_SIZE` 跨度的**长程依赖（long-term dependencies）**往往才是序列模型中最有价值的部分，例如语言模型需要“记住”当前正在生成词汇的整体上下文语境等。

### 隐状态重打包（Hidden Repackaging）

绕开这一困境的方法被称为**隐状态重打包（hidden repackaging）**。在一段序列上运行完 LSTM 之后，我们会得到该段末尾的最终隐状态（包含隐藏单元 $h$ 和细胞单元 $c$）。在某种意义上，它们编码了系统“当前”的上下文状态。虽然我们不能在自动微分计算图中继续穿过这些变量向更早的数据块求导，但我们**可以**将它们的**原始数值（raw values）**作为 $h_0$ 和 $c_0$ 输入给下一段数据上的 LSTM。为此，我们需要修改 LSTM 的训练代码，使其返回已经与梯度计算图剥离（detached）的末尾状态变量：

```python
def train_lstm(X, Y, h0, c0, parameters)
    H, cn = lstm(X, h0, c0, parameters)
    l = loss(H, Y)
    l.backward()
    opt.step()
    return H[-1].data, cn.data
```

随后，在连续的训练块循环中，我们用这些返回的数值（而不是全零张量）作为下一个数据块中 LSTM 的初始状态：

```python
h0, c0 = zeros()
for i in range(0,X.shape[0],BLOCK_SIZE):
    h0, c0 = train_lstm(X[i:i+BLOCK_SIZE], Y[i:i+BLOCK_SIZE], h0, c0, parameters)
```

必须着重强调的是：这一过程**本质上依然是在执行截断 BPTT**，因为我们仍然只通过完整序列的一小段窗口来计算梯度。但它构成了“完整 BPTT”与“每次都将初始隐状态重置为零”之间的折中方案（middle ground）：后续时间块的 LSTM 状态能够接收到来自更长程历史上下文的信息，并利用这些信息预测未来；但它**无法**评估调整 LSTM 参数会如何改变过去传递给它的那个初始状态。
