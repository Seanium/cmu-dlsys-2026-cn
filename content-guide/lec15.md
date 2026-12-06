本精学指南深度拆解 CMU DLSys Lecture 15（Sequence Modeling and Recurrent Networks），重点补全幻灯片中高度浓缩的四大系统与数学内核：**BPTT 展开计算图的伴随梯度推导**、**基于雅可比谱范数/特征值的梯度爆炸与消失严格证明**、**LSTM 四门控融合 GEMM 的硬件访存分析与细胞状态加法梯度高速公路**，以及**长序列训练的激活显存账本与 GPU 并行瓶颈**。这些底层原理将直接支撑你在 Lecture 16 现场编码与 HW4 中手写 Needle 的 `RNNCell`、`LSTMCell` 及语言模型。

---

## 一、系统定位与学习路线图：为什么序列建模改变了一切？

在模块 I–II（Lectures 01–14）中，无论是 MLP 还是 CNN，其计算图都有一个共同的系统前提：**样本间独立（i.i.d.），且计算图深度等于固定网络层数 $L$**。CNN 虽然在空间维度上通过 `im2col` 共享卷积核权重，但所有输出像素可以一次性映射为单次大尺寸 GEMM，在 GPU 上实现极高算术强度与完全并行。

进入序列建模（Lectures 15–18）后，任务数据变为有序序列 $(x_1, \dots, x_T)$，输入与输出之间存在强上下文依赖：

- **序列标注（Many-to-Many 对齐）**：如词性标注（POS Tagging：`The/DT quick/JJ brown/JJ fox/NN jumped/VBD`）和语音转文本（Speech-to-Text）。

![Lecture 15 Slide 6：语音转文本示例——音频波形按词边界切分为向量序列并转录为“Deep Learning Systems Algorithms and Implementation”，缺乏上下文时极易将“recognize speech”误判为“wreck a nice beach”](/assets/images/lec15_s06.png)

- **自回归建模（Autoregressive Prediction）**：每一步以历史 $(x_1, \dots, x_t)$ 预测下一元素 $x_{t+1}$，是时间序列预测与大语言模型（LLM）的核心范式。
- **序列到序列（Seq2Seq，非对齐 Many-to-Many）**：如机器翻译，输入长度 $T_{\text{src}}$ 与输出长度 $T_{\text{tgt}}$ 不同。

<div class="callout" markdown="1">
<strong>核心系统矛盾（贯穿 L15–L18 的主线）</strong><br/>
RNN 用极简的递推公式 $h_t = f(W_{hh} h_{t-1} + W_{hx} x_t + b_h)$ 解决了变长序列的状态压缩问题，却同时引入了三大系统级挑战：
<ol>
  <li><strong>数值稳定性瓶颈</strong>：有效计算图深度等于序列长度 $T$，连乘雅可比矩阵导致梯度随 $T$ 指数爆炸或消失；</li>
  <li><strong>显存容量瓶颈</strong>：BPTT 必须缓存全部 $T$ 个时间步的中间激活，显存开销随 $O(B \cdot T \cdot L \cdot H)$ 线性膨胀；</li>
  <li><strong>硬件并行瓶颈</strong>：$h_t$ 对 $h_{t-1}$ 的严格数据依赖（Loop-Carried Dependency）阻止了沿时间维 $T$ 的 GPU 并行计算——这正是 Lecture 17 引入 Transformer 自注意力机制的根本驱动力。</li>
</ol>
</div>

---

## 二、BPTT 展开计算图与反向模式自动微分推导

### 2.1 BPTT 展开 DAG 与参数共享语义

标准单层 RNN 的前向递推（设批次大小为 $B$，输入维度为 $D$，隐状态维度为 $H$，输出维度为 $V$，采用行向量批量约定，与 Needle/PyTorch 一致）为：

$$z_t = h_{t-1} W_{hh}^\top + x_t W_{hx}^\top + b_h \in \mathbb{R}^{B \times H}, \qquad h_t = f(z_t) \in \mathbb{R}^{B \times H}$$

$$y_t = g(h_t W_{yh}^\top + b_y) \in \mathbb{R}^{B \times V}, \qquad \mathcal{L} = \sum_{t=1}^{T} \mathcal{L}_t(y_t, y_t^\star)$$

在自动微分（Autograd）引擎眼中，循环本身并不需要特殊的“循环求导原语”。将 `for t in range(1, T+1)` 沿时间轴展开后，它就是一个普通的**有向无环图（DAG）**，唯一特征是参数节点 $W_{hh}, W_{hx}, b_h, W_{yh}, b_y$ 具有高度扇出（被全部 $T$ 个时间步共享引用）：

```text
                      W_yh, b_y (跨 t=1..T 共享)
                   ┌──────────┼──────────┐
                   ▼          ▼          ▼
                 [ y_1 ]    [ y_2 ]    [ y_T ]
                   │          │          │
                   ▼          ▼          ▼
                 [ L_1 ]    [ L_2 ]    [ L_T ] ──► L = L_1 + L_2 + ... + L_T
                   ▲          ▲          ▲
                   │          │          │
 [ h_0 ] ───────►[ h_1 ]────►[ h_2 ]─..─►[ h_T ]
                   ▲ ▲        ▲ ▲        ▲ ▲
                   │ │        │ │        │ │
                 x_1 │      x_2 │      x_T │
                     └──────────┴──────────┴──── W_hh, W_hx, b_h (跨 t=1..T 共享)
```

### 2.2 逐节点伴随量（Adjoint）精确推导

回顾 Lecture 04 的反向模式自动微分法则：任意节点 $v$ 的总伴随梯度 $\bar{v} = \frac{\partial \mathcal{L}}{\partial v}$ 等于所有以 $v$ 为输入的出边所传回局部梯度的**累加和**。

在展开的 RNN 计算图中，每个时间步的隐状态 $h_t$ 有两条出边：一条向上通往本地输出损失 $\mathcal{L}_t$，另一条向右通往下一时间步的前激活 $z_{t+1}$。因此，沿时间倒序 $t = T, T-1, \dots, 1$ 传播时（令边界条件 $\bar{h}_{T+1} = \mathbf{0}$）：

1. **隐状态 $h_t$ 的伴随梯度（双分支汇聚）**：

$$\bar{h}_t = \underbrace{\frac{\partial \mathcal{L}_t}{\partial h_t}}_{\text{当前步输出分支}} + \underbrace{\bar{z}_{t+1} W_{hh}}_{\text{未来步时间反传分支}} \in \mathbb{R}^{B \times H}$$

2. **穿过逐元素激活函数 $h_t = f(z_t)$**：

$$\bar{z}_t = \bar{h}_t \circ f'(z_t) \in \mathbb{R}^{B \times H}$$

3. **共享权重的跨时间步梯度累加**：由于 $W_{hh}$、$W_{hx}$、$b_h$ 在每个时间步都被使用一次，Reverse-Mode AD 自动将全部 $T$ 个时间步的局部梯度相加：

$$\frac{\partial \mathcal{L}}{\partial W_{hh}} = \sum_{t=1}^{T} \bar{z}_t^\top h_{t-1} \in \mathbb{R}^{H \times H}, \qquad \frac{\partial \mathcal{L}}{\partial W_{hx}} = \sum_{t=1}^{T} \bar{z}_t^\top x_t \in \mathbb{R}^{H \times D}, \qquad \frac{\partial \mathcal{L}}{\partial b_h} = \sum_{t=1}^{T} \sum_{b=1}^{B} (\bar{z}_t)_{b,:} \in \mathbb{R}^{H}$$

（注：若按列向量写法 $z_t = W_{hh} h_{t-1} + W_{hx} x_t + b_h$，则 $\bar{h}_t = \frac{\partial \mathcal{L}_t}{\partial h_t} + W_{hh}^\top \bar{z}_{t+1}$，$\frac{\partial \mathcal{L}}{\partial W_{hh}} = \sum_{t=1}^T \bar{z}_t h_{t-1}^\top$，数学本质完全等价。）

### 2.3 Full BPTT vs 截断反向传播（Truncated BPTT）

当语料长度极大（例如整本小说或整个 Penn Treebank 语料 $T \sim 10^6$）时，完整展开 Full BPTT 既无法装入显存，也无法频繁更新权重。工程上（包括 HW4 语言模型训练）普遍采用 **截断 BPTT（Truncated BPTT, TBPTT）**：

- 将长序列切分为固定窗口长度 $K$（例如 $K = 35$ 或 $128$）；
- 在窗口边界处，保留隐状态数值 $h_K$ 作为下一窗口的初始状态，但调用 `.detach()` **切断其在自动微分图中的父节点指针**：

```python
h = init_hidden(B, H)
for x_chunk, y_chunk in sequence_chunks(seq, chunk_len=K):
    # 关键：保留隐状态的数值延续性，但切断跨窗口的反向传播计算图，防止显存无限增长！
    h = h.detach()
    logits, h = model(x_chunk, h)
    loss = criterion(logits, y_chunk)
    optimizer.reset_grad()
    loss.backward()
    optimizer.step()
```

### 2.4 多层堆叠 RNN 的二维展开结构

将 $L$ 层 RNN 纵向堆叠时，第 $\ell$ 层在时刻 $t$ 的输入变为第 $\ell-1$ 层的隐状态 $h_t^{(\ell-1)}$（令 $h_t^{(0)} = x_t$）：

$$h_t^{(\ell)} = f\!\left(W_{hh}^{(\ell)} h_{t-1}^{(\ell)} + W_{hx}^{(\ell)} h_t^{(\ell-1)} + b_h^{(\ell)}\right)$$

![Lecture 15 Slide 11：多层堆叠 RNN 架构——底层隐状态 $h_t^{(1)}$ 既沿时间水平传递至 $h_{t+1}^{(1)}$，又沿深度垂直输入给第 2 层 $h_t^{(2)}$](/assets/images/lec15_s11.png)

从系统角度看，一个 $L$ 层、长度为 $T$ 的堆叠 RNN 的最长梯度路径长度为 $T + L - 1$。由于时间维度 $T$ 本身已经很长（数十至数百步），继续在纵向上大幅增加层数 $L$ 会加剧梯度衰减且进一步拉长串行关键路径，因此工业界 RNN/LSTM 通常只堆叠 $L = 2 \sim 4$ 层（远浅于 CNN 或 Transformer）。

---

## 三、梯度爆炸与梯度消失：雅可比特征值严格证明

为什么标准 RNN 即使在看似“正常”的权重初始化下，也会在长序列上瞬间崩溃？让我们把 Slides 12–14 的实验现象还原为精确的矩阵分析。

### 3.1 连乘雅可比矩阵与谱范数上界

考察时刻 $t$ 的损失 $\mathcal{L}_t$ 对更早时刻 $k$（$k < t$）隐状态 $h_k$ 的梯度贡献。由多元链式法则（采用列向量约定以匹配幻灯片公式 $h_j = f(W_{hh} h_{j-1} + W_{hx} x_j + b_h)$）：

$$\frac{\partial \mathcal{L}_t}{\partial h_k} = \frac{\partial \mathcal{L}_t}{\partial h_t} \cdot \frac{\partial h_t}{\partial h_k}, \qquad \text{其中 } \frac{\partial h_t}{\partial h_k} = \prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}} = \prod_{j=k+1}^{t} \mathrm{diag}\!\left(f'(z_j)\right) W_{hh}$$

令激活函数导数的全局上界为 $\gamma = \sup_{z \in \mathbb{R}} |f'(z)|$：

- 对 ReLU：$\gamma = 1$；
- 对 $\tanh$：$\gamma = 1$（仅在 $z=0$ 处取到）；
- 对 $\mathrm{sigmoid}$：$\gamma = \frac{1}{4}$（仅在 $z=0$ 处取到）。

利用矩阵算子 2-范数（最大奇异值 $\sigma_{\max}(\cdot) = \|\cdot\|_2$）的次乘性（submultiplicativity）：

$$\left\| \frac{\partial h_t}{\partial h_k} \right\|_2 \le \prod_{j=k+1}^{t} \left\|\mathrm{diag}(f'(z_j))\right\|_2 \cdot \|W_{hh}\|_2 \le \left(\gamma \cdot \|W_{hh}\|_2\right)^{t-k}$$

由此立即得到两条决定 RNN 命运的**特征值 / 奇异值定理**（Pascanu et al., 2013）：

1. **梯度消失充分条件（Vanishing Regime）**：只要 $\gamma \cdot \sigma_{\max}(W_{hh}) < 1$（对于线性情形 $f(z)=z$，等价于谱半径 $\rho(W_{hh}) = \max_i |\lambda_i(W_{hh})| < 1$），梯度范数将以**指数速度坍缩至 $0$**：

$$\left\| \frac{\partial h_t}{\partial h_k} \right\|_2 \le \alpha^{t-k} \xrightarrow{t-k \to \infty} 0 \qquad (\alpha = \gamma \sigma_{\max}(W_{hh}) < 1)$$

   此时总梯度 $\frac{\partial \mathcal{L}}{\partial W_{hh}}$ 完全被近距离项（$t-k$ 很小）主导，模型彻底丧失学习长程依赖的能力。

2. **梯度爆炸必要条件（Exploding Regime）**：当 $\gamma \cdot \sigma_{\max}(W_{hh}) > 1$（在线性特例 $h_t = W_{hh}^t h_0$ 下，对可对角化矩阵 $W_{hh} = Q \Lambda Q^{-1}$ 有 $W_{hh}^{t-k} = Q \Lambda^{t-k} Q^{-1}$，只要最大特征值 $|\lambda_{\max}| > 1$），沿着对应主特征向量方向的信号与梯度都会按 $|\lambda_{\max}|^{t-k}$ **指数级发散至 `Inf` / `NaN`**。

### 3.2 定量复现 Slides 12–13 的 ReLU 数值实验

幻灯片中用单层 ReLU RNN（隐维度为 $n$）做了两组极具启发性的对照实验，用 Lecture 06 的方差传递公式可以精确算出它们的演化速率：

对于均值为 0、方差为 $\sigma^2$ 的独立同分布高斯权重 $W_{hh} \sim \mathcal{N}(0, \sigma^2)$，若输入零且忽略时间步间的相关性，每经过一次 $h_t = \mathrm{ReLU}(W_{hh} h_{t-1})$，由于 ReLU 将约一半负分量置零，隐状态期望二范数平方按以下倍率递推：

$$\mathbb{E}\!\left[\|h_t\|_2^2\right] \approx \frac{1}{2} n \sigma^2 \cdot \mathbb{E}\!\left[\|h_{t-1}\|_2^2\right] \implies \|h_t\|_2 \approx \left(\sqrt{\frac{n \sigma^2}{2}}\right)^t \|h_0\|_2$$

将幻灯片中的三组参数代入该解析式，即可解释曲线为何对初始化极其敏感：

| 初始化方差 $\sigma^2$ | 单步方差倍率 $\frac{1}{2} n \sigma^2$ | 单步范数倍率 $\sqrt{\frac{1}{2} n \sigma^2}$ | $t=100$ 步后的累积缩放 | $t=200$ 步后的累积缩放 | 幻灯片对应现象 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $3 / n$（Slide 12） | $1.50$ | $1.2247$ | $1.2247^{100} \approx 6.4 \times 10^{8}$ | 远超 `FP32` 表示上限 | 在 $t \approx 68$ 处即飙升至 $10^6$（爆炸） |
| $2 / n$（Kaiming 临界点） | $1.00$ | $1.0000$ | $\approx 1$（但极不稳定） | 随机游走仍会偏离 | 剃刀边缘：微小的梯度更新就会打破平衡 |
| $1.5 / n$（Slide 13） | $0.75$ | $0.8660$ | $0.8660^{100} \approx 5.7 \times 10^{-7}$ | $0.8660^{200} \approx 3.2 \times 10^{-13}$ | 叠加有限维度波动与死神经元，跌至 $10^{-19}$（消失） |

### 3.3 为什么有界激活（$\tanh$ / $\mathrm{sigmoid}$）同样失败？

有界激活函数虽然通过将前向激活压在 $(-1, 1)$ 或 $(0, 1)$ 内消除了前向激活爆炸，但反向梯度乘子由导数控制：

$$\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le \frac{1}{4}, \qquad \tanh'(z) = 1 - \tanh^2(z) = \frac{4}{(e^z + e^{-z})^2} \approx 4 e^{-2|z|}\;\;(|z| \gg 1)$$

这就陷入了无解的**两难悖论**：

- 若 $\|W_{hh}\|_2$ 较小，则由于 $\sigma'(z) \le 0.25$ 或 $\tanh'(z) < 1$，乘积 $\gamma \|W_{hh}\|_2 < 1$ 直接触发梯度消失；
- 若人为增大 $\|W_{hh}\|_2$ 试图维持梯度规模，前激活幅值 $|z_t| = |W_{hh} h_{t-1} + \dots|$ 随之增大，立刻落入饱和区，导致 $\tanh'(z_t) \propto e^{-2|z_t|} \to 0$，梯度依然崩溃！

<div class="callout" markdown="1">
<strong>工程止血手段：梯度裁剪（Gradient Clipping）的边界</strong><br/>
在训练 RNN/LSTM（以及现代 LLM）时，工程上常对所有参数的全局梯度范数施加裁剪：若 $\|g\|_2 > \theta$，则令 $g \leftarrow \frac{\theta}{\|g\|_2} g$。梯度裁剪可以<strong>有效防止梯度爆炸导致的单步参数飞出悬崖</strong>（保留了梯度方向、限制了步长）；但它<strong>无法解决梯度消失</strong>——当远期时间步的梯度已经衰减到 $10^{-15}$ 并淹没在 FP32 舍入噪声中时，任何缩放都无法找回丢失的长程信号。真正解决梯度消失，必须从<strong>架构拓扑（LSTM 细胞状态 / 残差连接 / 注意力直连）</strong>下手。
</div>

---

## 四、LSTM 系统级剖析：四门控融合 GEMM 与加法梯度高速公路

### 4.1 双状态拆分与四门控融合计算

LSTM 将隐单元拆分为**隐状态 $h_t \in \mathbb{R}^{B \times H}$**（对外输出与门控计算接口）与**细胞状态 $c_t \in \mathbb{R}^{B \times H}$**（跨时间步的受保护线性记忆通道）。

![Lecture 15 Slide 16：LSTM 状态拆分图——从标准 RNN 单一隐状态 $h_t$ 演化为 $(h_t, c_t)$ 双轨状态传递](/assets/images/lec15_s16.png)

很多教材把 LSTM 的四个门写成 8 次独立的矩阵乘法（$W_{ii} x_t + W_{hi} h_{t-1}$、$W_{if} x_t + W_{hf} h_{t-1}$ 等）。但在真正的深度学习系统（Needle HW4、PyTorch、cuDNN）中，**绝对不会写 8 次小矩阵乘**，而是严格按照 Slide 17 的形式将其打包为**四门控融合 GEMM（Fused 4-Gate GEMM）**：

$$A_t = x_t W_{hx}^\top + h_{t-1} W_{hh}^\top + b_h = \begin{bmatrix} x_t & h_{t-1} \end{bmatrix} \begin{bmatrix} W_{hx}^\top \\ W_{hh}^\top \end{bmatrix} + b_h \in \mathbb{R}^{B \times 4H}$$

其中 $W_{hx} \in \mathbb{R}^{4H \times D}$，$W_{hh} \in \mathbb{R}^{4H \times H}$，$b_h \in \mathbb{R}^{4H}$。接着沿最后一维将 $A_t$ 均分为 4 个 $(B, H)$ 张量并施加非线性激活：

$$\begin{bmatrix} i_t,\; f_t,\; g_t,\; o_t \end{bmatrix} = \begin{bmatrix} \sigma(A_t^{(0)}),\; \sigma(A_t^{(1)}),\; \tanh(A_t^{(2)}),\; \sigma(A_t^{(3)}) \end{bmatrix}$$

$$c_t = c_{t-1} \circ f_t + i_t \circ g_t, \qquad h_t = \tanh(c_t) \circ o_t$$

### 4.2 硬件级 Roofline 分析：为什么必须做四门控融合 GEMM？

从 GPU 硬件执行视角（回顾 Lectures 10 & 12）分析，将 8 次分离 GEMM 融合为 1~2 次大 GEMM 带来三项决定性收益：

1. **输入与隐状态访存复用提升 $4\times$**：计算单个时间步的融合 GEMM $\begin{bmatrix} x_t & h_{t-1} \end{bmatrix} \in \mathbb{R}^{B \times (D+H)}$ 乘以权重 $W \in \mathbb{R}^{(D+H) \times 4H}$：
   - **总浮点计算量（FLOPs）**：$2 \cdot B \cdot (D+H) \cdot 4H = 8 B H (D+H)$ FLOPs；
   - **总访存流量（FP32，4 字节）**：读输入 $4 B(D+H)$ + 读权重 $4 \cdot 4H(D+H)$ + 写输出 $4 \cdot 4BH$ 字节。
   - **算术强度（Arithmetic Intensity, AI）**：

$$\mathrm{AI}_{\text{fused}} = \frac{8 B H (D+H)}{4 \left[ B(D+H) + 4H(D+H) + 4BH \right]} \approx \frac{2 B H}{B + 4H} \quad (\text{当 } D = H \text{ 时简化为 } \frac{4 B H}{3B + 4H})$$

   对比可知：若拆成 4 次独立门控计算，输入张量 $[x_t, h_{t-1}]$ 会被从 HBM 重复读取 $4$ 次；融合后仅需读取 $1$ 次，且输出维度从 $H$ 扩大为 $4H$，大幅增加了 GEMM 的输出 Tile 数量，能喂饱更多 GPU SM！
2. **揭示小 Batch 推理/训练的 Memory-Bandwidth Bound 本质**：当 $B = 1$（例如自回归单样本解码）且 $D = H = 1024$ 时：
   - $\mathrm{AI} \approx \frac{4 \times 1 \times 1024}{3 + 4096} \approx 1.0\text{ FLOP/Byte}$！
   - 现代 GPU（如 A100/H100）的计算/带宽拐点（Ridge Point）高达 $150 \sim 300\text{ FLOP/Byte}$。这意味着小批量 LSTM 的绝大部分时间都在等权重从显存搬运到寄存器，严重受限于**显存带宽**。
3. **削减内核启动（Kernel Launch）开销**：RNN 每个时间步的计算粒度本来就很小，在序列长度 $T = 512$ 上，把每步 8 个矩阵乘核函数融合为 1~2 个，再将随后的 4 个激活 + 逐元素门控融合为 1 个 Elementwise Fused Kernel，可直接把 CPU 端发起的 CUDA Kernel 数量减少 $5\times \sim 10\times$。

### 4.3 细胞状态“加法梯度高速公路”的严格数学证明

用 ASCII 数据流图透视 LSTM 单元内部的梯度主干道（顶部水平直通线）：

```text
c_{t-1} ─────────────────── ( × ) ─────────────────── ( + ) ───────────────────► c_t
                              ▲                         ▲                         │
                              │ f_t (遗忘门)             │                         ▼
                              │                       ( × )                    [ tanh ]
                              │                      ▲     ▲                      │
                              │                 i_t  │     │  g_t                 ▼
                           [ σ ]               [ σ ]       [ tanh ]            ( × ) ──► h_t
                              ▲                  ▲            ▲                  ▲
                              │                  │            │               o_t│ [ σ ]
                              └──────────────────┴────────────┴──────────────────┘
                                       Fused 4-Gate GEMM: W_hh h_{t-1} + W_hx x_t + b_h
                                                      ▲           ▲
                                                   h_{t-1}       x_t
```

为什么 Slide 18 强调“整套公式的核心秘密就在 $c_t = c_{t-1} \circ f_t + i_t \circ g_t$ 这一行”？我们对 $c_t$ 关于 $c_{t-1}$ 求全雅可比矩阵（注意 $h_{t-1} = \tanh(c_{t-1}) \circ o_{t-1}$ 也依赖 $c_{t-1}$，因此有直接路径与间接门控路径两部分）：

$$\frac{\partial c_t}{\partial c_{t-1}} = \underbrace{\mathrm{diag}(f_t)}_{\text{直接加法高速公路}} + \underbrace{\left( \mathrm{diag}(c_{t-1}) \frac{\partial f_t}{\partial h_{t-1}} + \mathrm{diag}(g_t) \frac{\partial i_t}{\partial h_{t-1}} + \mathrm{diag}(i_t) \frac{\partial g_t}{\partial h_{t-1}} \right) \frac{\partial h_{t-1}}{\partial c_{t-1}}}_{\text{经由 } h_{t-1} \text{ 的间接非线性路径}}$$

对比标准 RNN 与 LSTM 的梯度回传主项：

| 机制维度 | 标准 RNN（Vanilla RNN） | LSTM 细胞状态通路（Cell Highway） | ResNet 残差块（对比参照） |
| :--- | :--- | :--- | :--- |
| **状态更新公式** | $h_t = f(W_{hh} h_{t-1} + W_{hx} x_t + b_h)$ | $c_t = c_{t-1} \circ f_t + i_t \circ g_t$ | $x_\ell = x_{\ell-1} + \mathcal{F}(x_{\ell-1})$ |
| **跨步主雅可比** | $\prod_{j=k+1}^{t} \mathrm{diag}(f'(z_j)) W_{hh}$ | $\prod_{j=k+1}^{t} \mathrm{diag}(f_j) + \text{间接项}$ | $\prod_{j=k+1}^{\ell} \left(I + \frac{\partial \mathcal{F}_j}{\partial x_{j-1}}\right)$ |
| **是否反复左乘固定权重 $W_{hh}$** | **是**（特征值 $<1$ 必消失，$>1$ 必爆炸） | **否**（直接通路是对角门控矩阵，无 $W_{hh}$ 连乘） | **否**（恒等映射 $I$ 直通） |
| **饱和区行为** | $\tanh/\sigma$ 饱和 $\implies$ 导数 $\to 0$，**杀死梯度** | $f_t = \sigma(\cdot)$ 饱和在 $1$ $\implies$ $\mathrm{diag}(f_t) \approx I$，**无损保护梯度** | 恒等分支永不饱和 |

这一推导揭示了一个极具洞察力的反直觉事实：

- 在标准 RNN 中，把 $\mathrm{sigmoid}$ 推向饱和区是灾难性的（导数归零）；
- 在 LSTM 中，把遗忘门 $f_t = \sigma(z_f)$ 推向右侧饱和区（$z_f \gg 0 \implies f_t \approx \mathbf{1}$）时，虽然 $\frac{\partial f_t}{\partial z_f} \approx 0$，但 $f_t$ 本身作为**乘法缩放系数**乘在 $c_{t-1}$ 上，因此**上游梯度 $\frac{\partial \mathcal{L}}{\partial c_t}$ 乘以 $f_t \approx 1$ 后几乎无损地直接透传给 $c_{t-1}$**！
- **重要工程实践（Jozefowicz et al., 2015）**：在初始化 LSTM 时，常将遗忘门对应的偏置 $b_f$ 初始化为正数（如 $+1.0$ 或 $+2.0$），使训练初期 $f_t = \sigma(b_f) \approx 0.73 \sim 0.88$，在第一步反向传播就打通长程梯度高速公路，显著加速收敛。

---

## 五、序列显存账本、硬件并行瓶颈与架构扩展

### 5.1 BPTT 激活显存精确账本（Training vs Inference）

为什么训练长序列 LSTM 极易触发 `CUDA Out of Memory`？在推理阶段，我们只需保留当前时间步的状态 $(h_t, c_t)$，显存为常数级 $O(B \cdot L \cdot H)$；但在训练阶段，由于反向传播计算 $\bar{z}_t$ 与权重梯度必须读取前向每一步的输入与门控激活值，自动微分引擎必须把全部 $T$ 个时间步的中间张量常驻显存。

以 FP32（每元素 4 字节）、批次大小 $B$、序列长度 $T$、层数 $L$、隐状态维度 $H$（设 $D=H$）为例，统计每个时间步每层必须缓存的张量：

| 模型类型 | 每步每层前向必须缓存的激活张量（供 Backward 使用） | 缓存张量数（以 $B \times H$ 计） | 总激活显存公式（Bytes, FP32） |
| :--- | :--- | :---: | :---: |
| **Vanilla RNN（$\tanh$）** | 输入 $x_t$（底层共享）、隐状态 $h_t$（因为 $\tanh'(z_t) = 1 - h_t^2$ 可直接由 $h_t$ 复算） | $\approx 2$ | $\approx 8 B T L H$ |
| **Vanilla RNN（ReLU）** | 输入 $x_t$、前激活掩码/符号或 $h_t$ | $\approx 2$ | $\approx 8 B T L H$ |
| **LSTM（未融合 Autograd）** | 输入 $h_{t-1}, x_t$、未激活 $A_t(4H)$、门控 $(i_t, f_t, g_t, o_t)$、$c_t$、$\tanh(c_t)$、$h_t$ | 高达 $11 \sim 12$ | $\approx 44\text{–}48 \cdot B T L H$ |
| **LSTM（融合算子最优缓存）** | 仅存 $(i_t, f_t, g_t, o_t, c_t, \tanh(c_t), h_t)$（利用 $\sigma'=\sigma(1-\sigma)$、$\tanh'=1-\tanh^2$ 省去存 $A_t$） | $7 \sim 8$ | $\approx 28\text{–}32 \cdot B T L H$ |

**具体数值算例**：设 $B = 64,\; T = 512,\; L = 4,\; H = 1024$（仅是一个中等规模的 4 层 LSTM，参数量仅约 33M，权重本身在 FP32 下仅占 ~134 MB）：

- **优化后 LSTM 激活显存**：$32 \times 64 \times 512 \times 4 \times 1024 \approx 4.29 \times 10^9\text{ Bytes} \approx \mathbf{4.0\text{ GB}}$；
- **Needle 未融合基础 Autograd 激活显存**：若额外保存了 `split` 前的 $4H$ 拼接矩阵及中间逐元素乘法产物，激活显存可达 **6–8 GB**——是模型参数本身显存的 **50 倍以上**！

### 5.2 时间维串行瓶颈：从 RNN 走向 Transformer 的系统动因

尽管 LSTM 成功缓解了梯度消失，它却无法突破循环架构的根本计算图约束：

- **时间步间强数据依赖**：必须先算完 $h_1$ 才能算 $h_2$，算完 $h_{T-1}$ 才能算 $h_T$，时间步循环无法并行化，计算关键路径深度严格为 $\Theta(T)$；
- **多层流水线（Wavefront Parallelism）的局限**：对于堆叠 $L$ 层的 LSTM，一旦第 1 层算完 $h_1^{(1)}$，第 2 层就可以在计算 $h_1^{(2)}$ 的同时让第 1 层并行算 $h_2^{(1)}$（对角线波前推进）。但这最多只释放 $L$ 路并行（通常 $L \le 4$），在 $T = 1024$ 时串行步数依然高达 $T + L - 1 \approx 1027$ 步；
- **GPU 算力利用率低**：随着序列长度拉长，必须调小 Batch Size $B$ 以容纳 $O(BTLH)$ 显存，而小 $B$ 又导致单步 GEMM 落入低算术强度的带宽瓶颈。这正是 Lecture 17 中 **Transformer 用全并行矩阵乘（Self-Attention）取代时间步循环** 的底层硬件动因。

### 5.3 Seq2Seq 与双向 RNN 的架构权衡

在标准单向 RNN 基础上，Slides 22–23 给出了两种关键拓扑组合：

1. **序列到序列（Seq2Seq）编码器-解码器**：
   - Encoder 将任意长度源序列（如 `"Translating language is difficult <STOP>"`）压缩为一个固定维度的最终隐状态 $(h_{T_{\text{src}}}, c_{T_{\text{src}}})$；
   - Decoder 以该状态初始化，自回归生成目标序列（如 `"Traducir un idioma es difícil <STOP>"`）。
   - **架构瓶颈（预埋 Lecture 17 伏笔）**：无论源句子是 5 个词还是 500 个词，全部语义都必须被强行塞进一个固定长度的向量 $h_{T_{\text{src}}} \in \mathbb{R}^H$ 中，形成著名的**信息瓶颈（Information Bottleneck）**——后来 Bahdanau Attention 与 Transformer 正是为了打破这一瓶颈而生。

2. **双向循环神经网络（Bidirectional RNN）**：

![Lecture 15 Slide 23：双向循环神经网络架构——第 1 层沿时间正向传递，第 2 层沿时间反向传递，使任意时刻都能融合全序列信息](/assets/images/lec15_s23.png)

   在工程实现中，双向 RNN 存在两种常见变体，需注意区分：

   - **交错堆叠式（Slide 23 图示）**：第 1 层正向从 $t=1 \to T$ 计算 $h_t^{(1)}$，第 2 层反向从 $t=T \to 1$ 以 $h_t^{(1)}$ 为输入计算 $h_t^{(2)}$。此时 $h_t^{(2)}$ 已包含整个序列 $x_{1:T}$ 的信息；
   - **并行拼接式（PyTorch / 工业界标准 `bidirectional=True`）**：在同一层内独立运行一个正向 RNN（产出 $\overrightarrow{h}_t \in \mathbb{R}^H$）和一个反向 RNN（产出 $\overleftarrow{h}_t \in \mathbb{R}^H$），在每个时间步将两者沿特征维拼接为 $h_t = [\overrightarrow{h}_t;\; \overleftarrow{h}_t] \in \mathbb{R}^{2H}$。这种设计的系统优势在于：**正向链与反向链互不依赖，可在 GPU 上通过两个独立 CUDA Stream 完全并行执行**！

   > **严格因果约束警告**：双向 RNN **绝对不能直接用于自回归语言建模（预测 $x_{t+1}$）**，因为反向通路会将未来时刻 $x_{t+1}, \dots, x_T$ 的信息泄露给时刻 $t$，导致训练损失作弊归零但在真实生成时完全不可用。双向结构仅适用于**编码器（Encoder）**、序列标注或掩码语言建模（MLM，如 BERT）。

---

## 六、深度推导与工程自测题

{% details 自测题 1：为什么在 LSTM 反向传播中，即使 $f_t \approx 0.99$ 也会有微弱衰减？如何比较单层 ReLU RNN 与 LSTM 在 $T=100$ 时的梯度保留率？ %}
**解答与定量分析：**

1. **LSTM 细胞通路的衰减下界**：沿直接通路 $\frac{\partial c_t}{\partial c_k} \approx \prod_{j=k+1}^{t} \mathrm{diag}(f_j)$。
   - 若每步遗忘门 $f_j = 0.99$，经过 $T = 100$ 步后，梯度保留比例为 $0.99^{100} \approx 0.366$（仍保持在 $O(1)$ 量级，完全可有效更新早期权重）；
   - 即使每步 $f_j = 0.95$，经过 $T = 50$ 步仍保留 $0.95^{50} \approx 0.077$。更重要的是，**遗忘门 $f_t$ 是数据依赖的动态标量**，网络可以学会在需要长期记忆的特征通道上将 $f_t \to 0.999$，而在需要清空的短期特征通道上将 $f_t \to 0.01$。
2. **对比标准 ReLU RNN（Slide 13）**：
   - 在标准 RNN 中，单个固定权重矩阵 $W_{hh}$ 同时负责状态保存与非线性变换。只要 $W_{hh}$ 的方差从 $2/n$ 轻微下偏到 $1.5/n$，单步范数缩放率为 $\sqrt{0.75} \approx 0.866$；经过 $T = 100$ 步后，$0.866^{100} \approx 5.7 \times 10^{-7}$——相比 LSTM 衰减了将近 **6 个数量级**。
   - 并且标准 RNN 无法按输入内容动态把某几个隐状态维度的衰减率临时调回 $1.0$，而 LSTM 的输入相关门控 $f_t(x_t, h_{t-1})$ 赋予了模型“按需开关梯度高速公路”的能力。
{% enddetails %}

{% details 自测题 2：在 Needle HW4 中实现 `LSTMCell` 时，输入 `X` 形状为 `(B, D)`，状态 `(h, c)` 各为 `(B, H)`。请写出四门控融合 GEMM 的精确张量维度变换，并指出最容易踩的 3 个工程 Bug！ %}
**解答与 HW4 实现要点：**

1. **精确张量维度流（与 Needle `nn_sequence.py` 对齐）**：
   - 权重参数：`W_ih` 形状 `(D, 4*H)`，`W_hh` 形状 `(H, 4*H)`；若带偏置：`bias_ih` 与 `bias_hh` 形状均为 `(4*H,)`。
   - 单次融合线性变换（2 次大 GEMM 替代 8 次小 GEMM）：
     ```python
     gates = X @ self.W_ih + h @ self.W_hh
     if self.bias:
         gates = gates + self.bias_ih.broadcast_to(gates.shape) \
                       + self.bias_hh.broadcast_to(gates.shape)
     ```
     此时 `gates` 的形状为 `(B, 4*H)`。
   - 切分四门（注意 Needle 中 `ops.split` 会沿目标轴拆分为单元素切片，因此需先 `reshape((B, 4, H))` 再沿 `axis=1` 做 `split`）：
     ```python
     # gates: (B, 4*H) -> (B, 4, H) -> tuple of 4 tensors each of shape (B, H)
     i_raw, f_raw, g_raw, o_raw = ops.split(gates.reshape((B, 4, H)), axis=1)
     i = self.sigmoid(i_raw)
     f = self.sigmoid(f_raw)
     g = ops.tanh(g_raw)
     o = self.sigmoid(o_raw)
     c_out = f * c + i * g
     h_out = o * ops.tanh(c_out)
     ```
2. **HW4 高频 Bug 排雷**：
   - **Bug 1（门控顺序搞反）**：PyTorch 与 Needle 统一遵循 **`(i, f, g, o)`** 顺序（输入门、遗忘门、候选单元、输出门）。一旦把 `f` 和 `g` 顺手写反，前向数值就会与 PyTorch 参考测试完全不匹配。
   - **Bug 2（`reshape` 维度顺序错误）**：把 `(B, 4*H)` 误 `reshape` 为 `(B, H, 4)` 再按 `axis=2` 切分，会导致每个门控取到的是原向量的交错步长元素而非连续块，数学上完全等价于打乱了权重列顺序！必须 `reshape((B, 4, H))` 并沿 `axis=1` 切分。
   - **Bug 3（多层/多步训练忘记 `detach` 或 `h0` 设备/dtype 不一致）**：当 `h0` 为 `None` 时默认初始化全零张量，必须显式传入 `device=X.device, dtype=X.dtype`，否则在 CUDA 后端运行 `LSTM` 时会触发 CPU/GPU 张量混算崩溃。
{% enddetails %}

{% details 自测题 3：给定一个 2 层 LSTM（$H = 512, D = 512$），分别计算 Batch Size $B = 1$（在线推理）与 $B = 128$（离线训练）下单时间步单层的融合 GEMM 算术强度（FP32），并据此判断两者分别处于 Roofline 模型的哪个区域？ %}
**解答与 Roofline 数值计算：**

对于单层单步 LSTM，拼接输入 $\begin{bmatrix} x_t & h_{t-1} \end{bmatrix}$ 维度为 $(B, 1024)$，融合权重矩阵维度为 $(1024, 2048)$，输出维度为 $(B, 2048)$。

- **FLOPs**：$2 \times B \times 1024 \times 2048 = 4{,}194{,}304 \cdot B$ FLOPs；
- **FP32 访存字节数**：$4 \times \left(1024 B + 1024 \times 2048 + 2048 B\right) = 4 \times (3072 B + 2{,}097{,}152)$ Bytes。

代入两个不同的 Batch Size：

1. **当 $B = 1$（单样本自回归推理）**：
   - $\text{FLOPs} \approx 4.19 \times 10^6$；
   - $\text{Bytes} \approx 8.40 \times 10^6\text{ Bytes}$（99.85% 的访存全在读取 8.39 MB 的权重矩阵！）；
   - $\mathrm{AI} = \frac{4.19 \times 10^6}{8.40 \times 10^6} \approx \mathbf{0.50\text{ FLOP/Byte}}$。
   - **结论**：深度处于 **Memory-Bandwidth Bound（显存带宽受限）** 区域，GPU 计算核心利用率不足 $1\%$。工程上需要依赖批处理（Dynamic Batching）或权重量化（INT8/INT4，见 Lec 23）来减少权重搬运字节数。

2. **当 $B = 128$（批量训练）**：
   - $\text{FLOPs} \approx 5.37 \times 10^8$；
   - $\text{Bytes} = 4 \times (393{,}216 + 2{,}097{,}152) \approx 9.96 \times 10^6\text{ Bytes}$；
   - $\mathrm{AI} = \frac{5.37 \times 10^8}{9.96 \times 10^6} \approx \mathbf{53.9\text{ FLOP/Byte}}$。
   - **结论**：相比 $B=1$ 算术强度提升了 **$108\times$**，在 FP32 CUDA Core 上（例如 A100 FP32 峰值 19.5 TFLOPS、带宽 2 TB/s，拐点约 $9.75\text{ FLOP/Byte}$）已经完全进入 **Compute Bound（计算受限）** 区域；但在 TF32/FP16 Tensor Core 上（拐点 $\sim 156\text{ FLOP/Byte}$）仍偏带宽受限，需进一步增大 $B$ 或 $H$。
{% enddetails %}
