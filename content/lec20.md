本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026）第 20 讲，由 **Tianqi Chen** 主讲（课程共同讲师为 Tim Dettmers），主题为 **深度生成模型（Generative Models）**。本讲从判别式分类模型过渡到生成式建模，系统讲解两大核心范式——**生成对抗网络（GAN）**与**扩散模型（Diffusion Models）**——的数学原理、训练与采样机制，最后从深度学习系统“模块化组合（Composability）”的视角剖析 DCGAN 与 CycleGAN 的架构设计。

---

## 一、课程概览与问题定义（Slides 01–05）

### Slide 01 · 课程标题页

![Slide 01：10-414/714 Deep Learning Systems —— Generative Models 课程封面页](/assets/slides/lec20/slide-01.jpg)

- **课程信息**：CMU 10-414 / 714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026）
- **本讲主题**：**生成模型（Generative Models）**
- **主讲教师**：Tianqi Chen（本讲主讲）与 Tim Dettmers，Carnegie Mellon University

### Slide 02 · 课程大纲（总览）

![Slide 02：本讲核心大纲 —— 生成对抗训练（GAN）与扩散模型（Diffusion Models）](/assets/slides/lec20/slide-02.jpg)

本讲围绕深度生成建模的两大核心技术路线展开：

1. **生成对抗训练（Generative adversarial training, GAN）**：通过生成器与判别器的极小极大博弈学习目标数据分布，并将其作为可组合的模块化组件应用于图像生成与非配对图像翻译任务。
2. **扩散模型（Diffusion models）**：基于随机微分方程（SDE）的前向加噪与反向去噪过程、分数匹配（Score Matching）目标推导、噪声预测训练与潜在空间扩散（Latent Diffusion）。

### Slide 03 · 第一部分导引：生成对抗训练

![Slide 03：大纲高亮 —— 第一部分聚焦生成对抗训练（Generative adversarial training）](/assets/slides/lec20/slide-03.jpg)

本页作为章节切换页，标示课程首先进入第一部分：**生成对抗训练（Generative adversarial training）**。

### Slide 04 · 从分类器到生成器

![Slide 04：从分类器到生成器的范式转换。上方为类别概率预测器，输入数字图像 $x$ 并输出接近真实标签 $y=6$ 的预测 $\hat{y}$；下方为数字生成器，多次采样随机向量经上采样网络生成样本集合，目标是逼近目标数据分布](/assets/slides/lec20/slide-04.jpg)

对比监督学习中的**类别概率预测器（Class probability predictor）**与生成建模中的**数字生成器（Digits generator）**：

1. **类别概率预测器（监督分类）**：
   - 输入图像样本 $x$（例如手写数字 $6$ 的图像），经过卷积下采样编码网络得到模型输出 $h_\theta(x)$，并进一步产生预测类别 $\hat{y}$，与真实标签 $y = 6$ 进行对比。
   - **目标（Goal）**：让模型预测的类别 $\hat{y}$ 尽可能接近真实标签 $y$（predicted class get close to the label）。
2. **数字生成器（生成建模）**：
   - 虚线框内部表示一个**多次运行（Run multiple times）**的采样过程：输入一个**随机向量（Random vector）**，经过上采样生成网络输出一张合成数字图像；重复多次即可得到一批**生成样本（Generated samples）**。
   - 右侧对照的是**目标数据分布（Target data distribution）**中的真实手写数字样本网格。
   - **目标（Goal）**：让生成样本集合的概率分布“接近（close）”于目标数据分布（make the distribution of generated samples "close" to target data distribution）。

### Slide 05 · 定义概率分布之间的“距离”

![Slide 05：定义概率分布之间的距离 —— 对比生成样本分布与目标数据分布，说明生成训练需要衡量分布间差异并让生成样本看起来像真的](/assets/slides/lec20/slide-05.jpg)

与有监督分类任务不同，生成式建模的训练“目标”并不像逐样本标签那样直观：

- 与监督分类场景不同，生成模型的“目标”没那么显而易见（Unlike supervised classification setting, the "goal" is less obvious）。
- 为了构建有效的训练机制，我们需要在**生成数据集（Generated samples）**与**真实数据集（Target data distribution）**之间定义一种分布“距离（distance）”，并利用这种距离来驱动模型训练。
- 用自然语言来直白描述我们真正想要的性质：**确保生成出来的样本“看起来像真的（looks real）”**。

---

## 二、生成对抗网络（GAN）（Slides 06–09）

### Slide 06 · 借助神谕判别器学习生成器

![Slide 06：借助神谕判别器学习生成器 —— $z \sim \mathcal{N}(0, 1)$ 经生成器 $G$ 输出伪造数据 $G(z)$，与真实数据 $x$ 分别送入神谕判别器得到真假概率 $D(G(z))$ 与 $D(x)$](/assets/slides/lec20/slide-06.jpg)

假设我们拥有一个理想的**神谕判别器（Oracle Discriminator）**，它能够准确分辨输入数据究竟来自真实数据集还是伪造样本：

- **两条数据通路**：
  - **伪造数据分支**：从标准正态分布采样随机向量 $z \sim \mathcal{N}(0, 1)$，输入**生成器 $G$（Generator $G$）** 生成伪造数据（fake data）$G(z)$，再送入神谕判别器输出 $D(G(z))$（判定为真实或伪造，Real or fake）。
  - **真实数据分支**：直接将真实数据（real data）$x$ 送入神谕判别器输出 $D(x)$（Real or fake）。
- **判别器输出含义**：$D(\cdot)$ 表示“输入来自真实数据集的概率（Probability that input comes from the real dataset）”，其通过 Sigmoid 函数参数化为：

$$D(x) = \frac{1}{1 + e^{-h(x)}}$$

既然神谕判别器能够区分真假，我们就可以训练生成器 $G$ 去“欺骗（fool）”神谕判别器——也就是**最大化判别器的损失**。由此得到**生成器目标（Generator objective）**：

$$\max_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

### Slide 07 · 学习判别器

![Slide 07：学习判别器 —— 将神谕判别器替换为可学习的判别器 $D$，利用真实数据 $x$ 与生成伪造数据 $G(z)$ 通过二元交叉熵目标训练 $D$](/assets/slides/lec20/slide-07.jpg)

在现实中，我们并没有现成的神谕判别器，但完全可以利用真实数据 $x$ 和生成器当前产生的伪造数据 $G(z)$ 来**从数据中学习一个判别器 $D$（Discriminator $D$）**。

将真实样本标签设为 $1$、伪造样本标签设为 $0$，通过标准二元交叉熵损失训练判别器区分真假，由此得到**判别器目标（Discriminator objective）**：

$$\min_{D} \left\{ -\mathbb{E}_{x \sim \text{Data}} \big[ \log D(x) \big] - \mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

### Slide 08 · 生成对抗网络（极小极大博弈）

![Slide 08：生成对抗网络（GAN）—— 将生成器与判别器目标统一为极小极大（minimax）博弈，并给出实践中的非饱和生成器目标](/assets/slides/lec20/slide-08.jpg)

将判别器 $D$ 与生成器 $G$ 的优化目标合并到一起，便构成了 $D$ 与 $G$ 之间的**极小极大（Minimax）博弈**：

$$\min_{D} \max_{G} \left\{ -\mathbb{E}_{x \sim \text{Data}} \big[ \log D(x) \big] - \mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

**实践中的重要修正（非饱和生成器目标）**：

在实际训练中，我们通常**不**直接最大化 $-\log(1 - D(G(z)))$，而是改用以下目标来优化生成器 $G$：

$$\min_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \big[ \log D(G(z)) \big] \right\}$$

其核心含义是：**最大化判别器将生成图像预测为“真实”的概率**（在训练初期生成器较弱、$D(G(z)) \approx 0$ 时，该非饱和目标能提供更强的梯度信号，避免梯度消失）。

### Slide 09 · 生成对抗训练的工程实践流程

![Slide 09：生成对抗训练的工程实践流程 —— 交替执行判别器小批量更新与生成器小批量更新（可通过传入 label=1 实现）](/assets/slides/lec20/slide-09.jpg)

GAN 的训练是一个**交替迭代过程（Iterative process）**，每轮迭代依次执行两个步骤：

1. **判别器更新（Discriminator update）**：
   - 采样一个小批量（minibatch）的伪造样本判别输出 $D(G(z))$，并抽取一个小批量的真实样本判别输出 $D(x)$；
   - 固定 $G$ 的参数，更新 $D$ 以最小化：

$$\min_{D} \left\{ -\mathbb{E}_{x \sim \text{Data}} \big[ \log D(x) \big] - \mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

2. **生成器更新（Generator update）**：
   - 采样一个小批量的 $D(G(z))$；
   - 固定 $D$ 的参数，更新 $G$ 以最小化：

$$\min_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \big[ \log D(G(z)) \big] \right\}$$

   - 在工程实现中，这一步可以通过**直接向二元交叉熵损失传入 $\text{label} = 1$** 轻松完成。

---

## 三、扩散模型（Diffusion Models）（Slides 10–19）

### Slide 10 · 第二部分导引：扩散模型

![Slide 10：大纲高亮 —— 第二部分聚焦扩散模型（Diffusion models）](/assets/slides/lec20/slide-10.jpg)

本页作为章节切换页，标示课程进入第二部分：**扩散模型（Diffusion models）**。

### Slide 11 · 随机微分方程（SDE）基础

![Slide 11：随机微分方程（SDE）及其离散数值模拟 —— 拆解漂移项 $f(x_t)$、扩散项 $\sqrt{2D(x_t,t)}$ 与维纳过程 $dW_t$ 的物理意义](/assets/slides/lec20/slide-11.jpg)

**随机微分方程（Stochastic Differential Equation, SDE）**描述了状态变量 $x_t$ 在空间中的随机演化运动（Describes a stochastic movement of $x_t$ in the space），其连续时间形式为：

$$dx_t = f(x_t)\,dt + \sqrt{2 D(x_t, t)}\,dW_t$$

其中各项物理意义如下：

- **漂移项（Drift term）** $f(x_t)$：确定性方向项，将状态拉向分布的高密度众数（pulls towards modes）；
- **扩散项（Diffusion term）** $\sqrt{2 D(x_t, t)}$：随机扩散项，向系统持续注入噪声（inject noise）；
- **维纳过程（Wiener process）** $W_t$：连续时间高斯白噪声过程（gaussian white noise, see the discrete view）。

在离散视角下，取足够小的步长 $\eta_t$，该随机过程的**离散模拟（Discrete simulation of the process）**写为：

$$x_{t+1} \leftarrow x_t + \eta_t f(x_t) + \mathcal{N}\!\left(0,\, 2\eta_t D(x_t, t)\right)$$

其中 $\eta_t f(x_t)$ 对应漂移更新，$\mathcal{N}(0, 2\eta_t D(x_t, t))$ 对应扩散噪声注入。

### Slide 12 · 前向扩散过程

![Slide 12：前向扩散过程 —— 从真实图像分布 $q(x_0)$ 出发，随时间向右逐步注入高斯噪声直至接近标准正态白噪声 $q(x_T)$，并给出前向 SDE 与离散化形式](/assets/slides/lec20/slide-12.jpg)

**前向扩散过程（Forward Diffusion Process）**将来自真实数据分布 $q(x_0)$ 的原始图像 $x_0$ 逐步注入高斯噪声（Gradually add gaussian noise），最终生成近似标准正态分布的白噪声 $x_T \sim q(x_T)$（Close to standard normal distribution；插图来源：[CVPR 2022 Diffusion Models Tutorial](https://cvpr2022-tutorial-diffusion-models.github.io/)）。

其**前向 SDE（Forward SDE）** 定义为：

$$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$$

对应的**离散化形式（Discretized form）** 为：

$$x_{t+1} \leftarrow \left(1 - \frac{1}{2}\eta_t \beta(t)\right) x_t + \mathcal{N}\!\left(0,\, \eta_t \beta(t)\right)$$

- 第一项 $\left(1 - \frac{1}{2}\eta_t\beta(t)\right) x_t$ 使状态向原点 $0$ 收缩（Drifts toward 0）；
- 第二项 $\mathcal{N}(0, \eta_t\beta(t))$ 注入高斯随机噪声（Add noise）。

经过前向扩散过程后，原始图像 $x_0$ 被转化为白噪声 $x_T$。

### Slide 13 · 反向（去噪）过程

![Slide 13：反向去噪过程 —— 从白噪声 $q(x_T)$ 沿时间反方向通过包含分数函数 $\nabla_{x_t}\log q(x_t)$ 的反向 SDE 恢复数据分布 $q(x_0)$](/assets/slides/lec20/slide-13.jpg)

给定原始样本 $x_0$，从前向联合分布 $q(x_0, \dots, x_t, \dots, x_T \mid x_0)$ 中采样十分容易。而在生成阶段，我们需要沿着时间反方向运行轨迹 $x_T, \dots, x_t, \dots, x_0$，该反向过程可以由如下**反向 SDE（Reverse SDE）** 描述：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \beta(t)\nabla_{x_t}\log q(x_t)\right] dt + \sqrt{\beta(t)}\,dW_t$$

其中关键项 $\nabla_{x_t}\log q(x_t)$ 被称为**分数函数（Score function）**。如果我们能够数值模拟这个反向过程，就可以从纯噪声 $x_T$ 出发生成真实数据分布 $q(x_0)$。<d-footnote>注：关于反向 SDE 的符号约定，按 Anderson (1982) 反向时间定理，当时间步增量 $dt < 0$（从 $T$ 逆向积分至 $0$）时，前向 SDE $dx_t = -\frac{1}{2}\beta(t)x_t\,dt + \sqrt{\beta(t)}\,dW_t$ 对应的严格反向 SDE 为 $dx_t = \left[-\frac{1}{2}\beta(t)x_t - \beta(t)\nabla_{x_t}\log q(x_t)\right]dt + \sqrt{\beta(t)}\,d\bar{W}_t = -\left[\frac{1}{2}\beta(t)x_t + \beta(t)\nabla_{x_t}\log q(x_t)\right]dt + \sqrt{\beta(t)}\,d\bar{W}_t$。将其与 Slide 15 的参数化 $\nabla_{x_t}\log q(x_t) \approx s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$ 代入，即可精准得到 Slide 17 的生成方程 $dx_t = -\left[\frac{1}{2}\beta(t)x_t - \beta(t)\frac{\epsilon_\theta(x_t, t)}{\sigma_t}\right]dt + \sqrt{\beta(t)}\,dW_t$。此处正文中忠实保留原讲义 Slides 13–14 的书写。</d-footnote>

### Slide 14 · 反向过程的分数匹配与计算障碍

![Slide 14：反向过程的分数匹配 —— 用神经网络 $s_\theta(x_t, t)$ 近似红框标出的分数函数 $\nabla_{x_t}\log q(x_t)$，并指出边缘分数没有闭式解析解的问题](/assets/slides/lec20/slide-14.jpg)

为了求解反向 SDE，最直接的思路是引入神经网络 $s_\theta(x_t, t)$ 来近似未知的分数函数 $\nabla_{x_t}\log q(x_t)$，最小化以下均方误差：

$$\min_{\theta}\; \mathbb{E}_{t \sim U(0, T),\, x_t \sim q(x_t)} \Big[ \big\| s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t) \big\|^2 \Big]$$

**面临的问题（Issue）**：我们无法写出边缘对数密度梯度 $\nabla_{x_t}\log q(x_t)$ 的闭式解析公式（we don't have close-form formula for $\nabla_{x_t}\log q(x_t)$），因此该目标无法直接计算优化。

### Slide 15 · 条件分数匹配与噪声预测参数化推导

![Slide 15：条件分数匹配推导全流程 —— 从前向 SDE 推导出闭式条件分布 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2\mathbf{I})$，通过重参数化采样将条件分数化简为 $-\epsilon/\sigma_t$，最终转化为噪声预测目标](/assets/slides/lec20/slide-15.jpg)

虽然边缘分布 $q(x_t)$ 没有闭式解，但由线性前向 SDE $dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$ 可以严格推导出给定 $x_0$ 时的**条件转移分布**为精确高斯分布：

$$q(x_t \mid x_0) = \mathcal{N}\!\left(\gamma_t x_0,\, \sigma_t^2 \mathbf{I}\right)$$

其中系数满足：

$$\gamma_t = e^{-\frac{1}{2}\int_0^t \beta(s)\,ds}, \qquad \sigma_t^2 = 1 - e^{-\int_0^t \beta(s)\,ds}$$

于是我们可以将目标替换为可计算的**修正匹配目标（Modified matching objective）**：

$$\min_{\theta}\; \mathbb{E}_{t \sim U(0, T),\, x_0 \sim q(x_0),\, x_t \sim q(x_t \mid x_0)} \Big[ \big\| s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t \mid x_0) \big\|^2 \Big]$$

进一步通过以下三步化简：

1. **采样 $x_t$（Sample $x_t$）**：利用重参数化技巧：

$$x_t = \gamma_t x_0 + \sigma_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

2. **化简分数函数（Simplify the score）**：

$$\nabla_{x_t}\log q(x_t \mid x_0) = -\nabla_{x_t} \frac{(x_t - \gamma_t x_0)^2}{2\sigma_t^2} = -\frac{x_t - \gamma_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}$$

3. **噪声预测参数化（Parameterize）**：令分数网络参数化为 $s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$，代入目标函数即得：

$$\min_{\theta}\; \mathbb{E}_{t \sim U(0, T),\, x_0 \sim q(x_0),\, \epsilon \sim \mathcal{N}(0, \mathbf{I})} \left[ \frac{1}{\sigma_t^2} \big\| \epsilon_\theta(x_t, t) - \epsilon \big\|^2 \right]$$

### Slide 16 · 扩散模型的训练流程

![Slide 16：训练扩散模型 —— 随机采样时间步 $t \sim U(0, T)$ 与高斯噪声 $\epsilon$ 一步构造 $x_t$，通过时间步加权损失 $\frac{\lambda_t}{\sigma_t^2}\|\epsilon_\theta(x_t, t) - \epsilon\|^2$ 更新噪声预测网络](/assets/slides/lec20/slide-16.jpg)

基于上一页推导出的闭式条件分布 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2 \mathbf{I})$，训练过程无需多步迭代加噪，每一步只需：

1. **采样（Sample）**：均匀采样时间步 $t \sim U(0, T)$，采样高斯噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$，直接计算加噪样本：

$$x_t = \gamma_t x_0 + \sigma_t \epsilon$$

2. **更新参数**：更新噪声预测网络 $\epsilon_\theta(x_t, t)$ 以最小化加权损失：

$$\frac{\lambda_t}{\sigma_t^2} \big\| \epsilon_\theta(x_t, t) - \epsilon \big\|^2$$

   其中 $\lambda_t$ 为**时间步权重（Time step weighting）**，实践中通常取 $\lambda_t = \sigma_t^2$（从而消去分母 $\sigma_t^2$，简化为无权重均方误差）。

- **核心直觉（Intuition）**：**我们本质上就是在预测注入的噪声 $\epsilon$（we are predicting the noise $\epsilon$）！**

### Slide 17 · 扩散模型的生成（采样）过程

![Slide 17：扩散模型的生成过程 —— 将学到的噪声预测网络 $\epsilon_\theta(x_t, t)$ 代入反向 SDE，在每个时间步沿着预测噪声的反方向迈出一小步](/assets/slides/lec20/slide-17.jpg)

对比前向 SDE $dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$，将训练好的噪声预测网络代入后，得到**生成过程（Generation process）**：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \frac{\beta(t)\epsilon_\theta(x_t, t)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\,dW_t$$

- **核心直觉（Intuition）**：在每一步迭代中，沿着**预测噪声 $\epsilon_\theta(x_t, t)$ 的反方向**迈出一小步（take a small step in reverse direction of predicted noise）。
- **数值求解灵活性**：在实际系统中，存在多种不同的数值方法（如 Euler-Maruyama、DDPM、DDIM 及高阶 ODE/SDE 求解器）来离散运行这一生成过程（Different ways to numerically run the generation process）。

### Slide 18 · 潜在空间扩散模型（Latent Diffusion Models）

![Slide 18：潜在空间扩散模型（LDM）架构图 —— 先通过编码器 $\mathcal{E}$ 将像素空间图像 $x$ 压缩至潜在空间 $z$，在潜在空间内结合条件编码器 $\tau_\theta$ 与交叉注意力 U-Net 完成 $\times(T-1)$ 步去噪，最后由解码器 $\mathcal{D}$ 还原为高分辨率像素图像 $\tilde{x}$](/assets/slides/lec20/slide-18.jpg)

引用自 Rombach et al., *"High-Resolution Image Synthesis with Latent Diffusion Models"*, CVPR 2022（Stable Diffusion 核心架构）：

- **图解工作流**：
  - **像素空间（Pixel Space）**：原始高分辨率图像 $x$ 经编码器 $\mathcal{E}$ 压缩为低维潜在表示 $z$；去噪完成后的潜在向量再由解码器 $\mathcal{D}$ 重建为高分辨率输出图像 $\tilde{x}$。
  - **潜在空间（Latent Space）**：前向扩散过程（$z \to z_T$）与基于 **Denoising U-Net** $\epsilon_\theta$ 的 $\times(T-1)$ 步反向去噪循环（$z_T \to z_{T-1} \to \dots \to z$）全部在紧凑的潜在空间内执行。U-Net 内部包含跳跃连接（skip connection）与多组交叉注意力（crossattention，$Q, K, V$）模块。
  - **条件控制（Conditioning）**：语义分割图（Semantic Map）、文本（Text）、表征（Representations）或参考图像（Images）等条件输入经特定模态编码器 $\tau_\theta$ 编码后，通过特征拼接（concat）或交叉注意力切换开关（switch）注入 U-Net，从而实现可控生成。
- **核心思想**：
  1. 在低维潜在空间中运行扩散过程（Running diffusion process in latent space），大幅降低高分辨率生成的计算与显存开销；
  2. 去噪完成后解码回高分辨率像素空间（Decode back to higher resolution pixel space）。

### Slide 19 · GAN 与扩散模型的对比

![Slide 19：对比 GAN 与扩散模型 —— GAN 通过生成器 $G(z)$ 单步生成结果，而扩散模型学习多步迭代细化过程](/assets/slides/lec20/slide-19.jpg)

从生成机制与系统特性两个层面对比两类生成范式：

- **GAN**：输入 $z \sim \mathcal{N}(0, 1)$ 经过生成器 $G$ 直接输出 $G(z)$，即**通过单步 $G$ 生成输出（Generate output by single step $G$）**。
- **Diffusion Models**：从白噪声出发逐步去除噪声还原清晰图像，即**学习迭代细化过程而非单步生成（Learning iterative refinement instead of single step generation）**。

| 对比维度 | GAN（生成对抗网络） | 扩散模型（Diffusion Models） |
| :--- | :--- | :--- |
| **生成机制** | $z \sim \mathcal{N}(0, 1) \xrightarrow{G} G(z)$，**单步（Single-step）** 前向传播直接产出结果 | 学习**多步迭代细化（Iterative refinement）** 过程，从噪声逐步去噪为目标样本 |
| **核心范式** | 生成器与判别器的对抗极小极大博弈 | 基于 SDE / 分数匹配的逐步去噪与噪声预测 |
| **训练与推理特点** | 推理极快（单次前向），但对抗博弈存在训练不稳定与模式坍塌挑战 | 训练目标稳定（简单的均方误差回归），但推理需多次迭代调用神经网络 |

---

## 四、深度学习的模块化组合：从 DCGAN 到 CycleGAN（Slides 20–29）

### Slide 20 · 大纲回顾与系统视角切换

![Slide 20：大纲回顾 —— 结合 GAN 与扩散模型基础，进一步从模块化系统视角剖析 GAN 的组合应用](/assets/slides/lec20/slide-20.jpg)

在掌握了 GAN 与扩散模型的核心原理后，本页作为过渡，引出最后一部分内容：如何站在**深度学习系统模块化（Modularity）**的视角，把 GAN 当作一种通用“积木”嵌入复杂的网络架构中（以 DCGAN 与 CycleGAN 为例）。

### Slide 21 · 深度学习本质上是模块化的

![Slide 21：深度学习的层次化模块化结构 —— 从多层残差网络、单个残差块逐级拆解到底层 Linear（transpose + matmul）与 ReLU（max）算子](/assets/slides/lec20/slide-21.jpg)

深度学习系统之所以具备极强的表达与工程复用能力，是因为它天然具有**层次化的模块化结构（Deep learning is modular in nature）**：

- **高层架构（Multi-layer Residual Net）**：输入 $x$ 依次经过多个 `Residual Block`，再接 `Linear` 与 `Softmax CrossEntropy` 输出损失；
- **中层模块（Residual block）**：每个 `Residual Block` 内部封装了 $h_1 \to \text{Linear} \to \text{ReLU} \to \text{Linear} \to (+) \to h_2$ 以及从 $h_1$ 到 $+$ 的恒等跳跃连接；
- **底层算子（Linear & ReLU）**：
  - `Linear` 模块进一步拆解为权重 $w_1$ 经 `transpose` 得到 $h_2$，再与输入 $h_1$ 执行 `matmul` 得到 $h_3$；
  - `ReLU` 模块拆解为将输入 $h_1$ 与常量 $0$ 取 `max` 得到 $h_2$。

### Slide 22 · 将 GAN 作为一个可组合模块

![Slide 22：将 GAN 用作可组合模块 —— 多次运行生成器 $G$ 产生生成数据集合，与真实数据集合一同送入判别器 $D$ 构成即插即用的 GAN “loss”](/assets/slides/lec20/slide-22.jpg)

把模块化思想推广到生成建模中，我们可以把 GAN 封装为一个类似损失函数的可组合组件：

- 多次运行生成器 $G$（Run multiple times）产出**生成数据集合（Collection of generated data）**；
- 将生成数据集合与**真实数据集合（Collection of real data）**一同输入判别器 $D$，作为一个 **GAN “loss”** 模块。
- **核心设计思想**：
  - GAN 严格意义上并不完全等同于静态的数学损失函数，因为它内部包含了一个交替迭代更新流程（involves an iterative update recipe）；但我们依然可以像使用普通损失函数一样，将它与其他神经网络模块自由组合。
  - **使用准则**：每当我们希望**一个数据集合在分布上“看起来像（look like）”另一个数据集合**时，就可以接入一个 GAN “loss” 模块。

### Slide 23 · DCGAN：深度卷积生成对抗网络

![Slide 23：DCGAN 架构 —— 生成器使用包含 Conv2dTranspose 的卷积上采样单元从 $z \sim \mathcal{N}(0, 1)$ 生成伪造图像，判别器使用卷积下采样网络输出真假预测](/assets/slides/lec20/slide-23.jpg)

**DCGAN（Deep Convolutional Generative Adversarial Networks）** 是将卷积神经网络模块化地嵌入 GAN 的经典范例：

- **生成器（Generator）**：以高斯随机向量 $z \sim \mathcal{N}(0, 1)$ 为输入，经由一系列基于**二维转置卷积（`Conv2dTranspose`，幻灯片标注为 `Convolutional units with Conv2dTranpose`）**的上采样卷积单元逐步放大空间特征图，输出伪造图像（Fake image）。
- **判别器（Discriminator）**：接收真实图像或伪造图像（Fake image），通过标准卷积下采样网络提取特征并输出真假概率预测（Prediction）。

### Slide 24 · CycleGAN：图像到图像翻译效果展示

![Slide 24：CycleGAN 图像翻译效果示例 —— 展示莫奈画作与真实照片、斑马与马、夏季与冬季风景互转，以及同一风景照转换为莫奈、梵高、塞尚与浮世绘四种艺术风格](/assets/slides/lec20/slide-24.jpg)

**CycleGAN**（Zhu et al., *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*, ICCV 2017）展示了在**无成对训练数据**的条件下实现高质量跨域图像翻译的效果：

- **双向风格/域互转（上两行）**：
  - **莫奈画作 $\leftrightarrow$ 真实照片（Monet $\leftrightarrow$ Photos）**：支持 `Monet -> photo` 与 `photo -> Monet`；
  - **斑马 $\leftrightarrow$ 马（Zebras $\leftrightarrow$ Horses）**：支持 `zebra -> horse` 与 `horse -> zebra`；
  - **夏季 $\leftrightarrow$ 冬季（Summer $\leftrightarrow$ Winter）**：支持 `summer -> winter` 与 `winter -> summer`。
- **多画家风格迁移（第三行）**：将同一张真实风景照片（Photograph）分别翻译为 **Monet（莫奈）**、**Van Gogh（梵高）**、**Cezanne（塞尚）** 与 **Ukiyo-e（浮世绘）** 风格。

### Slide 25 · CycleGAN：非配对问题定义与结构目标

![Slide 25：CycleGAN 问题设定 —— 对比成对数据集 $\{(x_i, y_i)\}$ 与非配对数据集 $\{X\}, \{Y\}$，阐明 CycleGAN 的目标是学习两个非配对集合之间的双向翻译器](/assets/slides/lec20/slide-25.jpg)

本页对比了两种图像翻译的数据前提：

- **配对数据（Paired）**：样本一一对应成对出现 $\{(x_i, y_i)\}$（如左侧鞋履线稿 $x_i$ 与对应实物彩色图 $y_i$）；
- **非配对数据（Unpaired）**：仅有各自独立收集的两个图像集合 $X$ 与 $Y$（如左侧欧洲风景实拍照片集合 $X$ 与莫奈/印象派画作集合 $Y$），样本之间不存在逐一对应关系。
- **CycleGAN 核心目标**：在两个**非配对（unpaired）数据集合** $X$ 和 $Y$ 之间学习一个**双向翻译器（bi-directional translator）**。

### Slide 26 · CycleGAN 模型结构（一）：双向分布对抗模块

![Slide 26：CycleGAN 双向对抗模块 —— 翻译器 $G: X \to Y$ 配合 $\text{GAN}_Y$ 约束 $\hat{Y}$ 像 $Y$，翻译器 $F: Y \to X$ 配合 $\text{GAN}_X$ 约束 $\hat{X}$ 像 $X$](/assets/slides/lec20/slide-26.jpg)

利用前面建立的“GAN 作为可组合模块”思想，CycleGAN 首先构造双向分布匹配分支：

1. **$X \to Y$ 分支**：
   - 输入集合 $X$ 经过翻译器 $G$（$X \to Y \text{ translator } G$）映射得到生成集合 $\hat{Y}$；
   - 将 $\hat{Y}$ 与真实集合 $Y$ 一同送入对抗模块 $\text{GAN}_Y$，迫使**$\hat{Y}$ 的集合在分布上“看起来像” $Y$ 的集合**（Collection of $\hat{Y}$ should look like collection of $Y$）。
2. **$Y \to X$ 分支**：
   - 输入集合 $Y$ 经过翻译器 $F$（$Y \to X \text{ translator } F$）映射得到生成集合 $\hat{X}$；
   - 将 $\hat{X}$ 与真实集合 $X$ 一同送入对抗模块 $\text{GAN}_X$，迫使**$\hat{X}$ 的集合在分布上“看起来像” $X$ 的集合**（Collection of $\hat{X}$ should look like collection of $X$）。

### Slide 27 · CycleGAN 模型结构（二）：循环一致性约束

![Slide 27：CycleGAN 循环一致性模块 —— 样本 $X$ 经 $G$ 映射至 $Y$ 域再经 $F$ 映射回 $X'$，通过 $L_1$ 距离约束往返映射还原原始图像](/assets/slides/lec20/slide-27.jpg)

仅有分布级别的 $\text{GAN}_Y$ 和 $\text{GAN}_X$ 损失还不足以保证图像语义内容的对应（生成器可能忽略输入图像内容，把所有 $X$ 坍塌映射到 $Y$ 中的任意几张图）。为此，CycleGAN 引入了第二类核心模块——**循环一致性（Cycle consistency）**：

- **前向再反向映射路径**：输入图像 $X$ 先经过 $X \to Y$ 翻译器 $G$，紧接着再经过 $Y \to X$ 翻译器 $F$，得到重构图像 $X' = F(G(X))$。
- **$L_1$ 重构距离（$L_1$ distance）**：将 $X'$ 与原始输入 $X$ 一同送入 **$L_1$ 距离**损失模块，强制要求**前向映射后再反向映射应当回到原始图像**（map forward and back should map back to the original image）。同理，对 $Y \xrightarrow{F} \hat{X} \xrightarrow{G} Y'$ 也施加对称的循环一致性约束。

### Slide 28 · CycleGAN 完整系统组合架构

![Slide 28：CycleGAN 完整系统架构 —— 将 $\text{GAN}_Y$、$\text{GAN}_X$ 两个分布对齐模块与 $X \to G \to F \to X'$ 循环一致性 $L_1$ 距离模块组合在一起](/assets/slides/lec20/slide-28.jpg)

将前两页的所有模块拼接在一起（Putting it together），即构成完整的 CycleGAN 系统：

1. **$\text{GAN}_Y$ 模块**：确保 $G(X) = \hat{Y}$ 像真实风格域 $Y$；
2. **$\text{GAN}_X$ 模块**：确保 $F(Y) = \hat{X}$ 像真实风格域 $X$；
3. **循环一致性模块（$L_1$ distance）**：确保 $F(G(X)) = X'$ 保留原图 $X$ 的几何与语义内容（不发生内容丢失或模式坍塌）。

这一设计完美体现了本讲末尾强调的系统工程哲学：**复杂生成系统可以通过将 GAN“损失”模块与传统重构损失模块像搭积木一样组合而优雅地构建出来**。

### Slide 29 · CycleGAN 风格迁移实测结果

![Slide 29：CycleGAN 实测效果对比 —— 4 幅不同实拍风景输入（Input）分别转换为 Monet、Van Gogh、Cezanne 与 Ukiyo-e 艺术画风](/assets/slides/lec20/slide-29.jpg)

本页展示了 CycleGAN 在艺术风格迁移任务上的多组实测结果（源自 Zhu et al., ICCV 2017）：

- 最左列为 **输入真实照片（Input）**，涵盖花园庄园、石砌古堡、运河街景与滨水建筑 4 组不同场景；
- 右侧四列分别展示同一非配对框架学到的四种艺术风格翻译输出：**Monet（莫奈）**、**Van Gogh（梵高）**、**Cezanne（塞尚）** 与 **Ukiyo-e（浮世绘）**。模型在精准复现各自画家笔触与色调特征的同时，完整保留了原图的建筑结构、水面倒影与构图布局。
