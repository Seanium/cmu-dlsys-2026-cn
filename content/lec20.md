本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026）第 20 讲，由 **Tianqi Chen** 主讲（课程共同讲师为 Tim Dettmers），主题为 **深度生成模型（Generative Models）**。本讲从判别式分类模型过渡到生成式建模，系统讲解两大核心范式——**生成对抗网络（GAN）**与**扩散模型（Diffusion Models）**——的数学原理、训练与采样机制，最后从深度学习系统“模块化组合（Composability）”的视角剖析 DCGAN 与 CycleGAN 的架构设计。

---

## 一、课程大纲与问题定义（Slides 1–5）

### 1.1 课程大纲（Slides 1–3）

本讲围绕两大主题展开：

1. **生成对抗训练（Generative Adversarial Training, GAN）**：通过判别器与生成器的极小极大博弈学习数据分布，并将 GAN 作为可组合的系统模块应用于图像生成与图像翻译任务。
2. **扩散模型（Diffusion Models）**：基于随机微分方程（SDE）的前向加噪与反向去噪过程、分数匹配（Score Matching）目标推导、噪声预测训练与潜在空间扩散（Latent Diffusion）。

### 1.2 从分类器到生成器（Slide 4）

在传统的监督分类任务中（以手写数字识别为例）：
- **类别概率预测器（Class probability predictor）**：输入样本 $x$（例如数字 $6$ 的图像），经过神经网络计算得到预测输出 $h_\theta(x)$ 及预测类别 $\hat{y}$，并将其与真实标签 $y = 6$ 对比。
- **训练目标**：让模型预测的类别 $\hat{y}$ 尽可能接近真实标签 $y$。

而在生成任务中（以手写数字生成器为例）：
- **数字生成器（Digits generator）**：输入一个随机向量 $z$，通过生成网络映射为一张合成图像；将该过程**多次运行（Run multiple times）**即可得到一批**生成样本（Generated samples）**。
- **训练目标**：让生成样本的整体概率分布“接近（close）”于**目标数据分布（Target data distribution）**。

![Lecture 20 Slide 4：从分类器到生成器的范式转换。上方为监督分类器：输入图像 $x$ 经网络输出预测 $\hat{y}$ 并逼近标签 $y=6$；下方为数字生成器：多次采样随机向量并经上采样网络生成样本集合，目标是使其分布接近真实目标数据分布](/assets/images/lec20_s04.png)

### 1.3 定义概率分布之间的“距离”（Slide 5）

与监督分类场景不同，生成式建模的“训练目标”并不直观：
- 在分类任务中，单个样本拥有明确的标签 $y$，可以直接用交叉熵等逐样本损失衡量误差。
- 在生成任务中，我们需要比较的是**生成样本集合**与**真实数据集**两个分布之间的差异。
- 为了构建有效的训练机制，必须定义生成分布与真实数据分布之间的某种“距离（distance）”，并用该距离驱动参数更新。
- 用自然语言来概括我们真正想要的目标：**确保生成出来的样本“看起来像真的（looks real）”**。

---

## 二、生成对抗网络（GAN）（Slides 6–9）

### 2.1 借助神谕判别器学习生成器（Slide 6）

设想存在一个理想的**神谕判别器（Oracle Discriminator）** $D$，能够准确区分输入数据究竟来自真实数据集还是由生成器伪造：

- **真实数据分支**：输入真实样本 $x$，神谕判别器输出 $D(x)$。
- **伪造数据分支**：从标准正态分布采样随机向量 $z \sim \mathcal{N}(0, 1)$，经**生成器（Generator）** $G$ 生成伪造数据 $G(z)$，送入神谕判别器得到 $D(G(z))$。
- **判别器输出语义**：$D(x)$ 表示输入来自真实数据集的概率，通常通过 Sigmoid 激活参数化为：
  $$D(x) = \frac{1}{1 + e^{-h(x)}}$$

在已知神谕判别器 $D$ 的假设下，我们需要训练生成器 $G$ 去“欺骗（fool）”判别器，也就是**最大化判别器的分类损失**。由此得到生成器的目标函数：

$$\max_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

### 2.2 学习判别器（Slide 7）

在现实场景中，我们并没有现成的神谕判别器，但可以利用真实数据 $x$ 与生成器当前产生的伪造数据 $G(z)$ 来**联合训练一个可学习的判别器 $D$**。这是一个标准的二分类问题（真实数据标记为 $1$，伪造数据标记为 $0$），判别器通过最小化二元交叉熵损失进行优化：

$$\min_{D} \left\{ -\mathbb{E}_{x \sim \text{Data}} \big[ \log D(x) \big] - \mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

### 2.3 生成对抗网络的极小极大博弈（Slide 8）

将判别器目标与生成器目标合并，即构成判别器 $D$ 与生成器 $G$ 之间的**极小极大（Minimax）博弈**：

$$\min_{D} \max_{G} \left\{ -\mathbb{E}_{x \sim \text{Data}} \big[ \log D(x) \big] - \mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$

> **实践中的重要修正（非饱和生成器目标）**：在实际训练中，我们通常不直接最大化 $-\log(1 - D(G(z)))$，而是改用以下目标优化生成器 $G$：
> $$\min_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \big[ \log D(G(z)) \big] \right\}$$
> 其直观含义是：**最大化判别器将生成图像预测为“真实”的概率**（在训练早期 $D(G(z)) \approx 0$ 时能提供更强的梯度信号）。

### 2.4 生成对抗训练的工程实践流程（Slide 9）

GAN 的训练是一个**交替迭代过程（Iterative process）**，每轮迭代包含两个更新步骤：

1. **判别器更新（Discriminator update）**：
   - 从噪声分布采样一个小批量（minibatch）并通过生成器计算 $D(G(z))$，同时从真实数据集获取一个小批量计算 $D(x)$。
   - 固定 $G$ 的参数，更新判别器 $D$ 以最小化：
     $$\min_{D} \left\{ -\mathbb{E}_{x \sim \text{Data}} \big[ \log D(x) \big] - \mathbb{E}_{z \sim \text{Noise}} \big[ \log(1 - D(G(z))) \big] \right\}$$
2. **生成器更新（Generator update）**：
   - 重新采样一个小批量计算 $D(G(z))$。
   - 固定 $D$ 的参数，更新生成器 $G$ 以最小化：
     $$\min_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \big[ \log D(G(z)) \big] \right\}$$
   - 在代码实现中，这一步可以通过**直接向二元交叉熵损失传入 $\text{label} = 1$** 优雅地完成。

---

## 三、扩散模型（Diffusion Models）（Slides 10–19）

### 3.1 随机微分方程基础（Slide 11）

**随机微分方程（Stochastic Differential Equation, SDE）**描述了状态变量 $x_t$ 在空间中的随机演化运动，其一般形式为：

$$dx_t = f(x_t)\,dt + \sqrt{2 D(x_t, t)}\,dW_t$$

其中各分量含义如下：
- **漂移项（Drift term）** $f(x_t)\,dt$：确定性方向项，将状态拉向分布的众数（modes）或平衡点。
- **扩散项（Diffusion term）** $\sqrt{2 D(x_t, t)}\,dW_t$：随机扰动项，向系统持续注入噪声。
- **维纳过程（Wiener process）** $W_t$：连续时间布朗运动，其增量 $dW_t$ 对应高斯白噪声。

在离散时间视角下，取足够小的步长 $\eta_t$，该随机过程的**离散模拟（Discrete simulation）**为：

$$x_{t+1} \leftarrow x_t + \eta_t f(x_t) + \mathcal{N}\!\left(0,\, 2\eta_t D(x_t, t)\right)$$

### 3.2 前向扩散过程（Slide 12）

**前向扩散过程（Forward Diffusion Process）**从真实数据分布 $q(x_0)$ 中取出原始图像 $x_0$，逐步注入高斯噪声，最终将其转化为近似标准正态分布的白噪声 $x_T \sim q(x_T)$（插图来源：[CVPR 2022 Diffusion Models Tutorial](https://cvpr2022-tutorial-diffusion-models.github.io/)）。

其**前向 SDE（Forward SDE）** 定义为：

$$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$$

对应的**离散化形式（Discretized form）** 为：

$$x_{t+1} \leftarrow \left(1 - \frac{1}{2}\eta_t \beta(t)\right) x_t + \mathcal{N}\!\left(0,\, \eta_t \beta(t)\right)$$

其中：
- 第一项 $\left(1 - \frac{1}{2}\eta_t\beta(t)\right) x_t$ 使状态向原点 $0$ 收缩（Drifts toward $0$）；
- 第二项 $\mathcal{N}(0, \eta_t\beta(t))$ 注入均值为 $0$、方差为 $\eta_t\beta(t)$ 的高斯噪声（Add noise）。

经过足够多步（$t \to T$）后，$q(x_T)$ 非常接近标准正态分布 $\mathcal{N}(0, \mathbf{I})$。

### 3.3 反向（去噪）过程（Slide 13）

给定原始图像 $x_0$，从前向联合分布 $q(x_0, \dots, x_t, \dots, x_T \mid x_0)$ 中采样非常容易。而在生成阶段，我们需要沿时间反方向从纯噪声 $x_T$ 逐步恢复出数据分布 $x_0$。

反向轨迹 $x_T, \dots, x_t, \dots, x_0$ 同样可以由一个**反向 SDE（Reverse SDE）** 描述（讲义写法如下）：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \beta(t)\nabla_{x_t}\log q(x_t)\right] dt + \sqrt{\beta(t)}\,dW_t$$

其中核心项 $\nabla_{x_t}\log q(x_t)$ 被称为**分数函数（Score function）**，表示时刻 $t$ 的边缘概率密度对数关于 $x_t$ 的梯度。只要能够数值模拟这一反向过程，就可以从标准高斯白噪声 $x_T$ 出发生成服从真实数据分布 $q(x_0)$ 的样本。<d-footnote>注：关于反向 SDE 的符号约定，按 Anderson (1982) 反向时间定理，当时间步增量 $dt < 0$（从 $T$ 逆向积分至 $0$）时，前向 SDE $dx_t = -\frac{1}{2}\beta(t)x_t\,dt + \sqrt{\beta(t)}\,dW_t$ 对应的严格反向 SDE 为 $dx_t = \left[-\frac{1}{2}\beta(t)x_t - \beta(t)\nabla_{x_t}\log q(x_t)\right]dt + \sqrt{\beta(t)}\,d\bar{W}_t = -\left[\frac{1}{2}\beta(t)x_t + \beta(t)\nabla_{x_t}\log q(x_t)\right]dt + \sqrt{\beta(t)}\,d\bar{W}_t$。将其与 Slide 15 的参数化 $\nabla_{x_t}\log q(x_t) \approx s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$ 代入，即可精准得到 Slide 17 的生成方程 $dx_t = -\left[\frac{1}{2}\beta(t)x_t - \beta(t)\frac{\epsilon_\theta(x_t, t)}{\sigma_t}\right]dt + \sqrt{\beta(t)}\,dW_t$。此处正文中忠实保留原讲义 Slides 13–14 的书写，同时在精学指南中给出完整的符号与反向离散步长推导。</d-footnote>

### 3.4 反向过程的分数匹配（Slides 14–15）

为了模拟反向 SDE，我们引入一个神经网络 $s_\theta(x_t, t)$ 来近似未知的分数函数 $\nabla_{x_t}\log q(x_t)$，最初的**分数匹配目标**写为：

$$\min_{\theta}\; \mathbb{E}_{t \sim U(0, T),\, x_t \sim q(x_t)} \Big[ \big\| s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t) \big\|^2 \Big]$$

**核心障碍**：我们无法直接写出边缘分布分数 $\nabla_{x_t}\log q(x_t)$ 的闭式解析解（closed-form formula）。

![Lecture 20 Slide 14：反向过程的分数匹配。上方展示从白噪声 $q(x_T)$ 逆向去噪恢复清晰猫图 $q(x_0)$ 的方向；下方列出前向 SDE 与反向 SDE，标红的分数函数 $\nabla_{x_t}\log q(x_t)$ 由神经网络 $s_\theta(x_t, t)$ 近似，但边缘分数缺乏闭式解析表达式](/assets/images/lec20_s14.png)

**解决方案：去噪分数匹配（Denoising Score Matching）与噪声预测参数化（Slide 15）**

虽然边缘分布 $q(x_t)$ 没有闭式解，但从线性前向 SDE $dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$ 可以严格推导出给定初始样本 $x_0$ 时的**条件转移分布**为精确的高斯分布：

$$q(x_t \mid x_0) = \mathcal{N}\!\left(\gamma_t x_0,\, \sigma_t^2 \mathbf{I}\right)$$

其中均值缩放系数 $\gamma_t$ 与噪声方差 $\sigma_t^2$ 具有如下解析形式：

$$\gamma_t = e^{-\frac{1}{2}\int_0^t \beta(s)\,ds}, \qquad \sigma_t^2 = 1 - e^{-\int_0^t \beta(s)\,ds}$$

将难以计算的边缘分数替换为条件分数，得到**修正后的匹配目标（Modified matching objective）**：

$$\min_{\theta}\; \mathbb{E}_{t \sim U(0, T),\, x_0 \sim q(x_0),\, x_t \sim q(x_t \mid x_0)} \Big[ \big\| s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t \mid x_0) \big\|^2 \Big]$$

接着进行三步关键化简：

1. **重参数化采样 $x_t$**：
   $$x_t = \gamma_t x_0 + \sigma_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$
2. **化简条件分数函数**：由于 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2 \mathbf{I})$，对其对数密度求梯度得：
   $$\nabla_{x_t}\log q(x_t \mid x_0) = -\nabla_{x_t} \frac{\|x_t - \gamma_t x_0\|^2}{2\sigma_t^2} = -\frac{x_t - \gamma_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}$$
3. **重参数化分数网络为噪声预测网络**：令
   $$s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$$
   代入目标函数即得：
   $$\min_{\theta}\; \mathbb{E}_{t \sim U(0, T),\, x_0 \sim q(x_0),\, \epsilon \sim \mathcal{N}(0, \mathbf{I})} \left[ \frac{1}{\sigma_t^2} \big\| \epsilon_\theta(x_t, t) - \epsilon \big\|^2 \right]$$

![Lecture 20 Slide 15：去噪分数匹配推导全流程。从前向 SDE 推导出闭式条件分布 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2\mathbf{I})$，利用重参数化采样 $x_t = \gamma_t x_0 + \sigma_t\epsilon$ 将条件分数化简为 $-\epsilon/\sigma_t$，最终通过参数化 $s_\theta(x_t, t) = -\epsilon_\theta(x_t, t)/\sigma_t$ 将训练目标等价转化为预测高斯噪声 $\epsilon$](/assets/images/lec20_s15.png)

### 3.5 扩散模型的训练与生成过程（Slides 16–17）

#### 训练算法（Slide 16）

每一步训练无需真正逐步运行前向扩散，而是直接利用闭式核一步采样任意时刻 $t$：
1. 均匀采样时间步 $t \sim U(0, T)$，采样真实数据 $x_0 \sim q(x_0)$ 与标准高斯噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$；
2. 直接合成加噪样本：$x_t = \gamma_t x_0 + \sigma_t \epsilon$；
3. 更新噪声预测网络 $\epsilon_\theta(x_t, t)$ 以最小化加权均方误差：
   $$\frac{\lambda(t)}{\sigma_t^2} \big\| \epsilon_\theta(x_t, t) - \epsilon \big\|^2$$
   其中 $\lambda(t)$ 为时间步权重（Time step weighting），实践中通常取 $\lambda(t) = \sigma_t^2$（从而消去分母 $\sigma_t^2$，简化为直接最小化 $\|\epsilon_\theta(x_t, t) - \epsilon\|^2$）。

> **核心直觉**：扩散模型的训练本质上就是在**给定加噪图像 $x_t$ 和时刻 $t$ 的条件下，预测当初注入的高斯噪声 $\epsilon$**！

#### 生成过程（Slide 17）

训练完成后，将学到的噪声预测网络 $\epsilon_\theta(x_t, t)$ 代入反向 SDE，得到**生成过程（Generation process）**：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \beta(t)\frac{\epsilon_\theta(x_t, t)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\,dW_t$$

- **核心直觉**：在每个去噪时间步，沿着**预测噪声 $\epsilon_\theta(x_t, t)$ 的反方向**迈出一小步（并辅以适当的缩放与随机项）。
- **数值求解器多样性**：存在多种不同的数值积分方法（例如 Euler-Maruyama、DDPM 祖先采样、DDIM、高阶 ODE/SDE 求解器等）来运行这一生成过程。

### 3.6 潜在空间扩散模型（Slide 18）

在高分辨率像素空间中直接执行数百步迭代扩散的计算开销极为高昂。**潜在空间扩散模型（Latent Diffusion Models, LDM）**（Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022，即 Stable Diffusion 的理论基础）提出两阶段范式：

1. **在低维潜在空间（Latent space）运行扩散过程**：先通过自编码器将高分辨率图像压缩到紧凑的潜在表示空间，在潜在空间内完成前向加噪与反向去噪；
2. **解码回高分辨率像素空间**：去噪完成后，利用解码器将潜在表示还原为高分辨率像素图像。

### 3.7 GAN 与扩散模型的对比（Slide 19）

| 对比维度 | GAN（生成对抗网络） | 扩散模型（Diffusion Models） |
| :--- | :--- | :--- |
| **生成机制** | $z \sim \mathcal{N}(0, 1) \xrightarrow{G} G(z)$，**单步（Single-step）** 前向传播直接产出结果 | 学习**多步迭代细化（Iterative refinement）** 过程，从噪声逐步去噪为目标样本 |
| **核心范式** | 生成器与判别器的对抗极小极大博弈 | 基于 SDE / 分数匹配的逐步去噪与噪声预测 |
| **训练与推理特点** | 推理极快（单次前向），但对抗博弈存在训练不稳定与模式坍塌挑战 | 训练目标稳定（简单的均方误差回归），但推理需多次迭代调用神经网络 |

---

## 四、深度学习的模块化组合：从 DCGAN 到 CycleGAN（Slides 20–29）

### 4.1 深度学习本质上是模块化的（Slide 21）

深度学习系统之所以强大，核心在于其**层次化的模块化抽象（Modularity）**：
- **高层网络**：多层残差网络（Multi-layer Residual Net）由若干个 `Residual Block` 堆叠，再接 `Linear` $\to$ `Softmax` $\to$ `CrossEntropy` 构成；
- **中层模块**：单个 `Residual Block` 由 `Linear` $\to$ `ReLU` $\to$ `Linear` 加上恒等跳连（$+$）构成；
- **底层算子**：`Linear` 分解为 `transpose` 与 `matmul`，`ReLU` 分解为 $\max(h_1, 0)$。

这种逐层封装的软件抽象使得复杂模型可以像搭积木一样灵活组合。

### 4.2 将 GAN 作为一个可组合模块（Slide 22）

尽管 GAN 严格来说并非静态的数学损失函数（因为它包含判别器与生成器的交替迭代更新流程），但从系统架构的角度，**我们可以像使用普通损失函数一样，将 GAN“损失（GAN loss）”与其他神经网络模块自由组合**：

- 多次运行生成器 $G$ 得到“生成数据集合”；
- 将其与“真实数据集合”一同送入判别器 $D$，构成 **GAN “loss”**；
- **系统设计准则**：每当我们希望**一个数据集合在分布上“看起来像”另一个数据集合**时，都可以即插即用地接入一个 GAN “loss”模块。

### 4.3 DCGAN：深度卷积生成对抗网络（Slide 23）

**DCGAN（Deep Convolutional Generative Adversarial Networks）** 将卷积网络模块化地引入 GAN 架构中：
- **生成器（Generator）**：以随机向量 $z \sim \mathcal{N}(0, 1)$ 为输入，通过一系列包含**转置卷积（`Conv2dTranspose`）**的卷积上采样单元，逐步将空间分辨率放大并输出伪造图像（Fake image）。
- **判别器（Discriminator）**：采用标准卷积神经网络接收真实或伪造图像，逐层下采样并输出真假预测概率（Prediction）。

### 4.4 CycleGAN：非配对图像到图像翻译（Slides 24–29）

**CycleGAN**（Zhu et al., *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*, ICCV 2017）是“将 GAN 作为可组合模块”的经典系统范例。

#### 任务目标（Slides 24–25）

在缺乏成对标注图像的情况下，学习两个**非配对（Unpaired）数据集合** $X$ 与 $Y$（例如真实风景照片集合 $X$ 与梵高/莫奈画作集合 $Y$，或马与斑马、夏季与冬季风景）之间的**双向翻译器（Bi-directional translator）**。

#### 模型结构拆解（Slides 26–28）

CycleGAN 由两大类模块化约束组合而成：

1. **双向对抗模块（Bidirectional GAN Losses，Slide 26）**：
   - 引入 $X \to Y$ 翻译器 $G$，将 $X$ 映射为 $\hat{Y} = G(X)$，接入对抗模块 $\text{GAN}_Y$，迫使生成集合 $\hat{Y}$ 的整体分布“看起来像”真实集合 $Y$；
   - 引入 $Y \to X$ 翻译器 $F$，将 $Y$ 映射为 $\hat{X} = F(Y)$，接入对抗模块 $\text{GAN}_X$，迫使生成集合 $\hat{X}$ 的整体分布“看起来像”真实集合 $X$。
2. **循环一致性模块（Cycle Consistency Loss，Slide 27）**：
   - 仅有分布级 GAN 损失无法保证内容语义对应（生成器可能忽略输入图像内容，把任意 $X$ 都映射成 $Y$ 中的同一张图）。
   - 因此引入**循环一致性约束**：将样本 $X$ 先经 $G$ 映射至 $Y$ 域，再经 $F$ 映射回 $X$ 域得到重构图像 $X' = F(G(X))$，使用 **$L_1$ 距离（$L_1$ distance）** 约束 $X'$ 尽可能还原原始图像 $X$（即前向映射再反向映射应回到原图；同理对 $Y \xrightarrow{F} \hat{X} \xrightarrow{G} Y'$ 也成立）。

![Lecture 20 Slide 28：CycleGAN 完整系统架构图。左侧为非配对数据集 $X$ 与 $Y$；上方两个分支分别利用 $\text{GAN}_Y$ 和 $\text{GAN}_X$ 约束翻译集合 $\hat{Y}=G(X)$ 与 $\hat{X}=F(Y)$ 逼近目标域分布；下方分支展示循环一致性路径 $X \to G \to F \to X'$，通过 $L_1$ 距离确保往返映射重构原图](/assets/images/lec20_s28.png)

#### 生成效果（Slide 29）

通过组合两个 GAN 分布匹配模块与循环一致性 $L_1$ 重构模块，CycleGAN 在完全无需配对监督样本的条件下，成功实现了高质量的风格迁移与跨域图像翻译（如油画与真实照片互转、斑马与马互转、冬夏场景变换等）。
