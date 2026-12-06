本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026）第 20 讲，由 Tianqi Chen 主讲（课程共同讲师为 Tim Dettmers），主题为**生成模型**（Generative Models）。课程围绕**生成对抗训练**（GAN）与**扩散模型**（Diffusion Models）两大核心范式展开，系统推导对抗博弈目标、基于随机微分方程（SDE）的前向加噪与反向去噪分数匹配机制及潜在空间扩散架构，并从深度学习系统的模块化组合视角剖析 DCGAN 与 CycleGAN 的设计。

---

## 一、课程概览与生成建模问题定义（Slides 01–05）

### Slide 01 · 课程标题页：生成模型

![Slide 01：10-414/714 Deep Learning Systems —— Generative Models 课程封面页](/assets/slides/lec20/slide-01.jpg)

- **课程名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Generative Models（生成模型）
- **学期与讲师**：Fall 2026，Tianqi Chen（本讲主讲）与 Tim Dettmers，Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 本讲大纲

![Slide 02：课程大纲 —— 生成对抗训练（GAN）与扩散模型（Diffusion Models）](/assets/slides/lec20/slide-02.jpg)

本讲**大纲**（Outline）包含两大主线：

1. **生成对抗训练**（Generative adversarial training, GAN）
2. **扩散模型**（Diffusion models）

### Slide 03 · 第一部分导引：生成对抗训练

![Slide 03：大纲高亮 —— 进入第一部分“生成对抗训练”](/assets/slides/lec20/slide-03.jpg)

本页为章节切换页，高亮第一部分主题：**生成对抗训练**（Generative adversarial training），第二部分**扩散模型**（Diffusion models）置灰待讲。

### Slide 04 · 从分类器到生成器

![Slide 04：从分类器到生成器的范式转换示意图，上方为类别概率预测器，下方为数字生成器与目标数据分布对比](/assets/slides/lec20/slide-04.jpg)

本页通过对比监督分类任务与无监督生成任务，说明两者在输入输出形态与优化目标上的根本差异：

- **类别概率预测器**（Class probability predictor，图示上半部分）：
  - **数据流**：输入单张手写数字图像 $x$（图示为黑底白字的数字 `6`）$\rightarrow$ 经由空间尺寸逐步压缩的下采样神经网络（图中蓝色梯形体与红色虚线感受野示意）$\rightarrow$ 输出特征/概率分布 $h_\theta(x)$ $\rightarrow$ 得到**预测结果**（Prediction）$\hat{y}$，并与真实**标签**（Label）$y = 6$ 对比。
  - **目标**（Goal）：使预测类别尽可能接近真实标签（predicted class get close to the label）。
- **数字生成器**（Digits generator，图示下半部分）：
  - **数据流**：虚线框内为生成器前向过程，下方标注**多次运行**（Run multiple times）——输入一个**随机向量**（Random vector，竖直矩形示意）$\rightarrow$ 经由空间尺寸逐步放大的上采样神经网络 $\rightarrow$ 输出单张合成数字图像。重复多次采样后，汇总构成左侧 $10 \times 10$ 网格的**生成样本**（Generated samples），右侧对照真实 MNIST 数据集的 $10 \times 10$ 网格，代表**目标数据分布**（Target data distribution）。
  - **目标**（Goal）：使生成样本集合的概率分布“接近”目标数据分布（make the distribution of generated samples "close" to target data distribution）。

### Slide 05 · 定义概率分布之间的“距离”

![Slide 05：定义概率分布之间的距离，并列展示生成样本分布与目标数据分布](/assets/slides/lec20/slide-05.jpg)

右侧并列展示**生成样本**（Generated samples）与**目标数据分布**（Target data distribution）两组手写数字网格，左侧给出生成建模的核心问题陈述：

- 与有监督分类场景不同，生成任务的“目标”并不那么显而易见（Unlike supervised classification setting, the "goal" is less obvious）。
- 为了构建有效的训练机制，我们需要在生成数据集与真实数据集之间定义一种“距离”（distance），并用这一距离来驱动模型训练。
- 用自然语言直白地说，我们真正想要的是：**确保生成出来的样本“看起来像真的”**（make sure that the generated samples "looks real"）。

---

## 二、生成对抗网络基础与训练算法（Slides 06–09）

### Slide 06 · 借助神谕判别器学习生成器

![Slide 06：借助神谕判别器学习生成器的数据流与优化目标](/assets/slides/lec20/slide-06.jpg)

- **结构图解析**（两条并行通路）：
  - **伪造数据通路**：从标准正态分布采样**随机向量**（Random vector）$z \sim \mathcal{N}(0, 1)$ $\rightarrow$ 输入**生成器** $G$（Generator $G$）生成**伪造数据**（fake data）$G(z)$ $\rightarrow$ 输入**神谕判别器**（Oracle Discriminator）$\rightarrow$ 输出 $D(G(z))$，判定真假（Real or fake）。
  - **真实数据通路**：将**真实数据**（real data）$x$ 直接送入**神谕判别器** $\rightarrow$ 输出 $D(x)$，判定真假（Real or fake）。
  - **输出语义与参数化**：判别器输出表示**输入来自真实数据集的概率**（Probability that input comes from the real dataset），由 Sigmoid 函数定义为：

$$D(x) = \frac{1}{1 + e^{-h(x)}}$$

- **核心思想与生成器目标**：
  - 假设我们拥有一个能准确分辨真实数据与伪造数据的神谕判别器，那么训练生成器 $G$ 的任务就是去“欺骗”（fool）这个神谕判别器。
  - 等价地，我们需要**最大化判别器的损失**（maximize the discriminator loss），即**生成器目标**（Generator objective）：

$$\max_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \log\big(1 - D(G(z))\big) \right\}$$

### Slide 07 · 学习判别器

![Slide 07：将神谕判别器替换为可学习的判别器 D 并给出其二元交叉熵目标](/assets/slides/lec20/slide-07.jpg)

- **结构图变化**：将 Slide 06 中的“神谕判别器”替换为参数化、可训练的**判别器** $D$（Discriminator $D$），其余两条数据流与 $D(x) = 1 / (1 + e^{-h(x)})$ 保持不变。
- **核心思想**：现实中并不存在现成的神谕判别器，但我们可以利用真实数据 $x$ 与生成器当前产生的伪造数据 $G(z)$ 来从数据中学习它（We do not have an oracle discriminator, but we can learn it using the real and generated fake data）。
- **判别器目标**（Discriminator objective，标准二元交叉熵损失，真实样本标签为 $1$、伪造样本标签为 $0$）：

$$\min_{D} \left\{ -\mathbb{E}_{x \sim \text{Data}} \log D(x) - \mathbb{E}_{z \sim \text{Noise}} \log\big(1 - D(G(z))\big) \right\}$$

### Slide 08 · 生成对抗网络与极小极大博弈

![Slide 08：将判别器与生成器目标整合为极小极大博弈，并给出实践中的非饱和生成器目标](/assets/slides/lec20/slide-08.jpg)

顶部保留完整的 GAN 双分支数据流图（$z \sim \mathcal{N}(0, 1) \rightarrow G \rightarrow G(z) \rightarrow D \rightarrow D(G(z))$ 与 $x \rightarrow D \rightarrow D(x)$），下方给出联合训练目标：

- **极小极大博弈**（Minimax game）：将判别器与生成器的目标合并，形成 $D$ 与 $G$ 之间的“极小极大”博弈：

$$\min_{D} \max_{G} \left\{ -\mathbb{E}_{x \sim \text{Data}} \log D(x) - \mathbb{E}_{z \sim \text{Noise}} \log\big(1 - D(G(z))\big) \right\}$$

- **实践中的生成器替代目标**：在实际工程训练中，我们通常改用如下目标优化 $G$：

$$\min_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \log\big(D(G(z))\big) \right\}$$

其物理含义是**直接最大化判别器将生成图像预测为真实的概率**（maximize the probability that discriminator predicts generated image is real）。在训练初期 $D(G(z)) \approx 0$ 时，该非饱和目标能避免 $\log(1 - D(G(z)))$ 的梯度消失问题。

### Slide 09 · 生成对抗训练的工程实践流程

![Slide 09：生成对抗训练的迭代更新流程，交替执行判别器更新与生成器更新](/assets/slides/lec20/slide-09.jpg)

本页在 GAN 结构图下方给出具体的**迭代过程**（Iterative process），按小批量（minibatch）交替更新判别器与生成器：

- **判别器更新**（Discriminator update）：
  - 采样一个小批量的伪造样本输出 $D(G(z))$，并获取一个小批量的真实样本输出 $D(x)$。
  - 更新参数以最小化判别器损失：
    $$\min_{D} \left\{ -\mathbb{E}_{x \sim \text{Data}} \log D(x) - \mathbb{E}_{z \sim \text{Noise}} \log\big(1 - D(G(z))\big) \right\}$$
- **生成器更新**（Generator update）：
  - 采样一个小批量的生成样本输出 $D(G(z))$。
  - 更新 $G$ 的参数以最小化：
    $$\min_{G} \left\{ -\mathbb{E}_{z \sim \text{Noise}} \log\big(D(G(z))\big) \right\}$$
  - 实现技巧：在二元交叉熵损失接口中，只需直接向模型传入真实标签 `label = 1` 即可完成上述目标计算（同时冻结判别器参数，仅将梯度反传回生成器 $G$）。

---

## 三、扩散模型：SDE 视角、分数匹配与潜在扩散（Slides 10–19）

### Slide 10 · 第二部分导引：扩散模型

![Slide 10：大纲高亮 —— 进入第二部分“扩散模型”](/assets/slides/lec20/slide-10.jpg)

本页为章节切换页，第一部分**生成对抗训练**（Generative adversarial training）置灰，高亮进入第二部分：**扩散模型**（Diffusion models）。

### Slide 11 · 随机微分方程基础

![Slide 11：随机微分方程（SDE）的连续形式、漂移项与扩散项语义以及离散欧拉-丸山模拟形式](/assets/slides/lec20/slide-11.jpg)

本页引入**随机微分方程**（Stochastic Differential Equation, SDE），用于描述随机变量 $x_t$ 在空间中的随机运动（Describes a stochastic movement of $x_t$ in the space）：

- **连续时间 SDE 形式**：

$$dx_t = f(x_t)\,dt + \sqrt{2 D(x_t, t)}\,dW_t$$

- **各项含义**（对应图中三条箭头标注）：
  - **漂移项**（Drift term）$f(x_t)$：确定性牵引方向，将状态拉向概率分布的众数区域（pulls towards modes）。
  - **扩散项**（Diffusion term）$\sqrt{2 D(x_t, t)}$：控制随机扰动强度，向状态注入噪声（inject noise）。
  - **维纳过程**（Wiener process）$dW_t$：高斯白噪声增量（gaussian white noise, see the discrete view）。
- **小步长 $\eta_t$ 下的离散时间模拟**（Discrete simulation of the process, with small step size $\eta_t$）：

$$x_{t+1} \leftarrow x_t + \eta_t f(x_t) + \mathcal{N}\big(0, 2\eta_t D(x_t, t)\big)$$

图中箭头分别将 $\eta_t f(x_t)$ 对应回漂移项、将 $\mathcal{N}(0, 2\eta_t D(x_t, t))$ 对应回扩散项。

### Slide 12 · 前向扩散过程

![Slide 12：前向扩散过程示意图，展示猫咪图像从数据分布 q(x_0) 逐步加入高斯噪声直至逼近标准正态分布 q(x_T)，并给出前向 SDE 与离散化公式](/assets/slides/lec20/slide-12.jpg)

- **顶部演进图**：从左到右共 7 帧图像，下方右向箭头标注**逐步加入高斯噪声**（Gradually add gaussian noise）：
  - 最左侧为真实**数据分布**（Data distribution）$q(x_0)$ 中的清晰猫咪图像；
  - 随着时间步推进，图像结构被噪声逐步淹没；
  - 最右侧成为纯彩色白噪声，其分布 $q(x_T)$ **接近标准正态分布**（Close to standard normal distribution）。
- **前向 SDE**（Forward SDE，方差保持型 VP-SDE）：

$$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$$

- **离散化形式**（Discretized form）：

$$x_{t+1} \leftarrow \left(1 - \frac{1}{2}\eta_t \beta(t)\right) x_t + \mathcal{N}\big(0, \eta_t \beta(t)\big)$$

- **箭头标注与总结**：
  - 缩放项 $\left(1 - \frac{1}{2}\eta_t \beta(t)\right) x_t$：**向原点 $0$ 漂移**（Drifts toward 0）。
  - 随机项 $\mathcal{N}(0, \eta_t \beta(t))$：**叠加噪声**（Add noise）。
  - 右侧说明：前向扩散过程接收原始图像 $x_0$，最终生成白噪声 $x_T$（Forward diffusion process takes image $x_0$ and generate white noise $x_T$）。
- **图片来源脚注**：`Image source: https://cvpr2022-tutorial-diffusion-models.github.io/`

### Slide 13 · 反向（去噪）过程

![Slide 13：反向去噪过程示意图与反向 SDE 方程，引出对数概率梯度即分数函数](/assets/slides/lec20/slide-13.jpg)

- **顶部演进图**：与 Slide 12 相同的 7 帧图像序列，但底部箭头反转指向左侧，表示从噪声分布 $q(x_T)$ 逆向还原回数据分布 $q(x_0)$。
- **前向过程回顾**：

$$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$$

右侧备注：从前向条件联合分布 $q(x_0, \dots, x_t, \dots, x_T \mid x_0)$ 中采样非常容易（It is easy to sample from $q(x_0, \dots, x_t, \dots, x_T \mid x_0)$）。

- **反向 SDE**（Reverse SDE）：时间反转后的过程 $x_T, \dots, x_t, \dots, x_0$ 可由如下随机微分方程描述：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \beta(t)\nabla_{x_t}\log q(x_t)\right] dt + \sqrt{\beta(t)}\,dW_t$$

- **关键要素标注**：
  - 箭头指向 $\nabla_{x_t}\log q(x_t)$：**分数函数**（Score function），即时刻 $t$ 边缘分布对数概率密度关于状态 $x_t$ 的梯度。
  - 右下角说明：只要能够数值模拟这一反向过程，就能从纯噪声 $x_T$ 生成服从目标数据分布的样本（If we simulate this reverse process, we can generate data distribution from noise $x_T$）。
- **图片来源脚注**：`Image source: https://cvpr2022-tutorial-diffusion-models.github.io/`

### Slide 14 · 反向过程的分数匹配

![Slide 14：用神经网络 s_theta(x_t, t) 近似分数函数的分数匹配目标及其无法闭式求解的难题](/assets/slides/lec20/slide-14.jpg)

- **顶部与方程回顾**：保留左向去噪图像条带、前向 SDE 与反向 SDE，并用**红色方框**高亮反向 SDE 中的分数函数 $\nabla_{x_t}\log q(x_t)$。
- **神经网络近似**：用参数化神经网络 $s_\theta(x_t, t)$ 近似未知的分数函数（Approximate with neural network $s_\theta(x_t, t)$），得到直接分数匹配目标：

$$\min_{\theta} \mathbb{E}_{t \sim U(0, T),\, x_t \sim q(x_t)} \big\| s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t) \big\|^2$$

- **核心障碍**（Issue）：我们没有边缘分布分数函数 $\nabla_{x_t}\log q(x_t)$ 的闭式解析表达式（we don't have close-form formula for $\nabla_{x_t}\log q(x_t)$），因此无法直接计算该回归目标。
- **图片来源脚注**：`Image source: https://cvpr2022-tutorial-diffusion-models.github.io/`

### Slide 15 · 条件分数匹配与噪声预测等价推导

![Slide 15：通过闭式条件高斯核 q(x_t | x_0) 改写分数匹配目标并化简为噪声预测损失的完整推导](/assets/slides/lec20/slide-15.jpg)

本页解决 Slide 14 提出的闭式求解难题，完整给出从条件分数匹配（Denoising Score Matching）到噪声预测的数学推导：

1. **从前向 SDE 推导闭式条件转移核**（图中箭头标注 `can derive` 并以方框标出）：
   给定前向 SDE $dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$，在任意时刻 $t$，以 $x_0$ 为条件的转移分布是闭式高斯分布：

   $$q(x_t \mid x_0) = \mathcal{N}\big(\gamma_t x_0, \sigma_t^2 I\big)$$

   其中信号衰减系数与噪声方差分别为：

   $$\gamma_t = e^{-\frac{1}{2}\int_0^t \beta(s)\,ds}, \qquad \sigma_t^2 = 1 - e^{-\int_0^t \beta(s)\,ds}$$

2. **修改后的匹配目标**（Modified matching objective）：将不可计算的边缘分数 $\nabla_{x_t}\log q(x_t)$ 替换为条件分数 $\nabla_{x_t}\log q(x_t \mid x_0)$（二者关于 $\theta$ 的梯度等价）：

   $$\min_{\theta} \mathbb{E}_{t \sim U(0, T),\, x_0 \sim q(x_0),\, x_t \sim q(x_t \mid x_0)} \big\| s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t \mid x_0) \big\|^2$$

3. **重参数化采样** $x_t$（Sample $x_t$）：

   $$x_t = \gamma_t x_0 + \sigma_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

4. **化简条件分数函数**（Simplify the score）：

   $$\nabla_{x_t}\log q(x_t \mid x_0) = -\nabla_{x_t}\frac{(x_t - \gamma_t x_0)^2}{2\sigma_t^2} = -\frac{x_t - \gamma_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}$$

5. **噪声预测参数化**（Parameterize）：令神经网络按如下方式参数化分数函数：

   $$s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$$

   代入目标函数（图中以空心右箭头 $\Longrightarrow$ 连接），得到最终的**噪声预测均方误差目标**：

   $$\min_{\theta} \mathbb{E}_{t \sim U(0, T),\, x_0 \sim q(x_0),\, \epsilon \sim \mathcal{N}(0, I)} \frac{1}{\sigma_t^2} \big\| \epsilon_\theta(x_t, t) - \epsilon \big\|^2$$

- **图片来源脚注**：`Image source: https://cvpr2022-tutorial-diffusion-models.github.io/`

### Slide 16 · 扩散模型训练算法

![Slide 16：扩散模型的完整训练流程，采样时间步与噪声并最小化加权噪声预测误差](/assets/slides/lec20/slide-16.jpg)

本页将 Slide 15 的推导整理为简洁的训练步骤，右侧方框再次列出闭式核 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2 I)$、$\gamma_t = e^{-\frac{1}{2}\int_0^t \beta(s)\,ds}$ 与 $\sigma_t^2 = 1 - e^{-\int_0^t \beta(s)\,ds}$：

- **前向 SDE**：$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$
- **采样步骤**（Sample）：
  1. 从均匀分布采样时间步 $t \sim U(0, T)$；
  2. 采样标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，一步构造加噪样本 $x_t = \gamma_t x_0 + \sigma_t \epsilon$。
- **参数更新**：更新噪声预测网络 $\epsilon_\theta(x_t, t)$ 以最小化：

$$\frac{\lambda_t}{\sigma_t^2} \big\| \epsilon_\theta(x_t, t) - \epsilon \big\|^2$$

- **权重说明与核心直觉**：
  - 箭头指向系数 $\frac{\lambda_t}{\sigma_t^2}$：**时间步权重，通常令 $\lambda_t = \sigma_t^2$**（Time step weighting, usually set $\lambda_t = \sigma_t^2$），使系数约简为 $1$，直接优化简洁的 unweighted MSE 损失 $\|\epsilon_\theta(x_t, t) - \epsilon\|^2$。
  - **直觉**（Intuition）：**我们本质上是在预测加入的噪声 $\epsilon$！**（we are predicting the noise $\epsilon$ !）
- **图片来源脚注**：`Image source: https://cvpr2022-tutorial-diffusion-models.github.io/`

### Slide 17 · 扩散模型生成采样过程

![Slide 17：基于噪声预测网络 epsilon_theta(x_t, t) 的反向生成 SDE 与去噪步进直觉](/assets/slides/lec20/slide-17.jpg)

- **顶部演进图**：左向去噪序列，展示从纯噪声 $q(x_T)$ 逐步采样回到清晰数据分布 $q(x_0)$。
- **前向 SDE**：

$$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$$

- **生成过程**（Generation process，原幻灯片书写形式）：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \frac{\beta(t)\epsilon_\theta(x_t, t)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\,dW_t$$

（注：原页在此直接展示反向时间演化的形式以突出与前向项的对照；在反向积分 $dt < 0$ 中，将 $s_\theta(x_t, t) = -\epsilon_\theta(x_t, t)/\sigma_t$ 代入标准反向 SDE $dx_t = \left[-\frac{1}{2}\beta(t)x_t - \beta(t)s_\theta(x_t,t)\right]dt + \sqrt{\beta(t)}\,d\bar{W}_t$ 后，由 $t \to t - \Delta t$ 的单步更新即沿着预测噪声 $-\epsilon_\theta(x_t, t)$ 的反方向迈出一小步。）

- **箭头标注与底部说明**：
  - 箭头指向噪声项：**直觉上是沿着预测噪声的反方向迈出一小步**（Intuition take a small step in reverse direction of predicted noise）。
  - 底部结论：**存在多种不同的数值求解方式来运行生成过程**（Different ways to numerically run the generation process），例如欧拉-丸山（Euler-Maruyama）SDE 求解器、概率流 ODE（DDIM、DPM-Solver）等高阶采样器。
- **图片来源脚注**：`Image source: https://cvpr2022-tutorial-diffusion-models.github.io/`

### Slide 18 · 潜在空间扩散模型

![Slide 18：潜在扩散模型（LDM）架构图，展示像素空间编解码器、潜在空间 U-Net 去噪扩散过程与多模态条件交叉注意力机制](/assets/slides/lec20/slide-18.jpg)

本页展示经典 **Latent Diffusion Models**（LDM / Stable Diffusion 核心架构）的完整系统框图，由三大功能区构成：

1. **像素空间**（Pixel Space，左侧红色区域）：
   - 感知压缩编码器 $\mathcal{E}$ 将高分辨率输入图像 $x$ 压缩为低维潜在表示 $z$；
   - 潜在空间去噪完成后，解码器 $\mathcal{D}$ 将去噪得到的潜在表示 $z$ 还原为高分辨率重构图像 $\tilde{x}$。
2. **潜在空间**（Latent Space，中间绿色区域）：
   - 上方路径：前向**扩散过程**（Diffusion Process）在低维潜在空间中将 $z$ 逐步加噪为 $z_T$。
   - 下方路径：**去噪 U-Net**（Denoising U-Net）$\epsilon_\theta$ 接收 $z_T$，内部由多尺度编码-解码特征层、**跳跃连接**（skip connection，灰色虚线箭头）以及嵌入在多分辨率层中的**交叉注意力模块**（crossattention，标注 $Q$ 与 $K, V$ 的黄色卡片）组成。
   - U-Net 输出一步去噪结果 $z_{T-1}$，并通过**去噪步进模块**（denoising step）循环执行 $\times (T - 1)$ 次，逐步恢复出洁净潜在编码 $z$。
3. **条件控制区**（Conditioning，右侧灰色区域）：
   - 支持多种条件模态输入：**语义分割图**（Semantic Map）、**文本**（Text）、**表征向量**（Representations）与**图像**（Images）。
   - 条件信号经由领域专用编码器 $\tau_\theta$ 编码后，通过**切换开关**（switch）选择两种注入方式之一：输入至 U-Net 各层的**交叉注意力**（crossattention，作为 $K, V$），或通过**通道拼接**（concat）直接与潜在特征融合。

- **右下角核心要点**：
  - **在潜在空间中运行扩散过程**（Running diffusion process in latent space），大幅降低高分辨率像素级去噪的计算与显存开销；
  - **解码回更高分辨率的像素空间**（Decode back to higher resolution pixel space）。
- **文献引用脚注**：`Rombach et al., “High-Resolution Image Synthesis with Latent Diffusion Models”, CVPR 2022`

### Slide 19 · GAN 与扩散模型范式对比

![Slide 19：对比 GAN 单步直接生成与扩散模型多步迭代精炼两种生成范式](/assets/slides/lec20/slide-19.jpg)

本页从推理生成机制的角度直观对比两类模型：

- **GAN**（图示上半部分）：
  - 数据流：$z \sim \mathcal{N}(0, 1) \rightarrow \text{Generator } G \rightarrow G(z)$。
  - 核心特征：**通过单步前向传播 $G$ 直接生成输出**（Generate output by single step $G$）。
- **扩散模型**（Diffusion Models，图示下半部分）：
  - 数据流：7 帧从纯高斯白噪声逐步清晰化为猫咪图像的逆向序列（左向箭头）。
  - 核心特征：**学习迭代精炼过程，而非单步生成**（Learning iterative refinement instead of single step generation）。

---

## 四、模块化深度学习系统视角：DCGAN 与 CycleGAN（Slides 20–29）

### Slide 20 · 大纲回顾与系统组合过渡

![Slide 20：本讲大纲再次展示，作为核心范式回顾并过渡到 GAN 的模块化组合应用](/assets/slides/lec20/slide-20.jpg)

本页再次展示课程**大纲**（Outline）：

1. **生成对抗训练**（Generative adversarial training, GAN）
2. **扩散模型**（Diffusion models）

在完成 GAN 与扩散模型两大基础原理后，课程接下来回到深度学习系统的核心工程思想——模块化与可组合性（Composability），演示如何将 GAN 封装为可复用模块来构建更复杂的生成系统。

### Slide 21 · 深度学习的模块化本质

![Slide 21：深度学习三层模块化分解示意图——多层残差网络、残差块内部结构、Linear 与 ReLU 底层计算图](/assets/slides/lec20/slide-21.jpg)

（注：原幻灯片右下角页码标注为 `22`。）本页以残差网络为例，展示深度学习系统自顶向下的三层模块化抽象：

1. **顶层网络架构**（Multi-layer Residual Net）：
   - 输入 $x \rightarrow$ `Residual Block` $\rightarrow$ `Residual Block` $\rightarrow$ `Residual Block` $\rightarrow$ `Linear` $\rightarrow$ `Softmax CrossEntropy`。
2. **中层复合模块**（Residual block，虚线框封装）：
   - 输入节点 $h_1$ 分两路：主干分支依次经过 `Linear` $\rightarrow$ `ReLU` $\rightarrow$ `Linear`，与来自 $h_1$ 的恒等快捷连接在末端执行加法 `+`，汇总得到输出节点 $h_2$。
3. **底层基础算子计算图**（虚线框封装）：
   - **Linear 模块**：输入激活节点 $h_1$ 与绿色权重参数节点 $w_1$；先对 $w_1$ 执行 `transpose` 得到 $h_2$，再将 $h_1$ 与 $h_2$ 执行 `matmul` 得到输出 $h_3$。
   - **ReLU 模块**：将输入节点 $h_1$ 与常数节点 $0$ 共同送入逐元素 `max` 算子，得到输出 $h_2$。

### Slide 22 · 将 GAN 作为可组合模块使用

![Slide 22：将判别器封装为 GAN“损失”模块，驱动生成数据集合在分布上逼近真实数据集合](/assets/slides/lec20/slide-22.jpg)

（注：原幻灯片页码 `23`。）

- **模块抽象图**：
  - 左侧虚线框封装**生成器** $G$（Generator $G$），下方标注**多次运行**（Run multiple times），输出椭圆形代表的**生成数据集合**（Collection of generated data）；
  - 下方并行给出**真实数据集合**（Collection of real data）；
  - 两个集合共同输入右侧虚线框标注的 **GAN“损失”**（GAN "loss"），其内部封装着**判别器** $D$（Discriminator $D$）。
- **核心设计理念**：
  - GAN 并不完全等同于普通静态损失函数，因为它内部包含交替迭代的更新流程（GAN is not exactly like a loss function, as it involves an iterative update recipe）。但我们可以用与损失函数高度相似的方式，将它与其他神经网络模块自由组合（compose it with other neural network modules in a similar way like loss function）。
  - **组合原则**：**每当我们希望一个数据集合“看起来像”另一个数据集合时，就可以接入一个 GAN“损失”模块**（Use GAN "loss" whenever we want a collection of data to "look like" another collection）。

### Slide 23 · DCGAN：深度卷积生成对抗网络

![Slide 23：DCGAN 架构示意图，生成器采用 Conv2dTranspose 上采样卷积单元，判别器采用下采样卷积网络输出预测](/assets/slides/lec20/slide-23.jpg)

（注：原幻灯片页码 `24`。）本页以 **DCGAN**（Deep convolutional generative adversarial networks）说明如何将卷积神经网络模块直接装配进 GAN 框架：

- **生成器**（Generator，图示上半部分）：
  - 输入隐向量 $z \sim \mathcal{N}(0, 1)$ $\rightarrow$ 经由带转置卷积的**卷积单元**（原页标注 `Convolutional units with Conv2dTranpose`，标准算子名为 `Conv2dTranspose`），将空间维度从小到大逐步上采样展开 $\rightarrow$ 输出**伪造图像**（Fake image）。
- **判别器**（Discriminator，图示下半部分）：
  - 输入**伪造图像**（Fake image，训练时同样接收真实图像）$\rightarrow$ 经由空间维度从大到小逐层下采样的标准卷积网络 $\rightarrow$ 输出真假**预测结果**（Prediction）。

### Slide 24 · CycleGAN：图像到图像翻译

![Slide 24：CycleGAN 非配对图像翻译示例，展示莫奈画作与照片、斑马与马、夏季与冬季双向转换及多种绘画风格迁移](/assets/slides/lec20/slide-24.jpg)

（注：原幻灯片页码 `25`。）本页展示 **CycleGAN** 在无配对图像翻译（Image to image translation）任务上的代表性视觉效果：

- **上方两行（三组双向域间转换）**：
  1. **莫奈画作 $\leftrightarrow$ 实景照片**（Monet $\leftrightarrow$ Photos）：`Monet → photo` 将印象派河岸油画转为真实自然风光照片；`photo → Monet` 将滨水建筑照片转为莫奈画风。
  2. **斑马 $\leftrightarrow$ 马**（Zebras $\leftrightarrow$ Horses）：`zebra → horse` 将草地上的两匹斑马转为棕色马匹；`horse → zebra` 将奔跑中的棕色马转为斑马，同时保持背景草地与姿势不变。
  3. **夏季 $\leftrightarrow$ 冬季**（Summer $\leftrightarrow$ Winter）：`summer → winter` 将优胜美地夏日翠绿林景转为冬日雪景；`winter → summer` 将冬日雪山转为夏日绿意景观。
- **底部一行（单张照片转多流派艺术画风）**：
  - 将同一张虞美人花田实景**照片**（Photograph）分别翻译为**莫奈**（Monet）、**梵高**（Van Gogh）、**塞尚**（Cezanne）与**浮世绘**（Ukiyo-e）四种风格。
- **文献引用脚注**：`Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017`

### Slide 25 · CycleGAN：配对与非配对问题结构

![Slide 25：对比配对数据集与非配对数据集结构，阐明 CycleGAN 的目标是学习两个非配对集合之间的双向翻译器](/assets/slides/lec20/slide-25.jpg)

（注：原幻灯片页码 `26`。）

- **左侧数据设定对比图**：
  - **配对数据**（Paired）：样本以严格一一对应的二元组 $\{x_i, y_i\}$ 给出（图中为鞋类线稿 $x_i$ 与同款真实皮鞋/靴子照片 $y_i$ 逐对配齐）。
  - **非配对数据**（Unpaired）：仅给出两个独立的图像集合 $\{X\}$（若干实景建筑/风景照片）与 $\{Y\}$（若干油画作品），集合元素之间**不存在一一对应关系**。
- **右侧核心目标**：**CycleGAN 的目标是在两个非配对（unpaired）数据集合之间学习一个双向翻译器**（The goal of CycleGAN is to learn bi-directional translator between two unpaired collections of data）。
- **文献引用脚注**：`Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017`

### Slide 26 · CycleGAN 模型结构：双向对抗损失

![Slide 26：CycleGAN 的两个对抗模块，分别通过 GAN_Y 与 GAN_X 约束翻译集合在分布上逼近目标域](/assets/slides/lec20/slide-26.jpg)

（注：原幻灯片页码 `27`。）左侧保留非配对集合 $X, Y$ 缩略图，右侧直接利用 Slide 22 抽象出的 GAN“损失”模块组装出两条双向翻译对抗分支：

1. **正向翻译与目标域对抗约束**（$X \rightarrow Y$）：
   - 集合 $X$ 经过 **$X \rightarrow Y$ 翻译器 $G$**（$X \rightarrow Y$ translator $G$）生成翻译集合 $\hat{Y}$；
   - 将 $\hat{Y}$ 与真实集合 $Y$ 共同输入对抗模块 $\text{GAN}_Y$，约束 **$\hat{Y}$ 的集合应该看起来像 $Y$ 的集合**（Collection of $\hat{Y}$ should look like collection of $Y$）。
2. **反向翻译与源域对抗约束**（$Y \rightarrow X$）：
   - 集合 $Y$ 经过 **$Y \rightarrow X$ 翻译器 $F$**（$Y \rightarrow X$ translator $F$）生成翻译集合 $\hat{X}$；
   - 将 $\hat{X}$ 与真实集合 $X$ 共同输入对抗模块 $\text{GAN}_X$，约束 **$\hat{X}$ 的集合应该看起来像 $X$ 的集合**（Collection of $\hat{X}$ should look like collection of $X$）。

- **文献引用脚注**：`Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017`

### Slide 27 · CycleGAN 模型结构：循环一致性约束

![Slide 27：CycleGAN 的循环一致性模块，将原图 X 依次经 G 与 F 映射回 X' 并通过 L1 距离约束还原原图](/assets/slides/lec20/slide-27.jpg)

（注：原幻灯片页码 `28`。）仅有域级对抗损失时，翻译器可能将源域所有图像坍塌映射为目标域中毫无内容关联的样本，因此需要引入结构化的内容保持模块：

- **循环一致性数据流**：
  - 源域图像 $X$ $\rightarrow$ 经 **$X \rightarrow Y$ 翻译器 $G$** $\rightarrow$ 再经 **$Y \rightarrow X$ 翻译器 $F$** $\rightarrow$ 得到重构图像 $X' = F(G(X))$；
  - 将 $X'$ 与底部跳跃连接传来的原始图像 $X$ 共同送入 **$L_1$ 距离**（$L_1$ distance）模块，最小化 $\| F(G(X)) - X \|_1$。
- **核心原则**：**循环一致性——正向映射再反向映射回去，应当还原为原始图像**（Cycle consistency: map forward and back should map back to the original image）。
- **文献引用脚注**：`Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017`

### Slide 28 · CycleGAN 完整架构整合

![Slide 28：CycleGAN 完整模块化组合图，整合 GAN_Y 对抗模块、GAN_X 对抗模块与 L1 循环一致性模块](/assets/slides/lec20/slide-28.jpg)

（注：原幻灯片页码 `29`。）本页将 Slides 26–27 的全部组件拼装为完整的 **CycleGAN** 系统，直观印证“将 GAN 当作标准模块进行组合”的工程范式：

1. **正向分布对齐模块**（$\text{GAN}_Y$）：$X \xrightarrow{G} \hat{Y}$，与真实集合 $Y$ 共同进入 $\text{GAN}_Y$，保证 $\hat{Y}$ 的集合看起来像 $Y$ 的集合。
2. **反向分布对齐模块**（$\text{GAN}_X$）：$Y \xrightarrow{F} \hat{X}$，与真实集合 $X$ 共同进入 $\text{GAN}_X$，保证 $\hat{X}$ 的集合看起来像 $X$ 的集合。
3. **循环一致性重建模块**（$L_1$ distance）：$X \xrightarrow{G} \hat{Y} \xrightarrow{F} X'$，计算 $X'$ 与原图 $X$ 之间的 $L_1$ 距离，确保往返映射保留原图语义与空间结构（在对称实现中同时包含 $Y \xrightarrow{F} \hat{X} \xrightarrow{G} Y'$ 的反向循环一致性损失）。

- **文献引用脚注**：`Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017`

### Slide 29 · CycleGAN 风格迁移实验结果

![Slide 29：CycleGAN 风格迁移结果矩阵，将 4 张实景输入照片分别转换为莫奈、梵高、塞尚与浮世绘四种艺术画风](/assets/slides/lec20/slide-29.jpg)

（注：原幻灯片页码 `30`。）本页展示 CycleGAN 在非配对风景照片到名家画风翻译任务上的 4 组定性结果（`Some results`）：

- **输入列**（`Input`，垂直虚线左侧，共 4 张实景照片）：
  1. 欧式宫殿与雕花栏杆花园露台；
  2. 绿丘上的中世纪石砌古堡遗迹；
  3. 树木掩映、倒影清晰的城市运河河道；
  4. 蓝天下色彩明快的海港临水建筑群。
- **生成结果列**（垂直虚线右侧，4 种目标艺术风格）：
  - **Monet**（莫奈）：柔和的印象派光影与朦胧笔触；
  - **Van Gogh**（梵高）：浓烈的漩涡状笔触与高饱和黄蓝色彩对比；
  - **Cezanne**（塞尚）：块面化几何构图笔法与沉稳的蓝绿/赭石色调；
  - **Ukiyo-e**（浮世绘）：日本木版画平涂色块、温润纸底与清晰轮廓线条。
- **视觉观察**：在完全没有配对训练图像的前提下，由双向 GAN 模块与循环一致性 $L_1$ 模块组合而成的系统既准确迁移了各画派的纹理与配色分布，又完好保留了建筑、古堡、运河与倒影的原始几何结构。
- **文献引用脚注**：`Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017`
