本精学指南针对 CMU 10-414 / 10-714 Lecture 20（*Generative Models*）进行深度数学展开与系统级架构剖析。原讲义以极高的密度串联了 **GAN 对抗博弈**、**SDE 扩散模型与分数匹配**、**潜在空间扩散（LDM）**以及**模块化组合架构（DCGAN / CycleGAN）**；本指南在此基础上补齐课堂高度浓缩的核心推导——包括 **GAN 极小极大梯度消失证明与 Autograd 梯度截断图解**、**VAE 的 ELBO 与重参数化技巧（衔接 LDM 潜空间压缩）**，以及 **扩散模型前向/反向噪声调度、Anderson 反向 SDE 符号严格校验与推理算力瓶颈账本**。

---

## 一、系统学习地图：生成模型在 DL Systems 全栈中的定位

如果说 Lecture 02–18 构建的是“给定输入 $x$ 预测标签 $y$ 或下一 Token 概率”的**条件映射系统**，那么 Lecture 20 正式进入**高维连续分布采样系统**。从深度学习框架（Needle / PyTorch）与硬件执行视角看，生成模型并不是孤立的新算法，而是对全课程前序模块的极限压力测试：

```text
CMU 10-414/714 全栈关联图
──────────────────────────────────────────────────────────────────────────
  [L04–05 Autograd]     ──► GAN 交替训练中的 detach() 梯度截断边界
                        ──► VAE 重参数化技巧：将随机节点移出计算图反传路径
  [L11 & L14 卷积/HW4]  ──► DCGAN 的 Conv2dTranspose ≡ dilate + conv 反向对偶
  [L17–19 Attention/显存]──► Diffusion U-Net / DiT 的 O((HW)^2) 注意力瓶颈
                        ──► 潜空间 VAE 压缩（f=8）实现 4096× Attention 降本
  [L21 现场编码]        ──► 在 Needle 中手写完整生成对抗训练循环与参数冻结
──────────────────────────────────────────────────────────────────────────
```

![Lecture 20 Slide 4：从判别式分类器到概率分布生成器。分类器最小化逐样本预测 $\hat{y}$ 与标签 $y$ 的点对点误差；生成器则通过多次采样 $z$ 产出样本集合，优化目标是让生成分布 $p_g(x)$ 逼近真实数据分布 $p_{\text{data}}(x)$](/assets/images/lec20_s04.png)

<div class="callout" markdown="1">
**核心范式转变（从“点误差”到“分布散度”）**
监督学习只需在单样本 $(x_i, y_i)$ 上求可微损失 $\ell(h_\theta(x_i), y_i)$；生成模型面对的则是高维流形（例如 $512 \times 512 \times 3 \approx 7.86 \times 10^5$ 维图像空间）上的未知真实分布 $p_{\text{data}}(x)$。现代生成模型的三大路线，本质上是在选择不同的**分布距离代理目标**：
1. **GAN**：隐式密度模型，用可训练判别器 $D$ 动态逼近 **Jensen-Shannon 散度（JSD）**；
2. **VAE**：显式变分下界模型，最大化对数似然下界 **ELBO**（重构误差 + 隐空间 KL 散度）；
3. **Diffusion**：隐式/显式得分模型，通过多尺度加噪轨迹上的**去噪分数匹配（DSM）**逼近各时刻的对数密度梯度 $\nabla_{x_t}\log q_t(x_t)$。
</div>

---

## 二、GAN 极小极大博弈：完整梯度推导与系统计算图

### 2.1 最优判别器与 JSD 散度等价性推导

将讲义 Slide 8 的极小极大目标写为标准极大极小价值函数 $V(D, G)$（注意讲义写成 $\min_D \max_G \{-V(D, G)\}$，等价于经典 Goodfellow et al. (2014) 的 $\min_G \max_D V(D, G)$）：

$$V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

利用变量替换（令 $p_g$ 表示 $G(z)$ 诱导出的生成数据分布），将期望写成空间积分：

$$V(D, G) = \int_x \Big( p_{\text{data}}(x)\log D(x) + p_g(x)\log(1 - D(x)) \Big)\,dx$$

**第一步：固定 $G$，求解逐点最优判别器 $D^*(x)$**。
对任意固定的 $x$，令 $a = p_{\text{data}}(x) \ge 0$，$b = p_g(x) \ge 0$，$y = D(x) \in (0, 1)$，考察标量函数 $g(y) = a\log y + b\log(1 - y)$：

$$\frac{dg}{dy} = \frac{a}{y} - \frac{b}{1 - y} = 0 \implies y^* = \frac{a}{a + b}$$

二阶导数 $\frac{d^2 g}{dy^2} = -\frac{a}{y^2} - \frac{b}{(1-y)^2} < 0$ 严格为负，故全局唯一极大值点为：

$$D^*_G(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$

当且仅当生成分布完美匹配真实分布 $p_g(x) = p_{\text{data}}(x)$ 时，最优判别器处处输出 $D^*(x) = \frac{1}{2}$（彻底无法分辨真伪）。

**第二步：将 $D^*_G(x)$ 代回 $V(D, G)$，化简为 Jensen-Shannon 散度**。
令混合分布 $M(x) = \frac{1}{2}\big(p_{\text{data}}(x) + p_g(x)\big)$，则：

$$\begin{aligned}
C(G) &= V(D^*_G, G) \\
&= \int_x p_{\text{data}}(x) \log\frac{p_{\text{data}}(x)}{2 M(x)}\,dx + \int_x p_g(x) \log\frac{p_g(x)}{2 M(x)}\,dx \\
&= \int_x p_{\text{data}}(x) \left(\log\frac{p_{\text{data}}(x)}{M(x)} - \log 2\right)dx + \int_x p_g(x) \left(\log\frac{p_g(x)}{M(x)} - \log 2\right)dx \\
&= -\log 4 + D_{\mathrm{KL}}\!\left(p_{\text{data}} \,\|\, M\right) + D_{\mathrm{KL}}\!\left(p_g \,\|\, M\right) \\
&= -\log 4 + 2 \cdot \mathrm{JSD}\!\left(p_{\text{data}} \,\|\, p_g\right)
\end{aligned}$$

因为 $\mathrm{JSD}(p_{\text{data}} \| p_g) \ge 0$ 且当且仅当 $p_g = p_{\text{data}}$ 时取等号，所以极小极大博弈的理论纳什均衡对应着精确的分布匹配（全局最小值 $-\log 4$）。

---

### 2.2 为什么实践必须用非饱和损失？Logit 级梯度推导

讲义 Slide 8 特别指出：实践中优化生成器 $G$ 不使用原始极小极大损失 $\mathcal{L}_G^{\text{minimax}} = \log(1 - D(G(z)))$，而改用**非饱和损失（Non-Saturating Loss）** $\mathcal{L}_G^{\text{NS}} = -\log D(G(z))$。我们直接对判别器 Sigmoid 之前的 logit $h = h(G(z))$ 求导（其中 $D(G(z)) = \sigma(h) = \frac{1}{1+e^{-h}}$，利用 $\sigma'(h) = \sigma(h)(1-\sigma(h))$）：

1. **原始 Minimax 损失对 logit $h$ 的梯度**：
   $$\frac{\partial \mathcal{L}_G^{\text{minimax}}}{\partial h} = \frac{\partial}{\partial h}\log\big(1 - \sigma(h)\big) = \frac{-\sigma(h)(1 - \sigma(h))}{1 - \sigma(h)} = -\sigma(h) = -D(G(z))$$
2. **非饱和损失对 logit $h$ 的梯度**：
   $$\frac{\partial \mathcal{L}_G^{\text{NS}}}{\partial h} = \frac{\partial}{\partial h}\big(-\log \sigma(h)\big) = \frac{-\sigma(h)(1 - \sigma(h))}{\sigma(h)} = -(1 - \sigma(h)) = -\big(1 - D(G(z))\big)$$

将两种梯度在训练早期（生成器还很差，判别器轻松识破假样本，$D(G(z)) \to 0$，$h \ll 0$）进行对比：

| 训练阶段 | 判别器置信度 $D(G(z))$ | 原始 Minimax 梯度 $\frac{\partial \mathcal{L}^{\text{minimax}}}{\partial h}$ | 非饱和梯度 $\frac{\partial \mathcal{L}^{\text{NS}}}{\partial h}$ | 工程后果 |
| :--- | :--- | :--- | :--- | :--- |
| **训练早期**（假图极易识破） | $\approx 10^{-4}$ | $-10^{-4}$（**梯度消失**） | $-0.9999$（**满幅强梯度**） | 原始目标导致 $G$ 几乎停滞；非饱和目标提供强拉升信号 |
| **均衡点附近**（以假乱真） | $\approx 0.5$ | $-0.5$ | $-0.5$ | 两者梯度幅值与方向完全一致 |
| **局部过拟合**（骗过当前 $D$） | $\approx 0.99$ | $-0.99$ | $-0.01$（温和微调） | 非饱和目标在已成功样本上自动减小更新步长 |

两者在反向传播方向上同号（均为负，即梯度下降时增大 logit $h$），但**量级在早期相差数个数量级**——这就是 Slide 9 直接用“将假图标签设为 `label = 1` 传入 BCE Loss”来训练生成器的数学根源。

---

### 2.3 Autograd 计算图解剖：判别器步与生成器步的梯度截断

从 Lecture 04–05 的反向模式自动微分（Reverse-Mode AD）视角看，GAN 的交替更新要求框架精确控制**计算图边界**与**优化器作用范围**：

```text
[Step 1: 判别器 D 更新] —— 必须对 fake = G(z) 调用 detach()！
  z ──► [ G (参数 θ_G) ] ──► fake ══(detach 截断)══► fake_det ──► [ D (参数 θ_D) ] ──► L_D
                                                                        ▲
  x_real ───────────────────────────────────────────────────────────────┘
  反向传播: L_D ──► 仅对 θ_D 求导 (∇_{θ_D} L_D) ──► opt_D.step()
  (若不 detach，AD 会白白回传整个 G 的反向计算图，消耗 2× 算力与激活显存！)

[Step 2: 生成器 G 更新] —— 梯度必须穿透 D，但绝不更新 θ_D！
  z ──► [ G (参数 θ_G) ] ──► fake ──► [ D (参数 θ_D, 冻结不步进) ] ──► L_G (label=1)
  反向传播: L_G ──► 穿透 D 的输入雅可比 ∂D/∂fake ──► 传回 ∂L_G/∂θ_G ──► opt_G.step()
  (注意：计算 ∂L_G/∂fake 必然经过 D 的中间激活，但不应对 θ_D 执行 opt_D.step()，
   且下次 D 更新前必须清空 θ_D 上残留的梯度缓冲！)
```

---

### 2.4 模块化系统工程：DCGAN 的 `Conv2dTranspose` 与 CycleGAN 完整目标

1. **`Conv2dTranspose` 与 HW4 `dilate` 算子的底层对偶**（Slide 23）：
   在 Needle / HW4 卷积系统中，步长 $s > 1$ 的标准卷积将空间尺寸从 $H$ 下采样至 $H/s$；而 DCGAN 生成器使用的转置卷积 `Conv2dTranspose`（步长 $s$），在底层硬件实现上**完全等价于卷积操作对输入的反向传播**：先对特征图内部相邻元素之间插入 $s-1$ 行/列零值（即 HW4 中的 `dilate` 算子），再对外部补零并执行卷积核空间翻转后的标准步长-$1$ 卷积。
   - **硬件工程陷阱（棋盘效应 Checkerboard Artifacts）**：当卷积核尺寸 $K$ 不能被步长 $s$ 整除时（如 $K=3, s=2$），输出像素覆盖到的输入采样点数目在空间上周期性不均，导致生成图像出现高频网格伪影。工程上常令 $K$ 为 $s$ 的整数倍（如 DCGAN 采用 $K=4, s=2$），或直接改用 `Resize (Bilinear/Nearest) + Conv2d(stride=1)`。

2. **CycleGAN 完整多目标组合**（Slide 28）：
   将双向 GAN 模块与双向循环一致性模块叠加，即得 CycleGAN 端到端总目标：
   $$\mathcal{L}(G, F, D_X, D_Y) = \mathcal{L}_{\text{GAN}}(G, D_Y, X, Y) + \mathcal{L}_{\text{GAN}}(F, D_X, Y, X) + \lambda_{\text{cyc}}\,\mathcal{L}_{\text{cyc}}(G, F)$$
   其中双向循环一致性损失采用 $L_1$ 范数（相比 $L_2$ 范数更能抑制图像模糊、保留高频边缘）：
   $$\mathcal{L}_{\text{cyc}}(G, F) = \mathbb{E}_{x \sim p_{\text{data}}(x)}\big[\|F(G(x)) - x\|_1\big] + \mathbb{E}_{y \sim p_{\text{data}}(y)}\big[\|G(F(y)) - y\|_1\big]$$

![Lecture 20 Slide 28：CycleGAN 模块化组合全景。两个 GAN 分布匹配模块分别负责跨域风格逼真度（$\hat{Y} \approx Y$ 与 $\hat{X} \approx X$），底部 $X \to G \to F \to X'$ 的 $L_1$ 循环一致性约束则充当内容语义锚点，防止非配对训练中的模式坍塌](/assets/images/lec20_s28.png)

---

## 三、VAE、ELBO 推导与重参数化技巧（衔接 LDM 潜空间）

讲义 Slide 18 引入了 **Latent Diffusion Models（LDM）**——先在低维潜在空间执行扩散，再解码回高分辨率像素空间。实现这一“像素 $\leftrightarrow$ 潜在空间”双向压缩的核心基础模块，正是**变分自编码器（Variational Autoencoder, VAE）**。下面从第一性原理推导 VAE 的目标函数与自动微分实现机制。

### 3.1 证据下界（ELBO）的精确分解

设观测数据 $x$ 由潜变量 $z \sim p(z)$（通常取先验 $p(z) = \mathcal{N}(0, \mathbf{I})$）经解码器 $p_\theta(x \mid z)$ 生成。我们的目标是最大化边际对数似然 $\log p_\theta(x) = \log \int p_\theta(x, z)\,dz$，但高维积分不可计算，真实后验 $p_\theta(z \mid x) = \frac{p_\theta(x \mid z)p(z)}{p_\theta(x)}$ 也无闭式解。

引入一个由编码器参数化的**变分近似后验** $q_\phi(z \mid x)$，对 $\log p_\theta(x)$ 做恒等变形（无需 Jensen 不等式，直接得到精确残差项）：

$$\begin{aligned}
\log p_\theta(x) &= \mathbb{E}_{z \sim q_\phi(z \mid x)} \big[ \log p_\theta(x) \big] \\
&= \mathbb{E}_{q_\phi(z \mid x)} \left[ \log \frac{p_\theta(x, z)}{p_\theta(z \mid x)} \right] \\
&= \mathbb{E}_{q_\phi(z \mid x)} \left[ \log \left( \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \cdot \frac{q_\phi(z \mid x)}{p_\theta(z \mid x)} \right) \right] \\
&= \underbrace{\mathbb{E}_{q_\phi(z \mid x)} \left[ \log \frac{p_\theta(x \mid z) p(z)}{q_\phi(z \mid x)} \right]}_{\mathrm{ELBO}(\theta, \phi;\, x)} + \underbrace{D_{\mathrm{KL}}\!\Big(q_\phi(z \mid x) \,\Big\|\, p_\theta(z \mid x)\Big)}_{\ge 0}
\end{aligned}$$

由于 KL 散度恒非负，第一项 $\mathrm{ELBO}(\theta, \phi; x)$ 严格是 $\log p_\theta(x)$ 的下界。将其进一步拆分为两项极具工程直觉的损失：

$$\mathrm{ELBO}(\theta, \phi;\, x) = \underbrace{\mathbb{E}_{z \sim q_\phi(z \mid x)} \big[ \log p_\theta(x \mid z) \big]}_{\text{重构项（Reconstruction）}} - \underbrace{D_{\mathrm{KL}}\!\Big(q_\phi(z \mid x) \,\Big\|\, p(z)\Big)}_{\text{正则项（Latent KL Regularization）}}$$

- **重构项**：解码器从潜变量 $z$ 还原原图 $x$ 的精确度（当 $p_\theta(x \mid z) = \mathcal{N}(\hat{x}_\theta(z), \sigma_x^2\mathbf{I})$ 时，负对数似然等价于逐像素 MSE 损失）。
- **正则项**：强迫编码器输出的每个样本潜分布 $q_\phi(z \mid x)$ 靠近标准正态先验 $\mathcal{N}(0, \mathbf{I})$，从而保证潜空间连续、平滑且可直接从 $\mathcal{N}(0, \mathbf{I})$ 采样。

### 3.2 高斯 KL 散度的闭式解析解

编码器网络对输入 $x$ 输出 $d$ 维对角高斯分布的均值向量 $\mu_\phi(x)$ 与对数方差向量 $\log \sigma_\phi^2(x)$（直接预测 $\log \sigma^2$ 而非 $\sigma$ 可避免非负约束与数值下溢），即 $q_\phi(z \mid x) = \mathcal{N}\big(\mu, \operatorname{diag}(\sigma^2)\big)$，先验 $p(z) = \mathcal{N}(0, \mathbf{I})$。由于各维独立，按维度展开积分：

$$\begin{aligned}
D_{\mathrm{KL}}\!\big(\mathcal{N}(\mu_j, \sigma_j^2) \,\|\, \mathcal{N}(0, 1)\big)
&= \int q(z_j) \left[ -\frac{1}{2}\log(2\pi\sigma_j^2) - \frac{(z_j - \mu_j)^2}{2\sigma_j^2} + \frac{1}{2}\log(2\pi) + \frac{z_j^2}{2} \right] dz_j \\
&= -\frac{1}{2}\log\sigma_j^2 - \frac{\mathbb{E}[(z_j - \mu_j)^2]}{2\sigma_j^2} + \frac{\mathbb{E}[z_j^2]}{2} \\
&= -\frac{1}{2}\log\sigma_j^2 - \frac{\sigma_j^2}{2\sigma_j^2} + \frac{\mu_j^2 + \sigma_j^2}{2} \\
&= -\frac{1}{2}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)
\end{aligned}$$

对所有 $d$ 个潜在维度求和即得 VAE 代码中经典的无采样闭式 KL 损失：

$$D_{\mathrm{KL}}\!\Big(q_\phi(z \mid x) \,\Big\|\, \mathcal{N}(0, \mathbf{I})\Big) = -\frac{1}{2}\sum_{j=1}^{d} \left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

### 3.3 重参数化技巧（Reparameterization Trick）与反向传播路径

在计算 ELBO 重构项关于编码器参数 $\phi$ 的梯度 $\nabla_\phi \mathbb{E}_{z \sim q_\phi(z \mid x)}[\log p_\theta(x \mid z)]$ 时，反向模式自动微分遇到根本障碍：**采样操作 $z \sim \mathcal{N}(\mu_\phi, \sigma_\phi^2)$ 本身是一个随机节点，不存在确定的偏导数 $\frac{\partial z}{\partial \phi}$**。

如果退而求其次使用 REINFORCE（Score Function Estimator）：
$$\nabla_\phi \mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{q_\phi}\big[f(z)\nabla_\phi \log q_\phi(z \mid x)\big]$$
其蒙特卡洛估计方差极大，在高维潜空间中几乎无法收敛。

**重参数化技巧**通过确定性变换将随机性剥离到外部辅助噪声叶节点 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$：

$$z = g_\phi(\epsilon, x) = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

此时梯度期望可合法交换进入积分内部，形成完全可微的计算图（$\frac{\partial z}{\partial \mu} = \mathbf{1}$，$\frac{\partial z}{\partial \sigma} = \epsilon$）：

```text
[未重参数化：梯度在随机节点处断裂]
  x ──► Encoder(φ) ──► (μ, σ) ──► [ Sample z ~ N(μ, σ²) ] ──► Decoder(θ) ──► L_recon
                                         ▲
                                    ✗ 不可直接反传！

[重参数化技巧：随机性移至外部无参数叶节点 ε]
                                   ε ~ N(0, I) (外部叶节点，无需对 ε 求导)
                                        │
                                        ▼
  x ──► Encoder(φ) ──┬──► μ ────────► ( + ) ──► z ──► Decoder(θ) ──► L_recon
                     └──► σ ──► ( ⊙ ) ──┘
                                 ▲
  反向传播链式法则: ∂L/∂μ = ∂L/∂z，∂L/∂σ = (∂L/∂z) ⊙ ε  ──► 低方差精确路径导数！
```

> **连接 Slide 18（Latent Diffusion Models）**：Stable Diffusion 中的一阶段压缩模型正是带有弱 KL 权重（$\beta_{\text{KL}} \approx 10^{-6}$）+ 感知损失 + PatchGAN 判别器损失的 **KL-VAE**。它将 $512 \times 512 \times 3$ 的 RGB 像素张量压缩为 $64 \times 64 \times 4$ 的连续潜张量（空间下采样倍率 $f = 8$），随后扩散模型完全在这个 $64 \times 64 \times 4$ 的潜空间里运行，彻底释放高分辨率图像生成的算力瓶颈。

---

## 四、扩散模型深度推导：前向/反向 SDE、噪声调度与分数匹配

### 4.1 VP-SDE 前向解析核的严格推导（Slide 15 公式溯源）

讲义 Slide 12 给出了方差保持随机微分方程（Variance-Preserving SDE, **VP-SDE**）：

$$dx_t = -\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t$$

为什么在 Slide 15 可以直接写出闭式条件分布 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2 \mathbf{I})$？我们用**积分因子法（Integrating Factor）**配合 **Itô 等距定理（Itô Isometry）**三步给出完整推导：

1. **乘以积分因子**：定义 $B(t) = \int_0^t \beta(s)\,ds$，令积分因子为 $e^{\frac{1}{2}B(t)}$。对 $y_t = e^{\frac{1}{2}B(t)} x_t$ 应用 Itô 乘积法则：
   $$d\!\left(e^{\frac{1}{2}B(t)} x_t\right) = \frac{1}{2}\beta(t)e^{\frac{1}{2}B(t)} x_t\,dt + e^{\frac{1}{2}B(t)}\left(-\frac{1}{2}\beta(t) x_t\,dt + \sqrt{\beta(t)}\,dW_t\right) = e^{\frac{1}{2}B(t)}\sqrt{\beta(t)}\,dW_t$$
2. **从 $0$ 积分到 $t$**：
   $$e^{\frac{1}{2}B(t)} x_t - x_0 = \int_0^t e^{\frac{1}{2}B(s)}\sqrt{\beta(s)}\,dW_s \implies x_t = e^{-\frac{1}{2}B(t)} x_0 + e^{-\frac{1}{2}B(t)} \int_0^t e^{\frac{1}{2}B(s)}\sqrt{\beta(s)}\,dW_s$$
3. **计算条件均值与方差**：
   - 随机积分的均值为 $0$，因此条件均值为 $\mathbb{E}[x_t \mid x_0] = \gamma_t x_0$，其中 $\gamma_t = e^{-\frac{1}{2}\int_0^t \beta(s)\,ds}$。
   - 由于被积函数是确定性的，随机积分严格服从零均值高斯分布。由 Itô 等距定理 $\operatorname{Var}\!\left(\int_0^t h(s)\,dW_s\right) = \int_0^t h(s)^2\,ds$，计算方差系数 $\sigma_t^2$：
     $$\sigma_t^2 = e^{-B(t)} \int_0^t e^{B(s)} \beta(s)\,ds = e^{-B(t)} \Big[ e^{B(s)} \Big]_0^t = e^{-B(t)}\left(e^{B(t)} - 1\right) = 1 - e^{-\int_0^t \beta(s)\,ds}$$

立刻验证**方差保持性质（Variance Preserving）**：
$$\gamma_t^2 + \sigma_t^2 = e^{-\int_0^t \beta(s)\,ds} + \left(1 - e^{-\int_0^t \beta(s)\,ds}\right) \equiv 1$$
若输入数据归一化到单位方差 $\operatorname{Var}(x_0) = \mathbf{I}$，则任意时刻 $\operatorname{Var}(x_t) = \gamma_t^2\operatorname{Var}(x_0) + \sigma_t^2\mathbf{I} = \mathbf{I}$，激活数值分布全程保持稳态，极其有利于深层神经网络训练！

**与离散 DDPM（Ho et al., 2020）记号的精确对应**：
在离散时间 $t \in \{1, \dots, T\}$ 中，设每步加噪方差 $\beta_t \in (0, 1)$，$\alpha_t = 1 - \beta_t$，累积乘积 $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$。当步长趋于无穷小时，$\log \bar{\alpha}_t = \sum_{s=1}^t \log(1-\beta_s) \approx -\sum_{s=1}^t \beta_s \to -\int_0^t \beta(s)\,ds$，于是：
$$\gamma_t \longleftrightarrow \sqrt{\bar{\alpha}_t}, \qquad \sigma_t \longleftrightarrow \sqrt{1 - \bar{\alpha}_t}, \qquad x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon$$

---

### 4.2 噪声调度（Noise Schedules）与信噪比（Log-SNR）分析

在任意时刻 $t$，加噪样本 $x_t = \gamma_t x_0 + \sigma_t \epsilon$ 的**信噪比（Signal-to-Noise Ratio）**定义为：

$$\mathrm{SNR}(t) = \frac{\gamma_t^2}{\sigma_t^2} = \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}, \qquad \lambda_{\text{SNR}}(t) = \log\mathrm{SNR}(t)$$

$\beta(t)$ 的选择直接决定了模型在“宏观结构去噪（低 SNR）”与“高频纹理精细化（高 SNR）”之间的算力分配：

| 噪声调度方案 | 数学定义 | $\mathrm{SNR}(t)$ 演化特性 | 工程优缺点与代表模型 |
| :--- | :--- | :--- | :--- |
| **Linear Schedule**（DDPM 默认） | $\beta_t$ 从 $10^{-4}$ 线性增至 $0.02$（$T=1000$） | 在 $t > 0.6T$ 后 $\bar{\alpha}_t$ 过早衰减至接近 $0$ | 低分辨率（$32\times 32$）表现尚可；高分辨率图像大量后期步数浪费在纯白噪声上，且末尾 $\mathrm{SNR}(T) \neq 0$ 导致训练-推理偏移（Zero-Terminal SNR 缺陷） |
| **Cosine Schedule**（Improved DDPM） | $\bar{\alpha}_t = \frac{f(t)}{f(0)},\; f(t) = \cos^2\!\left(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\right)$ | 中间段 $\bar{\alpha}_t$ 近似线性下降，两端变化平缓 | 避免早期破坏太慢与后期过早饱和，显著提升对数似然（NLL）与高分辨率生成质量 |
| **Log-SNR / Rectified Flow**（EDM / SD3 / Flux） | 直接在 $\log\mathrm{SNR}$ 或直线插值 $x_t = (1-t)x_0 + t\epsilon$ 上重参数化采样 | 轨迹曲率极低，速度场 $v_t = \epsilon - x_0$ 近似恒定 | 极大降低高阶 ODE 数值求解误差，配合流匹配（Flow Matching）仅需 10–25 步即可达到顶尖画质 |

---

### 4.3 分数匹配、反向 SDE 符号严格校验与 Probability Flow ODE

![Lecture 20 Slide 14：反向过程分数匹配的问题定义。反向去噪依赖未知的边缘分数函数 $\nabla_{x_t}\log q(x_t)$，无法直接以闭式监督神经网络 $s_\theta(x_t, t)$](/assets/images/lec20_s14.png)

![Lecture 20 Slide 15：去噪分数匹配与噪声预测重参数化。利用解析条件核 $q(x_t \mid x_0) = \mathcal{N}(\gamma_t x_0, \sigma_t^2 \mathbf{I})$ 将条件分数化简为 $-\epsilon/\sigma_t$，并设 $s_\theta(x_t, t) = -\epsilon_\theta(x_t, t)/\sigma_t$，最终转化为预测注入噪声 $\epsilon$ 的加权均方误差](/assets/images/lec20_s15.png)

#### 严格推导 Anderson 反向 SDE 与离散去噪更新（校验 Slide 13/14 vs Slide 17）

根据 Anderson (1982) 反向时间随机微分方程定理，对于一般前向 SDE $dx_t = f(x_t, t)\,dt + g(t)\,dW_t$，沿时间反向（即 $t$ 从 $T$ 递减至 $0$，微分步长 $dt = -\Delta t < 0$）的精确反向 SDE 为：

$$dx_t = \Big[ f(x_t, t) - g(t)^2 \nabla_{x_t}\log q_t(x_t) \Big] dt + g(t)\,d\bar{W}_t$$

代入 VP-SDE 的 $f(x_t, t) = -\frac{1}{2}\beta(t) x_t$ 与 $g(t) = \sqrt{\beta(t)}$：

$$dx_t = \left[ -\frac{1}{2}\beta(t) x_t - \beta(t)\nabla_{x_t}\log q_t(x_t) \right] dt + \sqrt{\beta(t)}\,d\bar{W}_t = -\left[ \frac{1}{2}\beta(t) x_t + \beta(t)\nabla_{x_t}\log q_t(x_t) \right] dt + \sqrt{\beta(t)}\,d\bar{W}_t$$

现在代入 Slide 15 的噪声预测参数化 $\nabla_{x_t}\log q_t(x_t) \approx s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$，括号内的加号变为减号，**精准还原 Slide 17 的生成方程**：

$$dx_t = -\left[ \frac{1}{2}\beta(t) x_t - \beta(t)\frac{\epsilon_\theta(x_t, t)}{\sigma_t} \right] dt + \sqrt{\beta(t)}\,d\bar{W}_t$$

为了验证每一步的物理方向是否完全正确，令离散反向步长 $\Delta t > 0$（即 $dt = -\Delta t$，$x_{t-\Delta t} = x_t + dx_t$），用 Euler-Maruyama 离散化（反向布朗增量 $d\bar{W}_t \sim \mathcal{N}(0, \Delta t\,\mathbf{I})$）：

$$x_{t - \Delta t} = x_t + \underbrace{\frac{1}{2}\beta(t) x_t\,\Delta t}_{\text{反向前向收缩：适度放大信号}} - \underbrace{\beta(t)\frac{\epsilon_\theta(x_t, t)}{\sigma_t}\,\Delta t}_{\text{沿预测噪声反方向去噪！}} + \underbrace{\sqrt{\beta(t)\Delta t}\,z}_{\text{随机朗之万探索项}},\qquad z \sim \mathcal{N}(0, \mathbf{I})$$

每一项符号都清晰无误：
- 第一项 $+\frac{1}{2}\beta(t) x_t \Delta t$ 精确抵消前向过程向原点 $0$ 的收缩；
- 第二项 $-\beta(t)\frac{\epsilon_\theta(x_t, t)}{\sigma_t}\Delta t$ 沿预测噪声 $\epsilon_\theta$ 的**负方向**迈出一小步（对应 Slide 17 的核心直觉）；
- 第三项注入微量噪声，避免轨迹陷入单一局部极值。

#### 确定性加速：Probability Flow ODE 与 DDIM

Song et al. (2021) 证明：存在一条**完全确定性的常微分方程（Probability Flow ODE）**，其在任意时刻 $t$ 诱导出的边缘概率密度 $q_t(x)$ 与上述随机反向 SDE **完全相同**：

$$dx_t = \left[ -\frac{1}{2}\beta(t) x_t - \frac{1}{2}\beta(t)\nabla_{x_t}\log q_t(x_t) \right] dt = -\frac{1}{2}\beta(t)\left[ x_t - \frac{\epsilon_\theta(x_t, t)}{\sigma_t} \right] dt$$

注意漂移项中的分数系数由 $1$ 变为 $\frac{1}{2}$，且彻底移除了随机项 $\sqrt{\beta(t)}\,d\bar{W}_t$。因为没有随机扩散误差，我们可以使用大步长确定性求解器（**DDIM**、**DPM-Solver++**、**Heun 二阶法**），将推理步数从 DDPM 的 $1000$ 步直接压缩至 **20–50 步**，实现 $20\times\text{–}50\times$ 推理加速！

---

## 五、生成模型系统的计算与显存瓶颈深度剖析

从 AI Infra 与系统工程视角看，选型或部署一个生成模型必须同时审计**训练吞吐**、**推理延迟（NFE）**、**显存峰值**与**算术强度（Arithmetic Intensity）**。

### 5.1 训练 vs 推理的并行度不对称性（扩散模型核心系统特征）

扩散模型存在极端的**训练/推理并行度不对称**：
- **训练阶段（高度并行）**：利用前向闭式核 $x_t = \gamma_t x_0 + \sigma_t \epsilon$，一个 Mini-batch 内每张图片独立采样各自的 $t_i \sim U(0, T)$，单次前向 + 反向即可并行监督所有时间步，GPU Tensor Core 利用率极高。
- **推理阶段（严格串行）**：反向去噪轨迹 $x_T \to x_{T-1} \to \dots \to x_0$ 存在强数据依赖（$x_{t-\Delta t}$ 必须等 $x_t$ 算完才能送入网络），因此**无法跨时间步 $t$ 并行**！总延迟严格线性正比于 **NFE（Number of Function Evaluations，神经网络前向评估次数）**。

此外，文本条件生成广泛采用 **Classifier-Free Guidance（CFG）**：
$$\tilde{\epsilon}_\theta(x_t, t, c) = \epsilon_\theta(x_t, t, \varnothing) + w \cdot \Big(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing)\Big)$$
每个去噪步都需要同时计算“有条件 $c$”与“无条件 $\varnothing$”两次前向传播——通常通过把 Batch Size 沿第 0 维翻倍（`2 * B`）拼成一次 batched forward，直接带来 **$2\times$ 的计算量与激活显存开销**。

### 5.2 主流生成模型系统指标横向对比

| 架构家族 | 推理 NFE（前向次数） | 单图生成延迟（典型） | 主要硬件/算力瓶颈 | 显存热点 | 代表系统 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GAN（DCGAN / StyleGAN）** | **$1$**（单步） | 毫秒级（$\sim 5\text{–}30\text{ ms}$） | 上采样卷积 / 映射网络矩阵乘 | 训练需同时驻留 $G$ 与 $D$ 权重及两份优化器状态 | StyleGAN3, CycleGAN |
| **VAE** | **$1$**（仅 Decoder） | 毫秒级（$\sim 5\text{–}20\text{ ms}$） | Decoder 转置卷积 / 残差块 | 极低（推理只需 Decoder） | SD-VAE, VQ-VAE |
| **像素空间扩散（Pixel Diffusion）** | $50\text{–}1000$ | 秒至分钟级 | U-Net 高分辨率层 $O((HW)^2)$ Self-Attention 与海量中间特征图访存（Memory-bound） | 高分辨率跳连（Skip Connections）激活显存爆炸 | DDPM, ADM |
| **潜在空间扩散（LDM / U-Net）** | $20\text{–}50$（DDIM/DPM） | 亚秒至数秒级 | $2\times$ CFG 批量前向 + Cross-Attention（图像 Token $\times$ 文本 Token）+ 末步 VAE Decode | VAE 解码器末层 $512^2$ 上采样峰值显存往往高于 U-Net 本身 | Stable Diffusion 1.5 / XL |
| **潜在扩散 Transformer（DiT）** | $15\text{–}50$（Flow Matching） | 亚秒至数秒级 | Patchify 后的大矩阵 GEMM 与长序列 Self-Attention（易用 FlashAttention & Tensor Parallel 加速） | 注意力分数矩阵（FlashAttention 将 $O(N^2)$ 降至 $O(N)$） | DiT, SD3, Flux, Sora |

<div class="callout" markdown="1">
**为什么 Latent Diffusion（Slide 18）是系统工程的决定性突破？**
对 $512 \times 512 \times 3$ 图像直接做全局 Self-Attention，序列长度 $N_{\text{pixel}} = 512 \times 512 = 262{,}144$，注意力矩阵元素数高达 $N_{\text{pixel}}^2 \approx 6.87 \times 10^{10}$（仅 FP16 显存就需 **$137.4\text{ GB}$**，单卡直接 OOM！）。
经 $f = 8$ 的 KL-VAE 压缩至 $64 \times 64 \times 4$ 潜空间后，空间序列长度降至 $N_{\text{latent}} = 64 \times 64 = 4{,}096$：
- 空间像素/Token 数量压缩：$8^2 = \mathbf{64\times}$；
- 全局 Self-Attention 的 FLOPs 与注意力矩阵显存压缩：$64^2 = \mathbf{4{,}096\times}$（FP16 注意力矩阵从 $137.4\text{ GB}$ 骤降至 **$33.6\text{ MB}$**！）。
配合 Patch Size $p=2$ 的 DiT，Token 进一步缩减至 $32 \times 32 = 1{,}024$，使其完全落入 GPU Tensor Core 的高算术强度甜蜜区。
</div>

---

## 六、深度推导与工程自测题

{% details 深度推导：证明 Denoising Score Matching 与 Marginal Score Matching 具有完全相同的梯度 %}
**问题**：Slide 14 的边缘分数匹配目标为
$$J_{\text{ESM}}(\theta) = \frac{1}{2}\mathbb{E}_{x_t \sim q(x_t)}\Big[\|s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t)\|^2\Big]$$
Slide 15 将其替换为去噪分数匹配目标
$$J_{\text{DSM}}(\theta) = \frac{1}{2}\mathbb{E}_{x_0 \sim q(x_0),\, x_t \sim q(x_t \mid x_0)}\Big[\|s_\theta(x_t, t) - \nabla_{x_t}\log q(x_t \mid x_0)\|^2\Big]$$
请严格证明：$J_{\text{ESM}}(\theta)$ 与 $J_{\text{DSM}}(\theta)$ 仅相差一个与参数 $\theta$ 无关的常数 $C$，因此二者对 $\theta$ 的梯度完全相同（Vincent, 2011）。

---

**完整证明**：

先展开 $J_{\text{ESM}}(\theta)$ 的平方项：
$$J_{\text{ESM}}(\theta) = \frac{1}{2}\mathbb{E}_{q(x_t)}\big[\|s_\theta(x_t, t)\|^2\big] - \mathbb{E}_{q(x_t)}\Big[s_\theta(x_t, t)^\top \nabla_{x_t}\log q(x_t)\Big] + C_1$$
其中 $C_1 = \frac{1}{2}\mathbb{E}_{q(x_t)}[\|\nabla_{x_t}\log q(x_t)\|^2]$ 与 $\theta$ 无关。

同样展开 $J_{\text{DSM}}(\theta)$：
$$J_{\text{DSM}}(\theta) = \frac{1}{2}\mathbb{E}_{q(x_0, x_t)}\big[\|s_\theta(x_t, t)\|^2\big] - \mathbb{E}_{q(x_0, x_t)}\Big[s_\theta(x_t, t)^\top \nabla_{x_t}\log q(x_t \mid x_0)\Big] + C_2$$
其中 $C_2 = \frac{1}{2}\mathbb{E}_{q(x_0, x_t)}[\|\nabla_{x_t}\log q(x_t \mid x_0)\|^2]$ 也与 $\theta$ 无关，且第一项 $\mathbb{E}_{q(x_0, x_t)}[\|s_\theta(x_t, t)\|^2] = \mathbb{E}_{q(x_t)}[\|s_\theta(x_t, t)\|^2]$ 显然相等。

因此只需证明两者的**交叉项**完全相等！对 $J_{\text{ESM}}$ 的交叉项利用恒等式 $\nabla_{x_t}\log q(x_t) = \frac{\nabla_{x_t} q(x_t)}{q(x_t)}$ 及边缘化公式 $q(x_t) = \int q(x_0) q(x_t \mid x_0)\,dx_0$：

$$\begin{aligned}
\mathbb{E}_{q(x_t)}\Big[s_\theta(x_t, t)^\top \nabla_{x_t}\log q(x_t)\Big]
&= \int q(x_t)\, s_\theta(x_t, t)^\top \frac{\nabla_{x_t} q(x_t)}{q(x_t)}\,dx_t \\
&= \int s_\theta(x_t, t)^\top \nabla_{x_t} \left( \int q(x_0)\,q(x_t \mid x_0)\,dx_0 \right) dx_t \\
&= \iint q(x_0)\, s_\theta(x_t, t)^\top \nabla_{x_t} q(x_t \mid x_0)\,dx_0\,dx_t \\
&= \iint q(x_0)\, q(x_t \mid x_0)\, s_\theta(x_t, t)^\top \frac{\nabla_{x_t} q(x_t \mid x_0)}{q(x_t \mid x_0)}\,dx_0\,dx_t \\
&= \iint q(x_0, x_t)\, s_\theta(x_t, t)^\top \nabla_{x_t}\log q(x_t \mid x_0)\,dx_0\,dx_t \\
&= \mathbb{E}_{q(x_0, x_t)}\Big[s_\theta(x_t, t)^\top \nabla_{x_t}\log q(x_t \mid x_0)\Big]
\end{aligned}$$

两交叉项严格相等！因此：
$$J_{\text{DSM}}(\theta) = J_{\text{ESM}}(\theta) + (C_2 - C_1) \implies \nabla_\theta J_{\text{DSM}}(\theta) \equiv \nabla_\theta J_{\text{ESM}}(\theta)$$
证毕。注意一个小批量工程推论：虽然两者**期望梯度相同**，但 $C_2$ 包含条件分数方差，在 $t \to 0$（$\sigma_t \to 0$）时 $-\epsilon/\sigma_t$ 的方差会趋于无穷大，这正是 Slide 16 引入时间步权重 $\lambda(t) = \sigma_t^2$ 乘以目标函数以稳定梯度的深层原因！
{% enddetails %}

{% details 工程自测题：GAN 训练中 D-step 与 G-step 的梯度控制陷阱与 Needle / PyTorch 参考写法 %}
**思考题**：在基于 Needle（或 PyTorch）实现 Lecture 20 Slide 9 的 GAN 迭代训练时：
1. 若在判别器更新（D-step）中忘记对 `fake = G(z)` 调用 `.detach()`，会发生什么？
2. 若在生成器更新（G-step）中为了“冻结判别器”，对 `D(G(z))` 的输出或中间特征调用了 `.detach()`，又会发生什么？
3. 在 G-step 执行 `loss_G.backward()` 后，判别器参数 `D.parameters()` 上的 `.grad` 字段会发生什么变化？如何避免产生隐蔽 Bug？

---

**参考解答与工程规范代码**：

1. **D-step 漏掉 `detach()` 的后果**：
   - 反向传播会一路穿透 `fake` 进入生成器 `G` 的全部计算图，白白消耗 `G` 的反向 FLOPs 并多占一份 `G` 的激活显存；
   - 虽然 `opt_D.step()` 不会立刻修改 `G` 的参数，但 `G` 的 `.grad` 缓冲会被污染（若后续忘记 `opt_G.zero_grad()`，将叠加错误的对抗梯度）；
   - 更致命的是，在静态图或显存复用的框架中，D-step 释放了 `G` 的前向计算图，若试图在同一批 `fake` 上直接做 G-step 会触发 `Trying to backward through the graph a second time` 运行时错误。
2. **G-step 误用 `detach()` 的后果**：
   - 生成器 `G` 需要通过判别器输入的梯度 $\frac{\partial \mathcal{L}_G}{\partial \text{fake}} = \left(\frac{\partial D}{\partial \text{fake}}\right)^\top \frac{\partial \mathcal{L}_G}{\partial D}$ 才能获得更新方向；一旦截断，`G` 的梯度全零，训练彻底失效！
3. **G-step 对 `D.parameters().grad` 的副作用**：
   - 默认情况下，`loss_G.backward()` 不仅计算 $\frac{\partial \mathcal{L}_G}{\partial \text{fake}}$，还会顺带计算并累加 $\frac{\partial \mathcal{L}_G}{\partial \theta_D}$ 到判别器参数的 `.grad` 中。
   - **最佳工程实践**：在每次 `opt_D.step()` 之前显式调用 `opt_D.zero_grad()`；若追求极致显存与算力优化，可在 G-step 期间临时关闭 `D` 参数的 `requires_grad = False`（注意：这**只会跳过权重梯度 $\nabla_{\theta_D}$ 的计算与存储**，依然会完整保留输入激活梯度 $\nabla_{\text{fake}}$ 的反向传播路径！）。

```python
# 标准零泄漏 GAN 单步训练范式（与 Lecture 21 Needle 实现无缝对应）
def gan_train_step(G, D, opt_G, opt_D, real_x, batch_size, z_dim):
    # ---------------------------------------------------------
    # 1. Discriminator Update: min_D -[log D(x) + log(1 - D(G(z)))]
    # ---------------------------------------------------------
    opt_D.zero_grad()
    z = sample_normal((batch_size, z_dim))
    fake_x = G(z).detach()                      # 关键：截断进入 G 的计算图！

    logits_real = D(real_x)
    logits_fake = D(fake_x)
    loss_D = bce_with_logits(logits_real, ones_like(logits_real)) + \
             bce_with_logits(logits_fake, zeros_like(logits_fake))
    loss_D.backward()
    opt_D.step()

    # ---------------------------------------------------------
    # 2. Generator Update: min_G -log D(G(z))  (喂入 label = 1)
    # ---------------------------------------------------------
    opt_G.zero_grad()
    z2 = sample_normal((batch_size, z_dim))
    fake_x2 = G(z2)                             # 不 detach：保留完整图供反传
    logits_fake2 = D(fake_x2)                   # 梯度穿透 D，但不调用 opt_D.step()
    loss_G = bce_with_logits(logits_fake2, ones_like(logits_fake2))
    loss_G.backward()
    opt_G.step()
    return loss_D, loss_G
```
{% enddetails %}

{% details 算力账本自测：从 Pixel Diffusion 到 Latent Diffusion + DDIM，推理总延迟与 Attention 成本压缩了多少倍？ %}
**场景**：生成一张 $512 \times 512 \times 3$ 的图像，对比两种系统方案（假设 U-Net / Transformer 中最高分辨率的全局 Self-Attention 层通道维数为 $C = 512$，忽略头数拆分对总 FLOPs 的影响）：
- **方案 A（像素空间 DDPM）**：直接在 $512 \times 512$（或 $2\times$ 下采样后的 $256 \times 256$ 特征层，此处按最底层 $128 \times 128$ vs 潜空间同比例 $16 \times 16$ 对比，以及直接原分辨率对比）运行，$T = 1000$ 步串行采样，无 CFG；
- **方案 B（潜在空间 LDM + DDIM + CFG）**：采用 $f = 8$ 的 KL-VAE 将空间尺寸压缩至 $64 \times 64$，使用 DDIM 求解器将步数降至 $T = 25$ 步，并启用 Classifier-Free Guidance（$2\times$ Batch 计算量），最后执行 1 次 VAE Decode。

请量化估算两者的：（1）单步全局 Self-Attention 矩阵乘 FLOPs 压缩比；（2）含 CFG 在内的端到端总去噪 NFE 压缩比；（3）两者乘积带来的注意力总算力降幅。

---

**分步核算**：

1. **单步 Self-Attention FLOPs 压缩比**：
   对于序列长度 $N = H \times W$、特征维数 $C$ 的全局 Self-Attention，$QK^\top$ 与 $\mathrm{Attn}\cdot V$ 两步核心矩阵乘的 FLOPs 均为 $2 N^2 C$，合计 $4 N^2 C$（忽略 $O(NC^2)$ 线性投影项）。
   - 当空间下采样倍率 $f = 8$ 时，任意对应层级的空间边长均缩小 $8\times$，序列长度缩小 $f^2 = 64\times$：
     $$N_{\text{LDM}} = \frac{N_{\text{pixel}}}{64}$$
   - 代入二次项 $4 N^2 C$，单步 Self-Attention FLOPs 与注意力矩阵显存的缩减倍数为：
     $$\frac{\text{FLOPs}_{\text{attn, pixel}}}{\text{FLOPs}_{\text{attn, LDM}}} = \left(\frac{N_{\text{pixel}}}{N_{\text{LDM}}}\right)^2 = 64^2 = \mathbf{4{,}096\times}$$
   - 而卷积层（$O(N C^2 K^2)$）与线性投影层（$O(N C^2)$）的 FLOPs 则随空间面积缩小 $\mathbf{64\times}$。

2. **去噪步数（有效 NFE）压缩比**：
   - 方案 A：$\text{NFE}_A = 1000$；
   - 方案 B：使用 DDIM 降至 $25$ 步，但 CFG 使每步批大小翻倍（等价计算量 $\text{NFE}_B = 25 \times 2 = 50$）；
   - 有效去噪 NFE 压缩比：
     $$\frac{\text{NFE}_A}{\text{NFE}_B} = \frac{1000}{50} = \mathbf{20\times}$$

3. **端到端总算力降幅（不计末步单次 VAE Decode）**：
   - **卷积 / 投影主导部分**：$64 \times 20 = \mathbf{1{,}280\times}$ 降幅；
   - **全局 Self-Attention 主导部分**：$4{,}096 \times 20 = \mathbf{81{,}920\times}$ 降幅！
   - **系统瓶颈转移**：在完成这 $3\text{–}4$ 个数量级的压缩后，末步仅执行 1 次的高分辨率 VAE Decoder（需要在 $512 \times 512$ 像素级做卷积上采样）反而可能占据单图推理总显存峰值，因此在生产级推理引擎（如 TensorRT / Diffusers / TVM，见 Lecture 23）中，通常需要对 VAE Decoder 实施 **Tiled Decoding（分块解码）** 或算子融合来避免显存尖峰。
{% enddetails %}
