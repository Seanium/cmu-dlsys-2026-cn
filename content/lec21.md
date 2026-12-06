本讲为 **Lecture 21：生成对抗网络现场代码实现（Generative Models Implementation）**（授课日期：Fall 2026 · 11/12，授课教师：Tianqi Chen，对应官方实验 Notebook：`L21_ipynb.ipynb`）。本讲演示如何在自研的 **Needle** 深度学习框架中，从零完整实现一个生成对抗网络（Generative Adversarial Network, GAN）的训练流程，涵盖二维高斯真实数据构造、生成器 $G$ 与判别器 $D$ 定义、非饱和生成器目标、基于 `detach()` 的梯度截断更新，以及将整个对抗训练步骤进一步封装为可复用的模块化 `GANLoss` 接口。

> **原始 Colab 实验链接**：[Open in Colab — `21_generative_adversarial_networks_implementation.ipynb`](https://colab.research.google.com/github/dlsyscourse/public_notebooks/blob/main/21_generative_adversarial_networks_implementation.ipynb)

---

## 准备代码库环境（Prepare the codebase）

在开始实现之前，需要从 GitHub 克隆一份 Needle 代码仓库。完成 **HW2** 之后的 Needle 仓库（包含自动微分引擎、`nn` 模块、`SoftmaxLoss` 与 `Adam` 优化器）即可直接用于运行本讲代码。

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714f24
%cd /content/drive/MyDrive/10714f24
# comment out the following line if you run it for the second time
# as you already have a local copy of code
# !git clone https://github.com/myrepo/needle lecture21
!ln -s /content/drive/MyDrive/10714f24/lecture21 /content/needle
```

随后运行以下命令，将 Needle 的 Python 源码路径加入 Colab 的环境变量与 `PYTHONPATH` 中：

```python
%set_env PYTHONPATH /content/needle/python:/env/python
import sys
sys.path.append("/content/needle/python")
```

---

## 生成对抗网络的核心组件（Components of a generative adversarial network）

一个生成对抗网络（GAN）包含两个核心组件：

- **生成器（Generator）$G$**：接收一个随机噪声向量 $z$，将其映射为生成（伪造）数据 $G(z)$。
- **判别器（Discriminator）$D$**：尝试区分输入样本来自真实数据集还是生成器伪造的数据分布。

```text
                       [GAN 整体前向架构示意图]

Random vector                     fake data                     Probability that input
                                                                comes from the real dataset
    ( z ) -----> [ Generator G ] -----> ( G(z) ) -----> [ Discriminator D ] -----> ( D(G(z)) )   Real or fake
  z ~ N(0, 1)

                                  real data
                                        ( x )    -----> [ Discriminator D ] -----> ( D(x) )      Real or fake
                                                          D(x) = 1 / (1 + e^{-h(x)})
```

首先导入 Needle、NumPy 以及绘图所需的 Matplotlib 库：

```python
import needle as ndl
import numpy as np
from needle import nn
from matplotlib import pyplot as plt
```

### 准备训练数据集（Prepare the training dataset）

为了直观演示分布拟合过程，我们构造一个二维高斯分布作为“真实”数据集：

$$
X \sim \mathcal{N}(\mu, \Sigma), \qquad \Sigma = A^T A
$$

```python
A = np.array([[1, 2], [-0.2, 0.5]])
mu = np.array([2, 1])
# total number of sample data to generated
num_sample = 3200
data = np.random.normal(0, 1, (num_sample, 2)) @ A + mu
```

绘制真实数据点云（蓝色散点，呈现以 $(2, 1)$ 为中心、沿主轴倾斜的二维椭圆高斯分布）：

```python
plt.scatter(data[:,0], data[:,1], color="blue", label="real data")
plt.legend()
```

我们的目标是训练一个生成器 $G$，使其生成的样本分布能够与上述真实高斯分布高度吻合。

### 生成器网络 $G$（Generator network $G$）

现在构建生成器网络 $G$。为了保持模型结构简洁且便于后续直接检验学习到的仿射变换参数，我们使用单层线性神经网络作为生成器：

```python
model_G = nn.Sequential(nn.Linear(2, 2))
```

定义采样辅助函数 `sample_G`，从标准正态分布 $\mathcal{N}(0, I_2)$ 采样 `num_samples` 个二维随机噪声向量，经过 `model_G` 变换后导出为 NumPy 数组：

```python
def sample_G(model_G, num_samples):
    Z = ndl.Tensor(np.random.normal(0, 1, (num_samples, 2)).astype("float32"))
    fake_X = model_G(Z)
    return fake_X.numpy()
```

在训练开始前，先采样 3200 个初始生成样本并与真实数据对比可视化：

```python
fake_data_init = sample_G(model_G, 3200)
```

```python
plt.scatter(data[:,0], data[:,1], color="blue", label="real data")
plt.scatter(fake_data_init[:,0], fake_data_init[:,1], color="red", label="G(z) at init")
plt.legend()
```

在初始化阶段，生成器 $G$ 的权重是随机初始化的，因此生成的红色点云（聚集在原点附近）显然与蓝色真实训练数据完全不匹配。我们的目标就是通过生成对抗训练，驱使 $G(z)$ 的分布逐步逼近真实数据分布。

### 判别器 $D$（Discriminator $D$）

接下来构建用于区分真实样本与伪造样本的判别器网络 $D$。这里我们采用一个三层全连接神经网络（`2 -> 20 -> 10 -> 2`），并使用 `SoftmaxLoss` 来衡量分类似然。由于这里只区分两个类别（真 / 假），二分类场景下的 Softmax 函数在数学上等价于 Sigmoid 预测函数：

$$
\frac{\exp(x)}{\exp(x) + \exp(y)} = \frac{1}{1 + \exp(y - x)}
$$

我们直接复用 `SoftmaxLoss`，因为它在前序作业（HW2）中已经实现并可直接调用；而在大多数生产级实现中，通常会改用专门的二分类交叉熵损失（`BCELoss`）。

```python
model_D = nn.Sequential(
    nn.Linear(2, 20),
    nn.ReLU(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 2)
)
loss_D = nn.SoftmaxLoss()
```

---

## 生成对抗训练（Generative adversarial training）

生成对抗训练过程交替迭代更新生成器 $G$ 与判别器 $D$，从而求解如下“极小极大（minimax）”博弈问题：

$$
\min_D \max_G \left\{ -\mathbb{E}_{x \sim \text{Data}} \log D(x) - \mathbb{E}_{z \sim \text{Noise}} \log\big(1 - D(G(z))\big) \right\}
$$

需要注意的是，在实际工程中，生成器 $G$ 的更新步骤通常会采用一个等价方向但梯度性质更好的替代目标函数（非饱和损失）：

$$
\min_G \left\{ -\mathbb{E}_{z \sim \text{Noise}} \log\big(D(G(z))\big) \right\}
$$

### 生成器更新（Generator update）

现在配置生成器 $G$ 的更新步骤。在这一步中，需要优化的目标函数为：

$$
\min_G \left\{ -\mathbb{E}_{z \sim \text{Noise}} \log\big(D(G(z))\big) \right\}
$$

首先为生成器 $G$ 的参数创建 `Adam` 优化器：

```python
opt_G = ndl.optim.Adam(model_G.parameters(), lr=0.01)
```

```text
                       [生成器 G 更新阶段数据流示意图]

Random vector                     fake data                                              label
    ( z ) -----> [ Generator G ] -----> ( G(z) ) -----> [ Oracle Discriminator ] -----> ( D(G(z)) )   y = 1
  z ~ N(0, 1)
```

为了优化上述损失函数，只需用生成器产生一批伪造数据 $G(z)$，送入判别器 $D$，并计算该批伪造数据被判定为“真实类别”的负对数似然。换言之，此处我们为生成样本传入标签 $y = 1$：

```python
def update_G(Z, model_G, model_D, loss_D, opt_G):
    fake_X = model_G(Z)
    fake_Y = model_D(fake_X)
    batch_size = Z.shape[0]
    ones = ndl.ones(batch_size, dtype="int32")
    loss = loss_D(fake_Y, ones)
    loss.backward()
    opt_G.step()
```

### 判别器更新（Discriminator update）

接下来配置判别器 $D$ 的更新步骤。判别器所要优化的目标函数为：

$$
\min_D \left\{ -\mathbb{E}_{x \sim \text{Data}} \log D(x) - \mathbb{E}_{z \sim \text{Noise}} \log\big(1 - D(G(z))\big) \right\}
$$

首先为判别器 $D$ 的参数创建 `Adam` 优化器：

```python
opt_D = ndl.optim.Adam(model_D.parameters(), lr=0.01)
```

```text
                       [判别器 D 更新阶段数据流示意图]

Random vector                     fake data (detached)                                   label
    ( z ) -----> [ Generator G ] --X--> ( G(z) ) -----> [ Discriminator D ] -----> ( D(G(z)) )   y = 0
  z ~ N(0, 1)                    detach()

                                  real data
                                        ( x )    -----> [ Discriminator D ] -----> ( D(x) )      y = 1
                                                          D(x) = 1 / (1 + e^{-h(x)})
```

判别器的损失本质上是一个标准的二分类交叉熵损失：将生成数据标记为 $y = 0$（伪造），将真实数据标记为 $y = 1$（真实）。**尤为关键的是，在更新判别器时我们不需要将梯度反向传播回生成器，因此必须调用 `detach()` 来截断梯度传播。**

```python
def update_D(X, Z, model_G, model_D, loss_D, opt_D):
    fake_X = model_G(Z).detach()
    fake_Y = model_D(fake_X)
    real_Y = model_D(X)
    assert X.shape[0] == Z.shape[0]
    batch_size = X.shape[0]
    ones = ndl.ones(batch_size, dtype="int32")
    zeros = ndl.zeros(batch_size, dtype="int32")
    loss = loss_D(real_Y, ones) + loss_D(fake_Y, zeros)
    loss.backward()
    opt_D.step()
```

---

## 完整训练循环与结果验证（Putting it together）

将上述组件组装在一起。总而言之，生成对抗训练循环每一步交替执行以下两个操作：

- **判别器更新步（`update_D`）**；
- **生成器更新步（`update_G`）**。

```python
def train_gan(data, batch_size, num_epochs):
    assert data.shape[0] % batch_size == 0
    for epoch in range(num_epochs):
        begin = (batch_size * epoch) % data.shape[0]
        X = data[begin: begin+batch_size, :]
        Z = np.random.normal(0, 1, (batch_size, 2))
        X = ndl.Tensor(X, dtype="float32")
        Z = ndl.Tensor(Z, dtype="float32")
        update_D(X, Z, model_G, model_D, loss_D, opt_D)
        update_G(Z, model_G, model_D, loss_D, opt_G)

train_gan(data, 32, 2000)
```

经过 2000 轮迭代后，对训练完成的生成器采样并绘制散点图。可以看到，训练后的生成分布 $G(z)$（粉色点云）已高度覆盖并贴合蓝色真实数据分布，而初始分布（红色点云）则远离目标区域：

```python
fake_data_trained = sample_G(model_G, 3200)

plt.scatter(data[:,0], data[:,1], color="blue", label="real data")
plt.scatter(fake_data_init[:,0], fake_data_init[:,1], color="red", label="G(z) at init")
plt.scatter(fake_data_trained[:,0], fake_data_trained[:,1], color="pink", label="G(z) trained")

plt.legend()
```

### 检验训练后的生成器参数（Inspect the trained generator）

我们可以将训练得到的生成器 $G$ 的权重与偏置同构造真实数据集时使用的参数进行对比。**这里有一个极其重要的要点：必须对比协方差矩阵 $\Sigma = A^T A$，而不是直接逐元素对比变换矩阵 $A$。**

```python
gA, gmu = model_G.parameters()
```

计算真实数据的协方差矩阵 $A^T A$：

```python
A.T @A
```

> **Notebook 实测输出**：
> ```text
> array([[1.04, 1.9 ],
>        [1.9 , 4.25]])
> ```

计算生成器学到的协方差矩阵 $g_A^T g_A$：

```python
gA = gA.numpy()
gA.T @ gA
```

> **Notebook 实测输出**：
> ```text
> array([[1.1205902, 1.9722831],
>        [1.9722831, 4.2658772]], dtype=float32)
> ```

对比变换矩阵本身（`A` 与 `gA`），可以发现二者的矩阵元素截然不同，但它们的格拉姆矩阵（协方差）$A^T A$ 与 $g_A^T g_A$ 几乎一致：

```python
A
```

> **Notebook 实测输出**：
> ```text
> array([[ 1. ,  2. ],
>        [-0.2,  0.5]])
> ```

```python
gA
```

> **Notebook 实测输出**：
> ```text
> array([[ 0.42501464, -0.06834932],
>        [-0.9695116 , -2.0642688 ]], dtype=float32)
> ```

同时对比学到的均值偏置 `gmu` 与真实均值 `mu`：

```python
gmu, mu
```

> **Notebook 实测输出**：
> ```text
> (needle.Tensor([[2.0423617 1.024206 ]]), array([2, 1]))
> ```

均值向量 `[2.042, 1.024]` 与真实均值 `[2, 1]`、以及协方差矩阵均高度吻合，验证了 Needle 中的对抗训练实现正确收敛。

---

## 将 GAN 训练封装为模块化“损失函数”（Modularizing GAN "Loss"）

我们可以采用与标准损失函数（Loss Function）类似的抽象方式，将判别器的内部对抗更新与生成器的对抗损失封装为一个独立的 `GANLoss` 模块。下面的代码块展示了这种模块化封装的一种实现方式：

```python
class GANLoss:
    def __init__(self, model_D, opt_D):
        self.model_D = model_D
        self.opt_D = opt_D
        self.loss_D = nn.SoftmaxLoss()

    def _update_D(self, real_X, fake_X):
        real_Y = self.model_D(real_X)
        fake_Y = self.model_D(fake_X.detach())
        batch_size = real_X.shape[0]
        ones = ndl.ones(batch_size, dtype="int32")
        zeros = ndl.zeros(batch_size, dtype="int32")
        loss = self.loss_D(real_Y, ones) + self.loss_D(fake_Y, zeros)
        loss.backward()
        self.opt_D.step()

    def forward(self, fake_X, real_X):
        self._update_D(real_X, fake_X)
        fake_Y = self.model_D(fake_X)
        batch_size = real_X.shape[0]
        ones = ndl.ones(batch_size, dtype="int32")
        loss = self.loss_D(fake_Y, ones)
        return loss

```

借助 `GANLoss` 封装后，主训练循环被大幅简化，结构上与普通监督学习训练循环（`fake_X = model_G(Z)` $\to$ `loss = gan_loss.forward(fake_X, X)` $\to$ `loss.backward()` $\to$ `opt_G.step()`）几乎完全一致：

```python
model_G = nn.Sequential(nn.Linear(2, 2))
opt_G = ndl.optim.Adam(model_G.parameters(), lr = 0.01)

model_D = nn.Sequential(
    nn.Linear(2, 20),
    nn.ReLU(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 2)
)
opt_D = ndl.optim.Adam(model_D.parameters(), lr=0.01)
gan_loss = GANLoss(model_D, opt_D)


def train_gan(data, batch_size, num_epochs):
    assert data.shape[0] % batch_size == 0
    for epoch in range(num_epochs):
        begin = (batch_size * epoch) % data.shape[0]
        X = data[begin: begin+batch_size, :]
        Z = np.random.normal(0, 1, (batch_size, 2))
        X = ndl.Tensor(X, dtype="float32")
        Z = ndl.Tensor(Z, dtype="float32")
        fake_X = model_G(Z)
        loss = gan_loss.forward(fake_X, X)
        loss.backward()
        opt_G.step()

train_gan(data, 32, 2000)
```

训练完成后再次采样并绘制散点对比图，验证模块化 `GANLoss` 封装能够取得与显式双步更新完全一致的拟合效果：

```python
fake_data_trained = sample_G(model_G, 3200)

plt.scatter(data[:,0], data[:,1], color="blue", label="real data")
plt.scatter(fake_data_init[:,0], fake_data_init[:,1], color="red", label="G(z) at init")
plt.scatter(fake_data_trained[:,0], fake_data_trained[:,1], color="pink", label="G(z) trained")

plt.legend()
```
