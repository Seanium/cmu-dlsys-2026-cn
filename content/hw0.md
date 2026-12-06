本页完整保留并翻译 CMU 10-714 / 10-414 Deep Learning Systems 的官方 **Homework 0（`hw0.ipynb`）** 作业说明、数学定义、测试提交工作流以及全部原始初始代码（`src/simple_ml.py` 与 `src/simple_ml_ext.cpp`）。HW0 旨在帮助你快速复习本课程所需的前置基础，分别用原生 Python（基于 NumPy）和 C/C++（借助 `pybind11` 接口）实现 Softmax 回归以及简单的两层神经网络，并熟悉 `pytest` 本地测试与 `mugrade` 自动评分流程。

---

## 作业概述与开发环境配置

本次作业的目标是让你快速回顾在修读本课程**之前**就应熟悉的核心概念与思想。作业要求你实现一个基础的 Softmax 回归（Softmax Regression）算法，以及一个简单的两层神经网络（Two-Layer Neural Network）。你将同时使用原生 Python（配合 `numpy` 库）以及原生 C/C++（针对 Softmax 回归）完成上述实现。此外，本次作业还将带你走完向课程自动评分系统提交代码的完整流程。在此过程中，我们会给出实现各个函数的相关指导，但具体编码细节由你自主决定。需要特别强调的是：**在 Python 版本中，你应当充分利用 NumPy 提供的线性代数向量化调用；试图编写显式循环通常会令代码比预期慢得多。**

<div class="callout" markdown="1">
**重要阅读提示：** 我们深知本次作业的文字说明较多（尤其是开头部分），而实际需要编写的代码量相对较少。尽管如此，**请务必仔细阅读本说明的全部内容**。这些文字阐述了本课程所有作业的组织架构与设计哲学，将对你顺利完成后续更具挑战性的作业产生决定性影响。
</div>

CMU 10-714 课程的所有作业开发都可以在 Google Colab 环境中完成。不过，与常规在 Colab Notebook 单元格中直接撰写大段代码的使用方式不同，你在本课程中编写的绝大多数代码都将保存在（自动挂载同步的）Google Drive 内的 `.py` 与 `.cpp` 源文件中；Notebook 本身主要用于运行 Shell 脚本，以执行单元测试、编译 C++ 扩展以及将结果提交至自动评分系统（当然，你也可以在开发过程中用单元格临时测试代码片段，但这并非强制要求）。

这种对 Colab Notebook 的“非常规”用法背后有着直接的工程考量：除了提供便捷的云端 Notebook 环境外，Colab 还能够快速分配“标准化的”云端 GPU 计算环境，使你在后续涉及 CUDA 编程的作业中，无需自行购置物理 GPU 或手动配置 CUDA 工具链即可开展开发。当然，**我们也完全欢迎你在自己喜欢的任意本地或云端环境中进行开发与提交**，只是课程团队无法为除 Colab 之外的其他环境提供官方技术支持。

开始之前，请在 Colab 中通过菜单栏的 **File → Save a copy in Drive** 复制一份 Notebook 副本，然后运行下方代码单元格。该脚本会将你的 Google Drive 目录挂载到 Colab 环境中，创建 `/10714/hw0` 目录，并将 HW0 公开仓库克隆至该路径下：

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714
%cd /content/drive/MyDrive/10714
!git clone https://github.com/dlsyscourse/hw0.git
%cd /content/drive/MyDrive/10714/hw0
```

接下来，运行下方单元格安装作业所需的依赖库：

```python
!pip3 install --upgrade --no-deps git+https://github.com/dlsyscourse/mugrade.git
!pip3 install pybind11
!pip3 install numdifftools
```

---

## 问题 1：基础 `add` 函数与测试/自动评分工作流

为了演示本课程作业的开发、测试与自动评分工作流，我们先从实现一个极其简单的 `add` 函数入手。运行完前述初始化命令后，你的 `10714/hw0` 目录结构如下所示：

```text
data/
    train-images-idx3-ubyte.gz
    train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz
    t10k-labels-idx1-ubyte.gz
src/
    simple_ml.py
    simple_ml_ext.cpp
tests/
    test_simple_ml.py
Makefile
```

各目录与文件的职责如下：
- `data/`：存放本次作业所需的数据集（MNIST 手写数字数据集的 gzip 压缩文件）；
- `src/`：存放你需要编写核心实现代码的源文件；
- `tests/`：存放用于本地评估实现正确性以及向自动评分系统提交结果的测试文件；
- `Makefile`：用于编译作业中 C++ 扩展模块的构建文件。

第 1 题要求你实现 `simple_ml.add()` 函数（这个平凡函数并不会在后续其他模块中被调用，仅用于帮助你熟悉作业结构）。打开 `src/simple_ml.py`，你会看到如下函数存根（stub）：

```python
def add(x, y):
    """ A trivial 'add' function you should implement to get used to the 
    autograder and submission system.  The solution to this problem is in
    the homework notebook.

    Args:
        x (Python number or numpy array)
        y (Python number or numpy array)

    Return:
        Sum of x + y
    """
    ### YOUR CODE HERE
    pass
    ### END YOUR CODE
```

每个源文件中的文档字符串（docstring）都严格定义了函数预期的输入/输出映射关系（**你必须养成逐字仔细阅读 docstring 的习惯——根据往届经验，提交出错的头号原因就是没有认真阅读接口规范**）。对于 `add()` 函数，实现方式非常直观，只需将 `pass` 替换为 `return x + y`：

```python
def add(x, y):
    """ A trivial 'add' function you should implement to get used to the 
    autograder and submission system.  The solution to this problem is in
    the homework notebook.

    Args:
        x (Python number or numpy array)
        y (Python number or numpy array)

    Return:
        Sum of x + y
    """
    ### YOUR CODE HERE
    return x + y
    ### END YOUR CODE
```

请先在你的 `src/simple_ml.py` 文件中完成上述修改。

### 运行本地单元测试

写完代码后，我们需要验证函数是否正确工作，然后再提交给自动评分系统。整个学期中，本课程统一使用 Python 标准的单元测试框架 `pytest`。在修改并保存 `src/simple_ml.py` 后，运行如下命令：

```python
!python3 -m pytest -k "add"
```

如果一切顺利，你会看到 1 个测试用例通过。为了解测试的具体执行逻辑，可以查看 `tests/test_simple_ml.py` 中的 `test_add()` 函数：

```python
def test_add():
    assert add(5,6) == 11
    assert add(3.2,1.0) == 4.2
    assert type(add(4., 4)) == float
    np.testing.assert_allclose(add(np.array([1,2]), np.array([3,4])),
                               np.array([4,6]))
```

这段代码会对你实现的函数执行一组断言（assertion）。如果实现正确，所有断言都将无报错通过；反之，如果实现有误（例如将 `x + y` 误写为 `x - y`），断言便会失败，`pytest` 会明确指出失败对应的测试用例与行号：

```python
# in this example cell, we replaced "x + y" with "x - y" in simple_ml.add()
!python3 -m pytest -k "add"
```

借助报错信息所指向的失败行号，你可以迅速定位并调试代码中的缺陷。**你应当熟练阅读并跟踪测试文件，这是理解函数行为规范的最佳途径之一。**

学会编写与运用单元测试是现代软件工程的核心能力。虽然在本课程中你不一定要自己从零编写测试才能通过评分，但你**必须**熟悉如何阅读官方提供的测试代码以准确把握预期行为；同时，我们**强烈鼓励**你自行补充额外的测试用例——尤其是在代码通过了本地测试、却在自动评分提交时失败的场景下。

最后补充一个实用技巧：如果你习惯用 `print` 语句进行调试，请注意 **`pytest` 默认会捕获并隐藏标准输出**。只需向 `pytest` 传入 `-s` 标志（即 `pytest -s ...`），即可关闭输出捕获，完整打印所有调试信息。

### 向自动评分系统（mugrade）提交

通过本地单元测试后，即可向自动评分系统提交你的解答。本课程使用授课教师自研的自动评分平台 `mugrade`。首先访问课程注册链接 `https://mugrade.org/courses/1?enroll=664EqzbhsV5p99rbBYf0`，并**使用你的 Andrew 邮箱通过 Google 账号登录**。

创建账号并进入 **Deep Learning Systems** 课程后，点击页面右上角的 **Show API Key** 并复制你的专属密钥。该密钥与你个人的作业提交直接绑定，任何人持有该密钥都可以以你的名义提交作业，因此**切勿向他人泄露该密钥**。拿到密钥后，运行以下命令提交 `add` 题目的结果：

```python
!python3 -m mugrade submit YOUR_GRADER_KEY_HERE hw0 -k "add"
```

要理解该命令的内部工作机制，可以查看 `tests/test_simple_ml.py` 中紧接在 `test_add` 下方的 `submit_add()` 函数：

```python
def submit_add():
    mugrade.submit(add(1,2))
    mugrade.submit(add(4.5, 3.2))
    mugrade.submit(type(add(3,2)))
    mugrade.submit(add(np.array([1.,2.]), np.array[5,6]))
```

可以看到，这段代码的形式与单元测试非常相似，区别在于它用 `mugrade.submit()` 替代了本地 `assert`。每次调用都会在指定输入上计算你的 `add` 函数输出，并将计算结果发送至 `mugrade` 服务器；服务器将你的输出与仅存储在服务器端的标准答案进行比对，并即时更新该题的得分。登录 `mugrade` 网页进入 “Homework 0” 即可查看最新分数（如页面已打开，刷新即可）。

<div class="callout" markdown="1">
**关于 `mugrade` 架构的重要说明：** 如果你接触过其他自动评分系统，可能会发现 `mugrade` 的工作方式与众不同。大多数自动评分平台要求你打包上传代码，再由评分服务器解包并在隐藏测试用例上运行；而 `mugrade` 则是在**你的本地环境（如你的 Colab 实例）**中直接运行 `submit_*` 函数，仅将**运行结果**上传至服务器进行校验。

这种设计背后有着深刻的系统工程原因：本课程要求你构建相当复杂的深度学习系统，代码需要运行在 GPU 等专用硬件上，并执行耗时较长的真实神经网络训练测试。如果在远端黑盒服务器上执行，不仅极难调试自动评分用例上的异常，还会在截止日期前遭遇严重的服务器队列拥堵。将计算保留在本地后，你可以直接单步跟踪代码在评分用例上的执行细节（彻底缓解论坛上最常见的“本地测试全过但交上去就挂”的困境）；同时服务器端只需做轻量级结果比对，即便在截止时间最后一刻也能提供毫秒级即时反馈。

这种架构的潜在缺点在于**存在作弊的可能性**（因为你完全控制了本地执行环境，理论上可以绕过要求——例如在后文要求用 C++ 实现 Softmax 回归时偷换为 Python 实现）。在此郑重声明：**请切勿以任何形式试图绕过自动评分机制**。除运行 `mugrade submit` 外，完成全部题目后你还必须将 `/src` 目录打包为 `.tar.gz` 文件上传至 `mugrade` 平台。助教团队不仅可随时复核你的源码能否复现提交结果，还会通过 MOSS 等标准代码查重工具进行检测。
</div>

---

## 问题 2：加载 MNIST 数据集

熟悉了测试与提交流程之后，现在请实现 `src/simple_ml.py` 中的下一个函数：`parse_mnist()`。以下是该函数的完整声明与规范：

```python
def parse_mnist(image_filename, label_filename):
    """ Read an images and labels file in MNIST format.  See this page:
    http://yann.lecun.com/exdb/mnist/ for a description of the file format.

    Args:
        image_filename (str): name of gzipped images file in MNIST format
        label_filename (str): name of gzipped labels file in MNIST format

    Returns:
        Tuple (X,y):
            X (numpy.ndarray[np.float32]): 2D numpy array containing the loaded 
                data.  The dimensionality of the data should be 
                (num_examples x input_dim) where 'input_dim' is the full 
                dimension of the data, e.g., since MNIST images are 28x28, it 
                will be 784.  Values should be of type np.float32, and the data 
                should be normalized to have a minimum value of 0.0 and a 
                maximum value of 1.0 (i.e., scale original values of 0 to 0.0 
                and 255 to 1.0).

            y (numpy.ndarray[dtype=np.uint8]): 1D numpy array containing the
                labels of the examples.  Values should be of type np.uint8 and
                for MNIST will contain the values 0-9.
    """
    ### BEGIN YOUR CODE
    pass
    ### END YOUR CODE
```

请先访问 Yann LeCun 的 [MNIST 官方页面](http://yann.lecun.com/exdb/mnist/) 或其 [Wayback Machine 镜像页面](https://web.archive.org/web/20220509025752/http://yann.lecun.com/exdb/mnist/)（页面底部）查阅 MNIST 二进制 IDX 文件格式说明，然后严格按照上述 docstring 的形状（shape）、数据类型（`np.float32` / `np.uint8`）和归一化要求（像素值从 `[0, 255]` 线性缩放至 `[0.0, 1.0]`）编写数据加载器。推荐使用 Python 标准库中的 `struct` 与 `gzip` 模块配合 `numpy` 完成解析。

实现完成后，运行本地单元测试：

```python
!python3 -m pytest -k "parse_mnist"
```

通过后提交至 `mugrade`：

```python
!python3 -m mugrade submit YOUR_GRADER_KEY_HERE hw0 -k "parse_mnist"
```

---

## 问题 3：Softmax 损失函数

请在 `src/simple_ml.py` 中实现 `softmax_loss()` 函数，即 Softmax 损失（又称交叉熵损失，Cross-Entropy Loss）。回顾机器学习基础（课程也将在 9 月 1 日的讲座中系统讲解）：对于取值范围为 $y \in \{1, \ldots, k\}$ 的多分类任务，给定一个 logits 向量 $z \in \mathbb{R}^k$ 和真实类别标签 $y \in \{1, \ldots, k\}$，单样本的 Softmax 损失定义为：

$$
\ell_{\mathrm{softmax}}(z, y) = \log \sum_{i=1}^k \exp(z_i) - z_y
$$

请注意 docstring 中的要求：`softmax_loss()` 接收一个**二维数组** `Z`（形状为 `(batch_size, num_classes)`，即一整批样本各自的 $k$ 维 logits）以及对应的一维真实标签数组 `y`（形状为 `(batch_size,)`），并返回整个批次上的**平均 Softmax 损失**。

实现时请**不要使用任何显式 Python 循环**，所有计算都应直接使用 NumPy 的原生向量化操作完成（作为参考预期：官方参考答案仅包含一行代码）。

> **关于数值稳定性的说明：** 在“生产级”的 Softmax 损失实现中，通常需要对 logits 进行平移缩放（即减去最大值）以防止指数运算出现数值溢出；但就本次 HW0 而言，即使不处理数值缩放，作业其余部分也能正常运行。

实现完成后运行单元测试：

```python
!python3 -m pytest -k "softmax_loss"
```

通过后提交至 `mugrade`：

```python
!python3 -m mugrade submit YOUR_GRADER_KEY_HERE hw0 -k "softmax_loss"
```

---

## 问题 4：Softmax 回归的随机梯度下降（SGD）

本题要求你实现（线性）Softmax 回归的随机梯度下降（Stochastic Gradient Descent, SGD）。正如 9 月 1 日讲座中讨论的，我们考虑一个将 $n$ 维输入映射为 $k$ 维 logits 的线性假设函数（hypothesis function）：

$$
h(x) = \Theta^T x
$$

其中 $x \in \mathbb{R}^n$ 为输入特征向量，$\Theta \in \mathbb{R}^{n \times k}$ 为模型参数矩阵。给定数据集 $\{(x^{(i)} \in \mathbb{R}^n, y^{(i)} \in \{1, \ldots, k\})\}_{i=1}^m$，Softmax 回归对应的优化问题写作：

$$
\operatorname*{minimize}_{\Theta} \; \frac{1}{m} \sum_{i=1}^m \ell_{\mathrm{softmax}}\!\left(\Theta^T x^{(i)}, y^{(i)}\right)
$$

回顾课堂推导，单样本线性 Softmax 目标函数关于参数 $\Theta$ 的梯度为：

$$
\nabla_\Theta \ell_{\mathrm{softmax}}(\Theta^T x, y) = x (z - e_y)^T
$$

其中，归一化后的 Softmax 概率向量 $z$ 定义为：

$$
z = \frac{\exp(\Theta^T x)}{\mathbf{1}^T \exp(\Theta^T x)} \equiv \operatorname{normalize}\!\left(\exp(\Theta^T x)\right)
$$

$e_y$ 表示第 $y$ 个单位基向量（one-hot 向量，即仅在第 $y$ 个位置为 $1$，其余位置均为 $0$）。

采用课堂上介绍的紧凑矩阵记号，令 $X \in \mathbb{R}^{m \times n}$ 表示包含 $m$ 个样本的设计矩阵（可以是整个数据集，也可以是一个小批量 minibatch），$y \in \{1, \ldots, k\}^m$ 为对应的标签向量，并重载 $\ell_{\mathrm{softmax}}$ 表示该批次上的平均 Softmax 损失，则参数梯度可简洁地写为：

$$
\nabla_\Theta \ell_{\mathrm{softmax}}(X \Theta, y) = \frac{1}{m} X^T (Z - I_y)
$$

其中：

$$
Z = \operatorname{normalize}(\exp(X \Theta)) \quad \text{（按行归一化）}
$$

表示每个样本经 Softmax 归一化后的概率矩阵（原讲义此处文字笔误称为 logits 矩阵，实际指按行归一化的概率矩阵），而 $I_y \in \mathbb{R}^{m \times k}$ 表示由各样本真实标签对应的 one-hot 基向量按行拼接而成的矩阵。

利用上述梯度公式，请在 `src/simple_ml.py` 中实现 `softmax_regression_epoch()` 函数：使用给定的学习率/步长 `lr` 与小批量大小 `batch`，按原始数据顺序（**不要打乱顺序**）遍历整个数据集执行**单轮（single epoch）SGD**。如 docstring 所述，函数必须**原地（in-place）修改** `theta` 数组。

完成后运行单元测试（排除 C++ 测试）：

```python
!python3 -m pytest -k "softmax_regression_epoch and not cpp"
```

通过后提交至 `mugrade`：

```python
!python3 -m mugrade submit YOUR_GRADER_KEY_HERE hw0 -k "softmax_regression_epoch and not cpp"
```

### 使用 Softmax 回归训练完整 MNIST 分类器

尽管并非必测项，但你现在已经可以利用刚刚写好的代码，通过 SGD 在完整 MNIST 数据集上训练一个线性分类器了。`src/simple_ml.py` 中已经预先为你提供了辅助函数 `train_softmax()`（无需修改，但建议阅读其实现）。

运行以下代码即可查看训练过程。作为性能与精度参考，官方实现在 Colab 上耗时约 **3 秒**，最终可达到 **7.97% 的测试错误率**：

```python
import sys
sys.path.append("src/")
from simple_ml import train_softmax, parse_mnist

X_tr, y_tr = parse_mnist("data/train-images-idx3-ubyte.gz", 
                         "data/train-labels-idx1-ubyte.gz")
X_te, y_te = parse_mnist("data/t10k-images-idx3-ubyte.gz",
                         "data/t10k-labels-idx1-ubyte.gz")

train_softmax(X_tr, y_tr, X_te, y_te, epochs=10, lr=0.2, batch=100)
```

---

## 问题 5：两层神经网络的 SGD

完成了线性分类器的 SGD 之后，下面我们来看一个简单的两层神经网络（无偏置项）。对于输入向量 $x \in \mathbb{R}^n$，网络输出的 $k$ 维 logits $z \in \mathbb{R}^k$ 定义为：

$$
z = W_2^T \mathrm{ReLU}(W_1^T x)
$$

其中 $W_1 \in \mathbb{R}^{n \times d}$ 和 $W_2 \in \mathbb{R}^{d \times k}$ 分别是第一层和第二层的权重矩阵（隐藏层维度为 $d$）。同样采用 Softmax / 交叉熵损失，优化目标为：

$$
\operatorname*{minimize}_{W_1, W_2} \;\; \frac{1}{m} \sum_{i=1}^m \ell_{\mathrm{softmax}}\!\left(W_2^T \mathrm{ReLU}(W_1^T x^{(i)}), y^{(i)}\right)
$$

或者使用批矩阵形式（输入矩阵 $X \in \mathbb{R}^{m \times n}$），写作：

$$
\operatorname*{minimize}_{W_1, W_2} \;\; \ell_{\mathrm{softmax}}\!\left(\mathrm{ReLU}(X W_1) W_2, y\right)
$$

应用链式法则（课程将在 9 月 8 日的讲座中进一步讲解），我们可以推导出该网络的反向传播（Backpropagation）方程。为了便于直接编码实现，下面给出最终的矩阵形式。定义中间量：

$$
\begin{aligned}
Z_1 \in \mathbb{R}^{m \times d} &= \mathrm{ReLU}(X W_1) \\
G_2 \in \mathbb{R}^{m \times k} &= \operatorname{normalize}(\exp(Z_1 W_2)) - I_y \\
G_1 \in \mathbb{R}^{m \times d} &= \mathbf{1}\{Z_1 > 0\} \circ (G_2 W_2^T)
\end{aligned}
$$

其中 $\mathbf{1}\{Z_1 > 0\}$ 是一个二值指示矩阵（$Z_1$ 中严格大于 $0$ 的元素对应位置取 $1$，其余取 $0$），$\circ$ 表示逐元素乘法（Hadamard 积）。由此，目标函数关于两层权重的梯度分别为：

$$
\begin{aligned}
\nabla_{W_1} \ell_{\mathrm{softmax}}(\mathrm{ReLU}(X W_1) W_2, y) &= \frac{1}{m} X^T G_1 \\
\nabla_{W_2} \ell_{\mathrm{softmax}}(\mathrm{ReLU}(X W_1) W_2, y) &= \frac{1}{m} Z_1^T G_2
\end{aligned}
$$

<div class="callout" markdown="1">
**背景提示：** 如果在 9 月 8 日讲座之前这些精确的矩阵方程看起来略显晦涩，无需过度担心。它们本质上就是两层 ReLU 神经网络的标准反向传播公式：$Z_1$ 对应前向传播（forward pass），$G_2$ 与 $G_1$ 对应反向传播（backward pass），具体形式会因个人习惯的符号体系、损失函数写法及矩阵排布方式略有差异。只要你此前接触过神经网络、对这些概念有似曾相识之感，且听完 9 月 8 日课程后能融会贯通，背景就已经完全足够（毕竟，深度学习系统的核心价值之一，正是为了让我们不必再手动推导这些梯度）。但如果上述全部概念对你而言都**完全陌生**，那么在选修本课程之前先修读一门机器学习与神经网络基础课可能更为合适，或者你需要做好投入大量时间补课的心理准备。
</div>

利用上述梯度公式，请在 `src/simple_ml.py` 中实现 `nn_epoch()` 函数。与上一题相同，请按数据原顺序遍历各 minibatch，并**原地修改** `W1` 和 `W2` 数组。务必直接采用上述矩阵表达式编写向量化代码——这不仅远比显式循环高效，所需代码量也少得多。

完成后运行本地单元测试：

```python
!python3 -m pytest -k "nn_epoch"
```

通过后提交至 `mugrade`：

```python
!python3 -m mugrade submit YOUR_GRADER_KEY_HERE hw0 -k "nn_epoch"
```

### 训练完整的两层神经网络

与前面类似，尽管并非自动评分强制要求，但使用刚刚写好的 `nn_epoch()` 在 MNIST 上完整训练一个两层神经网络会非常有成就感。`src/simple_ml.py` 中提供了 `train_nn()` 函数用于执行多轮 SGD 训练。以下代码将训练一个具有 400 个隐藏单元的两层网络：

```python
import sys

# Reload the simple_ml module which has been cached from the earlier experiment
import importlib
import simple_ml
importlib.reload(simple_ml)

sys.path.append("src/")
from simple_ml import train_nn, parse_mnist

X_tr, y_tr = parse_mnist("data/train-images-idx3-ubyte.gz", 
                         "data/train-labels-idx1-ubyte.gz")
X_te, y_te = parse_mnist("data/t10k-images-idx3-ubyte.gz",
                         "data/t10k-labels-idx1-ubyte.gz")
train_nn(X_tr, y_tr, X_te, y_te, hidden_dim=400, epochs=20, lr=0.2)
```

官方参考实现在 Colab 上大约运行 **30 秒**，在 MNIST 测试集上可取得 **1.89% 的错误率**——不到 20 行核心代码便能做到如此效果，相当可观！

---

## 问题 6：基于 C++ 与 `pybind11` 的 Softmax 回归

本次作业的最后一题要求你用 **C++** 重新实现问题 4 中的线性 Softmax 回归单轮 SGD 函数。（严格来说，核心算法代码更接近原始 C 风格，但我们借助 C++ 特性以及 [pybind11](https://pybind11.readthedocs.io) 库来构建与 Python 之间的接口；后续作业中你也会继续使用 `pybind11` 桥接 C++ 与 Python。尽管存在其他绑定方案，但 `pybind11` 作为一个纯头文件库 header-only library，允许你仅用单个 C++ 源文件便完成整个 Python/C++ 接口封装，非常简洁优雅。）

本题需要编辑的文件是 `src/simple_ml_ext.cpp`。你要实现的具体函数签名如下：

```cpp
void softmax_regression_epoch_cpp(const float *X, const unsigned char *y, 
								  float *theta, size_t m, size_t n, size_t k, 
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a 
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     * 
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row 
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     * 
     * Returns:
     *     (None)
     */

    /// YOUR CODE HERE
    
    /// END YOUR CODE
}
```

让我们仔细拆解该函数的参数含义。它与 Python 版本的接口基本一一对应，但由于我们直接操作底层原始指针（raw pointer）而非高层“矩阵”对象，因此需要额外传入维度尺寸参数：
- `X`、`y`、`theta` 分别是指向此前 NumPy 数组底层数据缓冲区的原始指针；
- 对于二维数组，数据采用 **C 风格行优先（row-major）** 布局存储：矩阵 $X$ 的第 0 行连续存放在最前面，紧接着是第 1 行，依此类推（这与 Fortran 的列优先 column-major 顺序相反，后者先连续存放第 0 列、再存放第 1 列）；
- 此外，我们假设内存中**没有填充字节（no padding）**，即下一行紧接在上一行最后一个元素之后，不会为对齐特定内存边界而插入额外空隙（对齐问题将在后续课程专门讨论，本题暂不涉及）；
- 由于传入的仅仅是裸指针，为了获知底层矩阵的形状，必须显式传入 `m`（样本数）、`n`（输入特征维度）与 `k`（类别数）。

下面以元素索引为例说明如何访问行优先存储的二维数组。因为 `X` 表示一个 $m \times n$ 的行优先矩阵，要访问 $X$ 的第 $i$ 行第 $j$ 列元素 $(i, j)$，索引表达式为：

```cpp
X[i*n + j]
```

原因在于 `X` 共有 $n$ 列且同行元素连续存放，因此 `X[i*n]` 指向第 $i$ 行的起始元素，再向后偏移 $j$ 个位置即为第 $j$ 列元素。同样的规则适用于 `theta` 矩阵，但请务必注意 `theta` 的维度是 $n \times k$，因此访问其 $(i, j)$ 元素的索引表达式为：

```cpp
theta[i*k + j]
```

与 Python 不同，在 C++ 中直接读写裸内存必须格外谨慎，你需要熟练掌握这种一维线性索引计算（当然也可以自行封装辅助数据结构使访问更直观，但本题建议直接使用原始索引）。

源文件中另一段关键代码是负责暴露 Python 接口的 `pybind11` 绑定逻辑：

```cpp
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp", 
    	[](py::array_t<float, py::array::c_style> X, 
           py::array_t<unsigned char, py::array::c_style> y, 
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"), 
    py::arg("lr"), py::arg("batch"));
}
```

这段绑定代码已经预先写好，**你不需要做任何修改**。供好奇的同学参考：它通过 `pybind11` 的 NumPy 缓冲协议接口提取输入数组的原始指针与形状信息（同时强制 C-contiguous 行优先格式），然后直接转发调用你实现的 `softmax_regression_epoch_cpp` 函数。

基于上述说明，请实现 `softmax_regression_epoch_cpp`，使其完成与 Python 版本完全一致的参数更新。由于直接操作原始指针，你需要自行编写矩阵乘法运算，而不能调用 NumPy（**注意：本次作业请勿引入 Eigen 等外部矩阵库，请自己手写矩阵乘法……其实逻辑相当简洁**）。编写完成后，通过以下命令编译扩展并运行单元测试：

```python
!make
!python3 -m pytest -k "softmax_regression_epoch_cpp"
```

注意与纯 Python 题目不同，每次修改 C++ 源码后都需要先运行 `make` 编译生成共享库模块，再运行测试。凡涉及 C++ 开发的作业，我们都会提供完整的 `Makefile` 来自动处理编译选项与头文件路径。通过本地测试后，提交至 `mugrade`：

```python
!python3 -m mugrade submit YOUR_GRADER_KEY_HERE hw0 -k "softmax_regression_epoch_cpp"
```

### 用 C++ 版本训练完整的 Softmax 回归分类器

最后，让我们用这个“直接访问底层内存”的 C++ 版本在完整 MNIST 数据集上训练一次 Softmax 回归。既然此前的 Python 版本耗时约 3 秒，这个 C++ 版本理应快如闪电吧？运行下方代码一探究竟：

```python
import sys
sys.path.append("src/")

# Reload the simple_ml module to include the newly-compiled C++ extension
import importlib
import simple_ml
importlib.reload(simple_ml)

from simple_ml import train_softmax, parse_mnist

X_tr, y_tr = parse_mnist("data/train-images-idx3-ubyte.gz", 
                         "data/train-labels-idx1-ubyte.gz")
X_te, y_te = parse_mnist("data/t10k-images-idx3-ubyte.gz",
                         "data/t10k-labels-idx1-ubyte.gz")

train_softmax(X_tr, y_tr, X_te, y_te, epochs=10, lr = 0.2, batch=100, cpp=True)
```

意料之中的是，训练损失与错误率数值与 Python 版本完全吻合；但出人意料的是——**这段 C++ 代码竟然比 Python 版本慢了大约 5 倍！** 这究竟是怎么回事？

真相在于：你在 C++ 中“手写”的朴素三重循环矩阵乘法实际上非常低效。虽然 Python 语言本身是慢速解释型语言，但 NumPy 的底层矩阵乘法调用的是高度优化的 C（甚至更常见的是 Fortran！）线性代数库（BLAS），它们深度利用了处理器的 SIMD 向量化指令、多级缓存层次结构（cache hierarchy）以及其他决定数值计算性能的底层硬件特性。本课程后续讲座将深入剖析这些硬件加速原理，届时你甚至会亲手打造一个真正高效的矩阵运算库（至少在特定场景下能做到极高性能——老实说，要在通用场景全面击败 NumPy 绝非易事）。

至此，只要你的 C++ 代码准确复现了 Python 版本的行为并通过全部测试，你就圆满完成了 HW0，可以准备好开启下一阶段——**自动微分（Automatic Differentiation）**的深度探索了！

---

## 官方初始代码（Starter Code）

下方完整保留 HW0 仓库中的两个核心源文件，供对照接口规范与复核实现细节。

### 文件：`src/simple_ml.py`

```python
import struct
import numpy as np
import gzip
try:
    from simple_ml_ext import *
except:
    pass


def add(x, y):
    """ A trivial 'add' function you should implement to get used to the
    autograder and submission system.  The solution to this problem is in the
    the homework notebook.

    Args:
        x (Python number or numpy array)
        y (Python number or numpy array)

    Return:
        Sum of x + y
    """
    ### BEGIN YOUR CODE
    pass
    ### END YOUR CODE


def parse_mnist(image_filename, label_filename):
    """ Read an images and labels file in MNIST format.  See this page:
    http://yann.lecun.com/exdb/mnist/ for a description of the file format.

    Args:
        image_filename (str): name of gzipped images file in MNIST format
        label_filename (str): name of gzipped labels file in MNIST format

    Returns:
        Tuple (X,y):
            X (numpy.ndarray[np.float32]): 2D numpy array containing the loaded 
                data.  The dimensionality of the data should be 
                (num_examples x input_dim) where 'input_dim' is the full 
                dimension of the data, e.g., since MNIST images are 28x28, it 
                will be 784.  Values should be of type np.float32, and the data 
                should be normalized to have a minimum value of 0.0 and a 
                maximum value of 1.0 (i.e., scale original values of 0 to 0.0 
                and 255 to 1.0).

            y (numpy.ndarray[dtype=np.uint8]): 1D numpy array containing the
                labels of the examples.  Values should be of type np.uint8 and
                for MNIST will contain the values 0-9.
    """
    ### BEGIN YOUR CODE
    pass
    ### END YOUR CODE


def softmax_loss(Z, y):
    """ Return softmax loss.  Note that for the purposes of this assignment,
    you don't need to worry about "nicely" scaling the numerical properties
    of the log-sum-exp computation, but can just compute this directly.

    Args:
        Z (np.ndarray[np.float32]): 2D numpy array of shape
            (batch_size, num_classes), containing the logit predictions for
            each class.
        y (np.ndarray[np.uint8]): 1D numpy array of shape (batch_size, )
            containing the true label of each example.

    Returns:
        Average softmax loss over the sample.
    """
    ### BEGIN YOUR CODE
    pass
    ### END YOUR CODE


def softmax_regression_epoch(X, y, theta, lr = 0.1, batch=100):
    """ Run a single epoch of SGD for softmax regression on the data, using
    the step size lr and specified batch size.  This function should modify the
    theta matrix in place, and you should iterate through batches in X _without_
    randomizing the order.

    Args:
        X (np.ndarray[np.float32]): 2D input array of size
            (num_examples x input_dim).
        y (np.ndarray[np.uint8]): 1D class label array of size (num_examples,)
        theta (np.ndarrray[np.float32]): 2D array of softmax regression
            parameters, of shape (input_dim, num_classes)
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD minibatch

    Returns:
        None
    """
    ### BEGIN YOUR CODE
    pass
    ### END YOUR CODE


def nn_epoch(X, y, W1, W2, lr = 0.1, batch=100):
    """ Run a single epoch of SGD for a two-layer neural network defined by the
    weights W1 and W2 (with no bias terms):
        logits = ReLU(X * W1) * W2
    The function should use the step size lr, and the specified batch size (and
    again, without randomizing the order of X).  It should modify the
    W1 and W2 matrices in place.

    Args:
        X (np.ndarray[np.float32]): 2D input array of size
            (num_examples x input_dim).
        y (np.ndarray[np.uint8]): 1D class label array of size (num_examples,)
        W1 (np.ndarray[np.float32]): 2D array of first layer weights, of shape
            (input_dim, hidden_dim)
        W2 (np.ndarray[np.float32]): 2D array of second layer weights, of shape
            (hidden_dim, num_classes)
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD minibatch

    Returns:
        None
    """
    ### BEGIN YOUR CODE
    pass
    ### END YOUR CODE



### CODE BELOW IS FOR ILLUSTRATION, YOU DO NOT NEED TO EDIT

def loss_err(h,y):
    """ Helper funciton to compute both loss and error"""
    return softmax_loss(h,y), np.mean(h.argmax(axis=1) != y)


def train_softmax(X_tr, y_tr, X_te, y_te, epochs=10, lr=0.5, batch=100,
                  cpp=False):
    """ Example function to fully train a softmax regression classifier """
    theta = np.zeros((X_tr.shape[1], y_tr.max()+1), dtype=np.float32)
    print("| Epoch | Train Loss | Train Err | Test Loss | Test Err |")
    for epoch in range(epochs):
        if not cpp:
            softmax_regression_epoch(X_tr, y_tr, theta, lr=lr, batch=batch)
        else:
            softmax_regression_epoch_cpp(X_tr, y_tr, theta, lr=lr, batch=batch)
        train_loss, train_err = loss_err(X_tr @ theta, y_tr)
        test_loss, test_err = loss_err(X_te @ theta, y_te)
        print("|  {:>4} |    {:.5f} |   {:.5f} |   {:.5f} |  {:.5f} |"\
              .format(epoch, train_loss, train_err, test_loss, test_err))


def train_nn(X_tr, y_tr, X_te, y_te, hidden_dim = 500,
             epochs=10, lr=0.5, batch=100):
    """ Example function to train two layer neural network """
    n, k = X_tr.shape[1], y_tr.max() + 1
    np.random.seed(0)
    W1 = np.random.randn(n, hidden_dim).astype(np.float32) / np.sqrt(hidden_dim)
    W2 = np.random.randn(hidden_dim, k).astype(np.float32) / np.sqrt(k)

    print("| Epoch | Train Loss | Train Err | Test Loss | Test Err |")
    for epoch in range(epochs):
        nn_epoch(X_tr, y_tr, W1, W2, lr=lr, batch=batch)
        train_loss, train_err = loss_err(np.maximum(X_tr@W1,0)@W2, y_tr)
        test_loss, test_err = loss_err(np.maximum(X_te@W1,0)@W2, y_te)
        print("|  {:>4} |    {:.5f} |   {:.5f} |   {:.5f} |  {:.5f} |"\
              .format(epoch, train_loss, train_err, test_loss, test_err))



if __name__ == "__main__":
    X_tr, y_tr = parse_mnist("data/train-images-idx3-ubyte.gz",
                             "data/train-labels-idx1-ubyte.gz")
    X_te, y_te = parse_mnist("data/t10k-images-idx3-ubyte.gz",
                             "data/t10k-labels-idx1-ubyte.gz")

    print("Training softmax regression")
    train_softmax(X_tr, y_tr, X_te, y_te, epochs=10, lr = 0.1)

    print("\nTraining two layer neural network w/ 100 hidden units")
    train_nn(X_tr, y_tr, X_te, y_te, hidden_dim=100, epochs=20, lr = 0.2)
```

### 文件：`src/simple_ml_ext.cpp`

```cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <iostream>

namespace py = pybind11;


void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
								  float *theta, size_t m, size_t n, size_t k,
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a 
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     * 
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row 
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     * 
     * Returns:
     *     (None)
     */

    /// BEGIN YOUR CODE

    /// END YOUR CODE
}


/**
 * This is the pybind11 code that wraps the function above.  It's only role is
 * wrap the function above in a Python module, and you do not need to make any
 * edits to the code
 */
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp",
    	[](py::array_t<float, py::array::c_style> X,
           py::array_t<unsigned char, py::array::c_style> y,
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"),
    py::arg("lr"), py::arg("batch"));
}
```
