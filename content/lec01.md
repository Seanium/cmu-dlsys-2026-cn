本讲为卡内基梅隆大学（CMU）10-414 / 10-714 **Deep Learning Systems: Algorithms and Implementation**（深度学习系统：算法与实现）第一讲，由 Tianqi Chen（陈天奇）与 Tim Dettmers 联合开设（本讲由 Tim Dettmers 主讲），主题为课程导论与教学安排（Introduction and Logistics）。

## 课程导言与教学大纲（Slides 01–04）

### Slide 01 · 课程标题与授课团队

![Slide 01：10-414/714 深度学习系统课程封面与授课教师信息](/assets/slides/lec01/slide-01.jpg)

- **课程编号与名称**：10-414 / 714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Introduction and Logistics（导论与课程安排）
- **授课教师**：Tianqi Chen（陈天奇）与 Tim Dettmers
- **开课机构**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 本讲大纲（Outline）

![Slide 02：第一讲课程大纲概览](/assets/slides/lec01/slide-02.jpg)

本讲分为以下两个核心部分：

1. **为什么学习深度学习系统？**（Why study deep learning systems?）
2. **课程信息与教学安排**（Course info and logistics）

---

### Slide 03 · 大纲定位：为什么学习深度学习系统？

![Slide 03：大纲高亮第一部分——为什么学习深度学习系统](/assets/slides/lec01/slide-03.jpg)

本页高亮第一项议题（第二项置灰），正式进入第一部分：**为什么学习深度学习系统？**（Why study deep learning systems?）。

---

### Slide 04 · 课程核心宗旨（Aim of this course）

![Slide 04：课程核心宗旨与 Needle 框架实践目标](/assets/slides/lec01/slide-04.jpg)

- 本课程旨在系统介绍现代深度学习系统的底层运作机理。
- 你将学习现代深度学习系统的基础核心概念，包括**自动微分**（automatic differentiation）、**神经网络架构**（neural network architectures）、**优化算法**（optimization），以及在 **GPU 等硬件系统上的高效算子执行**（efficient operations on systems like GPUs）。
- 为夯实理解，你将在贯穿全学期的编程作业中**从零开始**（from scratch）构建名为 `needle` 的深度学习库——其整体设计与 PyTorch 大致相似——并在自己实现的库上编写多种常见神经网络架构。

---

## 为什么学习深度学习系统？（Slides 05–17）

### Slide 05 · 深度学习里程碑（一）：AlexNet、AlphaGo 与 StyleGAN

![Slide 05：深度学习早期三大里程碑——AlexNet、AlphaGo 与 StyleGAN](/assets/slides/lec01/slide-05.jpg)

本页以三项代表性成果回顾深度学习在 2012–2018 年间的关键突破：

- **AlexNet**（Krizhevsky et al., 2012）：幻灯片左侧摘录了原论文中 8 张 ImageNet 测试样本（`mite`、`container ship`、`motor scooter`、`leopard`、`grille`、`mushroom`、`cherry`、`Madagascar cat`）及其 Top-5 预测概率条形图（粉色条表示真实标签，蓝色条表示模型预测的其他类别，例如对 `grille` 样本 Top-1 为 `convertible`、真实类别 `grille` 排第 2；对 `cherry` 样本因画面中同时出现斑点狗，Top-1 预测为 `dalmatian`）。该工作以深度卷积网络结合 GPU 训练在图像识别上取得压倒性优势。
- **AlphaGo**（Silver et al., 2016）：幻灯片中部引用 2016 年 3 月 12 日 BBC 科技板块新闻截图（标题为 *"Artificial intelligence: Google's AlphaGo beats Go master Lee Se-dol"*），展示对局直播画面中的 19×19 棋盘、倒计时（`ALPHAGO 00:08:32` 对比 `LEE SEDOL 00:00:27`）、Google DeepMind AlphaGo 标识以及李世石对弈特写。
- **StyleGAN**（Karras et al., 2018）：幻灯片右侧展示由生成器合成的多尺度高分辨率人脸拼图，涵盖不同年龄、族裔、光照与表情，呈现出高度逼真的视觉生成质量。

---

### Slide 06 · 深度学习里程碑（二）：ChatGPT、AlphaFold 2 与 Stable Diffusion

![Slide 06：近期三大里程碑——ChatGPT、AlphaFold 2 与 Stable Diffusion](/assets/slides/lec01/slide-06.jpg)

本页展示 2021–2022 年间深度学习在通用语言交互、科学计算与文生图领域的里程碑：

- **ChatGPT**（OpenAI et al., 2022）：幻灯片左侧为对话界面截图。用户提问：*"Write a summary of the 'Deep Learning Systems: Algorithms and Implementation' course at CMU."*（“为 CMU 的《深度学习系统：算法与实现》课程写一份摘要。”）ChatGPT 首先说明截至 2021 年 9 月知识库中并无该门课程的特定细节，但随即基于课程标题与同类课程体系，结构化地生成了包含课程概览（Course Overview）、4 项学习目标（Course Objectives）及课程主题（Course Topics，以 *1. Introduction to Deep Learning Systems* 开篇）的推演摘要。
- **AlphaFold 2**（Jumper et al., 2021）：幻灯片中部上方为蛋白质结构预测竞赛（CASP7 2006 至 CASP14 2020）的**自由建模中位精度**柱状图（*Median Free-Modelling Accuracy*，纵轴为 0–100 的 GDT 分数）：CASP7–CASP12 长期徘徊在 30–40 GDT，CASP13（2018）初代 **AlphaFold**（紫色柱）跃升至约 58 GDT，CASP14（2020）**AlphaFold 2**（蓝色柱）突破至接近 87 GDT。下方给出两组三维结构叠合对比——`T1037 / 6vr4`（90.7 GDT，RNA polymerase domain）与 `T1049 / 6y4f`（93.3 GDT，adhesin tip），实验测定结构（绿色）与计算预测结构（蓝色）高度吻合。
- **Stable Diffusion**（Rombach et al., 2022）：幻灯片右侧展示扩散模型根据以下文本提示词生成的布面油画风格图像（一只穿蓝色西装、系领结的狗坐在讲台后，面前放着笔记本和笔）：
  > *"A dog dressed as a university professor nervously preparing his first lecture of the semester, 10 minutes before the start of class. Oil painting on canvas."*
  >
  > （“一只装扮成大学教授的狗，在开课前 10 分钟紧张地准备新学期的第一堂课。布面油画。”）

---

### Slide 07 · 社区驱动的基础设施（一）：不止属于科技巨头

![Slide 07：个人开发者与开源社区主导的代表性深度学习系统项目](/assets/slides/lec01/slide-07.jpg)

标题点明：**……这并不（仅仅）属于“大型科技巨头”**（*…Not (just) for the “big players”*）。许多产生广泛影响的深度学习系统工具均由个人研究者或小型开源团队主导：

| 项目名称 | 作者与年份 | GitHub 仓库地址 | 简要说明 |
| :--- | :--- | :--- | :--- |
| `Llama.cpp` | Gerganov, 2023 | [github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp) | 基于 C/C++ 的轻量化大语言模型本地推理与量化引擎 |
| PyTorch Image Models（`timm`） | Wightman, 2021 | [github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | 社区广泛采用的 PyTorch 视觉模型库与预训练权重集合 |
| `bitsandbytes` | Dettmers, 2021 | [github.com/bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 面向低显存训练与推理的 8-bit / 4-bit 量化与优化器底层库 |

---

### Slide 08 · 社区驱动的基础设施（二）：dmlc、MXNet、TVM 与 XGrammar

![Slide 08：dmlc、MXNet、TVM 与 XGrammar 等开源社区框架](/assets/slides/lec01/slide-08.jpg)

延续“不止属于科技巨头”的主题，本页展示了更多源自学术界与开源社区的系统级基础设施：

- **众多社区驱动的库与框架**（*..many community-driven libraries/frameworks*）：幻灯片左侧展示了 **dmlc**（Distributed Machine Learning Common）、**MXNet** 与 **TVM** 三个开源项目的标识。
- **`XGrammar`**（Dong et al., 2025）：幻灯片右侧展示了面向大语言模型高效结构化生成的开源引擎 `XGrammar` 标识及其仓库地址：[github.com/mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar)。

---

### Slide 09 · 深度学习普及的核心驱动力：Google Trends 与自动微分论断

![Slide 09：Google Trends 搜索词 deep learning 热度曲线与自动微分驱动论断](/assets/slides/lec01/slide-09.jpg)

本页展示了 Google Trends 中搜索词 `deep learning` 的随时间关注度曲线（*Interest over time*，纵轴相对热度 0–100，横轴时间刻度标出 `Jan 1, 2008`、`Aug 1, 2012`、`Mar 1, 2017` 并延续至近年），曲线下方以箭头标注了 6 个关键节点：

1. **2008 年前后**：深度学习开始在 NeurIPS 会议上获得关注（*Deep learning gains traction at NeurIPS*）；
2. **2012 年 8 月前后**：**AlexNet** 问世，曲线开始小幅抬升；
3. **2015 年前后**：**Keras** 发布（*Keras released*），曲线出现明显上升；
4. **2015 年末**：**TensorFlow** 发布（*TensorFlow released*），热度继续加速走高；
5. **2016 年末 / 2017 年初**：**PyTorch** 发布（*PyTorch released*），随后搜索热度陡峭攀升并长期维持在接近 100 的高位平台；
6. **曲线末端标注 `(Uh oh?)`**：近年直接检索 `deep learning` 的相对热度回落至 70 附近（一定程度上反映了公众和行业转向 LLM 等更具体词汇）。

幻灯片中部蓝色文本框提出了本讲的核心观点：

> **颇具争议性（？）的论断**（Controversial (?) claim）：推动深度学习广泛普及的**单一最大驱动力**，正是简单易用的**自动微分库**（automatic differentiation libraries）的诞生。

---

### Slide 10 · 理由一：亲手构建深度学习系统

![Slide 10：学习深度学习系统的理由一——构建现有或全新的系统框架](/assets/slides/lec01/slide-10.jpg)

**理由 #1：为了构建深度学习系统**（Reason #1: To build deep learning systems）

- 尽管深度学习库以及 TensorFlow、PyTorch 占据着主导地位，但这一领域的技术格局依然高度流动且演变迅速（例如 **JAX** 的崛起）。
- 你未来可能会参与现有框架的开发（几乎所有主流框架均已开源），或者针对特定任务打造全新的专用框架。
- 修读本课程（并辅以扎实的工程实践）将为你胜任这类系统开发工作做好准备。

---

### Slide 11 · 理由二：更高效地驾驭现有系统

![Slide 11：学习深度学习系统的理由二——理解底层原理以更高效地使用现有框架](/assets/slides/lec01/slide-11.jpg)

**理由 #2：为了更高效地使用现有系统**（Reason #2: To use existing systems more effectively）

- 理解现有深度学习系统的内部工作机制，能够让你以**高得多**（*much* more efficiently）的效率使用它们。
- 想要让你自定义的**非标准网络层**（custom non-standard layer）在 TensorFlow 或 PyTorch 中运行得（**快得多**）？……那你就必须搞清楚这些算子在底层究竟是如何被执行的。
- 理解深度学习系统是一项“**超能力**”（superpower），能帮助你以远高于常人的效率达成研究目标。

---

### Slide 12 · 理由三：深度学习系统简洁且富有乐趣

![Slide 12：学习深度学习系统的理由三——核心算法极其简洁且充满成就感](/assets/slides/lec01/slide-12.jpg)

**理由 #3：深度学习系统本身很有趣！**（Reason #3: Deep learning systems are fun!）

- 尽管现代框架表面上看起来十分复杂，但深度学习系统最核心的底层算法——**自动微分 + 基于梯度的优化**（automatic differentiation + gradient-based optimization）——其实极其简洁。
- 不同于操作系统等庞大工程，你完全可以用**不到 2000 行**（紧凑）代码写出一个“像样且合理”（reasonable）的深度学习库。
- 当你第一次亲手完成自己的自动微分库，并发现自己根本不需要知道如何在数学上手动推导，框架就能直接算出**梯度的梯度**（gradient of a gradient）时，那种体验令人着迷……

---

### Slide 13 · 研发演进（一）：十年前的深度学习工作流

![Slide 13：十年前深度学习研发架构图——4.4 万行代码与六个月开发周期](/assets/slides/lec01/slide-13.jpg)

**十年前从事深度学习研发**（Working on deep learning ten years ago）（左下角注明：*Based on real story*，改编自真实经历）：

- **图示架构**：顶部为**研究者**（Researcher）与**机器学习模型**（ML Models，框内列有 `ResNet`、`Transformer`、`...`）；底部为**数据**（Data，以 `IMAGENET` 为代表）与**算力硬件**（Compute，框内绘有 `NVIDIA CUDA` 标识、独立 GPU 显卡及多卡服务器主板）。
- **中间工程开销**：由于研究者与底层数据和硬件之间缺乏统一的深度学习系统抽象，研发工作需要横跨巨大的底层实现鸿沟——中间长条框内以红字醒目标注：**44k 行代码**（44k lines of code）与**六个月**（Six months）。

---

### Slide 14 · 研发演进（二）：现代深度学习系统下的工作流

![Slide 14：现代深度学习研发架构图——引入 PyTorch、TensorFlow、JAX 系统层](/assets/slides/lec01/slide-14.jpg)

**如今从事深度学习研发**（Working on deep learning now）（左下角同样注明：*Based on real story*）：

- **图示架构**：顶部（Researcher 与 ML Models）与底部（Data 与 Compute）保持不变，但在中间引入了一层 **Deep learning systems**（深度学习系统），右侧列出 **PyTorch**、**TensorFlow** 与 **JAX** 三个框架标识。
- **效率跃升**：在深度学习系统抽象层的支撑下，研究者所需编写的实验代码量与开发耗时大幅压缩——中间长条框内的红字降为：**100 行代码**（100 lines of code）与**数小时**（A few hours）。

---

### Slide 15 · 研发演进（三）：结合编程智能体的工作流

![Slide 15：借助编程智能体开展深度学习研发——耗时从数小时进一步缩短至数分钟](/assets/slides/lec01/slide-15.jpg)

**借助智能体从事深度学习研发**（Working on deep learning with agents）（左下角注明：*Based on real story*）：

- **图示变化**：在 **Deep learning systems**（PyTorch / TensorFlow / JAX）之上引入编程智能体辅助开发后，中间红字栏变为：**500 行代码**（500 lines of code，智能体可快速生成更完整的实验脚本与工具代码），而开发耗时一侧的 ~~数小时（A few hours）~~ 被红线划去，替换为**数分钟**（Minutes）。

---

### Slide 16 · 研发演进（四）：面向更大模型、海量数据与多元算力的未来系统

![Slide 16：持续演进中的深度学习技术栈——更大模型、海量高质量数据与多元异构算力](/assets/slides/lec01/slide-16.jpg)

**持续演进中的深度学习研发**（Working on deep learning (continuously evolving)）：

图示勾勒了下一代系统面临的三重扩展压力，并在中间抽象层打上醒目的蓝字问号——**Deep learning systems ?**（未来的深度学习系统将如何演进？）：

- **更大的模型**（Bigger models）：顶部模型框已更新为 `FLUX`、`deepseek`、`GPT-5` 等超大规模基础模型；
- **大规模高质量数据**（Large high-quality data）：底部左侧数据框扩展为 `LAION`、`wikitext`、`IMAGENET` 与全网数据（`internet`）；
- **更多元化的算力**（More diverse Compute）：底部右侧算力框在原有的 `NVIDIA CUDA`、独立 GPU 与多卡服务器主板之外，新增了 **Apple M2** 芯片与智能手机等端侧设备。

---

### Slide 17 · 深度学习系统的四大核心要素

![Slide 17：现代深度学习系统的四大核心技术要素](/assets/slides/lec01/slide-17.jpg)

本页以四个核心动词高度凝练了深度学习系统的技术骨架（幻灯片中四个首词加粗强调）：

- **组合**（**Compose**）：组合多个张量算子，以构建现代机器学习模型；
- **变换**（**Transform**）：对算子操作序列执行程序变换，即**自动微分**（automatic differentiation）；
- **加速**（**Accelerate**）：借助专用硬件高效加速底层计算；
- **扩展**（**Extend**）：持续扩展以支持更多硬件后端（hardware backends）与更多算子（operators）。

上述四大要素将在本学期全程逐步深入展开。

---

## 课程信息与教学安排（Slides 18–26）

### Slide 18 · 大纲定位：课程信息与教学安排

![Slide 18：大纲高亮第二部分——课程信息与教学安排](/assets/slides/lec01/slide-18.jpg)

本页将第一项议题置灰并高亮第二项，正式进入第二部分：**课程信息与教学安排**（Course info and logistics）。

---

### Slide 19 · 授课教师：Tianqi Chen（陈天奇）

![Slide 19：授课教师陈天奇（Tianqi Chen）简介与代表性开源系统](/assets/slides/lec01/slide-19.jpg)

幻灯片左侧为个人照片与主页链接，右侧分为三个展板展示学术、工业界与开源履历及个人爱好：

- **姓名与主页**：Tianqi Chen（陈天奇），[tqchen.com](https://tqchen.com/)
- **教授职位**（Professor）：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）教授，**Catalyst** 研究组成员。
- **业界过去与当前经历**（Industry past and current）：**OctoML** 与 **NVIDIA**。
- **主要学习系统创建者**（Creator of Major Learning Systems）：**TVM**、**MXNet** 与 **dmlc XGBoost** 核心作者。
- **烹饪与美食爱好者**（Cook and Foodie）：右侧展板附有一张陈天奇与自己亲手包制的一盘包子的合影。

---

### Slide 20 · 授课教师：Tim Dettmers

![Slide 20：授课教师 Tim Dettmers 所属机构、代表性研究与个人照片](/assets/slides/lec01/slide-20.jpg)

幻灯片左侧为个人照片，中部为两张信息卡片，右侧为生活照：

- **姓名**：Tim Dettmers
- **所属机构**（左卡片）：CMU **Catalyst** 研究组、机器学习系（Machine Learning Department）、计算机科学系（Computer Science Department），以及艾伦人工智能研究所（**Ai2**）。
- **代表性系统与研究**（右卡片）：**bitsandbytes** 库作者，以及 **QLoRA** 和 **4-bit / 8-bit 量化**（4 bit and 8 bit quantization）研究。
- **生活一面**（右侧照片）：穿着专业直排轮滑速滑鞋坐在公园长椅上的照片。

---

### Slide 21 · 课程学习目标

![Slide 21：课程三大核心学习目标](/assets/slides/lec01/slide-21.jpg)

**课程学习目标**（Learning objectives of the course）——在本课程结束时，你将能够：

- ……理解现代深度学习库的基本运作原理，包括**自动微分**与**基于梯度的优化**等核心概念；
- ……**真正**（*truly*）从零实现多种标准深度学习架构，包括多层感知机（MLPs）、卷积神经网络（ConvNets）、循环神经网络（RNNs）与 Transformer；
- ……理解硬件加速（例如在 GPU 上）在现代深度学习架构底层的工作原理，并能够自行开发高度优化的高效代码。

---

### Slide 22 · 暂定主题列表与课程日程

![Slide 22：课程暂定主题列表、官网前 16 讲排期截图与授课模式](/assets/slides/lec01/slide-22.jpg)

- **官网讲师与日程列表**：完整讲次与主讲安排发布于课程网站 [dlsyscourse.org](https://dlsyscourse.org)。
- **涵盖的主要主题**（Broad topics）：机器学习复习与背景（ML refresher/background）、自动微分（automatic differentiation）、全连接网络（fully connected networks）、优化算法（optimization）、神经网络库（NN libraries）、卷积网络（convnets）、硬件与 GPU 加速（hardware and GPU acceleration）、序列模型（sequence models）、大模型训练（training large models）、Transformer 与注意力机制（transformers + attention）、生成模型（generative models）。
- **双轨讲授模式**：正如课程标题所体现的，课程经常拆分为“**算法**”讲次（algorithm lectures）与“**实现**”讲次（implementation lectures），或在部分主题中合并为一讲。

幻灯片左侧嵌入了课程官网前 16 讲的日程表截图，完整转录如下：

| Date (CMU) | Lecture（讲次与主题） | Instructor | Slides | Video (2022 version) |
| :--- | :--- | :--- | :--- | :--- |
| 8/25 | 1 - Introduction / Logistics | Dettmers | pdf | YouTube |
| 8/27 | 2 - ML Refresher / Softmax Regression | Dettmers | pdf | YouTube |
| 9/1 | 3 - Manual Neural Networks / Backprop | Dettmers | pdf | YouTube (pt 1), YouTube (pt 2) |
| 9/3 | 4 - Automatic Differentiation | Chen | pdf | YouTube |
| 9/8 | 5 - Automatic Differentiation Implementation | Chen | ipynb | YouTube |
| 9/10 | 6 - Optimization | Dettmers | pdf | YouTube |
| 9/15 | 7 - Neural Network Library Abstractions | Chen | pdf | YouTube |
| 9/17 | 8 - Normalization, Dropout, + Implementation | Dettmers | pdf | YouTube |
| 9/22 | 9 - NN Library Implementation | Chen | ipynb | YouTube |
| 9/24 | 10 - Convolutional Networks | Dettmers | pdf | YouTube |
| 9/29 | 11 - Hardware Acceleration for Linear Algebra | Chen | pdf | YouTube |
| 10/1 | 12 - Hardware Acceleration + GPUs | Chen | pdf | YouTube |
| 10/6 | 13 - Hardware Acceleration Implementation | Chen | ipynb | YouTube |
| 10/8 | 14 - Convolutions Network Implementation | Dettmers | ipynb | YouTube |
| 10/13 | *No class - Fall Break*（秋假停课） | — | — | — |
| 10/15 | *No class - Fall Break*（秋假停课） | — | — | — |
| 10/20 | 15 - Sequence Modeling + RNNs | Dettmers | pdf | YouTube |
| 10/22 | 16 - Sequence Modeling Implementation | Dettmers | ipynb | YouTube |

---

### Slide 23 · 先修知识要求

![Slide 23：课程先修要求与 Homework 0 背景自测说明](/assets/slides/lec01/slide-23.jpg)

**先修要求**（Prerequisites）——选修本课程前，你需要熟练掌握：

- **系统编程**（Systems programming）：例如 CMU 15-213 水平；
- **线性代数**（Linear algebra）：例如 CMU 21-240 或 21-241 水平；
- **其他数学背景**：例如微积分（calculus）、概率论（probability）与基本证明（basic proofs）；
- **编程能力**：**Python** 与 **C++** 开发；
- **机器学习基础**：具备基本的机器学习先修经验（basic prior experience with ML）。

如果你对自身背景是否足够存在疑问，可以与任课教师交流，并查看当天稍晚发布的 **Homework 0**；选修本课程前，你**应当**（*should*）熟悉这份作业中涉及的所有概念。

---

### Slide 24 · 课程组成与成绩评定

![Slide 24：课程四大组成环节与评分权重分布](/assets/slides/lec01/slide-24.jpg)

**课程组成部分**（Components of the course）——本课程由以下四个主要环节构成：

1. **课堂讲授**（Class lectures）
2. **个人编程作业**（Programming-based (individual) homeworks）
3. **小组期末项目**（(Group) final project）
4. **课程论坛互动讨论**（Interaction/discussion in course forum）

只有积极参与上述所有环节，才能从这门课程中获得完整收获。

**成绩评定权重**（Grading breakdown）：**45%** 编程作业（homework）、**45%** 期末项目（project）、**10%** 课堂参与（class participation）。

---

### Slide 25 · 课堂讲授安排

![Slide 25：上课时间地点、教学形式、录播说明与讲义发布规则](/assets/slides/lec01/slide-25.jpg)

**课堂讲授**（Class lectures）：

- **时间与地点**：每周二、周四（TR）11:00–12:20，教室 **DH 2315**。
- **授课形式**：由幻灯片讲解、数学笔记与公式推导，以及现场代码演示（live coding illustration）混合构成。
- **录像与往期资源**：课堂会录制视频，但**不提供实时直播**（recorded but not streamed）。上一学期开设时的绝大多数课程视频录像（YouTube）目前依然公开可用。
- **讲义发布**：每讲幻灯片将在课前上传至课程网页。

---

### Slide 26 · 线下轮换出席机制（IPR）

![Slide 26：线下轮换出席机制（IPR）及座位优先规则](/assets/slides/lec01/slide-26.jpg)

**线下轮换排期**（In-person Rotation Schedule）：

- 本课程将采用**线下轮换制**（in-person rotation, IPR）。
- 每次课程安排全班一半同学线下出席，请密切关注课程论坛上的排班公告。
- 欢迎其他同学到场听课，前提是务必**优先将座位让给分配到该时段的同学**。
- 希望随着新学期推进，绝大多数希望线下听课的同学都能获得座位。

---

## 作业、期末项目、课程政策与学习建议（Slides 27–35）

### Slide 27 · 编程作业体系与 Needle 开发路线

![Slide 27：编程作业数量、独立完成要求与 Needle 框架增量开发目标](/assets/slides/lec01/slide-27.jpg)

**编程作业**（Programming homework assignments）：

- 本课程包含 **4 次正式编程作业**，外加一次用于复习与自测背景知识的 **Homework 0**。
- 所有作业均须**个人独立完成**（*individually*），具体规则见后续协作政策说明。
- 作业**完全**（*entirely*）基于代码编写：在逐次作业中，你将增量式地开发类 PyTorch 深度学习库 **Needle**，功能覆盖：
  - **自动微分**（automatic differentiation）；
  - **基于梯度的模型优化**（gradient-based optimization of models）；
  - **标准算子支持**：包括卷积（convolutions）、循环结构（recurrent structure）与自注意力（self-attention）；
  - **手工编写的高效线性代数后端**：同时支持 **CPU** 与 **GPU** 设备。
- 作业将采用课程组专门开发的定制自动评测系统（autograder）进行评分，具体演示与使用说明将在下一讲给出。

---

### Slide 28 · 期末项目规范

![Slide 28：期末项目分组人数限制与必须基于 Needle 实现的要求](/assets/slides/lec01/slide-28.jpg)

**期末项目**（Final project）：

- 除编程作业外，课程还设有期末项目，须以 **2–3 人小组**形式完成（**严格限定 2–3 人**，不得 1 人单干或 4 人组队）。
- 期末项目应当在 **Needle** 中开发一项实质性的新功能，或在该框架中实现一种新的网络架构（注意：你**必须**（*must*）在 Needle 中完成实现，例如不得使用 PyTorch 或 TensorFlow 完成期末项目）。
- 在期末项目提案（proposal）与组队截止日期前，课程组会发布一份备选项目课题与思路清单供参考。

---

### Slide 29 · 课程论坛与参与分（Ed）

![Slide 29：Ed 讨论论坛与课堂参与分评分细则](/assets/slides/lec01/slide-29.jpg)

**课程论坛**（Class forum）：

- 本课程在 **Ed** 平台开设讨论论坛与交流区（选课同学应当已收到邀请邮件；如未收到，请发邮件联系 **Nichelle Phillips**）。
- 你的课堂参与成绩（占总评 10%）依据该论坛的表现评定：要获得满分，你需要在整个学期内于 Ed 论坛上参与**至少 5 次**（at least *five*）讨论（例如关于编程作业的技术讨论）。
- 全班在课程讨论中活跃度**排名前 5**（Top 5）的同学，还将获得课堂参与的额外加分（extra credit）。

---

### Slide 30 · 协作政策

![Slide 30：作业与项目的独立提交规范与理性人原则](/assets/slides/lec01/slide-30.jpg)

**协作政策**（Collaboration policy）：

- 所有提交的内容（包括编程作业与期末项目的代码和文字报告）都必须由你本人完成（期末项目则须由小组成员共同完成）。
- 不过，你**可以**（*may*，事实上课程也鼓励你）与班上其他同学以及在课程讨论区中交流作业问题。
  - 这固然可能给不当抄袭留出空间，但请务必遵守**理性人原则**（reasonable person principle）：按需充分讨论，但绝不要简单地直接共享答案。

---

### Slide 31 · 生成式 AI 使用政策

![Slide 31：生成式 AI 工具使用规则与独立完成 HW0 的建议](/assets/slides/lec01/slide-31.jpg)

**生成式 AI 政策**（Generative AI Policy）：

- 你可以使用生成式 AI 工具（例如 **Claude Code**、**Codex CLI**、**Cursor**）生成的代码，且无需引用或注明代码来自这些工具。
- 你对这些工具生成的任何内容负**最终责任**，包括代码可能包含的任何缺陷或漏洞。
- 更重要的是，**当你借助 AI 工具完成作业时，你必须对自己真正从作业中学到了多少负全部责任**（幻灯片原文加粗强调）。
- 讲师强烈建议**不使用 AI 工具完成 HW0**：它本是一次热身作业（坦白讲，AI 工具可以轻而易举地做完它），但如果你无法独立完成这些基础内容，课程后续部分——尤其是期末项目——将会变得非常艰难。

---

### Slide 32 · 结合 AI 编程智能体学习的 7 步流程

![Slide 32：与 Claude Code 和 Codex CLI 等编程智能体高效协同学习的 7 阶段流程](/assets/slides/lec01/slide-32.jpg)

**借助 AI 工具使用与学习的建议**（Tips on how to use and learn with AI tools）——与编程智能体（如 **Claude Code**、**Codex CLI**）协作的多阶段流程：

1. 从网络及线上已有解法中收集相关资料；若对作业的某些部分不理解，让 ChatGPT 为你讲解清楚。
2. 将整理好的知识注入工作环境（包括 `.md` 文件、提示词 prompt 与相关图片）。
3. 求解作业，并让编程智能体编写**超越现有自带测试**的软件单元测试，以全面验证正确性。
4. 与编程智能体持续交互，弄清实现的每一处细节，并将本次会话的关键细节写入本地文件或环境文档。
5. 复用第 1–4 步的流程，但这一次让智能体结合你的解法与先前的对话讨论，为你设计一份**测验**（quiz），专门检验你的理解程度。
6. 争取在测验中达到 **90% 正确率**，随后仔细精读代码，排查自己是否仍存在理解盲区。
7. 继续生成更多问题来进一步测试和巩固理解。

---

### Slide 33 · 警惕 AI 工具导致的浅层学习信号

![Slide 33：使用 AI 工具时出现低效学习与理解浮浅的警示信号](/assets/slides/lec01/slide-33.jpg)

**使用 AI 工具学习效果不佳的信号**（Signs of poor learning with AI tools）：

- AI 工具的能力上限通常只比你自身的理解水平略高一点；如果你的理解本身有限，到了期末项目阶段就会举步维艰。
- 想在这一领域真正开展工作，**扎实精通**（mastery）是必不可少的，而依赖 AI 工具可能会阻碍你达成真正的精通。
- 如果你无法回答“**为什么**”（"why"）类问题，说明你应当放慢使用 AI 工具的节奏，安排一次深入的专题学习来夯实理解。
- 如果你无法回答具体实现细节，说明你的理解过于浮浅——典型表现为**无法自己调试定位问题**（unable to debug problem），以及**无法清晰描述一个正确的解决方案应该是什么样**（unable to describe what a solution should look like）。

---

### Slide 34 · 学生身心健康提示

![Slide 34：关注学生身心健康、提前寻求支持与保持生活平衡](/assets/slides/lec01/slide-34.jpg)

**学生身心健康**（Student well-being）：

- CMU 以及像本课程这样的硬核课程都处于高压环境之中。
- 根据授课团队的经验，绝大多数**学术诚信违规行为**，都是在这种高压环境下出于绝望（desperation）而做出的冲动决定。
- 请千万不要让情况发展到这一步（甚至可能造成更严重的后果）；一旦你感到出现某些状况正在妨碍你正常投入学习，请**提前主动联系授课教师或助教（TAs）**。
- 不要为了这门课牺牲生活质量：务必留出时间好好睡觉、健康饮食、坚持锻炼，与朋友和家人相聚并保持社交。

---

### Slide 35 · 课后即刻行动

![Slide 35：利用剩余时间登录 Ed 论坛打招呼并浏览课程官网](/assets/slides/lec01/slide-35.jpg)

**在剩下的时间里……**（In the remaining time…）：

- 登录课程 **Ed 论坛**（[edstem.org/us/courses/101618/discussion/8203601](https://edstem.org/us/courses/101618/discussion/8203601)）并向大家打个招呼；
- 访问课程官方主页：[dlsyscourse.org](https://dlsyscourse.org/)。
