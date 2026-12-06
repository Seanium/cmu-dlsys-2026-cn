本讲为卡内基梅隆大学（CMU）**10-414 / 10-714：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现，2026 年秋季学期）**的第一讲，由 **Tim Dettmers** 与 **Tianqi Chen（陈天奇）** 共同开设（本讲由 Tim Dettmers 主讲）。课程围绕“为什么要学习深度学习系统”以及“本学期的课程架构、Needle 框架开发路线与教学规范”展开，为全学期从零构建类 PyTorch 深度学习框架奠定全景基础。

## 课程导言与教学大纲（Slides 1–4）

### Slide 01 · 课程标题与授课团队

![Slide 01：10-414/714 深度学习系统课程封面与授课教师信息](/assets/slides/lec01/slide-01.jpg)

- **课程编号与名称**：**10-414 / 714 – Deep Learning Systems: Algorithms and Implementation**（深度学习系统：算法与实现）
- **本讲主题**：**Introduction and Logistics**（课程导论与教学安排）
- **授课教师**：**Tianqi Chen（陈天奇）** 与 **Tim Dettmers**
- **开课单位**：**Carnegie Mellon University**（卡内基梅隆大学）

---

### Slide 02 · 本讲大纲（Outline）

![Slide 02：第一讲课程大纲概览](/assets/slides/lec01/slide-02.jpg)

本讲围绕以下两大核心部分展开：
1. **为什么要学习深度学习系统？（Why study deep learning systems?）**
2. **课程信息与教学安排（Course info and logistics）**

---

### Slide 03 · 课程大纲：进入第一部分

![Slide 03：大纲高亮显示第一部分——为什么要学习深度学习系统](/assets/slides/lec01/slide-03.jpg)

本页高亮第一议题，正式进入第一部分内容：**为什么要学习深度学习系统？（Why study deep learning systems?）**（第二部分“课程信息与教学安排”将在随后展开）。

---

### Slide 04 · 课程核心宗旨（Aim of this course）

![Slide 04：课程核心宗旨与 Needle 框架实践目标](/assets/slides/lec01/slide-04.jpg)

本课程旨在系统性地介绍现代深度学习系统的底层运作机理：
- **核心知识体系**：你将深入学习现代深度学习系统的基础核心概念，包括**自动微分（Automatic Differentiation）**、**神经网络架构（Neural Network Architectures）**、**优化算法（Optimization）**，以及在 **GPU 等硬件平台上的高效算子执行（Efficient Operations on Systems like GPUs）**。
- **从零构建 Needle 框架**：为了将理论真正落到实处，贯穿全学期的编程作业将引导你**从零开始（from scratch）**构建名为 **Needle** 的深度学习库——其设计大致类似于 PyTorch——并直接在自己编写的框架上实现多种主流神经网络架构。

---

## 为什么学习深度学习与深度学习系统？（Slides 5–17）

### Slide 05 · 为什么学习深度学习？早期里程碑（2012–2018）

![Slide 05：深度学习早期三大里程碑——AlexNet、AlphaGo 与 StyleGAN](/assets/slides/lec01/slide-05.jpg)

讲义首先通过三项标志性成果展示深度学习在过去十余年改变计算机科学乃至现实世界的影响力：
- **AlexNet（Krizhevsky et al., 2012）**：在 ImageNet 大规模图像分类任务中取得突破性胜利。幻灯片左侧展示了测试图像及模型给出的 Top-5 预测概率分布（如 `mite`、`container ship`、`motor scooter`、`leopard`、`grille`/`convertible`、`mushroom`、`cherry`/`dalmatian`、`Madagascar cat`），标志着深度卷积神经网络结合 GPU 训练的崛起。
- **AlphaGo（Silver et al., 2016）**：幻灯片中部引用 2016 年 3 月 12 日 BBC 报道截图（*“Artificial intelligence: Google's AlphaGo beats Go master Lee Se-dol”*），展示结合深度神经网络与蒙特卡洛树搜索的系统击败人类围棋世界冠军李世石的经典对局画面。
- **StyleGAN（Karras et al., 2018）**：幻灯片右侧展示了高质量生成人脸拼图，表明生成对抗网络已经能够合成极难与真实照片区分的高分辨率人脸图像。

---

### Slide 06 · 为什么学习深度学习？科学突破与生成式 AI 时代（2021–2022）

![Slide 06：近期里程碑——ChatGPT、AlphaFold 2 与 Stable Diffusion](/assets/slides/lec01/slide-06.jpg)

进入 2020 年代，深度学习进一步向通用语言智能、科学发现与多模态生成全面拓展：
- **ChatGPT（OpenAI et al., 2022）**：幻灯片左侧展示了向 ChatGPT 提问 *“Write a summary of the 'Deep Learning Systems: Algorithms and Implementation' course at CMU.”*（总结 CMU《深度学习系统：算法与实现》课程）的对话截图，大语言模型随后流利地生成了课程概览、学习目标与主题清单，体现出强泛化交互能力。
- **AlphaFold 2（Jumper et al., 2021）**：幻灯片中部展示了蛋白质结构预测竞赛（CASP7 2006 至 CASP14 2020）的自由建模中位精度柱状图（*Median Free-Modelling Accuracy*，指标为 GDT 分数）：从 CASP13（2018）初代 AlphaFold 跃升至 CASP14（2020）的 **AlphaFold 2（接近 90 GDT）**，并在下方对比了 `T1037 / 6vr4`（90.7 GDT，RNA polymerase domain）和 `T1049 / 6y4f`（93.3 GDT，adhesin tip）的实验测定结果（绿色）与计算预测结构（蓝色），高度重合。
- **Stable Diffusion（Rombach et al., 2022）**：幻灯片右侧展示了开源文生图扩散模型的生成效果，所用提示词为：*"A dog dressed as a university professor nervously preparing his first lecture of the semester, 10 minutes before the start of class. Oil painting on canvas."*（“一只装扮成大学教授的狗，在开课前 10 分钟紧张地准备新学期的第一堂课。布面油画风格。”）。

---

### Slide 07 · 不止属于“巨头”：社区驱动的基础设施（一）

![Slide 07：个人研究者与开源社区主导的高影响力深度学习系统项目](/assets/slides/lec01/slide-07.jpg)

标题点明：**……这并不（仅仅）属于“大型科技巨头”（…Not (just) for the “big players”）**。大量极具影响力的深度学习基础设施源自个人研究者与开源社区：

| 开源项目 | 作者与年份 | 开源仓库地址 | 核心定位与贡献 |
| :--- | :--- | :--- | :--- |
| **`Llama.cpp`** | Georgi Gerganov (2023) | `https://github.com/ggerganov/llama.cpp` | 纯 C/C++ 实现、支持跨端侧硬件与低比特量化的轻量化大语言模型推理引擎 |
| **PyTorch Image Models (`timm`)** | Ross Wightman (2021) | `https://github.com/huggingface/pytorch-image-models` | 视觉预训练模型权重、网络结构与高效训练管线的社区事实标准库 |
| **`bitsandbytes`** | Tim Dettmers (2021) | `https://github.com/bitsandbytes-foundation/bitsandbytes` | 面向 PyTorch 的 8-bit/4-bit 量化与低显存优化器 CUDA 内核库 |

---

### Slide 08 · 不止属于“巨头”：社区驱动的基础设施（二）

![Slide 08：dmlc、MXNet、TVM 与 XGrammar 等社区驱动框架](/assets/slides/lec01/slide-08.jpg)

延续“不止属于大厂”的主题，本页进一步展示从学术界与开源社区孵化出的系统级软件生态：
- **众多社区驱动的库与框架（..many community-driven libraries/frameworks）**：左侧列举了 **dmlc**（Distributed Machine Learning Common）、**Apache MXNet** 与 **Apache TVM** 标志——这些项目同样由高校研究团队与开源社区推动，成为深度学习编译与分布式训练的重要基石。
- **`XGrammar`（Dong et al., 2025）**：右侧重点展示最新社区成果 `XGrammar`（仓库地址：`https://github.com/mlc-ai/xgrammar`），面向大语言模型的高效结构化输出（受限文法解码）引擎。

---

### Slide 09 · 推动深度学习普及的“最大单一驱动力”

![Slide 09：Google Trends 关键词 deep learning 搜索热度时间线与自动微分驱动假说](/assets/slides/lec01/slide-09.jpg)

讲义通过 Google Trends 中关键词 `deep learning` 自 2008 年 1 月以来的搜索热度变化曲线（横轴标注了 `Jan 1, 2008`、`Aug 1, 2012`、`Mar 1, 2017` 等刻度，纵轴为 0–100 相对热度），串联了学科发展的关键历史节点：
1. **2008 年前后**：深度学习开始在 NeurIPS 学术会议上获得关注（*Deep learning gains traction at NeurIPS*）；
2. **2012 年 8 月前后**：**AlexNet** 诞生，热度开始缓缓抬头；
3. **2015 年前后**：**Keras** 发布（*Keras released*），紧接着 **TensorFlow** 发布（*TensorFlow released*），曲线出现明显拐点；
4. **2016 年末 / 2017 年初**：**PyTorch** 发布（*PyTorch released*），随后搜索热度陡峭飙升并长期维持在接近 100 的高位平台；
5. **曲线末端标注 `(Uh oh?)`**：近年来 `deep learning` 这一搜索词的热度有所回落（很大程度上反映出产业与公众检索词汇向 LLM、GenAI 等更具体的术语分流）。

基于这条与开源框架发布高度同步的爆发曲线，幻灯片中心文本框提出了本讲的**“颇具争议性（？）的论断（Controversial (?) claim）”**：
> **推动深度学习实现大规模普及的单一最大驱动力，正是简单易用的自动微分（Automatic Differentiation）库的诞生。**

---

### Slide 10 · 理由一：构建深度学习系统

![Slide 10：学习深度学习系统的理由一——亲自构建或参与开源系统研发](/assets/slides/lec01/slide-10.jpg)

**理由一：为了构建深度学习系统（Reason #1: To build deep learning systems）**
- 尽管 TensorFlow 与 PyTorch 目前在深度学习库中占据主导地位，但这一领域的技术版图依然**高度流动且充满变数**（例如 **JAX** 的快速崛起）。
- 未来你既可能投身于现有主流框架的开发与维护（事实上几乎所有主流框架均已开源），也可能针对特定领域任务打造全新的专用框架。
- 修完本课程（配合扎实的工程实践）将为你胜任系统研发工作做好充分准备。

---

### Slide 11 · 理由二：更高效地使用现有系统

![Slide 11：学习深度学习系统的理由二——理解底层机制以更高效地使用现有框架](/assets/slides/lec01/slide-11.jpg)

**理由二：为了更高效地使用现有系统（Reason #2: To use existing systems more effectively）**
- 深入理解现有深度学习系统的内部运作机理，能够让你以高得多的效率驾驭这些框架。
- 当你想让自己设计的**自定义非标准网络层（custom non-standard layer）**在 TensorFlow 或 PyTorch 中运行得**（快得多）**时，你必须理解这些算子在底层究竟是如何被调度、访存与执行的。
- 掌握深度学习系统底层知识是一项**“超能力（superpower）”**，能让你以事半功倍的效率推进并达成自己的科研目标。

---

### Slide 12 · 理由三：深度学习系统极具乐趣

![Slide 12：学习深度学习系统的理由三——核心算法极其简洁且富有成就感](/assets/slides/lec01/slide-12.jpg)

**理由三：深度学习系统本身极具乐趣！（Reason #3: Deep learning systems are fun!）**
- 尽管现代框架表面上看起来复杂庞大，但支撑深度学习系统的最核心底层算法——**自动微分（Automatic Differentiation）+ 基于梯度的优化（Gradient-Based Optimization）**——其实极其简洁。
- 与操作系统等动辄数百万行代码的庞大软件不同，你完全可以用**不到 2000 行（紧凑）代码**写出一个“像样且合理（reasonable）”的深度学习库。
- 当你第一次亲手完成自己的自动微分引擎，并惊喜地发现你甚至不需要知道如何在纸面上推导高阶导数公式，框架就能直接求出**“梯度的梯度（gradient of a gradient）”**时，那种豁然开朗的成就感令人着迷……

---

### Slide 13 · 十年前的深度学习研发形态

![Slide 13：十年前深度学习研发工作流示意图——4.4 万行代码与六个月研发周期](/assets/slides/lec01/slide-13.jpg)

**十年前从事深度学习研究的工作流（Working on deep learning ten years ago）**（左下角标注 *Based on real story*，源自真实经历）：
- **架构形态**：研究者（Researcher）直接面向机器学习模型（ML Models，如 ResNet、Transformer 等）以及底层的数据（Data，如 ImageNet）和算力硬件（Compute，如 NVIDIA CUDA、GPU 卡及多卡主板），中间缺少统一的深度学习系统抽象层。
- **工程代价**：研究人员不得不手写大量底层前向/反向计算、数据加载与硬件调度代码，典型规模高达 **44,000 行代码（44k lines of code）**，耗时约 **六个月（Six months）**。

---

### Slide 14 · 现代深度学习系统下的研发形态

![Slide 14：现代深度学习研发工作流——引入 PyTorch/TensorFlow/JAX 等系统抽象层](/assets/slides/lec01/slide-14.jpg)

**如今从事深度学习研究的工作流（Working on deep learning now）**（同样标注 *Based on real story*）：
- **架构演进**：在研究者与底层 Data（ImageNet）/ Compute（NVIDIA CUDA 与 GPU）之间，引入了以 **PyTorch、TensorFlow、JAX** 为代表的 **Deep learning systems（深度学习系统）** 抽象层。
- **效率跃升**：自动微分、标准算子与硬件加速被优雅封装，同样的研究想法现在仅需约 **100 行代码（100 lines of code）** 与 **数小时（A few hours）** 即可完成原型验证。

---

### Slide 15 · 结合 AI 编程智能体的研发形态

![Slide 15：借助编程智能体与深度学习系统协同开发——耗时从数小时缩短至数分钟](/assets/slides/lec01/slide-15.jpg)

**借助智能体开展深度学习研发（Working on deep learning with agents）**（标注 *Based on real story*）：
- **新范式下的代码与时间**：当研究者在 **PyTorch / TensorFlow / JAX** 等深度学习系统之上叠加现代编程智能体（Coding Agents）后，产出规模约为 **500 行代码（500 lines of code）**（智能体可快速生成更完备的实验脚手架与测试），而开发周期更是从原本的 ~~数小时（A few hours）~~ 进一步被压缩至 **数分钟（Minutes）**。

---

### Slide 16 · 持续演进的深度学习研发图景

![Slide 16：面向更大模型、海量大质量数据与多元异构算力的未来深度学习系统](/assets/slides/lec01/slide-16.jpg)

**持续演进中的深度学习系统（Working on deep learning (continuously evolving)）**：
研发生态仍在快速演化，对下一代 **Deep learning systems ?** 提出全新的系统挑战：
- **更大的模型（Bigger models）**：如 **FLUX**、**DeepSeek**、**GPT-5** 等超大规模基础模型；
- **大规模高质量数据（Large high-quality data）**：涵盖 **LAION**、**WikiText**、**ImageNet** 与全网语料（**internet**）；
- **更多元化的算力平台（More diverse Compute）**：从传统的 **NVIDIA CUDA**、独立显卡与多卡服务器节点，扩展至 **Apple M2** 等统一内存芯片乃至智能手机等端侧设备。

---

### Slide 17 · 深度学习系统的四大核心要素

![Slide 17：现代深度学习系统的四大核心技术要素](/assets/slides/lec01/slide-17.jpg)

本页提炼出贯穿本学期全部内容的**深度学习系统核心要素（Elements of deep learning systems）**：
1. **张量算子组合**：通过组合多个张量操作（tensor operations）来构建现代机器学习模型；
2. **算子序列变换**：对一系列计算操作实施程序变换，即**自动微分（automatic differentiation）**；
3. **专用硬件加速**：借助 GPU 等专用硬件高效加速张量计算；
4. **多后端与算子扩展**：灵活扩展以支持更多样的硬件后端与更丰富的算子集合。

这四大要素将在整个学期的理论与编程作业中逐一深入剖析。

---

## 授课教师、学习目标与课程架构（Slides 18–26）

### Slide 18 · 课程大纲：进入第二部分

![Slide 18：大纲高亮显示第二部分——课程信息与教学安排](/assets/slides/lec01/slide-18.jpg)

本页切换大纲高亮状态，正式进入第二部分：**课程信息与教学安排（Course info and logistics）**。

---

### Slide 19 · 授课教师：Tianqi Chen（陈天奇）

![Slide 19：授课教师陈天奇（Tianqi Chen）学术背景、开源代表作与烹饪爱好](/assets/slides/lec01/slide-19.jpg)

- **基本信息**：**Tianqi Chen（陈天奇）**，个人主页：`https://tqchen.com/`
- **教授职位（Professor）**：卡内基梅隆大学计算机科学学院（**Carnegie Mellon University, School of Computer Science**）教授，**Catalyst** 研究组核心成员。
- **业界经历（Industry past and current）**：曾联合创立 **OctoML**，并任职于 **NVIDIA**。
- **主要学习系统创建者（Creator of Major Learning Systems）**：Apache **TVM**、Apache **MXNet** 与 **dmlc XGBoost** 的核心创建者。
- **生活一面（Cook and Foodie）**：热爱下厨的烹饪爱好者与美食家（幻灯片右侧附有亲手制作一盘包子的生活照）。

---

### Slide 20 · 授课教师：Tim Dettmers

![Slide 20：授课教师 Tim Dettmers 所属机构、量化研究代表作与轮滑速滑爱好](/assets/slides/lec01/slide-20.jpg)

- **基本信息**：**Tim Dettmers**
- **所属研究机构**：CMU **Catalyst** 研究组、机器学习系（**Machine Learning Department**）、计算机科学系（**Computer Science Department**）成员，同时任职于艾伦人工智能研究所（**Ai2**）。
- **代表性系统与算法研究**：**bitsandbytes** 库作者，**QLoRA** 与 **4-bit / 8-bit 量化（4 bit and 8 bit quantization）** 方法核心提出者。
- **生活一面**：幻灯片右侧展示了他穿着专业速滑轮滑鞋在公园长椅上的照片，是一位轮滑速滑爱好者。

---

### Slide 21 · 课程学习目标（Learning Objectives）

![Slide 21：课程三大核心学习目标](/assets/slides/lec01/slide-21.jpg)

学完本课程后，你将能够：
1. **理解底层运作机理**：透彻掌握现代深度学习库的基本原理，涵盖**自动微分（automatic differentiation）**与**基于梯度的优化（gradient-based optimization）**等核心概念；
2. **真正从零实现经典架构**：能够完全不依赖第三方封装、真正从零编写多种标准深度学习架构，包括**多层感知机（MLPs）**、**卷积神经网络（ConvNets）**、**循环神经网络（RNNs）**与 **Transformer**；
3. **精通硬件加速原理与性能调优**：理解 GPU 等硬件加速器在现代深度学习背后的底层工作原理，并能够亲手编写高度优化的高性能代码。

---

### Slide 22 · 课程暂定主题与日程安排

![Slide 22：课程暂定主题、官网日程截图与算法/实现双轨讲授模式](/assets/slides/lec01/slide-22.jpg)

- **官方日程发布页**：完整授课教师名单与最新日程发布于课程官网 `https://dlsyscourse.org`。
- **涵盖的主要主题（Broad topics）**：机器学习基础复习与背景知识（ML refresher/background）、自动微分（automatic differentiation）、全连接网络（fully connected networks）、优化算法（optimization）、神经网络库抽象（NN libraries）、卷积网络（convnets）、硬件与 GPU 加速（hardware and GPU acceleration）、序列模型（sequence models）、大模型训练（training large models）、Transformer 与注意力机制（transformers + attention）、生成模型（generative models）。
- **双轨授课结构**：正如课程标题所示，课程通常拆分为**“算法原理课（algorithm lectures）”**与**“工程实现课（implementation lectures）”**（或在部分主题中合二为一）。

幻灯片左侧展示了课程官网前 16 讲的详细排期表截图，整理如下：

| 日期（CMU） | 讲次与主题 | 授课教师 | 讲义格式 | 往期视频 |
| :--- | :--- | :--- | :--- | :--- |
| 8/25 | 1 - Introduction / Logistics | Dettmers | pdf | YouTube |
| 8/27 | 2 - ML Refresher / Softmax Regression | Dettmers | pdf | YouTube |
| 9/1 | 3 - Manual Neural Networks / Backprop | Dettmers | pdf | YouTube (pt 1, pt 2) |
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

### Slide 23 · 先修知识要求（Prerequisites）

![Slide 23：课程先修知识要求与 Homework 0 自测建议](/assets/slides/lec01/slide-23.jpg)

修读本课程需要熟练掌握以下背景知识：
- **系统编程（Systems programming）**：例如 CMU 15-213（计算机系统导论）水平；
- **线性代数（Linear algebra）**：例如 CMU 21-240 或 21-241 水平；
- **其他数学基础**：微积分（calculus）、概率论（probability）与基本数学证明能力（basic proofs）；
- **编程开发能力**：熟练掌握 **Python** 与 **C++** 开发；
- **机器学习基础**：具备基本的机器学习先修经验（basic prior experience with ML）。

如果对自身背景是否匹配存在疑问，建议直接与授课教师沟通，并查看当天稍晚发布的 **Homework 0**——选修本课程前，你应当对 HW0 中涉及的所有概念感到熟悉。

---

### Slide 24 · 课程四大组成部分与成绩评定

![Slide 24：课程四大核心环节与成绩评分权重](/assets/slides/lec01/slide-24.jpg)

本课程由以下四大核心环节构成，只有全面参与全部环节才能收获课程的完整价值：
1. **课堂讲授（Class lectures）**
2. **个人编程作业（Programming-based individual homeworks）**
3. **小组期末项目（Group final project）**
4. **课程论坛互动讨论（Interaction / discussion in course forum）**

**成绩评定比例（Grading breakdown）**：
- **编程作业（Homework）**：**45%**
- **期末项目（Project）**：**45%**
- **课堂参与（Class participation）**：**10%**

---

### Slide 25 · 课堂讲授安排（Class lectures）

![Slide 25：上课时间地点、教学形式与课程录播资料说明](/assets/slides/lec01/slide-25.jpg)

- **上课时间与地点**：每周二、周四（TR）**11:00–12:20**，教室 **DH 2315**。
- **授课内容形式**：结合幻灯片讲解、数学笔记/公式推导，以及现场代码演示（live coding illustration）。
- **录播与往期视频**：课堂会进行录像，但**不提供实时直播**（recorded but not streamed）；往期学期的绝大多数课程录像（YouTube）依然公开可用。
- **讲义发布**：每讲幻灯片将在课前发布至课程官方网页。

---

### Slide 26 · 线下轮换出席机制（In-person Rotation Schedule）

![Slide 26：课程线下轮换出席（IPR）与座位优先规则](/assets/slides/lec01/slide-26.jpg)

- 课程采用**线下轮换制（In-person Rotation, IPR）**。
- 每次课程安排全班**一半学生**线下到场听课，请密切关注课程论坛上的排班通知。
- 欢迎其他同学线下到场，但请务必**优先将座位让给当次被分配到该时段的同学**。
- 随着开学后选课名单逐步稳定，课程组希望能为绝大多数愿意线下出席的同学提供座位。

---

## 编程作业、期末项目与论坛参与（Slides 27–29）

### Slide 27 · 编程作业体系（Needle 框架开发）

![Slide 27：四次正式编程作业、HW0 与 Needle 自动评测系统说明](/assets/slides/lec01/slide-27.jpg)

- **作业数量与热身**：全学期包含 **4 次编程作业（HW1–HW4）**，外加一次用于复习和检验背景基础的 **Homework 0**。
- **独立完成要求**：所有作业均须**个人独立完成（individually）**（具体规范见后续协作政策说明）。
- **全代码驱动的 Needle 开发路线**：作业完全以编程为核心，循序渐进地打造类 PyTorch 深度学习框架 **Needle**，涵盖：
  - **自动微分（automatic differentiation）**；
  - **基于梯度的模型优化（gradient-based optimization of models）**；
  - **卷积（convolutions）、循环结构（recurrent structure）、自注意力（self-attention）**等标准算子支持；
  - **手工编写的 CPU 与 GPU 高效线性代数后端**。
- **自动评测**：作业将通过课程组专门研发的定制自动评测系统（autograder）进行评分（具体演示与使用说明将在下一讲给出）。

---

### Slide 28 · 期末项目要求（Final project）

![Slide 28：期末项目分组规范与必须基于 Needle 实现的核心约束](/assets/slides/lec01/slide-28.jpg)

- **组队规模**：期末项目须以 **2–3 人小组**形式完成（**严格限定 2–3 人**，不允许 1 人单干或 4 人组队）。
- **技术栈硬性约束**：期末项目应当在 **Needle 框架中**开发一项实质性的新功能，或在框架内实现一种新的模型架构（**注意：你必须完全在 Needle 中实现，不得直接使用 PyTorch 或 TensorFlow 完成期末项目**）。
- **选题参考**：在项目提案（proposal）与组队截止日期前，课程组将发布一份可选项目课题与灵感清单供大家参考。

---

### Slide 29 · 课程论坛与参与分（Ed 论坛）

![Slide 29：Ed 课程论坛邀请与 10% 课堂参与分评分细则](/assets/slides/lec01/slide-29.jpg)

- **平台与邀请**：本课程在 **Ed** 上设立官方讨论论坛与交流空间（选课同学应已收到邀请邮件；若尚未收到，请发邮件联系 **Nichelle Phillips**）。
- **参与分评分标准**：课堂参与成绩完全依据 Ed 论坛活跃度评定——要获得该部分**满分**，你需要在整个学期内于 Ed 论坛至少参与 **5 次讨论**（例如围绕编程作业的技术讨论等）。
- **额外加分激励**：全班在课程讨论中活跃贡献**排名前 5（Top 5）**的同学，还将获得课堂参与的额外加分（extra credit）。

---

## 协作政策、生成式 AI 使用指南与身心健康（Slides 30–35）

### Slide 30 · 协作政策（Collaboration policy）

![Slide 30：作业与项目的独立提交规范及“理性人原则”](/assets/slides/lec01/slide-30.jpg)

- **原创性要求**：所有提交的内容（包括编程作业的个人提交，以及期末项目的代码与书面报告）都必须由你本人（或项目小组成员）独立完成。
- **鼓励技术讨论**：与此同时，课程允许并**鼓励**你与同学以及在课程讨论区交流作业思路。
- **理性人原则（Reasonable person principle）**：自由讨论固然可能留出不当抄袭的空间，但请务必自觉遵守**理性人原则**——可以按需充分讨论思路与疑惑，但绝不要直接共享答案或代码。

---

### Slide 31 · 生成式 AI 使用政策（Generative AI Policy）

![Slide 31：生成式 AI 工具使用政策与独立完成 HW0 的强烈建议](/assets/slides/lec01/slide-31.jpg)

- **允许使用且无需引用**：你可以在作业中使用生成式 AI 工具（例如 **Claude Code**、**Codex CLI**、**Cursor**）生成代码，且无需在提交物中注明或引用代码来自这些工具。
- **对代码质量负全责**：你必须对 AI 工具生成的任何内容负**最终责任（ultimately responsible）**，包括其中可能包含的任何漏洞或缺陷。
- **对学习深度负全责**：**更重要的是，当你借助 AI 工具解决作业时，你必须对自己真正从中学到了多少负全部责任。**
- **强烈建议独立完成 HW0**：主讲教师强烈建议**不要使用 AI 工具**完成 **HW0**——它本就是一次热身自测作业（坦白说，现代 AI 工具能够轻而易举地做完它），但如果你无法独立完成这些基础热身题，后续课程——尤其是期末大项目——将会变得极为艰难。

---

### Slide 32 · 借助 AI 编程智能体高效学习的 7 阶段方法

![Slide 32：与 Claude Code / Codex CLI 等编程智能体协同学习的多阶段流程](/assets/slides/lec01/slide-32.jpg)

讲义给出了一套与编程智能体（如 **Claude Code**、**Codex CLI**）协作并确保深度学习吸收的多阶段实操流程：
1. **资料收集与概念扫盲**：从网络和在线参考方案中收集相关资料；如果对作业的某些部分不理解，先让 ChatGPT 等工具为你解释清楚；
2. **上下文知识注入**：将整理好的关键知识写入工作环境（包括 `.md` 文档、提示词 prompt 与相关图片）；
3. **求解与强化测试**：完成作业求解，并要求编程智能体编写**超越现有自带测试集**的软件单元测试，以更全面地验证正确性；
4. **深度追问与记录沉淀**：与编程智能体持续交互对话，彻底搞懂代码实现的细节，并将整个会话的技术细节整理写入环境文档；
5. **以考代学（设计测验）**：复用第 1–4 步的流程，但这一次让智能体结合你的代码实现与技术讨论为你设计一份测验（quiz），专门检验你对方案的理解；
6. **90% 正确率自检与精读查漏**：力争在测验中达到 **90% 以上的正确率**，然后仔细研读代码，排查是否仍存在理解盲区；
7. **持续出题巩固**：生成更多问题进一步检验并夯实你的理解。

---

### Slide 33 · 警惕 AI 工具导致的低效学习信号

![Slide 33：使用 AI 工具时出现浅层理解与学习失效的四大警示信号](/assets/slides/lec01/slide-33.jpg)

- **能力边界受限于自身理解**：AI 工具的实战表现通常仅比你自身的理解高出一点点；如果自身理解有限，到了复杂的期末项目阶段依然会举步维艰。
- **精通（Mastery）无法被替代**：要在深度学习系统领域真正立足并开展工作，必须达到扎实精通的水平，而过度依赖 AI 工具恰恰可能阻碍你实现精通。
- **“为什么（Why）”检验失效**：如果你无法回答关于设计与实现的“为什么”类问题，说明你应当放慢 AI 工具的使用节奏，专门安排一次深度专题学习来补强理解。
- **实现细节过于浅薄**：如果你无法回答具体实现细节——典型表现为**无法自己调试（debug）问题**，或**无法清晰描述一个正确解决方案应当长什么样**——就意味着你的理解过于浮浅。

---

### Slide 34 · 学生身心健康提示（Student well-being）

![Slide 34：关注学生身心健康、杜绝绝望下的学术违规与保持生活平衡](/assets/slides/lec01/slide-34.jpg)

- **正视课程与环境压力**：CMU 以及像本课程这样的高强度硬核系统课本身处于高压环境之中。
- **高压是学术违规的常见诱因**：根据授课团队的经验，绝大多数**学术诚信违规行为**，往往源自这种高压环境以及学生在走投无路、近乎绝望（desperation）时做出的冲动决定。
- **尽早主动寻求帮助**：千万不要让事情发展到这一地步（甚至更糟的后果）；一旦察觉任何问题开始影响你全面参与课程学习，请**提前主动联系任课教师或助教（TAs）**。
- **保持健康的生活方式**：**不要为了这门课牺牲生活质量**——务必留出时间好好睡觉、健康饮食、坚持锻炼，并与朋友、家人保持社交与陪伴。

---

### Slide 35 · 课后即刻行动

![Slide 35：课后立即登录 Ed 论坛问候并浏览课程官网](/assets/slides/lec01/slide-35.jpg)

利用本节课剩余的时间，完成以下两件事：
1. 登录课程 **Ed 论坛**发帖打个招呼：`https://edstem.org/us/courses/101618/discussion/8203601`
2. 浏览课程官方主页获取讲义与最新安排：`https://dlsyscourse.org/`
