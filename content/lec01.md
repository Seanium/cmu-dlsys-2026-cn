本讲为卡内基梅隆大学（CMU）**10-414 / 10-714：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现，2026 年秋季学期）**的第一讲，由 **Tim Dettmers** 与 **Tianqi Chen（陈天奇）** 共同开设（本讲由 Tim Dettmers 于 8 月 25 日主讲）。课程围绕“为什么要学习深度学习系统”以及“本学期的课程架构、Needle 框架开发路线与教学规范”展开，为全学期从零构建类 PyTorch 深度学习框架奠定全景框架。

## 课程目标与核心大纲（Slides 1–4）

本讲包含两大核心部分：
1. **为什么要学习深度学习系统？（Why study deep learning systems?）**
2. **课程信息与教学安排（Course info and logistics）**

### 课程核心宗旨（Slide 4）

本课程旨在系统性地介绍现代深度学习系统的底层运作机理：
- 你将深入学习现代深度学习系统的核心基础概念，包括**自动微分（Automatic Differentiation）**、**神经网络架构（Neural Network Architectures）**、**优化算法（Optimization）**，以及在 **GPU 等硬件平台上的高效算子执行（Efficient Operations on Systems like GPUs）**。
- 为了将理论真正落到实处，在整个学期的系列编程作业中，你将**从零构建（from scratch）一个名为 Needle 的深度学习库**——其设计与 PyTorch 大致相似——并直接在自己编写的框架上实现各类主流深度学习架构。

---

## 为什么学习深度学习与深度学习系统？（Slides 5–17）

### 深度学习改变世界的关键里程碑（Slides 5–6）

过去十余年间，深度学习在视觉、博弈、生成、科学计算与自然语言领域接连实现历史性突破：

![Lecture 1 Slide 5：深度学习早期三大里程碑——AlexNet（2012 ImageNet 分类与 Top-5 概率分布）、AlphaGo（2016 击败围棋世界冠军李世石）与 StyleGAN（2018 高保真人脸生成）](/assets/images/lec01_s05.png)

- **早期标志性突破（Slide 5）**：
  - **AlexNet（Krizhevsky et al., 2012）**：在 ImageNet 大规模图像分类竞赛中取得决定性胜利，展示深度卷积神经网络结合 GPU 训练的威力。
  - **AlphaGo（Silver et al., 2016）**：结合深度神经网络与蒙特卡洛树搜索，在 2016 年 3 月击败人类围棋顶级棋手李世石（Lee Se-dol）。
  - **StyleGAN（Karras et al., 2018）**：能够合成难以与真实照片区分的高分辨率人脸图像。
- **近期大爆发与生成式 AI 时代（Slide 6）**：
  - **AlphaFold 2（Jumper et al., 2021）**：以原子级精度破解困扰生物学界半个世纪的蛋白质三维结构预测难题。
  - **ChatGPT（OpenAI et al., 2022）**：将大语言模型（LLM）推向全球大众视野，重塑人机交互与知识生产方式。
  - **Stable Diffusion（Rombach et al., 2022）**：推动开源文生图扩散模型爆发（讲义展示的示例提示词为：*"A dog dressed as a university professor nervously preparing his first lecture of the semester, 10 minutes before the start of class. Oil painting on canvas."*——“一只装扮成大学教授的狗，在开课前 10 分钟紧张地准备新学期的第一堂课。布面油画风格。”）。

### 不止属于“巨头”：社区驱动的系统创新（Slides 7–8）

深度学习系统的前沿突破并非大科技公司专属，大量极具影响力的基础设施源自个人研究者与开源社区：

| 开源项目 / 框架 | 主要作者与年份 | 代码仓库 | 核心定位 |
| :--- | :--- | :--- | :--- |
| **PyTorch Image Models (`timm`)** | Ross Wightman (2021) | `https://github.com/huggingface/pytorch-image-models` | 视觉预训练模型与高效训练管线的社区标准库 |
| **`llama.cpp`** | Georgi Gerganov (2023) | `https://github.com/ggerganov/llama.cpp` | 纯 C/C++ 编写、支持多端侧硬件与低比特量化的 LLM 推理引擎 |
| **`bitsandbytes`** | Tim Dettmers (2021) | `https://github.com/bitsandbytes-foundation/bitsandbytes` | 面向 PyTorch 的 8-bit/4-bit 量化与低显存优化器 CUDA 内核库 |
| **`XGrammar`** | Yixin Dong et al. (2025) | `https://github.com/mlc-ai/xgrammar` | 高效的大语言模型结构化输出（受限解码）引擎 |

除此之外，整个深度学习生态还涌现出大量由开源社区主导的底层库与框架（Slide 8）。

### 推动深度学习普及的“最大单一驱动力”（Slide 9）

![Lecture 1 Slide 9：Google Trends“deep learning”搜索热度时间线（2008 年起）——标注 NeurIPS 兴起、AlexNet、Keras、TensorFlow、PyTorch 发布节点与自动微分库驱动假说](/assets/images/lec01_s09.png)

讲义通过 Google Trends 中关键词 `deep learning` 自 2008 年以来的搜索热度曲线，串联了关键时间节点：
1. **2008–2009 年前后**：深度学习开始在 NeurIPS 学术会议上获得关注（Deep learning gains traction at NeurIPS）；
2. **2012 年 8 月前后**：**AlexNet** 问世，搜索热度开始缓慢爬升；
3. **2015 年**：**Keras** 发布，随后 **TensorFlow** 发布，热度曲线出现明显拐点；
4. **2016 年末 / 2017 年初**：**PyTorch** 发布，随后搜索热度陡峭飙升并长期维持高位（峰值 100）；
5. **曲线末端标注 `(Uh oh?)`**：近年来“deep learning”这一搜索词的热度有所回落（很大程度上源于公众与产业界词汇向 LLM、GenAI 等新术语迁移）。

基于这一趋势，课程提出了一个**“颇具争议性（？）的论断（Controversial (?) claim）”**：
> **推动深度学习实现大规模普及的单一最大驱动力，正是易用的自动微分（Automatic Differentiation）库的诞生。**

### 学习深度学习系统的三大核心理由（Slides 10–12）

#### 理由一：构建深度学习系统（Slide 10）
- 尽管 TensorFlow 与 PyTorch 目前在深度学习库中占据主导地位，但这一领域的技术版图依然**高度流动且充满变数**（例如 **JAX** 的快速崛起）。
- 未来你可能会投身于现有主流框架的研发（几乎所有主流框架均已开源），或者针对特定领域任务打造全新的专用框架。
- 本课程（配合后续工程实践）将为你具备构建深度学习系统的核心能力打下坚实基础。

#### 理由二：更高效地使用现有系统（Slide 11）
- 深入理解现有深度学习框架的内部机制，能够让你以远高于普通用户的效率驾驭这些工具。
- 当你想让自己设计的非标准自定义算子/网络层在 TensorFlow 或 PyTorch 中运行得**快得多**时，你必须理解这些操作在底层是如何调度与执行的。
- 掌握深度学习系统知识是一种**“超能力（superpower）”**，能让你以更高效率推进并实现自己的科研目标。

#### 理由三：深度学习系统本身极具乐趣（Slide 12）
- 尽管现代框架表面上看起来庞大而复杂，但深度学习系统背后最核心的底层算法——**自动微分（Automatic Differentiation）+ 基于梯度的优化（Gradient-Based Optimization）**——实际上极其简洁。
- 不同于操作系统等动辄数百万行代码的系统软件，你完全可以用**不到 2000 行（紧凑）代码**写出一个“像样”的深度学习库。
- 当你第一次亲手完成自己的自动微分引擎，并惊讶地发现自己甚至不需要知道如何在纸面上推导二阶导数公式，就能直接求出**“梯度的梯度（gradient of a gradient）”**时，那种顿悟的乐趣无与伦比。

### 深度学习研发范式的演进历程（Slides 13–16）

讲义用四张对比图（均标注 *Based on real story*，源自真实研发经历）勾勒了深度学习系统如何重塑算法研究者的生产力：

| 研发阶段 | 研究者与模型/数据/算力的交互形态 | 典型代码规模 | 典型研发耗时 | 核心变化 |
| :--- | :--- | :--- | :--- | :--- |
| **十年前（Slide 13）** | 研究者直接对接 ML Models（ResNet、Transformer 等）、Data 与 Compute，缺乏现代框架抽象 | **约 44,000 行代码** | **6 个月** | 手工编写大量底层前向/反向传播与硬件对接代码 |
| **现代框架时代（Slide 14）** | 在研究者与模型/数据/算力之间引入 **Deep learning systems** 抽象层 | **约 100 行代码** | **数小时** | 自动微分、标准算子库与硬件加速被封装为高层原语 |
| **AI 编程智能体时代（Slide 15）** | 研究者结合 **Coding Agents** 与 **Deep learning systems** 协同开发 | **约 500 行代码** | **从数小时缩短至数分钟（Minutes）** | 智能体自动生成样板代码、实验脚本与测试，迭代极速加快 |
| **持续演进的未来（Slide 16）** | 面对**更大规模的模型**（FLUX、DeepSeek、GPT-5）、**海量高质量数据**（LAION、WikiText、Internet）与**更多元异构的算力**（More diverse Compute） | 持续演进 | 持续压缩 | 下一代 **Deep learning systems ?** 必须应对规模扩张与硬件碎片化的双重挑战 |

### 深度学习系统的四大核心组成要素（Slide 17）

贯穿本学期的全部内容，均围绕现代深度学习系统的四大核心技术要素展开：
1. **张量算子组合（Tensor Composition）**：通过组合多个张量操作来构建现代机器学习模型；
2. **算子序列变换（Automatic Differentiation）**：对一系列计算操作执行程序变换，即自动微分；
3. **专用硬件加速（Hardware Acceleration）**：借助 GPU 等专用硬件高效加速张量计算；
4. **多后端与多算子扩展（Extensibility）**：灵活扩展以支持更多样的硬件后端与更丰富的算子集合。

---

## 授课教师、学习目标与课程架构（Slides 18–26）

### 授课教师（Slides 19–20）

![Lecture 1 Slide 19：授课教师陈天奇（Tianqi Chen）简介——CMU SCS / Catalyst 教授，OctoML 与 NVIDIA 业界经历，TVM / MXNet / XGBoost 创始人，以及热爱烹饪美食的一面](/assets/images/lec01_s19.png)

- **Tianqi Chen（陈天奇）**（个人主页：`https://tqchen.com/`）：
  - **学术职位**：卡内基梅隆大学计算机科学学院（CMU School of Computer Science）教授，Catalyst 研究组核心成员。
  - **业界经历（过往与当前）**：OctoML、NVIDIA。
  - **代表性机器学习系统**：Apache **TVM**、Apache **MXNet**、dmlc **XGBoost** 的主要创建者。
  - **生活一面**：热衷下厨的烹饪爱好者与美食家（Cook and Foodie）。

![Lecture 1 Slide 20：授课教师 Tim Dettmers 简介——CMU MLD / CSD / Catalyst 与 Ai2 成员，bitsandbytes、QLoRA 及 4-bit/8-bit 量化作者，以及速滑轮滑爱好](/assets/images/lec01_s20.png)

- **Tim Dettmers**：
  - **学术与研究机构**：CMU 机器学习系（Machine Learning Department）、计算机科学系（Computer Science Department）、Catalyst 研究组成员，同时任职于艾伦人工智能研究所（Ai2）。
  - **代表性工作**：**bitsandbytes**、**QLoRA**，以及 **4-bit 与 8-bit 量化**方法的核心作者。
  - **生活一面**：轮滑速滑爱好者。

### 课程学习目标（Slide 21）

学完本课程后，你将能够：
1. **透彻理解现代深度学习库的底层原理**，涵盖自动微分、基于梯度的优化等核心机制；
2. **真正从零实现主流深度学习架构**，包括多层感知机（MLPs）、卷积神经网络（ConvNets）、循环神经网络（RNNs）与 Transformer；
3. **理解 GPU 等硬件加速器在现代深度学习架构背后的底层工作原理**，并能够亲手编写高度优化的高性能代码。

### 课程主题安排（Slide 22）

完整讲义与日程安排发布于课程官网：`https://dlsyscourse.org`。全学期涵盖的核心主题包括：
- 机器学习基础复习与背景知识（ML refresher / background）
- 自动微分（Automatic differentiation）
- 全连接网络（Fully connected networks）
- 优化算法（Optimization）
- 神经网络库抽象与实现（NN libraries）
- 卷积神经网络（ConvNets）
- 硬件与 GPU 加速（Hardware and GPU acceleration）
- 序列模型（Sequence models）
- 大模型训练（Training large models）
- Transformer 与注意力机制（Transformers + attention）
- 生成模型（Generative models）

正如课程标题 *Algorithms and Implementation* 所示，课程讲授通常交替拆分为**“算法原理课（algorithm lectures）”**与**“工程实现课（implementation lectures）”**，或在部分主题中合二为一。

### 先修知识要求（Slide 23）

修读本课程需要熟练掌握以下背景知识：
- **系统编程（Systems programming）**：例如 CMU 15-213（计算机系统导论）水平；
- **线性代数（Linear algebra）**：例如 CMU 21-240 或 21-241 水平；
- **其他数学基础**：微积分、概率论与基本数学证明；
- **编程语言与工程能力**：熟练掌握 **Python** 与 **C++** 开发；
- **机器学习基础**：具备基本的 ML 先修经验。

如果不确定自身基础是否达标，可以与任课教师交流，或直接查看当日发布的 **Homework 0**——选修本课前，你应当对 HW0 中涉及的所有概念感到熟悉。

### 课程组成、成绩评定与授课形式（Slides 24–26）

#### 四大组成部分与评分权重（Slide 24）
本课程包含四大核心环节，充分参与全部环节才能获得完整收益：
1. 课堂讲授（Class lectures）
2. 个人编程作业（Programming-based individual homeworks）
3. 小组期末项目（Group final project）
4. 课程论坛互动讨论（Interaction / discussion in course forum）

**成绩评定比例**：
- **编程作业（Homework）**：**45%**
- **期末项目（Final Project）**：**45%**
- **课堂参与（Class Participation）**：**10%**

#### 课堂讲授安排（Slide 25）
- **时间与地点**：每周二、周四（TR）11:00–12:20，教室 DH 2315。
- **授课形式**：融合幻灯片讲解、数学笔记/公式推导，以及现场代码演示（live coding illustration）。
- **录播与资料**：课堂将录制视频但不提供实时直播；往期课程的大多数公开视频录像（YouTube）持续开放供参考；每讲幻灯片会在课前发布至课程官网。

#### 线下轮换出席机制（In-person Rotation Schedule，Slide 26）
- 课程采用**线下轮换制（In-person Rotation, IPR）**：每次由一半学生到场线下听课，请密切关注课程论坛上的分组通知。
- 欢迎其他同学到场旁听，但必须优先将座位让给当次被分配到该时段的同学。
- 随着开学后选课人数趋于稳定，课程组希望绝大多数愿意线下出席的同学都能获得座位。

---

## 编程作业、期末项目与论坛参与（Slides 27–29）

### 编程作业体系（Slide 27）
- 全学期包含 **4 次正式编程作业（HW1–HW4）**，外加 1 次用于背景复习与能力自测的 **Homework 0**。
- 所有作业均须**个人独立完成**（具体规范见下文协作政策）。
- 作业完全以代码开发为核心：循序渐进地打造类 PyTorch 深度学习框架 **Needle**，涵盖：
  - 自动微分引擎（Automatic differentiation）；
  - 基于梯度的模型优化（Gradient-based optimization）；
  - 卷积、循环结构、自注意力等标准算子支持；
  - 手工编写的 **CPU 与 GPU 高效线性代数后端**。
- 作业将采用课程组自研的自动评测系统（autograder）进行评分（下一讲将演示具体使用方法）。

### 期末项目（Slide 28）
- 期末项目须以 **2–3 人小组**形式完成（**严格限定 2–3 人**，不允许 1 人单干或 4 人组队）。
- 项目内容要求在 **Needle 框架内**开发一项实质性的新功能，或在 Needle 中实现一种新的模型架构（**必须基于 Needle 实现，不得直接使用 PyTorch 或 TensorFlow 完成项目**）。
- 在项目提案（proposal）与组队截止日期前，课程组将发布一份可选课题/灵感清单。

### 课程论坛与参与分（Slide 29）
- 课程使用 **Ed 论坛**作为讨论与交流空间（选课同学应已收到邀请邮件；若未收到，请联系 Nichelle Phillips）。
- **10% 的课堂参与成绩**依据 Ed 论坛活跃度评定：在整个学期内至少参与 **5 次讨论**（包括围绕作业展开的技术讨论等）即可获得满分。
- 全班论坛讨论贡献**排名前 5（Top 5）**的同学还将获得额外的参与加分（extra credit）。

---

## 协作政策、生成式 AI 使用指南与身心健康（Slides 30–35）

### 协作政策（Slide 30）
- 所有提交的内容（包括编程作业与期末项目的代码及书面报告）都必须由你本人（或项目小组成员）原创完成。
- 与此同时，课程允许并**鼓励**你与同学以及在课程论坛上讨论作业思路。
- 虽然自由讨论会带来潜在的抄袭风险，但请务必遵循**“理性人原则（reasonable person principle）”**：可以充分讨论思路与问题，但绝不要直接共享答案。

### 生成式 AI 使用政策（Slide 31）
- 本课程**允许使用生成式 AI 工具**（例如 Claude Code、Codex CLI、Cursor 等）编写代码，且无需在提交物中引用或注明代码来自这些工具。
- 但你必须对 AI 工具生成的所有内容**负最终责任**，包括其中潜藏的任何逻辑缺陷或 Bug。
- **更重要的是**：当你借助 AI 工具完成作业时，你必须对自己**真正学到了多少**负责。
- 授课教师**强烈建议不要使用任何 AI 工具来完成 HW0**：HW0 是一次热身自测作业（坦白说，现代 AI 工具可以轻松代做），但如果你无法独立完成 HW0，后续课程——尤其是期末项目——将会变得异常艰难。

### 借助 AI 编程智能体高效学习的 7 阶段方法（Slide 32）

针对 Claude Code、Codex CLI 等编程智能体，讲义给出了一套系统化的多阶段协同学习流程：
1. **资料收集与概念扫盲**：从网络和已有参考实现中收集相关资料；若对作业中的某些部分不理解，先让 ChatGPT 等工具为你解释清楚原理；
2. **上下文知识注入**：将整理好的关键知识写入工作环境（如 `.md` 文档、提示词 prompt 以及相关图表/图片）；
3. **求解与强化测试**：完成作业实现，并要求编程智能体编写**超越现有评测集**的软件测试，以更严格地验证正确性；
4. **深度追问与记录沉淀**：与编程智能体多轮互动，彻底搞懂代码实现的每一处细节，并将对话中的核心技术细节整理写入环境文档；
5. **以考代学（Quiz 生成）**：复用第 1–4 步的上下文，让智能体基于你的代码实现与技术讨论为你设计一份测验（Quiz），专门检验你的理解深度；
6. **高标准自检与查漏补缺**：力争在测验中达到 **90% 以上的正确率**，随后逐行精读代码，排查是否存在任何理解盲区；
7. **持续迭代验证**：继续生成更多有针对性的思考题与追问，反复夯实理解。

### 警惕 AI 工具导致的低效学习信号（Slide 33）
- **认知天花板效应**：AI 工具的表现往往只比使用者自身的理解高出一点点；如果自身基础薄弱，在复杂的期末项目中仍会陷入困境。
- **精通（Mastery）不可替代**：要在深度学习系统领域立足并开展工作，必须达到真正的“精通”，而盲目依赖 AI 工具恰恰会阻碍精通的形成。
- **“为什么（Why）”检验**：如果你无法回答关于设计与实现的“为什么”类问题，就应当立刻放慢 AI 工具的使用节奏，开展一次深度专项学习来补足理解。
- **细节检验**：如果你无法解释具体实现细节——表现为**无法调试定位问题**，或**无法在写代码前清晰描述正确方案应当长什么样**——就说明你的理解过于肤浅。

### 学生身心健康提示（Slide 34）
- CMU 以及本课程这类高强度硬核系统课本身压力巨大。
- 根据授课团队的长期经验，绝大多数**学术诚信违规事件**并非蓄意为之，而是在高压环境下、走投无路时做出的绝望决定。
- 千万不要让事态恶化到这一步（甚至更糟的境地）：一旦发现有任何情况开始影响你正常修读课程，请**提前主动联系教授或助教（TAs）**。
- **切勿为了这门课牺牲生活质量**：务必留出充足的时间保证睡眠、健康饮食、体育锻炼，并与朋友家人保持社交与陪伴。

### 课后即刻行动（Slide 35）
1. 登录课程 Ed 论坛打个招呼：`https://edstem.org/us/courses/101618/discussion/8203601`
2. 浏览课程官方网站获取讲义与作业日程：`https://dlsyscourse.org/`
