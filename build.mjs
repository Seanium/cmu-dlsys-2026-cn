import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',  slug: '',      part: 'Overview', short: '课程总览与 Needle 架构',   title: 'CMU 10-414 / 10-714：Deep Learning Systems（Fall 2026 中文双版本）', subtitle: 'Tim Dettmers & Tianqi Chen 2026 秋季最新讲义：24 讲逐讲精研 + HW0–HW4 Needle 框架全源码剖析', group: '课程总览' },
  { file: 'lec01.md',  slug: 'lec01', part: 'Lec 01',   short: 'L01 导论与课程全景',       title: 'Lecture 01：深度学习系统导论与课程架构',                            subtitle: '为什么从零构建 DL 框架、三大支柱（算法/系统/硬件）与 Needle 路线图', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec02.md',  slug: 'lec02', part: 'Lec 02',   short: 'L02 ML 复习与 Softmax',    title: 'Lecture 02：机器学习基础复习与 Softmax 回归',                       subtitle: '交叉熵损失、矩阵化梯度推导、数值稳定性（Log-Sum-Exp）与小批量 SGD', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec03.md',  slug: 'lec03', part: 'Lec 03',   short: 'L03 手写网络与反向传播',   title: 'Lecture 03：手动构建多层神经网络与反向传播',                        subtitle: '两层 ReLU MLP 矩阵链式法则、维度对齐检查与计算图前驱直觉', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec04.md',  slug: 'lec04', part: 'Lec 04',   short: 'L04 自动微分（AD）原理',   title: 'Lecture 04：自动微分——前向模式与反向模式 AD',                       subtitle: 'DAG 计算图、Adjoint（伴随量）、反向拓扑遍历与扩展计算图求高阶导', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec05.md',  slug: 'lec05', part: 'Lec 05',   short: 'L05 AD 现场代码实现',      title: 'Lecture 05：自动微分现场实现（Needle Autograd Notebook）',          subtitle: 'Value / Op / Tensor 类设计、Lazy Evaluation 与 compute_gradient_of_variables', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec06.md',  slug: 'lec06', part: 'Lec 06',   short: 'L06 优化算法与初始化',     title: 'Lecture 06：全连接网络、初始化与现代优化器',                        subtitle: 'Kaiming/Xavier 方差保持、Momentum、Nesterov、Adam 与 Weight Decay', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec07.md',  slug: 'lec07', part: 'Lec 07',   short: 'L07 神经网络库抽象设计',   title: 'Lecture 07：深度学习框架与神经网络库模块化抽象',                    subtitle: 'Module / Parameter / Optimizer / Dataset / DataLoader 架构解耦设计', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec08.md',  slug: 'lec08', part: 'Lec 08',   short: 'L08 归一化与 Dropout',     title: 'Lecture 08：归一化（BatchNorm/LayerNorm）、残差连接与正则化',        subtitle: '训练/推理统计量分离、梯度流方差稳定与 Inverted Dropout 实现', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec09.md',  slug: 'lec09', part: 'Lec 09',   short: 'L09 NN 库现场实现',        title: 'Lecture 09：神经网络库现场实现（Needle `nn` 模块 Notebook）',       subtitle: '手写 Module 参数递归收集、Linear/ReLU/Sequential 与端到端训练循环', group: '模块 I · 自动微分与神经网络库（L01–L09）' },
  { file: 'lec10.md',  slug: 'lec10', part: 'Lec 10',   short: 'L10 硬件加速与线性代数',   title: 'Lecture 10：线性代数硬件加速——缓存、向量化与分块矩阵乘',            subtitle: '多级 Cache 局部性、SIMD 向量化、寄存器分块与 C++ GEMM 优化阶梯', group: '模块 II · 硬件加速与 GPU 后端（L10–L14）' },
  { file: 'lec11.md',  slug: 'lec11', part: 'Lec 11',   short: 'L11 卷积神经网络',         title: 'Lecture 11：卷积神经网络系统——Im2col、Padding 与 Stride',           subtitle: '多通道卷积张量布局（NHWC vs NCHW）、矩阵乘降维与卷积反向传播推导', group: '模块 II · 硬件加速与 GPU 后端（L10–L14）' },
  { file: 'lec12.md',  slug: 'lec12', part: 'Lec 12',   short: 'L12 GPU 架构与并行加速',   title: 'Lecture 12：GPU 硬件加速——SIMT、Shared Memory 与 CUDA 编程',       subtitle: 'Grid/Block/Thread 映射、Warp 调度、共享内存协作分块与线程粗化', group: '模块 II · 硬件加速与 GPU 后端（L10–L14）' },
  { file: 'lec13.md',  slug: 'lec13', part: 'Lec 13',   short: 'L13 硬件加速现场实现',     title: 'Lecture 13：硬件加速与 NDArray 后端现场实现（Notebook）',           subtitle: 'Stride 视图零拷贝（transpose/reshape/broadcast）、Compact 与 C++/CUDA 绑定', group: '模块 II · 硬件加速与 GPU 后端（L10–L14）' },
  { file: 'lec14.md',  slug: 'lec14', part: 'Lec 14',   short: 'L14 卷积网络现场实现',     title: 'Lecture 14：卷积算子与 Im2col Strided 现场实现（Notebook）',        subtitle: '基于 `as_strided` 零复制构建 6D 滑窗张量并映射至高效矩阵乘法', group: '模块 II · 硬件加速与 GPU 后端（L10–L14）' },
  { file: 'lec15.md',  slug: 'lec15', part: 'Lec 15',   short: 'L15 序列建模与 RNN/LSTM',  title: 'Lecture 15：序列建模、RNN 与 LSTM 系统实现',                        subtitle: 'BPTT 展开计算图、梯度爆炸/消失、门控状态传递与隐状态显存占用', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec16.md',  slug: 'lec16', part: 'Lec 16',   short: 'L16 序列建模现场实现',     title: 'Lecture 16：RNN / LSTM 现场代码实现（Notebook）',                   subtitle: '从单步 RNNCell/LSTMCell 到多层序列前向与截断反向传播实现', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec17.md',  slug: 'lec17', part: 'Lec 17',   short: 'L17 Transformer 与自回归', title: 'Lecture 17：Transformer 架构与自回归语言模型',                      subtitle: 'Scaled Dot-Product Attention、多头并行、因果掩码、位置编码与 KV Cache', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec18.md',  slug: 'lec18', part: 'Lec 18',   short: 'L18 Transformer 现场实现', title: 'Lecture 18：Transformer 现场代码实现（Slides + Notebook）',         subtitle: '批量多头注意力张量变换、Pre-Norm Transformer Block 与自回归解码验证', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec19.md',  slug: 'lec19', part: 'Lec 19',   short: 'L19 大模型分布式训练',     title: 'Lecture 19：大模型训练系统——显存优化与分布式并行',                  subtitle: 'Activation Checkpointing、混合精度、数据并行、流水并行与张量并行', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec20.md',  slug: 'lec20', part: 'Lec 20',   short: 'L20 生成模型（GAN/Diff）', title: 'Lecture 20：深度生成模型系统——GAN、VAE 与扩散模型',                 subtitle: '生成目标函数、重参数化技巧、去噪扩散步长采样与计算瓶颈剖析', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec21.md',  slug: 'lec21', part: 'Lec 21',   short: 'L21 生成模型现场实现',     title: 'Lecture 21：生成模型现场代码实现（Notebook）',                      subtitle: '在 Needle 框架内完整实现生成网络训练循环与梯度分离控制', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec22.md',  slug: 'lec22', part: 'Lec 22',   short: 'L22 预训练模型定制微调',   title: 'Lecture 22：预训练模型定制——PEFT / LoRA 与模型适配系统',            subtitle: '低秩适配矩阵分解、显存节省账本、量化微调（QLoRA）与多租户服务', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec23.md',  slug: 'lec23', part: 'Lec 23',   short: 'L23 模型编译与高效部署',   title: 'Lecture 23：模型部署、机器学习编译与推理优化',                      subtitle: '图编译（TVM/Relax）、权重量化、端侧/云端 LLM 推理引擎与内存规划', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'lec25.md',  slug: 'lec25', part: 'Lec 25',   short: 'L25 前沿趋势与课程总结',   title: 'Lecture 25：深度学习系统前沿方向与全课程回顾',                      subtitle: '从手写 Needle 到生产级 AI Infra：编译、低精度、推理与开源生态展望', group: '模块 III · 序列、Transformer 与大模型（L15–L25）' },
  { file: 'hw0.md',    slug: 'hw0',   part: 'HW 0',     short: 'HW0 Softmax 与 C++ 扩展',  title: 'HW0 源码精解：NumPy / C++ Softmax 回归与两层 MLP',                  subtitle: 'pybind11 绑定、MNIST 二进制解析、数值稳定 Softmax 与 C++ 矩阵梯度实现', group: '模块 IV · Needle 官方源码作业（HW0–HW4）' },
  { file: 'hw1.md',    slug: 'hw1',   part: 'HW 1',     short: 'HW1 Needle 自动微分引擎',  title: 'HW1 源码精解：从零构建 Needle 自动微分（Autograd）引擎',            subtitle: '拓扑排序（DFS）、Tensor 算子前向/反向规则与反向传播图构建全剖析', group: '模块 IV · Needle 官方源码作业（HW0–HW4）' },
  { file: 'hw2.md',    slug: 'hw2',   part: 'HW 2',     short: 'HW2 神经网络库与优化器',   title: 'HW2 源码精解：Needle `nn`、`optim`、`init` 与 `data` 全栈实现',    subtitle: 'Kaiming/Xavier 初始化、LayerNorm/BatchNorm、SGD/Adam 与 CIFAR/MNIST 训练', group: '模块 IV · Needle 官方源码作业（HW0–HW4）' },
  { file: 'hw3.md',    slug: 'hw3',   part: 'HW 3',     short: 'HW3 C++ & CUDA NDArray',   title: 'HW3 源码精解：手写 C++ 与 CUDA `NDArray` 高性能算子后端',           subtitle: 'Stride/Offset 视图系统、Aligned C++ Tiled GEMM 与 CUDA Shared Memory 分块', group: '模块 IV · Needle 官方源码作业（HW0–HW4）' },
  { file: 'hw4.md',    slug: 'hw4',   part: 'HW 4',     short: 'HW4 CNN/RNN/Transformer',  title: 'HW4 源码精解：基于自研 CUDA 后端实现 ResNet9、LSTM 与语言模型',     subtitle: 'Dilate/Conv 算子、RNN/LSTM 序列层、PTB 语言模型与端到端深度网络集成', group: '模块 IV · Needle 官方源码作业（HW0–HW4）' }
];

const UPSTREAM_URL = 'https://dlsyscourse.org/';
const REPO_URL = 'https://github.com/Seanium/cmu-dlsys-2026-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '讲义精译版'} · CMU DLSys 2026</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">CMU DLSys (Fall 2026)<span>${isGuide ? '交互精学版' : '讲义精译版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">讲义精译版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">课程官网 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '讲义精译版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原课：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">CMU 10-414 / 10-714 (Fall 2026) ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至讲义精译版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一节 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一节 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
