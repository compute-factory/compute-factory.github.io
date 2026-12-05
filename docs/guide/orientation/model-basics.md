---
title: 模型基础知识
description: 从 Qwen3-0.6B 的真实架构出发，按词嵌入、注意力、前馈网络及输出采样四层，系统拆解完整数学公式、基础运行机制与张量维度流转。
---

# 模型基础知识

读完前两章后，你已经知道大语言模型会把文本切分成一串词元（Token）编号，并在推理阶段逐个预测下一个词元；也知道生产环境里的推理系统必须围绕显存容量与读写速度做优化。但如果不掀开模型外壳，看清一串整数编号在模型内部究竟经历了哪些矩阵运算、每一步的数据长什么形状，后续面对显存占用估算、缓存管理或并行切分时，就很难把系统问题对应到具体的计算层。

本章以开源模型 **Qwen3-0.6B**（[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)）的真实结构为蓝本，固定使用同一句 6 词元中文输入「大语言模型推理的核心是」，先给出整座模型的全局架构与四层拆分，再为每一层单独开章，从输入出发写出完整的数学定义与计算公式，并在对应定义下附带可展开的简洁计算实例，随后展开该层的核心机制。读完这一章，你将具备读懂任意开源大模型配置文件与前向计算路径的最小数学基础。

## 整体架构拆解

把一个真实大语言模型的权重和代码摊开，它并不是一座不可拆解的整体，而是由四类功能明确的基础层首尾相连组装而成。先看清整座模型的宏观骨架，再统一全章通用的张量维度记法，后面逐层拆解时就能随时对号入座。

### 四层架构速览

**以 `Qwen3-0.6B` 为代表的现代主流大语言模型采用仅解码器（Decoder-Only）架构，整条前向计算路径可拆解为「词嵌入层 → 注意力层 → 前馈网络层 → 输出采样层」四个核心部分。**

原始 Transformer（[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)）由编码器与解码器两部分组成，据此衍生出三类路线：与**仅解码器架构**（Decoder-Only Architecture）相对的，是只保留编码器、擅长文本分类与检索的**仅编码器架构（Encoder-Only，如 BERT）**，以及同时保留两者的**编码器-解码器架构（Encoder-Decoder，如 T5）**。仅解码器架构只保留解码器堆栈，每次基于已有上文逐词预测下一个词元，结构最简洁统一，已成为现代通用大语言模型的主流形态。依据 `Qwen/Qwen3-0.6B` 官方配置与 PyTorch 模块树（`Qwen3ForCausalLM`）绘制的完整前向架构如下：

![Qwen3-0.6B 真实前向结构与统一维度口径](/images/orientation/model-basics/qwen3-architecture-overview.svg)

*图 1：`Qwen3-0.6B`（`Qwen3ForCausalLM`）完整前向结构、四层拆分与统一维度口径。依据官方模型配置绘制，来源：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)。*

对照图 1 从上到下，整座模型的四类核心层各司其职（这里先建立全局轮廓，具体公式与运行机制留在后续四章逐一展开）：

1. **词嵌入层（Embedding）**：位于图 1 阶段 1，负责把输入的离散整数编号 `input_ids` 查表转换成连续的浮点向量，让文本进入数值计算空间。
2. **注意力层（Self-Attention）**：位于图 1 阶段 2 上半部蓝色区域，负责在引入位置信息的前提下让序列中不同位置的词元互相交换信息，把前文语境汇聚到当前词元。
3. **前馈网络层（MLP / FFN）**：位于图 1 阶段 2 下半部紫色区域，负责对每个词元的向量独立做升维非线性加工；<mark>注意力层与前馈网络层配上残差连接与层归一化组成一个解码器块（Decoder Layer），在 `Qwen3-0.6B` 中连续重复堆叠 28 次</mark>。
4. **输出采样层（LM Head + Sampling）**：位于图 1 阶段 3，负责把最后一层输出的隐藏向量投影回整个词表的分数，再经概率化与采样选出下一个词元（本例为 `'基于'`）。

::: details 点击展开：Qwen3-0.6B 真实 PyTorch 模块树对照
在 Python 中加载 `Qwen/Qwen3-0.6B` 并执行 `print(model)`，可以直接看到与图 1 一一对应的四层模块定义（已添加中文注释）：

```text
Qwen3ForCausalLM(
  (model): Qwen3Model(
    (embed_tokens): Embedding(151936, 1024)                 # 第 1 部分：词嵌入层
    (layers): ModuleList(
      (0-27): 28 x Qwen3DecoderLayer(                       # 28 层同构解码器块
        (self_attn): Qwen3Attention(                        # 第 2 部分：注意力层
          (q_proj): Linear(in_features=1024, out_features=2048, bias=False)
          (k_proj): Linear(in_features=1024, out_features=1024, bias=False)
          (v_proj): Linear(in_features=1024, out_features=1024, bias=False)
          (o_proj): Linear(in_features=2048, out_features=1024, bias=False)
          (q_norm): Qwen3RMSNorm((128,), eps=1e-06)
          (k_norm): Qwen3RMSNorm((128,), eps=1e-06)
        )
        (mlp): Qwen3MLP(                                    # 第 3 部分：前馈网络层
          (gate_proj): Linear(in_features=1024, out_features=3072, bias=False)
          (up_proj): Linear(in_features=1024, out_features=3072, bias=False)
          (down_proj): Linear(in_features=3072, out_features=1024, bias=False)
          (act_fn): SiLUActivation()
        )
        (input_layernorm): Qwen3RMSNorm((1024,), eps=1e-06)
        (post_attention_layernorm): Qwen3RMSNorm((1024,), eps=1e-06)
      )
    )
    (norm): Qwen3RMSNorm((1024,), eps=1e-06)                # 输出前最终归一化
    (rotary_emb): Qwen3RotaryEmbedding()                    # 全局旋转位置编码表
  )
  (lm_head): Linear(in_features=1024, out_features=151936, bias=False)  # 第 4 部分：输出投影头
)
```

对照该结构树读模型的 `config.json`，可以看到 `Qwen3-0.6B` 全部 596,049,920 个唯一参数（BF16 理论显存约 `1136.88 MiB`）完全落在这四类模块中：词嵌入（与输出头共享）占 `26.10%`，28 层注意力占 `29.56%`，28 层前馈网络占 `44.33%`，全部 113 个归一化层仅占 `0.01%`。
:::

### 统一维度口径

**在神经网络计算中，必须严格区分流动中的「激活张量形状」与固定存储的「层权重形状」，并用同一套符号口径贯穿全篇。**

开始阅读公式前，先统一三个最基础的数学对象：

- **向量（Vector）**：排成一列或一行的一维数字数组，形状记为 `[H]`，如单个词元的隐藏表示 `[1024]`。
- **矩阵（Matrix）**：按行和列排布的二维数字表，形状记为 `[M, N]`，模型的线性层权重全是矩阵。
- **张量（Tensor）**：三维及以上的数组。推理时同时处理多条请求、多个词元，因此数据流通常以三维 `[B, S, H]` 或四维 `[B, S, N_q, d_h]` 存在。

全章及全部配图严格遵循图 1 顶部的**双轨维度口径**：

1. **激活张量形状（流动中的数据）**：统一写为 `[符号维度] = [具体数值]`，例如主干隐藏状态 `X: [B, S, H] = [1, 6, 1024]`。
2. **权重参数形状（静止的参数）**：统一按 PyTorch 真实内存存储布局写为 `W: [out, in]`（线性层权重，行数为输出维度、列数为输入维度）或 `γ: [dim]`（归一化缩放向量），例如 `q_proj` 写作 `W: [N_q·d_h, H] = [2048, 1024]`。

下表汇总全章使用的 9 个核心维度符号及其在 `Qwen3-0.6B` 贯穿示例中的取值：

| 符号 | 含义 | `Qwen3-0.6B` 取值 | 所在层级 |
| --- | --- | ---: | --- |
| $B$ | 批大小（Batch Size），同时处理的请求条数 | `1` | 全程激活张量第 0 维 |
| $S$ | 序列长度（Sequence Length），当前输入的词元数 | `6` | 全程激活张量第 1 维 |
| $H$ | 隐藏维度（`hidden_size`），每个词元的向量长度 | `1024` | 贯穿 28 层的主干宽度 |
| $L$ | 解码器层数（`num_hidden_layers`） | `28` | 解码器块重复堆叠次数 |
| $N_q$ | Query 注意力头数（`num_attention_heads`） | `16` | 注意力层查询分支 |
| $N_{kv}$ | Key/Value 头数（`num_key_value_heads`） | `8` | 注意力层键值分支 |
| $d_h$ | 单头维度（`head_dim`），每个注意力头的向量长度 | `128` | 注意力点积与位置旋转 |
| $I$ | 前馈网络中间维度（`intermediate_size`） | `3072` | 前馈网络升维宽度 |
| $V$ | 词表大小（`vocab_size`），模型认识的总词元数 | `151936` | 词嵌入表与输出投影头 |

记住这套符号表，后面看到任何一层公式，都能立刻把符号替换成真实模型的精确数字；<mark>任意权重矩阵的元素总数乘以每个数的字节数（如 BF16 占 2 字节），就是该层在显存里的静态大小</mark>。

## 词嵌入层

分词器把中文句子「大语言模型推理的核心是」切成了 6 个整数编号 `[26288, 102064, 104949, 113272, 104867, 20412]`。整数编号只是词典里的页码，数字 `104949` 并不比 `26288` 语义「大四倍」。模型的第一层——词嵌入层——如何把这些离散页码变成可以参与矩阵运算的浮点向量？

### 词嵌入定义

**词嵌入层（Token Embedding）维护一张形状为 `W: [V, H]` 的浮点数查询表，把每个词元编号直接映射为表中对应下标的那一行向量。**

**词嵌入（Token Embedding）** 为词表里的每一个词元分配一个长度为 $H$ 的可学习坐标向量。设词嵌入权重矩阵为 $W_E \in \mathbb{R}^{V \times H}$，输入批次中第 $t$ 个位置的词元编号为 $\text{id}_t \in \{0, 1, \dots, V-1\}$，记 $e_{\text{id}_t} \in \{0, 1\}^{V}$ 为仅第 $\text{id}_t$ 位为 `1`、其余全为 `0` 的**独热向量（One-Hot Vector）**，则词嵌入的完整映射公式为：

$$X_t = e_{\text{id}_t} W_E = W_E[\text{id}_t,\; :] \in \mathbb{R}^{H} \tag{1}$$

在实际硬件执行中，框架不会真的拿十几万个 `0` 去乘矩阵，而是直接用整数编号当行下标做**显存查表（Table Lookup）**，把形状 `[B, S]` 的整数张量瞬间变成 `[B, S, H]` 的浮点张量。<mark>词嵌入层几乎不消耗浮点算力，它的主要成本是存放 `W: [V, H]` 权重表的静态显存</mark>。

::: details 点击展开：词嵌入查表计算实例
设极小演示词表大小 $V = 5$、隐藏维度 $H = 4$，词嵌入矩阵 $W_E$（`W: [5, 4]`）如下：

| 编号 $\text{id}$ | 词元 | 对应权重行 $W_E[\text{id}, :]$ |
| ---: | --- | --- |
| `0` | `"大"` | `[ 0.2, -0.4,  0.8,  0.1]` |
| `1` | `"模型"` | `[ 0.6,  0.5, -0.2,  0.9]` |
| `2` | `"推理"` | `[-0.3,  0.7,  0.4, -0.5]` |
| `3` | `"是"` | `[ 0.1,  0.0, -0.6,  0.3]` |
| `4` | `"基于"` | `[ 0.8, -0.2,  0.5,  0.4]` |

当输入句子 `"模型 推理"` 转为 `input_ids = [[1, 2]]`（`[B, S] = [1, 2]`）时，直接按编号抽出第 `1` 行和第 `2` 行，拼装得到输出张量 $X$（`[B, S, H] = [1, 2, 4]`）：

$$
X = \begin{bmatrix} W_E[1, :] \\ W_E[2, :] \end{bmatrix} = \begin{bmatrix} 0.6 & 0.5 & -0.2 & 0.9 \\ -0.3 & 0.7 & 0.4 & -0.5 \end{bmatrix}
$$

在真实 `Qwen3-0.6B` 中，输入 `input_ids`（`[1, 6]`）按同样方式从 `W: [151936, 1024]` 中取出 6 行，得到 `X: [B, S, H] = [1, 6, 1024]` 送入第 0 层解码器。
:::

### 权重共享机制

**将输入词嵌入 `embed_tokens` 与模型末端输出头 `lm_head` 绑定到同一份物理权重（Weight Tying），能为小尺寸多语言模型直接省去约四分之一的总显存。**

在图 1 右侧那条贯穿首尾的琥珀色虚线上，标注着 `tie_word_embeddings = True`。现代多语言模型普遍采用 15 万级别的超大词表来缩短中文与代码的词元数，导致单张词嵌入表体积急剧膨胀：

- `embed_tokens` 的权重形状为 `W: [V, H] = [151936, 1024]`，包含 `155,582,464` 个参数（BF16 下占 `296.75 MiB`）。
- 模型末端的 `lm_head` 负责把 `1024` 维隐藏向量投影回 `151,936` 个词表分数，其 PyTorch 权重存储形状同样为 `W: [V, H] = [151936, 1024]`。

既然两张表都在同一套词表空间与隐藏空间之间建立双向映射，`Qwen3-0.6B` 直接让两者指向同一块物理内存地址（实机检查 `embed_tokens.weight.data_ptr() == lm_head.weight.data_ptr()` 返回 `True`）。下表展示了不同参数规模下词嵌入占比的差异：

| 模型 | 词表大小 $V$ | 隐藏维度 $H$ | 单张词嵌入参数 | 占总参数比例 | 权重共享策略 |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-0.6B | 151,936 | 1,024 | 155.58M | 26.10% | `tie_word_embeddings = true`（共享） |
| Qwen2.5-7B | 152,064 | 3,584 | 545.00M | 7.16% | `tie_word_embeddings = false`（独立） |

这张表解释了权重共享的工程分水岭：<mark>对 0.6B 级小模型，不共享权重会让输入输出两张表白白吃掉全模型近一半的容量</mark>；而进入 7B 及更大规模后，中间解码器层成为绝对主体，拆开 `lm_head` 仅多占约 7% 显存，却能换来输出端更高的拟合自由度。

## 注意力层

走出词嵌入层后，张量 `X: [B, S, H]` 里每个位置的向量仍然彼此隔离——句子末尾的 `'是'` 还完全不知道前面出现过 `'大语言模型'` 和 `'推理'`。注意力层一方面通过自注意力打破词元隔离、动态聚合上文语境，另一方面必须依赖位置编码让模型分辨词元的先后顺序。

### 自注意力定义

**自注意力（Self-Attention）从输入隐藏状态 $X$ 出发，先经三个独立线性层投影出查询（$Q$）、键（$K$）、值（$V$），再通过 $Q$ 与 $K$ 的缩放点积计算关联权重并对 $V$ 加权求和，最后经输出线性层投影回主干维度 $H$。**

设当前注意力层的输入为经过前置归一化后的隐藏状态张量 $X \in \mathbb{R}^{B \times S \times H}$（以单条请求计为矩阵 $X \in \mathbb{R}^{S \times H}$），完整前向计算由三步组成（[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)）：

1. **输入线性投影生成 $Q, K, V$**：输入 $X$ 分别乘以三个可学习权重矩阵的转置 $W_Q^{\top}, W_K^{\top}, W_V^{\top}$，生成查询（Query，当前词元想检索什么信息）、键（Key，历史词元提供的匹配标签）和值（Value，历史词元携带的实际语义内容）：

$$
\begin{aligned}
Q &= X W_Q^{\top}, & K &= X W_K^{\top}, & V &= X W_V^{\top}
\end{aligned}
\tag{2}
$$

2. **多头切分与缩放点积因果注意力**：将 $Q, K, V$ 的特征维切分为 $N_q$ 个并行注意力头（每头维度 $d_h$），使不同注意力头在各自独立的子空间内分别计算关联权重（如主语指代、动宾搭配或局部词序）。在每个头 $i$ 内计算点积相似度、除以 $\sqrt{d_h}$ 防止内积方差随维度放大，并叠加**因果掩码（Causal Mask, $M$）**（下三角含对角线为 `0`，上三角为 $-\infty$，保证位置 $t$ 只能看到位置 $\le t$ 的历史词元）：

$$\operatorname{head}_i = \operatorname{softmax}\!\left(\frac{Q_i K_i^{\top}}{\sqrt{d_h}} + M\right) V_i \tag{3}$$

3. **多头拼接与输出投影**：把所有 $N_q$ 个注意力头的输出沿特征维拼接为 `[S, N_q·d_h]`，再乘以输出权重矩阵 $W_O^{\top}$（`W_O: [H, N_q·d_h]`），融合各子空间的上下文特征并使输出张量 $Y$ 精确回归主干维度 `[S, H]`：

$$Y = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_{N_q}) W_O^{\top} \tag{4}$$

公式 (2) 至 (4) 给出了从输入 $X$ 到输出 $Y$ 的完整闭环。<mark>在多头结构上，业界按 Query 头数与 KV 头数的配比衍生出多头注意力（MHA）、分组查询注意力（GQA）和多查询注意力（MQA）等变体</mark>（例如 `Qwen3-0.6B` 采用 `16` 个 Q 头搭配 `8` 个 KV 头的 GQA 形式，并在点积前对 $Q, K$ 施加轻量头维归一化 QK-Norm）；这些变体对推理显存缓存的影响会在后续「推理原理」章节专门展开，本章只需先把握从 $X \to Q/K/V \to Y$ 的统一计算结构。

::: details 点击展开：自注意力矩阵计算实例
设单头演示模型序列长度 $S = 2$（词元 `"模型"` 与 `"推理"`）、隐藏维 $H = 4$、单头维 $d_h = 4$（满足 $\sqrt{d_h} = 2$）。

1. **输入与投影**：输入矩阵 $X \in \mathbb{R}^{2 \times 4}$ 经 $Q = X W_Q^{\top}$、$K = X W_K^{\top}$、$V = X W_V^{\top}$ 投影后得到：
   $$
   Q = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 1 & 1 \end{bmatrix}, \quad
   K = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 1 & 1 & 0 & 1 \end{bmatrix}, \quad
   V = \begin{bmatrix} 1.0 & 0.0 & 0.0 & 2.0 \\ 0.0 & 2.0 & 1.0 & 0.0 \end{bmatrix}
   $$
2. **缩放点积并叠加因果掩码**：
   $$
   \frac{Q K^{\top}}{\sqrt{4}} + M
   = \frac{1}{2}\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} + \begin{bmatrix} 0 & -\infty \\ 0 & 0 \end{bmatrix}
   = \begin{bmatrix} 1.0 & -\infty \\ 0.5 & 1.0 \end{bmatrix}
   $$
3. **逐行 Softmax 得到注意力权重矩阵 $A$**：
   $$
   A = \operatorname{softmax}\!\left(\begin{bmatrix} 1.0 & -\infty \\ 0.5 & 1.0 \end{bmatrix}\right)
   \approx \begin{bmatrix} 1.00 & 0.00 \\ 0.38 & 0.62 \end{bmatrix}
   $$
4. **加权聚合 $V$**：
   $$
   \begin{aligned}
   \operatorname{head} &= A V \\
   &\approx \begin{bmatrix} 1.00 & 0.00 & 0.00 & 2.00 \\ 0.38 & 1.24 & 0.62 & 0.76 \end{bmatrix}
   \end{aligned}
   $$

观察结果矩阵：位置 `0`（`"模型"`）受因果掩码约束只保留自身特征；位置 `1`（`"推理"`）则按 `38% : 62%` 的权重融合了上文 `"模型"` 与自身的值向量。最后再乘以输出矩阵 $W_O^{\top}$ 即可得到本层输出 $Y$。
:::

### 位置编码

**自注意力本身对词元排列顺序完全不敏感；位置编码不是可有可无的插件，而是 Transformer 大语言模型能够理解语序的基础运行机制，现代主流大模型普遍采用旋转位置编码（RoPE）。**

从公式 (2) 和 (3) 可以直接看出一个根本缺陷：把输入句子里 `"模型"` 和 `"推理"` 两行互换，对应的 $Q, K, V$ 也只是同步互换了两行。在不施加位置信息的条件下，自注意力计算的是无序集合上的两两相似度，无法区分「猫追狗」与「狗追猫」——这一性质在数学上称为**置换等变性（Permutation Equivariance）**。因此，必须向模型显式注入词元的顺序信息。

#### 位置编码演进

**自然语言的语义关联取决于词元之间的相对距离，而非它们落在整篇文章的第几个绝对编号；现代大语言模型最终从绝对位置编码全面转向了兼顾相对距离与长上下文能力的 RoPE。**

设想短语「大语言模型推理」：无论它出现在 20 字短句的第 `0` 位，还是出现在长文档的第 `5,000` 位，词元内部的语法搭配和语义依赖完全一致。模型真正需要捕捉的是「`"推理"` 在 `"模型"` 后面紧邻第 1 位」这种**相对距离（Relative Distance）**，而不是死记硬背「第 `5,002` 位和第 `5,003` 位搭配」。依赖绝对位置编号会让模型在不同位置重复学习相同的语法规律，更致命的是推理长度一旦超过训练上限，从未见过的绝对编号（如第 `8,192` 位）完全没有训练信号，模型性能迅速崩溃。

围绕这一需求，位置编码经历了三代演进，最终收敛到 RoPE：

- **绝对位置编码（Absolute Positional Encoding）**：包括原始 Transformer 的**正弦余弦固定编码**（Sinusoidal）与早期 GPT-2 的**可学习绝对位置表（Learned APE）**。做法是在进入第 0 层前，把每个绝对位置编号对应的向量直接加到词嵌入上（$X + P$）。这类方案在现代大语言模型中逐渐被淘汰：一方面，把位置向量硬加进语义向量，会让注意力点积混入大量「内容 × 位置」的交叉噪音；另一方面，绝对位置编号天然不具备平移不变性，超出训练长度后的外推能力极差。
- **显式相对位置偏置（Relative Position Bias，如 T5 Bias、ALiBi）**：不再修改输入词向量，而是直接把相对距离 $n - m$ 换算成一个标量偏置加到注意力打分矩阵 $Q K^{\top}$ 上（例如 ALiBi 按距离施加线性递减惩罚）。这类方案具备良好的长度外推能力，但固定形态的加性偏置与词元语义内容解耦过强，在超长上下文的细粒度信息检索中表达能力不及 RoPE。
- **旋转位置编码（Rotary Position Embedding, RoPE）**（[Su et al., 2021](https://arxiv.org/abs/2104.09864)）：在投影得到 $Q, K$ 后按绝对位置做正交旋转，却在两者点积时自动消去绝对位置、精确浮现相对距离调制。它同时满足零可训练参数、无加性语义干扰、天然平移不变与优秀的长上下文扩展性，成为 LLaMA、Qwen、Mistral、DeepSeek 等现代大语言模型的统一基础机制。

![Q/K/V 线性投影与 RoPE 多频旋转位置编码机制](/images/orientation/model-basics/attention-rope-flow.svg)

*图 2：输入 $X$ 经 $Q/K/V$ 线性投影后，对 $Q, K$ 施加 RoPE 二维平面旋转与 64 组多频子空间编码的完整流程。*

#### RoPE 二维原理

**在最简化的二维平面里，把查询向量和键向量分别按各自的位置编号做平面旋转，两者旋转后的点积就严格只取决于它们的相对位置差。**

在展开推导之前，先统一 RoPE 二维与高维公式中涉及的全部符号：

| 符号 | 含义与物理量解释 | `Qwen3-0.6B` 对应值 |
| --- | --- | --- |
| $m, n$ | 词元在序列中的绝对位置编号（整数索引，$0, 1, \dots, S-1$） | `0` 到 `5` |
| $d_h$ | 单个注意力头的向量维度（偶数） | `128` |
| $i$ | 二维子空间分组编号，范围 $0 \le i < d_h / 2$ | `0` 到 `63`（共 64 组） |
| $B_{\text{rope}}$ | 基频常数（`config.json` 中的 `rope_theta`），决定低频组最长周期 | `1,000,000` |
| $\theta_i$ | 第 $i$ 个二维子空间的旋转角速度（单位：弧度/词元；二维情形简记为 $\theta$） | $\theta_0 = 1.0$ 至 $\theta_{63} \approx 1.24 \times 10^{-6}$ |
| $r(\alpha)$ | 作用在单个二维子空间上的 $2\times 2$ 逆时针旋转矩阵 | $2\times 2$ 实矩阵 |
| $R_m$ | 由全部 $d_h / 2$ 个 $2\times 2$ 旋转块 $r(m\theta_i)$ 沿主对角线拼成的 $d_h \times d_h$ 分块对角矩阵 | $128 \times 128$ 分块对角矩阵 |

先暂时放下 `128` 维的高维向量，把单个注意力头的维度简化到最小情形 $d_h = 2$。此时，位置 $m$ 的查询向量 $q = [q_0, q_1]^{\top}$ 和位置 $n$ 的键向量 $k = [k_0, k_1]^{\top}$ 各只有两个实数分量。这两个坐标轴并不预先对应「名词」「动词」之类的人类语义，而是线性投影输出的两个相邻特征通道；在几何上，把它们看作二维平面上从原点出发的向量箭头，箭头的**长度**（模长）代表特征强度，箭头的**方向角**代表相位。

二维平面上，把任意向量逆时针旋转角度 $\alpha$ 对应的 $2\times 2$ 旋转矩阵记作：

$$
r(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}
$$

RoPE 的核心构造是用**词元的位置编号乘以固定角速度 $\theta$**（单位：弧度/词元）来决定旋转角：位置 `0` 不旋转，位置 `1` 旋转 $\theta$，位置 $m$ 的查询向量 $q$ 旋转 $m\theta$，位置 $n$ 的键向量 $k$ 旋转 $n\theta$：

$$
\begin{aligned}
\tilde{q}_m &= r(m\theta)\, q = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} q_0 \\ q_1 \end{pmatrix} &&\text{（位置 m 旋转 mθ）} \\
\tilde{k}_n &= r(n\theta)\, k = \begin{pmatrix} \cos(n\theta) & -\sin(n\theta) \\ \sin(n\theta) & \cos(n\theta) \end{pmatrix} \begin{pmatrix} k_0 \\ k_1 \end{pmatrix} &&\text{（位置 n 旋转 nθ）}
\end{aligned}
\tag{5}
$$

因为旋转是刚性正交变换，不改变向量模长，且旋转矩阵满足两条初等三角恒等式：① 转置等于反向旋转（$r(\alpha)^{\top} = r(-\alpha)$）；② 连续两次旋转等于角度相加（$r(-\alpha) r(\beta) = r(\beta - \alpha)$）。计算旋转后两个向量的点积（即注意力打分），绝对位置 $m$ 和 $n$ 自动抵消：

$$
\begin{aligned}
\tilde{q}_m^{\top} \tilde{k}_n &= \big(r(m\theta)\, q\big)^{\top} \big(r(n\theta)\, k\big) &&\text{（代入公式 5 的旋转向量）} \\
&= q^{\top} r(m\theta)^{\top} r(n\theta)\, k &&\text{（矩阵转置乘法展开）} \\
&= q^{\top} r(-m\theta)\, r(n\theta)\, k &&\text{（正交矩阵转置即逆旋转）} \\
&= q^{\top} r\!\big((n - m)\theta\big)\, k &&\text{（旋转角相加仅剩相对距离）}
\end{aligned}
\tag{6}
$$

公式 (6) 揭示了 RoPE 的全部几何本质：**两个二维向量各自按绝对位置独立旋转后，它们的点积结果严格只依赖相对距离 $n - m$，与绝对位置 $m, n$ 无关**。把二维向量改写成极坐标形式，能够把「语义本身的角度」与「位置带来的转角」彻底分清——设查询向量 $q$ 旋转前的模长为 $\|q\|$、由自身分量 $(q_0, q_1)$ 决定的**初始角度**为 $\alpha_q$，键向量 $k$ 旋转前的模长为 $\|k\|$、初始角度为 $\alpha_k$，旋转后两者的点积直接化简为：

$$
\tilde{q}_m^{\top} \tilde{k}_n = \|q\|\,\|k\|\,\cos\!\Big(\underbrace{(\alpha_k - \alpha_q)}_{\text{语义初始角度差}} + \underbrace{(n - m)\theta}_{\text{相对位置转角差}}\Big)
$$

这条极坐标表达把两个角度的来源彻底分清：<mark>在这单个二维平面内，不同词元旋转前的初始角度 $\alpha$ 由各自语义向量决定，而基础步进角 $\theta$ 对所有位置保持一致</mark>，再按位置编号 $m, n$ 分别叠加转角 $m\theta$ 与 $n\theta$。哪怕两个词元内容完全相同（初始角度相等），只要落在不同位置也会产生 $(n - m)\theta$ 的角度差；对任意两个不同词元，点积则同时融合了语义角度差 $(\alpha_k - \alpha_q)$ 与相对位置角度差 $(n - m)\theta$。

#### RoPE 高维推广

**把 $d_h$ 维向量按相邻分量拆成 $d_h / 2$ 个二维子空间，并对同一词元内部的不同子空间分配从快到慢的角速度 $\theta_i$，既完整保留二维的相对距离性质，又同时覆盖近邻高精度与长上下文大跨度。**

真实模型的单头维度远大于 `2`（如 `Qwen3-0.6B` 为 $d_h = 128$）。自注意力中两个词元交互的唯一入口是 $d_h$ 维点积 $q_m^{\top} k_n$，把相邻分量两两配对后，整个高维点积天然分解为 $d_h / 2$ 个二维子空间点积之和：

$$q_m^{\top} k_n = \sum_{i=0}^{d_h/2 - 1} \big(q_{m, 2i}\, k_{n, 2i} + q_{m, 2i+1}\, k_{n, 2i+1}\big)$$

推广到高维时，角速度的分配遵循一条严格的「**同子空间跨词元同速，同词元内跨子空间变速**」原则：

- **跨词元（同一个二维子空间 $i$ 内）步进角保持一致**：不同词元的语义差异体现在各自投影向量 $(q_{m,2i}, q_{m,2i+1})$ 的初始角度 $\alpha$ 中；落到同一个编号 $i$ 的二维子空间时，所有位置都按同一个步进角 $\theta_i$ 旋转，仅因位置编号 $m, n$ 不同而转过不同角度 $m\theta_i$ 与 $n\theta_i$。如果位置 $m$ 和位置 $n$ 在同一子空间内使用不同步进角 $\theta_m \neq \theta_n$，角度差 $n\theta_n - m\theta_m$ 就无法化简为相对距离 $(n - m)$，平移不变性立刻失效。
- **跨子空间（同一个词元内部的 $d_h / 2$ 组之间）步进角各不相同**：单一角速度存在「分辨率与周期」的根本矛盾——速度过快（如每步转 $60^\circ$），每隔 6 个词元就会转满 $360^\circ$ 回到原方向，导致相隔 1 步与相隔 7 步完全重合；速度过慢（如每步转 $0.004^\circ$），虽然几万步不会回绕，但相邻两词元的夹角差几乎为零，在 BF16 精度下无法分辨局部词序。在同一个词元的 $d_h$ 维向量里并行安排 64 组转速从快到慢的二维子空间，就能在同一时刻用高频组精确分辨紧邻词序、用低频组跨越数万词元不回绕。

::: details 点击展开：为什么跨子空间（同一个词元内部的组之间）步进角必须各不相同
**为什么跨子空间（同一个词元内部的组之间）步进角必须各不相同？** 设 4 维向量 $q = k = [1, 0, 1, 0]^{\top}$（拆成 2 个二维子空间 $[1, 0]$ 与 $[1, 0]$，初始角度均为 $0^\circ$），通过「错误反例」与「RoPE 正确方案」直接对比不同相对距离 $\Delta = n - m$ 的点积结果：

**反例（错误方案，实际 RoPE 中不存在）：组内多组同速（$\theta_0 = 60^\circ,\; \theta_1 = 60^\circ$）**
- **Token 0 ($m=0$) 与 Token 1 ($n=1$)**（隔 1 词）：相对转角 $(60^\circ, 60^\circ)$，点积 $\cos 60^\circ + \cos 60^\circ = 1.000$
- **Token 0 ($m=0$) 与 Token 7 ($n=7$)**（隔 7 词）：相对转角 $(420^\circ, 420^\circ)$ 等价于 $(60^\circ, 60^\circ)$，点积依然为 `1.000`
- 结论：隔 1 词与隔 7 词（以及隔 13 词、19 词）的点积完全重合，无法区分，因此这种组内同速的设计在真实模型中根本不能采用。

**正确方案（RoPE 实际采用）：组内不同速度（$\theta_0 = 60^\circ,\; \theta_1 = 6^\circ$），各词元共用这套速度表**

| 词元位置对 | 相对距离 $\Delta$ | 子空间 0 相对转角 | 子空间 1 相对转角 | 点积 $\cos(\Delta\theta_0) + \cos(\Delta\theta_1)$ |
| --- | ---: | ---: | ---: | ---: |
| Token 0 与 Token 1 | `1` | $60^\circ$ | $6^\circ$ | `1.495` |
| Token 0 与 Token 2 | `2` | $120^\circ$ | $12^\circ$ | `0.478` |
| Token 0 与 Token 7 | `7` | $420^\circ \equiv 60^\circ$ | $42^\circ$ | `1.243` |
| Token 10 与 Token 11 | `1` | $60^\circ$ | $6^\circ$ | `1.495` |

对比结果一目了然：组内采用不同速度后，隔 1 词（`1.495`）、隔 2 词（`0.478`）、隔 7 词（`1.243`）全部得到不同点积（尽管子空间 0 在隔 7 词时转回 $60^\circ$，子空间 1 的 $42^\circ$ 依然将其清晰区分）；同时把 `(Token 0, Token 1)` 平移到 `(Token 10, Token 11)`，因两者共用同一套速度表且同隔 1 词，点积精确保持 `1.495` 不变。
:::

高维 RoPE 的完整计算与证明由公式 (7) 与 (8) 衔接完成：

1. **计算各子空间的几何递减角速度**：第 $i$ 个二维子空间（对应分量 $(x_{2i}, x_{2i+1})$）分配角速度 $\theta_i$，如图 2 中栏下方三个表盘所示，随 $i$ 增大转速由高频平滑过渡到低频：

$$\theta_i = B_{\text{rope}}^{-2i / d_h}, \qquad i = 0, 1, \dots, \frac{d_h}{2} - 1 \tag{7}$$

2. **组装分块对角矩阵并执行高维点积**：将 $d_h / 2$ 个 $2\times 2$ 旋转块 $r(m\theta_i)$ 沿主对角线排开构成 $R_m$，对整条 $d_h$ 维向量 $q_m, k_n$ 一次性完成旋转；由于分块对角矩阵的转置与乘法逐块独立执行，每个对角块直接复用公式 (6) 的二维结论 $r(m\theta_i)^{\top} r(n\theta_i) = r((n - m)\theta_i)$：

$$
\begin{aligned}
R_m &= \operatorname{diag}\!\Big(r(m\theta_0),\; r(m\theta_1),\; \dots,\; r\!\big(m\theta_{d_h/2 - 1}\big)\Big) &&\text{（拼成高维分块对角旋转矩阵）} \\
\tilde{q}_m &= R_m q_m, \qquad \tilde{k}_n = R_n k_n &&\text{（分别按各自绝对位置旋转）} \\
\tilde{q}_m^{\top} \tilde{k}_n &= q_m^{\top} R_m^{\top} R_n k_n &&\text{（高维点积按对角块逐组相乘）} \\
&= q_m^{\top} R_{n - m} k_n &&\text{（每组均消去绝对位置剩相对距）}
\end{aligned}
\tag{8}
$$

公式 (8) 完整确立了高维 RoPE 的运行机制：<mark>每个词元在投影后只需按自身绝对位置 $m$ 对 $d_h / 2$ 个子空间独立旋转，但在高维点积中，每一对子空间都会自动抵消绝对位置并叠加出多尺度的相对距离调制</mark>。此外，RoPE 仅作用于决定注意力权重的 $Q$ 和 $K$（不旋转承载语义内容的 $V$），零可训练参数（仅缓存轻量 $\cos/\sin$ 数值表），严格保持向量模长不变，多组不同频率余弦项叠加后天然具备随距离增大的衰减趋势，且调大基频 $B_{\text{rope}}$ 即可平滑扩展上下文窗口（如 `Qwen3-0.6B` 原生支持 `40,960` 词元）。

::: details 点击展开：RoPE 四维多频旋转计算实例（严格对照公式 5 → 8）
设演示注意力头维度 $d_h = 4$（拆为 $d_h / 2 = 2$ 个二维子空间，$i \in \{0, 1\}$），为便于手算取基频常数 $B_{\text{rope}} = 100$。假设两个内容相同的 4 维向量 $q = [1, 0, 1, 0]^{\top}$、$k = [1, 0, 1, 0]^{\top}$ 分别位于序列位置 $m = 1$ 和 $n = 3$（相对距离 $n - m = 2$）：

1. **按公式 (7) 计算两个子空间的角速度 $\theta_i = B_{\text{rope}}^{-2i/d_h}$**：
   $$
   \begin{aligned}
   \theta_0 &= 100^{-0/4} = 1.00\text{ rad/token} &&\text{（子空间 0 高频，转速快）} \\
   \theta_1 &= 100^{-2/4} = 0.10\text{ rad/token} &&\text{（子空间 1 低频，转速慢）}
   \end{aligned}
   $$

2. **按公式 (5) 与 (8) 构造 $R_1, R_3$ 并分别旋转 $q, k$**：
   - 位置 $m = 1$：子空间 `0` 转 $1\theta_0 = 1.0\text{ rad}$，子空间 `1` 转 $1\theta_1 = 0.1\text{ rad}$：
     $$
     \begin{aligned}
     \tilde{q}_1 &= R_1 q = [\cos 1.0,\; \sin 1.0,\; \cos 0.1,\; \sin 0.1]^{\top} &&\text{（两个子空间独立旋转）} \\
     &\approx [0.540,\; 0.841,\; 0.995,\; 0.100]^{\top} &&\text{（数值近似）}
     \end{aligned}
     $$
   - 位置 $n = 3$：子空间 `0` 转 $3\theta_0 = 3.0\text{ rad}$，子空间 `1` 转 $3\theta_1 = 0.3\text{ rad}$：
     $$
     \begin{aligned}
     \tilde{k}_3 &= R_3 k = [\cos 3.0,\; \sin 3.0,\; \cos 0.3,\; \sin 0.3]^{\top} &&\text{（两个子空间独立旋转）} \\
     &\approx [-0.990,\; 0.141,\; 0.955,\; 0.296]^{\top} &&\text{（数值近似）}
     \end{aligned}
     $$

3. **对照公式 (8) 验证高维点积仅依赖相对位移 $n - m = 2$**：
   - 直接用旋转后的向量求内积：$\tilde{q}_1^{\top} \tilde{k}_3 \approx 0.564$。
   - 按公式 (8) 直接代入相对位移 $n - m = 2$：
     $$
     \begin{aligned}
     q^{\top} R_2 k &= \cos(2\theta_0) + \cos(2\theta_1) &&\text{（两子空间相对转角余弦之和）} \\
     &= \cos(2.0) + \cos(0.2) &&\text{（代入两组角速度取值）} \\
     &\approx -0.416 + 0.980 &&\text{（高频迅速衰减，低频稳定）} \\
     &\approx 0.564 &&\text{（与直接点积精确吻合）}
     \end{aligned}
     $$

若将两词元整体平移至 $m = 100,\; n = 102$（相对距离仍为 `2`），点积依然精确等于 `0.564`；同一词元内的子空间 `0`（高频）与子空间 `1`（低频）在相隔 2 步时分别给出 `-0.416` 与 `0.980` 的不同尺度响应，共同构成独一无二的距离编码。
:::

## 前馈网络层

注意力层完成了跨词元的信息加权混合，但所有操作本质上仍是对值向量的线性组合，缺少深度的非线性特征加工能力。紧跟在注意力之后的**前馈网络层**负责对每个词元的特征通道独立做非线性变换，而**残差连接**与**层归一化**则把「注意力 + 前馈网络」稳固地粘合成可以连续堆叠 28 层的解码器块。

### 前馈网络定义

**前馈网络（Feed-Forward Network, FFN / MLP）对序列中每一个词元的隐藏向量独立执行「升维扩张 → 非线性激活 → 降维回归」，在特征维度做非线性变换且不跨词元交互。**

在原始 Transformer（[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)）中，标准两层前馈网络接收单个词元的隐藏向量 $x \in \mathbb{R}^{H}$，先通过升维权重 $W_{\text{up}} \in \mathbb{R}^{I \times H}$ 扩张到更宽的中间维度 $I$（早期常取 $I = 4H$），经非线性激活函数（如 $\operatorname{ReLU}(u) = \max(0, u)$）筛选特征，再通过降维权重 $W_{\text{down}} \in \mathbb{R}^{H \times I}$ 投回主干维度 $H$：

$$\operatorname{FFN}(x) = \operatorname{Activation}\!\left(x W_{\text{up}}^{\top} + b_{\text{up}}\right) W_{\text{down}}^{\top} + b_{\text{down}} \tag{9}$$

对整个序列张量 $X \in \mathbb{R}^{B \times S \times H}$，公式 (9) 以完全相同的权重 $(W_{\text{up}}, W_{\text{down}})$ 并行作用在全部 $B \times S$ 个词元上，输入输出张量形状保持 `[B, S, H] → [B, S, I] → [B, S, H]`。

::: details 点击展开：前馈网络矩阵计算实例
设单条词元输入向量 $x = [1.0,\; -0.5]$（$H = 2$），中间维度 $I = 3$，偏置为 `0`，激活函数取 $\operatorname{ReLU}$，权重矩阵为：

$$
W_{\text{up}} = \begin{bmatrix} 1.0 & 0.0 \\ 0.0 & 2.0 \\ 1.0 & 1.0 \end{bmatrix} \in \mathbb{R}^{3 \times 2}, \qquad
W_{\text{down}} = \begin{bmatrix} 0.5 & 1.0 & -0.4 \\ 0.2 & -0.5 & 0.8 \end{bmatrix} \in \mathbb{R}^{2 \times 3}
$$

按矩阵步骤依次推进：
1. **升维线性投影**：$u = x W_{\text{up}}^{\top} = [1.0,\; -1.0,\; 0.5]$（形状 `[2] → [3]`）
2. **非线性激活过滤**：$h = \operatorname{ReLU}(u) = [1.0,\; 0.0,\; 0.5]$（负通道被截断置零）
3. **降维线性投影**：$y = h W_{\text{down}}^{\top} = [0.30,\; 0.60]$（形状 `[3] → [2]`）

输出向量 $y$ 的维度精确回归 $H = 2$，随后交由残差连接叠加到原始输入 $x$ 上。
:::

### SwiGLU 门控结构

**现代大语言模型普遍用三矩阵门控结构 SwiGLU 取代两层标准 FFN，在相同算力预算下显著增强非线性表达能力，它也是全模型参数占比最高的组件。**

对照图 1 阶段 2 下半部紫色区域，`Qwen3MLP` 采用 **SwiGLU（Swish-Gated Linear Unit）**（[Shazeer, 2020](https://arxiv.org/abs/2002.05202)）。与公式 (9) 只有 $W_{\text{up}}$ 一路升维不同，SwiGLU 从输入 $x \in \mathbb{R}^{H}$ 出发并行经过 `gate_proj`（$W_{\text{gate}} \in \mathbb{R}^{I \times H}$）与 `up_proj`（$W_{\text{up}} \in \mathbb{R}^{I \times H}$）两路升维，用经过平滑激活函数 $\operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$ 的门控分支按通道逐元素调制另一分支，再由 `down_proj`（$W_{\text{down}} \in \mathbb{R}^{H \times I}$）降维回归：

$$\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}\!\left(x W_{\text{gate}}^{\top}\right) \odot \left(x W_{\text{up}}^{\top}\right)\right) W_{\text{down}}^{\top} \tag{10}$$

其中 $\odot$ 表示同形状张量的逐元素乘法。因为线性矩阵由 2 个增至 3 个，现代模型通常把扩张倍率从传统 $4H$ 下调至 $\frac{8}{3}H$ 到 $3H$ 之间。在 `Qwen3-0.6B` 中，$I = 3072 = 3H$，单层 `Qwen3MLP` 拥有 `3 × 3072 × 1024 = 9,437,184` 个参数，是单层注意力线性权重的 **1.5 倍**；<mark>28 层 SwiGLU 合计占据 264.24M 参数，达到全模型总权重的 44.33%</mark>。

### 残差连接

**残差连接（Residual Connection）在网络层外侧架设一条恒等直通旁路，把原始输入直接加到变换输出上（$y = x + F(x)$），既防止深层网络发生梯度消失与性能退化，又强制锁定每一层的输入输出维度完全一致。**

在最普通的深度神经网络中，每一层直接拟合完整的新特征 $y = F(x)$。如果把 28 层非线性变换首尾串联，反向传播训练时梯度必须连乘 28 个雅可比矩阵；只要每层梯度系数略小于 1，传到底层就会指数衰减趋近于 0，导致深层模型难以有效收敛。

为解决这一退化问题，ResNet（[He et al., 2015](https://arxiv.org/abs/1512.03385)）提出了最简洁的**残差连接**定义：输入 $x$ 分成两路，主路经过若干网络层计算出相对输入的「残差增量」$F(x)$，旁路不做任何变换直接将原始输入 $x$ 恒等透传（Identity），最后在输出端逐元素相加：

$$y = x + F(x)$$

![标准残差块结构示意图](/images/orientation/model-basics/resnet-residual-block.png)

*图 3：标准残差块结构示意图，输入 $x$ 经主路变换 $F(x)$ 与右侧恒等旁路相加得到 $x + F(x)$。依据原论文 [Deep Residual Learning for Image Recognition (He et al., 2015)](https://arxiv.org/abs/1512.03385) 绘制，原图来源：[Wikimedia Commons — ResBlock.png](https://commons.wikimedia.org/wiki/File:ResBlock.png)。*

对照图 3，这一结构的核心威力来自求导后的恒等项：$\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}$。即使深层主路 $\frac{\partial F}{\partial x}$ 接近于 0，来自模型顶部的梯度依然能沿着右侧恒等旁路的单位矩阵 $I$ 无损直达底层。

落到真实的大语言模型 `Qwen3-0.6B` 上，每一层 `Qwen3DecoderLayer`（对应图 1 左侧两条青绿色虚线旁路）并非把整层打包做一个大残差，而是围绕注意力子层与前馈网络子层各设一条旁路，构成**双段前置归一化残差结构**（Pre-Norm Residual）：

$$
\begin{aligned}
X_{\text{mid}}^{(l)} &= X^{(l-1)} + \operatorname{SelfAttn}\!\left(\operatorname{Norm}\!\left(X^{(l-1)}\right)\right) \\
X^{(l)} &= X_{\text{mid}}^{(l)} + \operatorname{MLP}\!\left(\operatorname{Norm}\!\left(X_{\text{mid}}^{(l)}\right)\right)
\end{aligned}
\tag{11}
$$

相比早期原始 Transformer 把归一化放在残差加法之后的 **Post-Norm**（$\operatorname{Norm}(x + F(x))$），`Qwen3` 采用的 **Pre-Norm** 排布有两项直接优势：

1. **恒等主干全程无阻断**：归一化前置到子层输入端后，从第 0 层到第 27 层的残差主干全程只有纯粹的加法，没有任何缩放或非线性阻挡，训练数十层乃至上百层大模型不再依赖苛刻的学习率预热。
2. **锁死主干张量形状**：因为 $X^{(l-1)}$ 与子层输出必须能够逐元素相加，每一层解码器的输入和输出形状被严格锁定为 `[B, S, H] = [1, 6, 1024]`。<mark>正是这一形状不变性，让现代大模型只需重复堆叠同构的 Decoder Layer（28 层、64 层甚至上百层）就能纵向扩展参数规模</mark>。

### 层归一化

**层归一化（Layer Normalization）在每个词元的 $H$ 维特征内部实时重标定数值尺度，消除多层残差累加引发的数值爆炸与分布漂移；现代大模型普遍采用省去均值计算的 RMSNorm。**

随着 28 层残差不断向上累加，隐藏向量的数值幅值会越来越大，导致后续线性投影与 Softmax 出现精度溢出（尤其在 BF16/FP16 低精度下）。**层归一化**对每个词元独立的 $H$ 维向量 $x = (x_1, \dots, x_H)$ 做即时尺度校准，不跨样本、不跨词元位置依赖。

传统 **LayerNorm** 先计算当前向量所有分量的均值 $\mu$ 与方差 $\sigma^2$，做零均值单位方差标准化后再用可学习参数 $\gamma, \beta \in \mathbb{R}^{H}$ 还原表达能力：

$$
\mu = \frac{1}{H}\sum_{i=1}^{H} x_i, \qquad
\sigma^2 = \frac{1}{H}\sum_{i=1}^{H} (x_i - \mu)^2, \qquad
\operatorname{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
\tag{12}
$$

其中 $\epsilon$ 为极小防除零常数（如 `1e-6`）。研究发现，LayerNorm 起稳定作用的核心在于**按向量幅值重新缩放**，而非把均值平移到 0。因此现代大模型（LLaMA、Qwen、DeepSeek）全面改用**均方根归一化（Root Mean Square Layer Normalization, RMSNorm）**（[Zhang & Sennrich, 2019](https://arxiv.org/abs/1910.07467)），彻底省去均值 $\mu$ 与偏置 $\beta$，只除以向量各分量的均方根 $\operatorname{RMS}(x)$ 并乘以可学习缩放向量 $\gamma \in \mathbb{R}^{H}$：

$$
\operatorname{RMS}(x) = \sqrt{\frac{1}{H}\sum_{i=1}^{H} x_i^2 + \epsilon}, \qquad
\operatorname{RMSNorm}(x) = \frac{x}{\operatorname{RMS}(x)} \odot \gamma
\tag{13}
$$

对比公式 (12) 与公式 (13)，两者差异一目了然：

| 归一化算子 | 统计量计算 | 可学习参数（单层） | 硬件访存与计算特点 |
| --- | --- | --- | --- |
| LayerNorm | 均值 $\mu$ + 方差 $\sigma^2$（两次归约） | 缩放 $\gamma$ + 偏置 $\beta$（共 $2H$） | 需多做一次减均值与偏置加法 |
| RMSNorm | 仅均方根 $\operatorname{RMS}(x)$（一次归约） | 仅缩放 $\gamma$（共 $H$） | 减少归约与访存，更易在 GPU 上算子融合 |

在 `Qwen3-0.6B` 中，RMSNorm 出现在全模型四个位置：每层注意力前的 `input_layernorm`（`γ: [1024]`）、每层 MLP 前的 `post_attention_layernorm`（`γ: [1024]`）、注意力内部的 `q_norm`/`k_norm`（`γ: [128]`）以及输出前的 `model.norm`（`γ: [1024]`）——全部 113 个 RMSNorm 总计仅 65,536 个参数（占总参数 `0.01%`），却守护着全模型 28 层的数值稳定。

::: details 点击展开：RMSNorm 计算实例
设单条输入向量 $x = [1.0,\; 2.0,\; 2.0,\; 0.0]$（$H = 4$），初始缩放向量 $\gamma = [1.0,\; 1.0,\; 1.0,\; 1.0]$，$\epsilon = 10^{-6}$：

1. **计算均方根**：
   $$
   \begin{aligned}
   \operatorname{RMS}(x) &= \sqrt{\frac{1.0^2 + 2.0^2 + 2.0^2 + 0.0^2}{4} + 10^{-6}} &&\text{（代入向量平方均值）} \\
   &\approx 1.50 &&\text{（开方得均方根）}
   \end{aligned}
   $$
2. **按均方根缩放并乘以 $\gamma$**：
   $$
   \begin{aligned}
   \operatorname{RMSNorm}(x) &= \frac{[1.0,\; 2.0,\; 2.0,\; 0.0]}{1.50} \odot [1, 1, 1, 1] &&\text{（除以均方根并乘缩放项）} \\
   &\approx [0.67,\; 1.33,\; 1.33,\; 0.00] &&\text{（归一化输出向量）}
   \end{aligned}
   $$

缩放后向量的均方根严格归一到 `1.00`，即使输入整体放大 100 倍（`[100, 200, 200, 0]`），经 RMSNorm 后仍精准落回 `[0.67, 1.33, 1.33, 0.00]`。
:::

::: details 点击展开：Qwen3-0.6B 全部 596.05M 唯一参数逐项核算
1. **词嵌入（与输出头共享）**：
   $$
   \begin{aligned}
   P_{\text{embed}} &= V \times H &&\text{（词表大小乘隐藏维度）} \\
   &= 151{,}936 \times 1{,}024 &&\text{（代入官方配置）} \\
   &= 155{,}582{,}464 &&\text{（占总参数 26.10\%）}
   \end{aligned}
   $$

2. **单层注意力模块（含 QK-Norm）**：
   $$
   \begin{aligned}
   P_{\text{attn}} &= 2048\times 1024 + 1024\times 1024 + 1024\times 1024 + 1024\times 2048 + 2\times 128 &&\text{（Q/K/V/O 权重加 QK-Norm）} \\
   &= 6{,}291{,}712 &&\text{（28 层合计 176,167,936）}
   \end{aligned}
   $$

3. **单层 SwiGLU 前馈网络**：
   $$
   \begin{aligned}
   P_{\text{mlp}} &= 3 \times I \times H &&\text{（gate/up/down 三个矩阵）} \\
   &= 3 \times 3072 \times 1024 &&\text{（代入官方配置）} \\
   &= 9{,}437{,}184 &&\text{（28 层合计 264,241,152）}
   \end{aligned}
   $$

4. **全模型总唯一参数与 BF16 理论权重显存**：
   $$
   \begin{aligned}
   P_{\text{total}} &= P_{\text{embed}} + 28 \times (P_{\text{attn}} + P_{\text{mlp}} + 2\times 1024) + 1024 &&\text{（叠加 57 个层/终归一化）} \\
   &= 596{,}049{,}920 &&\text{（与实机去重计数一致）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   \text{Mem}_{\text{BF16}} &= \frac{596{,}049{,}920 \times 2\text{ B}}{1024^2} &&\text{（BF16 每参数占 2 字节）} \\
   &\approx 1136.88\text{ MiB} &&\text{（实测分配 1136.89 MiB）}
   \end{aligned}
   $$
:::

## 输出采样层

隐藏状态张量穿过全部 28 层解码器后，依然是一组形状为 `[1, 6, 1024]` 的浮点数。模型最后一层如何从这个隐藏张量出发算出覆盖全词表的打分，再挑选出下一个汉字 `'基于'`？调用模型 API 时常见的 `temperature`、`top_k`、`top_p` 参数到底在改写哪一步的数字？

### 输出投影定义

**输出层从最后一层解码器输出 $H^{(L)}$ 出发，依次经过最终 RMSNorm、`lm_head` 线性投影得到全词表原始打分（Logits）、截取末位词元打分，最后由 Softmax 转化为和为 1 的概率分布。**

设第 $L$ 层（`Qwen3-0.6B` 中为 `layers[27]`）输出的隐藏状态张量为 $H^{(L)} \in \mathbb{R}^{B \times S \times H}$，输出头的完整前向计算公式由四步衔接而成：

1. **最终层归一化（`model.norm`）**：因为 28 层采用 Pre-Norm 残差结构，最后一次残差相加后的主干尚未归一化，需先经 `model.norm` 校准尺度：

$$H_{\text{norm}} = \operatorname{RMSNorm}\!\left(H^{(L)}\right) \in \mathbb{R}^{B \times S \times H} \tag{14}$$

2. **词表线性投影（`lm_head`）**：乘以输出头权重矩阵的转置 $W_{\text{head}}^{\top}$（`W_head: [V, H] = [151936, 1024]`，在 `Qwen3-0.6B` 中与 `embed_tokens` 共享同一份权重），把隐藏维 $H$ 映射到词表维 $V$，得到**原始打分**（Logits）张量 $Z$：

$$Z = H_{\text{norm}} W_{\text{head}}^{\top} \in \mathbb{R}^{B \times S \times V} \tag{15}$$

3. **截取末位词元打分**：<mark>推理生成下一个词元时，只有最后一个位置融合了全部 $S$ 个词元的完整上文</mark>，因此取出序列末位切片 $z = Z_{:,\, -1,\, :} \in \mathbb{R}^{B \times V}$（`[1, 151936]`）。
4. **温度缩放 Softmax 转为概率分布**：原始打分 $z_i$ 可正可负且无界（本例中分布在 `[-13.06, 13.31]`），通过 **Softmax** 函数压缩为严格位于 $(0, 1)$ 且总和等于 1 的概率分布 $P$：

$$P_i = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)} \tag{16}$$

其中 $T > 0$ 为**温度（Temperature）**，默认取 $T = 1.0$ 即为标准 Softmax。

::: details 点击展开：输出投影与温度 Softmax 计算实例
设极小演示词表包含 $V = 3$ 个词元 `["基于", "通过", "理解"]`、隐藏维 $H = 2$。假设经 `model.norm` 后的末位隐藏向量 $h = [1.0,\; 1.0]$，输出头权重 $W_{\text{head}} \in \mathbb{R}^{3 \times 2}$ 的三行分别为 `[1.5, 0.5]`、`[1.0, 0.0]`、`[0.5, -0.5]`：

1. **词表投影得原始 Logits**：
   $$
   \begin{aligned}
   z &= h W_{\text{head}}^{\top} &&\text{（隐藏向量投影到 3 维词表）} \\
   &= [2.0,\; 1.0,\; 0.0] &&\text{（原始未归一化打分）}
   \end{aligned}
   $$
2. **不同温度 $T$ 下的 Softmax 概率对比**：
   - **$T = 1.0$（标准）**：$z / 1.0 = [2.0, 1.0, 0.0]$ → 概率 `["基于": 66.52%, "通过": 24.47%, "理解": 9.00%]`
   - **$T = 0.5$（低温）**：$z / 0.5 = [4.0, 2.0, 0.0]$ → 概率 `["基于": 86.68%, "通过": 11.73%, "理解": 1.59%]`
   - **$T = 2.0$（高温）**：$z / 2.0 = [1.0, 0.5, 0.0]$ → 概率 `["基于": 50.65%, "通过": 30.72%, "理解": 18.63%]`

可见同一组 Logits 仅调节温度 $T$，第一名概率就在 `50.65%` 到 `86.68%` 之间大幅摆动。
:::

把这一计算放到真实 `Qwen3-0.6B` 的 `151,936` 维词表上，当输入为「大语言模型推理的核心是」时，末尾词元的真实 Top-5 Logits 及不同温度下的实测分布如图 4 所示：

![Qwen3-0.6B 真实 Logits 与不同温度下的 Softmax 概率分布](/images/orientation/model-basics/logits-softmax-sampling.svg)

*图 4：`Qwen3-0.6B` 面对 151,936 词表时末位词元的真实 Top-5 Logits，以及 $T=0.5, 1.0, 1.5$ 下的实测 Softmax 概率与 `Top-p(0.90)` 候选数对比。*

### 常用采样策略

拿到全词表的原始分数或概率分布后，模型需要选出唯一一个词元作为本步输出，再把它拼回输入序列末尾继续下一轮预测。不同任务对「确定性」与「多样性」的需求不同，工程上通过一组标准化的解码与采样策略进行控制（[Hugging Face Transformers Generation Strategies](https://huggingface.co/docs/transformers/en/generation_strategies)）。

#### 贪心解码

**贪心解码（Greedy Decoding）每步直接选取分数最高的词元（$\arg\max_i z_i$），完全跳过随机抽样，输出严格确定且可复现。**

对照图 4 左侧面板，在 151,936 个词元中，`'基于'`（`id=104210`）以 `13.31` 分排第一，领先第二名 `'通过'`（`12.94`）`0.37` 分。设置 `do_sample=False` 时，模型永远选中 `'基于'`。贪心解码适合数学验证与确定性代码补全，但在长文本开放写作中容易陷入重复短语循环。

#### 温度缩放

**温度（Temperature, $T > 0$）在执行 Softmax 前把全部候选词元的原始分数统一除以 $T$；温度越低，候选词元之间的概率差距拉得越大、输出越确定保守；温度越高，候选词元之间的概率差距缩得越小、输出越随机发散。**

温度缩放的计算分为两步：先将原始打分 $z_i$ 缩放为 $z'_i = z_i / T$，再代入 Softmax。把任意两个候选词元 $a$ 与 $b$ 的概率相除，分母求和项自动消去，可以直接看出温度如何改变两者之间的概率差距：

$$
P_i = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)}, \qquad
\frac{P_a}{P_b} = \exp\!\left(\frac{z_a - z_b}{T}\right)
\tag{17}
$$

公式 (17) 右侧的指数项 $\exp((z_a - z_b)/T)$ 直接决定了不同温度区间的行为规律：

- **低温（$0 < T < 1$，拉大差距、趋于确定）**：除以小于 `1` 的 $T$ 会把原本的分差 $z_a - z_b$ 放大，再经指数运算急剧拉开领先词元与落后词元的概率倍率，整条分布变得**尖锐集中**。输出更稳定、保守、事实一致性高，但重复度上升；极限 $T \to 0^+$ 时概率 100% 集中在最高分词元，退化为贪心解码。
- **标准温度（$T = 1.0$，维持原始差距）**：直接按模型训练学到的原始分数差做 Softmax 转换，不做人为拉伸或压缩。
- **高温（$T > 1$，缩小差距、趋于随机）**：除以大于 `1` 的 $T$ 会把分差 $z_a - z_b$ 压缩，高分词元的领先优势大幅缩水，原本接近 0 的次优词与冷门词概率被整体抬高，分布变得**平坦均匀**（极限 $T \to +\infty$ 时全词表趋于等概率 $1/V$）。输出多样性与发散度上升，但温度过高时大量冷门长尾词被抽中，极易出现逻辑跳跃或离题乱码。

用 `Qwen3-0.6B` 对「大语言模型推理的核心是」的实测结果验证公式 (17)：第一名 `'基于'`（`13.31`）与第二名 `'通过'`（`12.94`）原始分差为 $\Delta z = 0.37$。对照图 4 右侧三组柱状图与下表：

| 温度 $T$ | 缩放后分差 $\Delta z / T$ | `#1 / #2` 理论倍率 | `#1 '基于'` | `#2 '通过'` | `#3 '____'` | `#4 '理解'` | `#5 '将'` | `Top-p(0.90)` 候选数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5`（低温） | `0.74` | `2.10×` | 43.59% | 20.59% | 9.73% | 5.21% | 2.46% | 11 |
| `1.0`（原始） | `0.37` | `1.45×` | 10.45% | 7.18% | 4.93% | 3.61% | 2.48% | 634 |
| `1.5`（高温） | `0.25` | `1.28×` | 2.06% | 1.60% | 1.25% | 1.01% | 0.79% | 20,294 |

<mark>当 $T$ 从 `0.5` 升至 `1.5` 时，第一名与第二名的概率优势从 2.10 倍跌至 1.28 倍，前五名词元合计概率从 81.58% 暴跌到不足 7%</mark>，超过 93% 的概率分散进后面十几万个冷门词元中，这就是高温下必须配合截断策略限制长尾的直接数学原因。

#### Top-k / Top-p 截断

**Top-k 按固定个数砍掉长尾，Top-p（核采样）按累计概率动态划定安全边界，两者都通过把截断线外的 Logits 置为 $-\infty$ 来锁死随机采样的质量下限。**

开启随机采样（`do_sample=True`）时，主流框架按图 4 底部的固定顺序串行生效：**温度缩放（`logits ÷ T`）→ Top-k 截断 → Top-p 核截断 → Softmax 归一化 → 多项式抽样**：

- **Top-k 截断**：只保留得分最高的前 $k$ 个词元（如 `top_k = 50`），其余屏蔽。候选数恒定，实现简单，但无法随语境确定度动态伸缩。
- **Top-p 核采样（Nucleus Sampling）**：按概率降序累加，截取累计概率刚达到阈值 $p$（如 `0.90`）的最小集合。<mark>观察上表最右列：固定 `top_p = 0.90` 时，随着温度从 `0.5` 升至 `1.5`，动态候选集从 11 个膨胀到 20,294 个（1,845 倍）</mark>。生产配置中通常把适中温度与 `top_p`、`top_k` 联合使用，兼顾多样性与输出稳定。

## 入门动手实战

把前面四章拆解的结构与公式亲手跑一遍，最能把抽象的张量维度变成直觉。本节仅假定本机已安装基础 Python（有 CUDA GPU 时自动以 `bfloat16` 运行并核对显存，无 GPU 时自动回退到 CPU `float32`，全流程耗时在 1 分钟内）。

### 环境搭建

**用独立虚拟环境安装 `torch` 与 `transformers`，即可在不污染系统依赖的前提下完整复现 `Qwen3-0.6B` 的结构解剖与采样观测。**

先新建独立的实验工作目录与 Python 虚拟环境：

```bash
# 新建独立实验目录并进入
mkdir -p ~/compute_factory_lab/model-basics
cd ~/compute_factory_lab/model-basics

# 创建并激活 Python 虚拟环境（Windows PowerShell 请改用 .\.venv\Scripts\Activate.ps1）
python3 -m venv .venv
source .venv/bin/activate
```

- **环境隔离要点**：所有脚本与依赖都限定在 `~/compute_factory_lab/model-basics/.venv` 内，清理或复现都互不干扰。

接着安装深度学习框架 PyTorch 与模型加载库 Transformers：

```bash
# 安装 PyTorch 与支持 Qwen3 架构的 Transformers（需 >= 4.51.0）
pip install -U torch transformers
```

- **下载加速提示**：首次运行会自动拉取约 `1.2 GB` 的 `Qwen3-0.6B` 权重；若访问 Hugging Face Hub 较慢，可先执行 `export HF_ENDPOINT=https://hf-mirror.com`。

### 脚本运行分析

**通过 PyTorch 的 `register_forward_hook` 挂载回调，无需改动模型一行源码，就能同步验证权重共享、四层张量形状流转与不同温度下的概率分布变化。**

在实验目录 `~/compute_factory_lab/model-basics` 下新建文件 `inspect_qwen3.py`，写入以下完整脚本：

```python
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# 默认从 Hugging Face Hub 自动下载；若已提前下载到本地，请改为本机目录（如 "/path/to/models/Qwen3-0.6B"）
MODEL_PATH = "Qwen/Qwen3-0.6B"
PROMPT = "大语言模型推理的核心是"

# 1. 自动选择设备与精度（有 GPU 用 bfloat16，无 GPU 回退 CPU float32）
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
print(f"PyTorch={torch.__version__} | Transformers={transformers.__version__} | device={device} | dtype={dtype}")

# 2. 加载分词器与模型并切至推理模式
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=dtype).to(device)
model.eval()

# 3. 核对权重共享与唯一参数总量（按底层指针 data_ptr 去重）
tied = model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
unique_params = {p.data_ptr(): p.numel() for _, p in model.named_parameters()}
total_unique = sum(unique_params.values())
print(f"tie_word_embeddings={tied} | unique_params={total_unique:,}")

if device == "cuda":
    theo_mib = total_unique * 2 / (1024 ** 2)  # BF16 每参数占 2 字节
    alloc_mib = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"BF16 理论权重显存={theo_mib:.2f} MiB | 实测显存={alloc_mib:.2f} MiB")

# 4. 挂载前向钩子，捕获四类核心层的真实输出张量形状
trace = []
def record_shape(name):
    def _hook(module, inp, out):
        tensor = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(tensor):
            trace.append((name, list(tensor.shape)))
    return _hook

layer0 = model.model.layers[0]
watch_list = [
    ("model.embed_tokens", model.model.embed_tokens),
    ("layers[0].input_layernorm", layer0.input_layernorm),
    ("layers[0].self_attn.q_proj", layer0.self_attn.q_proj),
    ("layers[0].self_attn.k_proj", layer0.self_attn.k_proj),
    ("layers[0].self_attn.o_proj", layer0.self_attn.o_proj),
    ("layers[0].mlp.gate_proj", layer0.mlp.gate_proj),
    ("layers[0].mlp.down_proj", layer0.mlp.down_proj),
    ("layers[27] (last block)", model.model.layers[27]),
    ("model.norm", model.model.norm),
    ("lm_head", model.lm_head),
]
hooks = [m.register_forward_hook(record_shape(n)) for n, m in watch_list]

# 5. 执行一次完整前向推理（inference_mode 关闭梯度记录以节省内存）
inputs = tokenizer(PROMPT, return_tensors="pt").to(device)
print(f"Tokens={[tokenizer.decode([i]) for i in inputs['input_ids'][0].tolist()]}")

with torch.inference_mode():
    out = model(**inputs, use_cache=True)

for h in hooks:
    h.remove()

print("\n--- 前向激活张量形状轨迹 ---")
for name, shape in trace:
    print(f"{name:30s} -> {shape}")

# 6. 对比不同温度下的 Top-3 概率与 Top-p(0.90) 候选词元数
last_logits = out.logits[0, -1].float()  # 转回 float32 保证 Softmax 精度
print("\n--- 温度缩放与 Top-p(0.90) 对比 ---")
for temp in (0.5, 1.0, 1.5):
    probs = torch.softmax(last_logits / temp, dim=-1)
    top_probs, top_ids = torch.topk(probs, 3)
    sorted_p, _ = torch.sort(probs, descending=True)
    n_p90 = int((torch.cumsum(sorted_p, dim=-1) < 0.90).sum().item()) + 1
    top3_str = ", ".join(f"{tokenizer.decode([tid])!r}:{prob*100:.2f}%" for prob, tid in zip(top_probs.tolist(), top_ids.tolist()))
    print(f"T={temp:.1f} | top-p(0.90) 候选数={n_p90:5d} | Top-3: {top3_str}")
```

- **代码关键点**：用 `p.data_ptr()` 去重避免把共享的 `embed_tokens` 与 `lm_head` 重复计数；用 `torch.inference_mode()` 禁用训练梯度图；采样前把 `last_logits` 转回 `float32` 避免 15 万维指数求和出现精度截断。

在已激活的虚拟环境中运行脚本：

```bash
# 执行 Qwen3-0.6B 结构与采样验证脚本
python inspect_qwen3.py
```

- **执行说明**：若已把模型权重下载到本地目录，请先修改脚本顶部的 `MODEL_PATH` 为本机实际路径。

以下为实机运行获取的关键原始输出（采样环境：NVIDIA GeForce RTX 5070 12 GiB、CUDA 13.2、PyTorch 2.15.0+cu132、Transformers 5.22.2；无关加载进度行用 `...` 省略）：

```text
PyTorch=2.15.0+cu132 | Transformers=5.22.2 | device=cuda | dtype=torch.bfloat16
...
tie_word_embeddings=True | unique_params=596,049,920
BF16 理论权重显存=1136.88 MiB | 实测显存=1136.89 MiB
Tokens=['大', '语言', '模型', '推理', '的核心', '是']

--- 前向激活张量形状轨迹 ---
model.embed_tokens             -> [1, 6, 1024]
layers[0].input_layernorm      -> [1, 6, 1024]
layers[0].self_attn.q_proj     -> [1, 6, 2048]
layers[0].self_attn.k_proj     -> [1, 6, 1024]
layers[0].self_attn.o_proj     -> [1, 6, 1024]
layers[0].mlp.gate_proj        -> [1, 6, 3072]
layers[0].mlp.down_proj        -> [1, 6, 1024]
layers[27] (last block)        -> [1, 6, 1024]
model.norm                     -> [1, 6, 1024]
lm_head                        -> [1, 6, 151936]

--- 温度缩放与 Top-p(0.90) 对比 ---
T=0.5 | top-p(0.90) 候选数=   11 | Top-3: '基于':43.59%, '通过':20.59%, '____':9.73%
T=1.0 | top-p(0.90) 候选数=  634 | Top-3: '基于':10.45%, '通过':7.18%, '____':4.93%
T=1.5 | top-p(0.90) 候选数=20294 | Top-3: '基于':2.06%, '通过':1.60%, '____':1.25%
```

**执行结果分析**：

1. **权重共享与显存严丝合缝**：`tie_word_embeddings=True` 证实了词嵌入层与输出头共用同一份底层张量；`596,049,920` 个 BF16 参数的理论显存 `1136.88 MiB` 与实测 `1136.89 MiB` 几乎零误差。
2. **四层张量流转与图 1 完全一致**：从 `embed_tokens` 输出 `[1, 6, 1024]` 开始，主干经 `input_layernorm`、`o_proj`、`down_proj` 直至 `layers[27]` 与 `model.norm` 全程保持 `[1, 6, 1024]`；仅在 `q_proj`（`2048`）与 `mlp.gate_proj`（`3072`）内部临时扩张，最终由 `lm_head` 投影到 `151,936` 维词表空间。
3. **温度缩放与核采样直观看见**：温度从 `0.5` 升至 `1.5` 时，头部词元 `'基于'` 概率由 `43.59%` 降至 `2.06%`，而 `top-p(0.90)` 候选数由 `11` 激增至 `20,294`。
4. **常见异常排查**：若报 `KeyError: 'qwen3'`，说明 `transformers` 版本低于 `4.51.0`，升级即可；若在纯 CPU 上运行，权重以 `float32`（4 字节/参数）加载，内存占用约 `2.4 GiB` 且不打印 GPU 显存行，其余输出完全一致。

## 小结

从 `Qwen3-0.6B` 的真实架构出发，走完词嵌入、注意力、前馈网络及输出采样四层后，现代大语言模型的底层运作可以收束为四条清晰脉络：

1. **统一口径看清显存账本**：流动中的激活张量按 `[B, S, H]` 等符号追踪，静止权重按 PyTorch 存储布局 `W: [out, in]` 记账；参数总量乘以精度字节数即精确等于静态显存，小尺寸多语言模型通过共享 `embed_tokens` 与 `lm_head` 可直接省下四分之一显存。
2. **自注意力与 RoPE 共同构成语境理解基石**：输入 $X$ 线性投影为 $Q, K, V$ 后，RoPE 用零参数多频二维旋转把相对位置直接写进 $Q, K$ 点积，再配合因果掩码与多头拼接完成跨词元信息聚合。
3. **前馈网络、残差连接与层归一化撑起深层堆叠**：SwiGLU 三矩阵门控承担了全模型 44.33% 的最大参数份额；Pre-Norm RMSNorm 校准数值尺度，残差旁路提供恒等梯度通道并锁死 `[B, S, H]` 维度，使 28 层同构解码器得以稳定串联。
4. **输出层把高维向量落回词表，采样参数控制生成分布**：`layers[27]` 输出经 `model.norm` 与 `lm_head` 投影、截取末位 Logits，再按「温度缩放 → Top-k → Top-p → Softmax → 抽样」产出下一词元。

掌握这套从模型配置文件到每层公式与张量形状的基础模型观之后，下一章便可以顺势进入 **GPU 架构**，看清这些密集的矩阵乘法与显存搬运在真实显卡的计算核心与存储层级上是如何执行的。

## 延伸阅读

- **Transformer 奠基论文**：[Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — 缩放点积注意力、多头注意力与标准两层前馈网络的原始出处。
- **旋转位置编码（RoPE）原论文**：[RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864) — 完整推导二维旋转矩阵、多频周期与相对位置远程衰减性质。
- **RMSNorm 与 SwiGLU 原论文**：[Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)](https://arxiv.org/abs/1910.07467) · [GLU Variants Improve Transformer (Shazeer, 2020)](https://arxiv.org/abs/2002.05202) — 现代解码器块归一化与门控前馈网络的一手出处。
- **解剖样本官方报告与模型仓库**：[Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388) · [Qwen/Qwen3-0.6B on Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B) — 核对完整 `config.json` 与模型模块结构的一手来源。
- **系统视角教材与从零实现课程**：[How to Scale Your Model — Transformers](https://jax-ml.github.io/scaling-book/transformers/) · [Stanford CS336 Assignment 1: Basics](https://github.com/stanford-cs336/assignment1-basics) — 适合对照本章公式手写一遍完整现代 Transformer。
- **解码与采样策略官方文档**：[Hugging Face Transformers — Text Generation Strategies](https://huggingface.co/docs/transformers/en/generation_strategies) — 查证 `do_sample`、`temperature`、`top_k`、`top_p` 的执行顺序与默认参数。
