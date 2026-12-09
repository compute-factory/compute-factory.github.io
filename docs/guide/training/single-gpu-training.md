---
title: 单卡训练流程
description: 顺着「数据准备 → 前向传播 → 计算损失 → 反向传播 → 更新权重」五步闭环拆解单卡模型训练的机理及算例，再展开显存账本、混合精度与 nanochat 实测对照。
---

# 单卡训练流程

推理阶段只需要把训练好的权重放进显存，按输入序列算一遍前向即可输出文本；而训练阶段要让模型权重在成千上万轮迭代里不断改写自己，直到预测分布贴近真实语料。由于多了误差求导与参数更新两套动作，同一规模的模型在单张 GPU 上训练所需的显存容量、计算步骤与工程状态都要比推理复杂得多。

要想看懂训练进程在忙什么、为什么常出现显存不足（Out-of-Memory, OOM），必须顺着单步迭代的因果链路从头走一遍。下文先给出整条单卡训练闭环的竖向结构图与分步概览，再为五个核心步骤各立一章讲清流转关系与数学原理，将配套小模型手算算例收入可展开折叠块中；走通五步主干之后，再展开显存账本、梯度累积与混合精度等系统机制，最后在极简开源项目 [nanochat](https://github.com/karpathy/nanochat) 上完成单卡实测对照。

## 训练全流程概览

**单卡训练的每一次迭代都严格沿着「数据准备 $\to$ 前向传播 $\to$ 计算损失及输出梯度 $\to$ 反向传播 $\to$ 更新权重」自上而下推进，前一阶段的张量输出直接构成下一阶段的计算输入。**

![单卡模型训练全流程五步闭环](/images/training/single-gpu-training/training-overview-vertical.svg)

*图 1：单卡模型训练全流程五步闭环竖向结构图。左侧主干依次串联从样本读取到权重更新的五个阶段，右侧虚线与实线轨道分别表示前向激活跨步暂存，以及权重更新后回流开启下一轮迭代。*

对照图 1 从上到下的五个阶段，各自完成的工作如下：

1. **数据准备（DataLoader）**：从磁盘读取原始文本语料并转换为整数词元（Token）编号序列，按固定长度整理出输入序列 `inputs` 和对应的标准答案 `targets`，打包成一个批次送入 GPU。
2. **前向传播（Forward Pass）**：将 `inputs` 依次送入网络各层完成向量映射与矩阵运算，得出每个位置对词表全部候选词的预测打分 `logits`，同时把供求导使用的中间计算结果（激活值）暂存进显存。
3. **计算损失及输出梯度（Loss）**：将预测打分 `logits` 归一化为概率分布并与标准答案 `targets` 对比，算出衡量误差大小的标量数值 `loss`，同时算好输出层第一道误差梯度作为反向传播的起点。
4. **反向传播（Backward Pass）**：从起点误差梯度出发，沿着计算图从输出层逆序走回输入层，结合第 2 步暂存的激活值逐层算出每个参数的梯度，并在消费完本层激活后立刻释放其显存。
5. **更新权重（Optimizer Step）**：优化器读取本步算出的参数梯度以及历史统计状态，按更新规则改写模型权重，随后清空梯度缓存，让更新后的权重进入下一轮前向计算。

<mark>训练与推理在流程上的本质分界在于：推理只走第 1 步与第 2 步即可输出结果，而训练必须补全第 3 至第 5 步来持续改写权重。</mark>下面按图 1 顺序逐章拆解这五个阶段；每章附带的折叠计算实例均沿用同一套最小演示设定：**词表共 3 个词元（`0: "<|bos|>"`、`1: "AI"`、`2: "训练"`）**、两层极简网络（隐藏维 $d = 2$），在序列 `"<|bos|> AI 训练"` 上追踪单步更新。

## 数据准备：DataLoader

神经网络无法直接对磁盘上长度参差不齐的字符串做矩阵乘加，必须先把语料整理成规整的整数张量才能送入 GPU。训练循环的第一步，就是由数据加载器把文本转化为成对的输入与监督目标。

**DataLoader 从磁盘文本或预处理分片中按固定形状提取词元编号，通过将同一段序列右移一位裁出 `inputs` 与 `targets`，让序列中的每个位置都能同时完成「预测下一个词元」监督。**

大语言模型训练遵循自回归（Autoregressive）预测范式：给定序列前 $t$ 个词元，模型需要预测第 $t+1$ 个词元是什么。为此，**数据加载器（DataLoader）**（参考 [PyTorch Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)）先调用**分词器**（Tokenizer）把原始文本切分为词表里的整数编号，再按设定的**微批次大小**（Batch Size, $B$）与**序列长度**（Sequence Length, $T$）取出长度为 $T + 1$ 的连续编号行 `row`，用错位一位的切片同时得到输入与标准答案：

```python
# row 的形状为 (B, T + 1)，包含连续的 T + 1 个词元编号
inputs = row[:, :-1]   # 取前 T 个位置 [0, 1, ..., T-1]，形状 (B, T)
targets = row[:, 1:]   # 取右移一位的后 T 个位置 [1, 2, ..., T]，形状 (B, T)
```

按照这一错位关系，对批次内任意样本下标 $b$ 与时间步 $t \in \{0, \dots, T - 1\}$，输入位置 `inputs[b, t]` 需要预测的目标恰好就是同一序列的下一个词元：

$$\text{inputs}[b, t] = x_t \quad \Longrightarrow \quad \text{targets}[b, t] = x_{t+1} \tag{1}$$

这样处理后，单次送进 GPU 的有效监督词元总量等于 $B \cdot T$，整条序列无需循环推理 $T$ 次就能在后续矩阵乘法里一次并行算完。而在工程实践中（如 `nanochat/dataloader.py`），原始语料里的单篇文章往往长短不一，如果直接按最长样本补齐大量无意义的 `<pad>` 占位符，会让矩阵计算单元空转；因此主流训练框架普遍采用**样本打包（Packing）**：把多篇短文档用文档起始符 `<|bos|>` 首尾拼接塞满长度 $T + 1$ 的连续行，再整块送入 GPU 显存，防止显卡计算阶段等待 CPU 拆包。

::: details 点击展开：DataLoader 错位切分与贯穿模型设定计算实例
为了把五步连贯地手算一遍，全篇五章统一采用同一个**最小可手算演示配置**：
- 词表共有 $V = 3$ 个词元：`{0: "<|bos|>", 1: "AI", 2: "训练"}`。
- 微批次大小 $B = 1$，序列长度 $T = 2$。
- 网络包含两层线性变换（隐藏维度 $d = 2$，第一层权重 $W_1 \in \mathbb{R}^{2 \times 2}$，输出层权重 $W_2 \in \mathbb{R}^{2 \times 3}$）。

假设磁盘读入短句 `"AI 训练"`，在句首拼上起始符 `0` 后形成长度为 $T + 1 = 3$ 的编号行 `row = [0, 1, 2]`。按 `row[:, :-1]` 与 `row[:, 1:]` 切片，DataLoader 产出两张形状为 `[1, 2]` 的整数张量：

- `inputs = [[0, 1]]`（对应输入词元 `"<|bos|>"`, `"AI"`）
- `targets = [[1, 2]]`（对应监督目标 `"AI"`, `"训练"`）

观察位置对照结果：位置 $t = 0$ 输入 `"<|bos|>"` 负责预测 `"AI"`，位置 $t = 1$ 输入 `"AI"` 负责预测 `"训练"`（标准答案词元编号 $c = 2$）。后续前向传播、损失、反向传播与更新权重的例子将紧扣位置 $t = 1$ 连续追踪完整数值流。
:::

## 前向传播

拿到形状为 `[B, T]` 的整数张量 `inputs` 后，数据正式进入神经网络。这一步既要沿着网络层从浅到深推导出对全词表的预测分数，又必须把后续求导所需的中间张量妥善留存在显存中。

**前向传播（Forward Pass）将离散词元输入依次映射为多层连续特征，最终输出形状为 `[B, T, V]` 的未归一化预测打分 `logits`，同时将各层的中间计算结果作为激活值暂存于显存，供后续反向传播求导使用。**

在真实的大语言模型（如数十层 Transformer 解码器）中，前向传播必须严格区分**内部隐藏层**与**最末端输出头**：

- **多层内部隐藏计算（特征空间 $d$ 维，不对应具体词元）**：输入的词元编号先经**词嵌入查表**（Embedding）转为维度为 $d$ 的向量，随后连续穿过 $L$ 层隐藏层（如注意力与前馈网络）。在这几十层的内部变换里，所有中间张量始终停留在抽象的特征空间中，每个坐标值都不对应词表里的某个具体词汇。
- **最末端输出投影头（LM Head，映射到词表 $V$ 维）**：直到最后一层隐藏层产出最终特征向量，模型才用最后一个线性层 $W_{\text{head}} \in \mathbb{R}^{d \times V}$ 将其投影回词表大小 $V$ 维。由于 $W_{\text{head}}$ 的 $V$ 列事先按词表编号 `0, 1, ..., V - 1` 排好，**只有这最后一步输出头算出的 `logits`（对应下面两层演示网络中的 $Y_2$），其第 $j$ 个分量才精确对应词表中第 $j$ 号候选词元的预测打分。**

为了便于贯穿前向与反向的手算追踪，演示网络只保留一层内部隐藏层（第 1 层：$X_1 \in \mathbb{R}^{1 \times d}$ 为输入、$W_1 \in \mathbb{R}^{d \times d}$ 为权重、$Y_1 \in \mathbb{R}^{1 \times d}$ 为线性输出），经 $\text{ReLU}(Y_1) = \max(0, Y_1)$ 激活后得到第 2 层的输入 $X_2 \in \mathbb{R}^{1 \times d}$，再由末端输出头（第 2 层：权重 $W_2 \in \mathbb{R}^{d \times V}$）算出最终输出打分 $Y_2 \in \mathbb{R}^{1 \times V}$：

$$
\begin{aligned}
Y_1 &= X_1 W_1 &&\text{（第 1 层隐藏层：输入向量乘权重，仍在特征空间）} \\
X_2 &= \text{ReLU}(Y_1) &&\text{（经激活门控后，成为第 2 层的输入）} \\
Y_2 &= X_2 W_2 &&\text{（第 2 层输出头：投影到词表维得打分 logits）}
\end{aligned}
\tag{2}
$$

在前向计算过程中，除了最终交给下一步算损失的 `logits`（$Y_2$）之外，每一层自身的输入（第 1 层的 $X_1$、第 2 层的 $X_2$）以及激活门控需要的第 1 层输出 $Y_1$ 都必须作为中间缓存留在 GPU 显存中。<mark>推理时算完输出就可以直接覆写或丢弃这些前向缓存，而训练时必须保留到第 4 步反向传播消费完毕才能释放，这正是训练比推理占用更多动态显存的直接原因。</mark>

::: details 点击展开：前向传播及缓存计算实例
沿用同一个 **3 词表**（`0: "<|bos|>"`、`1: "AI"`、`2: "训练"`）：在 DataLoader 切片的 $t = 1$ 位置，模型收到的输入是编号 `1`（`"AI"`），标准答案目标为编号 `2`（`"训练"`）。

设 `"AI"` 经词嵌入查表后送入第 1 层的**输入向量**为 $X_1 = [1.0,\; 0.5]$，第 1 层隐藏权重为 $W_1 \in \mathbb{R}^{2 \times 2}$，第 2 层末端输出头（LM Head）权重为 $W_2 \in \mathbb{R}^{2 \times 3}$：

$$W_1 = \begin{bmatrix} 0.5 & -0.2 \\ 0.4 & 0.8 \end{bmatrix}, \qquad W_2 = \begin{bmatrix} 0.0 & 1.0 & 1.0 \\ 0.5 & 0.5 & 0.0 \end{bmatrix}$$

第 1 层算出的 $Y_1$ 与激活后的 $X_2$ 仍停留在 2 维隐藏特征空间，**不对应词表中的任何词**；只有末端第 2 层输出头 $W_2$ 的 **3 列按词表编号顺序分别对应 3 个候选词元**——第 `0` 列 $[0.0, 0.5]^\top$ 对应 `"<|bos|>"`，第 `1` 列 $[1.0, 0.5]^\top$ 对应 `"AI"`，第 `2` 列 $[1.0, 0.0]^\top$ 对应 `"训练"`。顺着式 (2) 从第 1 层算到第 2 层：

1. **第 1 层隐藏线性输出 $Y_1 = X_1 W_1$**：
   $$
   \begin{aligned}
   Y_{1,0} &= 1.0 \times 0.5 + 0.5 \times 0.4 &&\text{（第 0 维点积）} \\
   &= 0.7 &&\text{（得出第 1 层输出第 0 分量）} \\
   Y_{1,1} &= 1.0 \times (-0.2) + 0.5 \times 0.8 &&\text{（第 1 维点积）} \\
   &= 0.2 &&\text{（得出第 1 层输出第 1 分量）}
   \end{aligned}
   $$
2. **经过 ReLU 转为第 2 层输入 $X_2 = \text{ReLU}(Y_1)$**：由于 $Y_1 = [0.7,\; 0.2]$ 两个分量均大于 $0$，全部放行保留，得到第 2 层输入 $X_2 = [0.7,\; 0.2]$。
3. **第 2 层输出头线性投影 $Y_2 = X_2 W_2$（按列依次给词表 3 个候选词打分）**：
   $$
   \begin{aligned}
   Y_{2,0} &= 0.7 \times 0.0 + 0.2 \times 0.5 = 0.1 &&\text{（第 0 列：候选词 "<|bos|>" 得分）} \\
   Y_{2,1} &= 0.7 \times 1.0 + 0.2 \times 0.5 = 0.8 &&\text{（第 1 列：候选词 "AI" 得分）} \\
   Y_{2,2} &= 0.7 \times 1.0 + 0.2 \times 0.0 = 0.7 &&\text{（第 2 列：候选词 "训练" 得分）}
   \end{aligned}
   $$

前向传播结束时，第 2 层输出 `logits` 向量 $Y_2 = [0.1,\; 0.8,\; 0.7]$——无论输入是什么，输出层都会对全词表每个候选词算出一个打分，再交给下一步转为概率。本例中错词 `"AI"` 拿到最高分（`0.8`），高于标准答案 `"训练"`（`0.7`）。同时显存内从前到后保留了第 1 层输入 $X_1 = [1.0,\; 0.5]$、第 1 层输出 $Y_1 = [0.7,\; 0.2]$ 与第 2 层输入 $X_2 = [0.7,\; 0.2]$ 等待反向求导使用。
:::

## 计算损失及输出梯度

走出前向传播后，我们只拿到了可正可负的原始打分 `logits`，还无法量化本次预测究竟偏离标准答案多远，更还没有产出驱动参数调整的误差起点。这一步负责把 `logits` 与 `targets` 放到同一把标尺下比较，得出损失并推导出反向求导的第一道梯度。

**损失计算阶段先用 Softmax 与交叉熵将无界打分 `logits` 压缩为单一标量损失 $\mathcal{L}$，同时在对第 2 层输出 `logits`（$Y_2$）求偏导后直接得到形式极简的输出梯度起点 $\frac{\partial \mathcal{L}}{\partial Y_2} = p - y^*$。**

前向传播末端由第 2 层输出头算出的 `logits` 向量 $Y_2 = [Y_{2,0}, Y_{2,1}, \dots, Y_{2,V-1}]$ 长度等于词表大小 $V$。这里的下标 $0, 1, \dots, V-1$ 通过输出头的列顺序绑定了词表中的每个词元；各个分量 $Y_{2,j}$ 本身可以是任意正负实数，反映模型认为第 $j$ 号词元作为下一个词的倾向强弱。与此同时，DataLoader 给出的标准答案是一个确定的词元编号（记为**标准答案编号 $c$**，例如例子里的 $c = 2$ 代表 `"训练"`）。

由于任意实数打分 $Y_2$ 不能直接当作概率，也无法与单个整数编号 $c$ 直接相减，因此损失计算阶段按顺序执行两步变换：先对全词表打分 $Y_2$ 应用 **Softmax** 函数，将无界实数全部映射到 $(0, 1)$ 区间且总和为 `1` 的概率分布 $p = [p_0, p_1, \dots, p_{V-1}]$（对任意词元编号 $j \in \{0, 1, \dots, V - 1\}$）：

$$p_j = \frac{e^{Y_{2,j}}}{\sum_{k=0}^{V-1} e^{Y_{2,k}}} \tag{3}$$

得到每个候选词的预测概率后，再按标准答案编号 $c$ 取出正确答案分到的概率 $p_c$，计算**交叉熵损失（Cross-Entropy Loss）**：

$$\mathcal{L} = -\ln p_c \tag{4}$$

式 (4) 只惩罚标准答案位置的概率：模型给正确词元 $c$ 分配的概率 $p_c$ 越接近 `1`，损失 $\mathcal{L}$ 越逼近 `0`；若模型把概率分散给错误词导致 $p_c \to 0$，损失就会迅速升高。

接着要把这一个标量损失 $\mathcal{L}$ 对第 2 层输出打分 $Y_2$ 求偏导，得到反向传播的起点输出梯度 $\frac{\partial \mathcal{L}}{\partial Y_2}$。为了与长度为 $V$ 的概率分布 $p$ 逐位对齐，把标准答案编号 $c$ 改写成长度为 $V$ 的目标概率向量——**独热向量（One-Hot Vector）** $y^*$（带星号以示标准答案标签）：仅在正确词元编号 $c$ 处取 `1`（目标概率 100%），其余所有错误词元编号处取 `0`（目标概率 0%）。把式 (3) 与式 (4) 联立对 $Y_2$ 求偏导，结果恰好化简为「当前预测概率分布减去目标分布」：

$$\frac{\partial \mathcal{L}}{\partial Y_2} = p - y^* \tag{5}$$

::: details 点击展开：式 (5) 梯度公式 ∂L/∂Y₂ = p - y* 完整推导
记 Softmax 归一化分母为 $S = \sum_{k=0}^{V-1} e^{Y_{2,k}}$，则任意词元 $k$ 的预测概率为 $p_k = e^{Y_{2,k}} / S$。

1. **先把交叉熵损失写成含 $S$ 与 $Y_{2,c}$ 的形式**：
   $$
   \begin{aligned}
   \mathcal{L} &= -\ln p_c &&\text{（代入交叉熵定义）} \\
   &= -\ln\!\left(\frac{e^{Y_{2,c}}}{S}\right) &&\text{（代入 Softmax 概率）} \\
   &= \ln S - Y_{2,c} &&\text{（拆开分式对数，便于逐项求导）}
   \end{aligned}
   $$
2. **先求通用项 $\ln S$ 对任意分量 $Y_{2,j}$ 的偏导数**：
   $$
   \begin{aligned}
   \frac{\partial \ln S}{\partial Y_{2,j}} &= \frac{1}{S} \cdot \frac{\partial S}{\partial Y_{2,j}} &&\text{（对数函数链式求导）} \\
   &= \frac{1}{S} \cdot e^{Y_{2,j}} &&\text{（求和项中仅第 j 项非零）} \\
   &= p_j &&\text{（还原为第 j 个词元的概率）}
   \end{aligned}
   $$
3. **分两种情况对 $\mathcal{L} = \ln S - Y_{2,c}$ 求偏导**：
   - **当 $j = c$（标准答案所在位置）时**，$\frac{\partial Y_{2,c}}{\partial Y_{2,c}} = 1$：
     $$
     \begin{aligned}
     \frac{\partial \mathcal{L}}{\partial Y_{2,c}} &= \frac{\partial \ln S}{\partial Y_{2,c}} - \frac{\partial Y_{2,c}}{\partial Y_{2,c}} &&\text{（两项分别对当前分量求导）} \\
     &= p_c - 1 &&\text{（代入第 2 步结果与导数 1）}
     \end{aligned}
     $$
   - **当 $j \neq c$（其他错误词元位置）时**，$Y_{2,c}$ 不含 $Y_{2,j}$，因此 $\frac{\partial Y_{2,c}}{\partial Y_{2,j}} = 0$：
     $$
     \begin{aligned}
     \frac{\partial \mathcal{L}}{\partial Y_{2,j}} &= \frac{\partial \ln S}{\partial Y_{2,j}} - 0 &&\text{（目标位置打分视作常数，求导为 0）} \\
     &= p_j &&\text{（只剩该错误词的预测概率）}
     \end{aligned}
     $$
4. **用独热向量 $y^*$ 合并两类结果**：因为独热向量在 $j = c$ 处满足 $y^*_c = 1$、在 $j \neq c$ 处满足 $y^*_j = 0$，上面两种情况对任意 $j \in \{0, \dots, V - 1\}$ 均可统一写为 $\frac{\partial \mathcal{L}}{\partial Y_{2,j}} = p_j - y^*_j$，写成整向量形式即 $\frac{\partial \mathcal{L}}{\partial Y_2} = p - y^*$。
:::

式 (5) 直接揭示了训练的「纠偏方向」：在梯度下降沿负梯度更新的规则下，对于任何错误词（$y^*_j = 0$），梯度 $p_j > 0$（后续更新会压低它的打分）；而对于标准答案（$y^*_c = 1$），梯度 $p_c - 1 < 0$（后续更新会抬高它的打分）。此外，当单个批次包含 $M$ 个有效监督位置（例如 $M = B \cdot T$）时，PyTorch 的 `F.cross_entropy` 默认取全部有效位置的损失均值，每个位置回传的输出梯度也随之按 $\frac{1}{M}$ 等比例缩小。

::: details 点击展开：交叉熵损失与输出起点梯度计算实例
词表仍为 `{0: "<|bos|>", 1: "AI", 2: "训练"}`，将前向传播算出的第 2 层 `logits` 向量 $Y_2 = [0.1,\; 0.8,\; 0.7]$（标准答案编号 $c = 2$ 即 `"训练"`，对应独热向量 $y^* = [0,\; 0,\; 1]$）代入计算：

1. **计算自然指数与归一化分母**：
   $$
   \begin{aligned}
   e^{0.1} &\approx 1.1052, \quad e^{0.8} \approx 2.2255, \quad e^{0.7} \approx 2.0138 &&\text{（逐项取指数）} \\
   \sum_{k=0}^{2} e^{Y_{2,k}} &\approx 1.1052 + 2.2255 + 2.0138 &&\text{（求指数和）} \\
   &= 5.3445 &&\text{（Softmax 分母）}
   \end{aligned}
   $$
2. **得出概率分布与交叉熵损失（式 3 与式 4）**：
   $$
   \begin{aligned}
   p &= \left[\frac{1.1052}{5.3445},\; \frac{2.2255}{5.3445},\; \frac{2.0138}{5.3445}\right] &&\text{（按分母归一化）} \\
   &\approx [0.2068,\; 0.4164,\; 0.3768] &&\text{（三词预测概率）} \\
   \mathcal{L} &= -\ln(0.3768) &&\text{（代入标准答案 2 的概率）} \\
   &\approx 0.9761 &&\text{（本步交叉熵标量损失）}
   \end{aligned}
   $$
3. **直接算得第 2 层输出起点梯度（代入式 5）**：
   $$
   \begin{aligned}
   \frac{\partial \mathcal{L}}{\partial Y_2} &= p - y^* &&\text{（应用 Softmax + 交叉熵合并导数）} \\
   &= [0.2068,\; 0.4164,\; 0.3768] - [0,\; 0,\; 1] &&\text{（代入概率与独热标签）} \\
   &= [0.2068,\; 0.4164,\; -0.6232] &&\text{（传给反向传播的起点梯度）}
   \end{aligned}
   $$

结果中只有正确目标位置 `2` 拿到负梯度 `-0.6232`（提示抬高得分），而错猜最高分 `"AI"` 拿到最大正梯度 `+0.4164`（提示压低得分）。
:::

## 反向传播

此时我们已经得到最后一层输出 `logits`（$Y_2$）的起点梯度 $\frac{\partial \mathcal{L}}{\partial Y_2}$，但距离改写整个网络还差最关键的拆解动作：不仅输出头需要调整，前面每一层隐藏层权重各自造成多少误差、该往哪个方向改，必须沿计算图从后往前逐层拆算并把误差一路递回去。

**反向传播（Backward Pass）依托自动微分引擎沿计算图从后往前逐层求导：每层借助前向暂存的本层输入 $X$ 算出权重梯度（写入参数张量的 `.grad` 属性，即 `param.grad`），同时算出对本层输入的梯度 $\frac{\partial \mathcal{L}}{\partial X}$ 传给前一层当作上一层的输出梯度，随后立刻释放已消费完的前向激活缓存。**

在 PyTorch 的**自动微分**（Autograd）框架（参考 [PyTorch Autograd Tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)）中，模型里每一个可训练权重参数对象（例如 `W1`、`W2`，统称 `param`）都会配有一块同形状的梯度缓存属性 **`param.grad`**（即 `W1.grad`、`W2.grad`）。调用 `loss.backward()` 的目的，就是按从后往前的顺序算出所有权重对应的偏导数并填进各自的 `.grad` 中，供第 5 步优化器读取并更新参数。

先看神经网络里最基本的**单层线性变换**：用最常见的 $X \in \mathbb{R}^{B \times m}$ 表示该层的输入、$W \in \mathbb{R}^{m \times n}$ 表示该层的权重、$Y \in \mathbb{R}^{B \times n}$ 表示该层的输出，其前向计算公式为：

$$Y = X W \tag{6}$$

在反向传播走到这一层时，后面一层已经算好并递回了损失 $\mathcal{L}$ 对本层输出 $Y$ 的梯度 $\frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{B \times n}$。根据多元微积分链式法则，这一层必须同时完成两条求导计算——一条算给自己权重的梯度，另一条算给前一层的传递梯度：

$$\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}, \qquad \frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top \tag{7}$$

::: details 点击展开：式 (7) 矩阵链式求导完整推导
按矩阵乘法定义，第 $r$ 个样本的第 $j$ 个输出分量为 $Y_{r, j} = \sum_{k=0}^{m-1} X_{r, k} W_{k, j}$。

1. **推导权重梯度 $\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}$**：权重元素 $W_{i, j}$ 参与了输出矩阵第 $j$ 列全部行 $r$ 的乘法，且对应系数正是输入分量 $X_{r, i}$（即 $\frac{\partial Y_{r, j}}{\partial W_{i, j}} = X_{r, i}$）。把所有样本行 $r$ 的路径相加：
   $$
   \begin{aligned}
   \frac{\partial \mathcal{L}}{\partial W_{i,j}} &= \sum_{r=0}^{B-1} \frac{\partial \mathcal{L}}{\partial Y_{r,j}} \cdot \frac{\partial Y_{r,j}}{\partial W_{i,j}} &&\text{（累加该权重影响的所有输出行）} \\
   &= \sum_{r=0}^{B-1} \left(\frac{\partial \mathcal{L}}{\partial Y}\right)_{r,j} \cdot X_{r,i} &&\text{（代入输出梯度与该层输入）} \\
   &= \sum_{r=0}^{B-1} (X^\top)_{i,r} \cdot \left(\frac{\partial \mathcal{L}}{\partial Y}\right)_{r,j} &&\text{（将输入矩阵转置使相邻下标对齐）} \\
   &= \left(X^\top \frac{\partial \mathcal{L}}{\partial Y}\right)_{i,j} &&\text{（合并为矩阵乘法形式）}
   \end{aligned}
   $$
2. **推导输入梯度 $\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$**：第 $r$ 行的输入分量 $X_{r, i}$ 参与了该行全部输出列 $j$ 的乘法，且对应系数为权重 $W_{i, j}$（即 $\frac{\partial Y_{r, j}}{\partial X_{r, i}} = W_{i, j}$）。把所有输出列 $j$ 的路径相加：
   $$
   \begin{aligned}
   \frac{\partial \mathcal{L}}{\partial X_{r,i}} &= \sum_{j=0}^{n-1} \frac{\partial \mathcal{L}}{\partial Y_{r,j}} \cdot \frac{\partial Y_{r,j}}{\partial X_{r,i}} &&\text{（累加该输入特征影响的所有输出列）} \\
   &= \sum_{j=0}^{n-1} \left(\frac{\partial \mathcal{L}}{\partial Y}\right)_{r,j} \cdot W_{i,j} &&\text{（代入输出梯度与该层权重）} \\
   &= \sum_{j=0}^{n-1} \left(\frac{\partial \mathcal{L}}{\partial Y}\right)_{r,j} \cdot (W^\top)_{j,i} &&\text{（把权重矩阵转置使求和下标相邻）} \\
   &= \left(\frac{\partial \mathcal{L}}{\partial Y} W^\top\right)_{r,i} &&\text{（合并为矩阵乘法形式）}
   \end{aligned}
   $$
:::

式 (7) 中两项结果有着截然不同的去向：左式 $\frac{\partial \mathcal{L}}{\partial W}$ 留在本层写进 `param.grad`，供后续优化器改写该层权重；右式 $\frac{\partial \mathcal{L}}{\partial X}$ 则**充当跨层传递的接力棒**——把它回传给上一层，正好就是上一层反向求导时需要的「对其自身输出的梯度」。

把前向传播中的两层演示网络（式 2）按层号下标对齐到式 (6) 与式 (7)，就能直接看清这一「后层递给前层」的接力关系：
- **前一层（第 1 层隐藏层）**：输入记为 $X_1$、权重为 $W_1$、输出记为 $Y_1$，即 $Y_1 = X_1 W_1$；
- **层间激活连接**：$X_2 = \text{ReLU}(Y_1)$，把第 1 层的输出经过非线性门控后变成第 2 层的输入；
- **后一层（第 2 层输出头）**：输入记为 $X_2$、权重为 $W_2$、输出记为 $Y_2$，即 $Y_2 = X_2 W_2$。

反向传播从第 2 层一路推回第 1 层，依次执行三步：

1. **后一层（第 2 层）先算 `W2.grad` 与自身输入梯度 $\frac{\partial \mathcal{L}}{\partial X_2}$**：第 2 层拿到第 3 步算好的起点梯度 $\frac{\partial \mathcal{L}}{\partial Y_2} = p - y^*$，并读取前向留下的本层输入 $X_2$，直接套用式 (7)：
   - 本层权重梯度：$\frac{\partial \mathcal{L}}{\partial W_2} = X_2^\top \frac{\partial \mathcal{L}}{\partial Y_2}$（写入 `W2.grad`，留给优化器）
   - 本层输入梯度：$\frac{\partial \mathcal{L}}{\partial X_2} = \frac{\partial \mathcal{L}}{\partial Y_2} W_2^\top$（**不是为了更新参数，而是准备回传给第 1 层使用**）
2. **层间传递：后一层的输入梯度变为前一层的输出梯度**：前向计算时 $X_2 = \text{ReLU}(Y_1)$ 把 $Y_1 > 0$ 的分量原样送入 $X_2$、把 $Y_1 \le 0$ 的分量截断为 `0`。相应地，反向只要把第 2 层算出的输入梯度 $\frac{\partial \mathcal{L}}{\partial X_2}$ 按前向 $Y_1$ 的正负逐分量门控（$Y_1 > 0$ 处乘 `1` 原样放行，$Y_1 \le 0$ 处乘 `0` 截断），就**直接得到了前一层（第 1 层）反推所需的输出梯度 $\frac{\partial \mathcal{L}}{\partial Y_1}$**（若两层之间没有激活门控而直接相连 $X_2 = Y_1$，则更直接有 $\frac{\partial \mathcal{L}}{\partial Y_1} = \frac{\partial \mathcal{L}}{\partial X_2}$）。此时第 2 层的输入缓存 $X_2$ 已经消费完毕，立刻从显存释放。
3. **前一层（第 1 层）接过 $\frac{\partial \mathcal{L}}{\partial Y_1}$ 继续求导并算完释放**：第 1 层收到第 2 层递来的 $\frac{\partial \mathcal{L}}{\partial Y_1}$，读取更前面留存的本层输入 $X_1$，再次套用式 (7)：
   - 本层权重梯度：$\frac{\partial \mathcal{L}}{\partial W_1} = X_1^\top \frac{\partial \mathcal{L}}{\partial Y_1}$（写入 `W1.grad`，留给优化器）
   - 若前面还有更浅的网络层或词嵌入层，继续算 $\frac{\partial \mathcal{L}}{\partial X_1} = \frac{\partial \mathcal{L}}{\partial Y_1} W_1^\top$ 接力递回前层；算完后立刻释放显存中的 $X_1$ 与 $Y_1$。

<mark>看清这三步接力关系，也就明白了梯度递推与激活释放的本质：每一层都用后一层递回的「本层输出梯度 $\frac{\partial \mathcal{L}}{\partial Y}$」算出自身的 `.grad`，再额外算出「本层输入梯度 $\frac{\partial \mathcal{L}}{\partial X}$」送给上一层当作上一层的「输出梯度」；用完的前向输入缓存 $X_2$、$Y_1$、$X_1$ 逐层清空，反向结束时显存里只留下各层参数梯度 `param.grad`。</mark>

::: details 点击展开：两层网络反向传播计算实例
延续前面算例：已知第 3 步得到的第 2 层输出梯度 $\frac{\partial \mathcal{L}}{\partial Y_2} = [0.2068,\; 0.4164,\; -0.6232]$，以及前向留存在显存中的三个张量（按从后往前消费顺序依次为：第 2 层输入 $X_2 = [0.7,\; 0.2]$、第 1 层输出 $Y_1 = [0.7,\; 0.2]$ 与第 1 层输入 $X_1 = [1.0,\; 0.5]$）。演示后一层如何把输入梯度递给前一层继续反向求导：

1. **第 2 层（输出头）先算出自身权重梯度 `W2.grad`**：
   $$
   \begin{aligned}
   \frac{\partial \mathcal{L}}{\partial W_2} &= X_2^\top \frac{\partial \mathcal{L}}{\partial Y_2} &&\text{（代入式 7 权重梯度公式）} \\
   &= \begin{bmatrix} 0.7 \\ 0.2 \end{bmatrix} \begin{bmatrix} 0.2068 & 0.4164 & -0.6232 \end{bmatrix} &&\text{（代入第 2 层输入与输出梯度）} \\
   &= \begin{bmatrix} 0.1448 & 0.2915 & -0.4362 \\ 0.0414 & 0.0833 & -0.1246 \end{bmatrix} &&\text{（写入 W2.grad 留给优化器）}
   \end{aligned}
   $$
2. **第 2 层算出自身输入梯度 $\frac{\partial \mathcal{L}}{\partial X_2}$，并穿过 ReLU 递给第 1 层**：
   $$
   \begin{aligned}
   \frac{\partial \mathcal{L}}{\partial X_2} &= \frac{\partial \mathcal{L}}{\partial Y_2} W_2^\top &&\text{（代入式 7 输入梯度公式）} \\
   &= \begin{bmatrix} 0.2068 & 0.4164 & -0.6232 \end{bmatrix} \begin{bmatrix} 0.0 & 0.5 \\ 1.0 & 0.5 \\ 1.0 & 0.0 \end{bmatrix} &&\text{（代入输出梯度与第 2 层权重转置）} \\
   &= \begin{bmatrix} -0.2068 & 0.3116 \end{bmatrix} &&\text{（得出第 2 层输入梯度）}
   \end{aligned}
   $$
   至此第 2 层输入 $X_2$ 使用完毕并从显存释放；因前向第 1 层输出 $Y_1 = [0.7,\; 0.2]$ 两个分量均大于 `0`，穿过 ReLU 门控全部乘 `1` 放行，第 2 层递出的 $\frac{\partial \mathcal{L}}{\partial X_2}$ 直接作为**第 1 层的输出梯度** $\frac{\partial \mathcal{L}}{\partial Y_1} = [-0.2068,\; 0.3116]$。
3. **第 1 层（隐藏层）接过 $\frac{\partial \mathcal{L}}{\partial Y_1}$ 算出自身权重梯度 `W1.grad`**：
   $$
   \begin{aligned}
   \frac{\partial \mathcal{L}}{\partial W_1} &= X_1^\top \frac{\partial \mathcal{L}}{\partial Y_1} &&\text{（代入第 1 层输入与后层递来的输出梯度）} \\
   &= \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} \begin{bmatrix} -0.2068 & 0.3116 \end{bmatrix} &&\text{（代入第 1 层输入向量数值）} \\
   &= \begin{bmatrix} -0.2068 & 0.3116 \\ -0.1034 & 0.1558 \end{bmatrix} &&\text{（写入 W1.grad 留给优化器）}
   \end{aligned}
   $$

随后第 1 层输入 $X_1$ 与输出 $Y_1$ 全部从显存释放，此时显存里只剩模型权重 `W1`、`W2` 以及刚写好的梯度 `W1.grad`、`W2.grad`。
:::

## 更新权重

反向传播执行完毕后，网络权重本身的数值其实仍然原封不动，我们只是拿到了挂在各层权重参数上的梯度张量（`param.grad`）。真正把误差信息兑现成参数改进、完成这一步闭环并清理现场迎向下一轮迭代的，就是优化器更新步骤。

**优化器（Optimizer）根据本步梯度与持久维护的历史动量统计改写模型权重，随后调用 `zero_grad(set_to_none=True)` 清空本步梯度，避免旧梯度累加污染下一轮迭代并及时交还梯度显存。**

如果采用最基础的随机梯度下降（SGD），权重只需沿着负梯度方向按**学习率**（Learning Rate, $\eta$）迈出一步：$w_t = w_{t-1} - \eta g_t$。但在深度语言模型里，词嵌入、注意力投影与深层规范化参数的梯度幅值往往相差数个数量级，固定步长极易导致震荡或停滞。现代大模型训练普遍采用 **AdamW**（带解耦权重衰减的自适应矩估计优化器）：在第 $t$ 个更新步中，优化器先按指数滑动平均更新当前参数对应的**一阶动量**（$m_t$，平滑梯度方向）与**二阶动量（$v_t$，平滑梯度平方尺度）**，经偏差修正后执行解耦权重衰减与自适应更新：

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
w_t &= w_{t-1}(1 - \eta \lambda) - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{aligned}
\tag{8}
$$

其中 $\beta_1, \beta_2$ 为动量衰减系数（典型默认值分别为 $0.9$ 和 $0.999$），$\lambda$ 为**权重衰减**（Weight Decay）系数用于约束权重过大，$\epsilon$（通常取 $10^{-8}$）用于防止分母除零。

调用 `optimizer.step()` 改写权重之后，必须紧接着调用 `zero_grad(set_to_none=True)`：PyTorch 的 `.backward()` 默认把新算出的梯度**累加**到参数现有的 `.grad` 属性上，只有清空梯度缓存才能防止不同更新步混杂；传入 `set_to_none=True` 更会直接把梯度张量底层的显存块交还给分配器，以更低的基线水位进入下一轮 `DataLoader → 前向传播`。

::: details 点击展开：AdamW 单步权重更新计算实例
选取第 2 层输出头中连接输入分量 $X_{2,0}$ 到目标词 `"训练"` 的权重元素 $W_2[0, 2] = 1.0$ 追踪更新：上一步反向传播算出它的梯度是 $g_1 = -0.4362$。设超参数 $\eta = 0.1$、$\lambda = 0.01$、$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\epsilon = 10^{-8}$，初始动量状态 $m_0 = 0, v_0 = 0$，代入第 $t = 1$ 步公式 (8)：

1. **更新一阶与二阶动量缓冲**：
   $$
   \begin{aligned}
   m_1 &= 0.9 \times 0 + 0.1 \times (-0.4362) &&\text{（代入一阶平滑系数）} \\
   &\approx -0.043625 &&\text{（得出第 1 步一阶动量）} \\
   v_1 &= 0.999 \times 0 + 0.001 \times (-0.4362)^2 &&\text{（代入二阶平滑系数）} \\
   &\approx 0.00019031 &&\text{（得出第 1 步二阶动量）}
   \end{aligned}
   $$
2. **执行第 $t = 1$ 步偏差修正**：
   $$
   \begin{aligned}
   \hat{m}_1 &= \frac{-0.043625}{1 - 0.9^1} &&\text{（除以首步偏差因子 0.1）} \\
   &= -0.4362 &&\text{（还原梯度量级）} \\
   \hat{v}_1 &= \frac{0.00019031}{1 - 0.999^1} &&\text{（除以二阶偏差因子 0.001）} \\
   &= 0.190310 &&\text{（还原梯度平方量级）}
   \end{aligned}
   $$
3. **执行解耦权重衰减并完成更新**：
   $$
   \begin{aligned}
   w_{\text{decayed}} &= 1.0 \times (1 - 0.1 \times 0.01) &&\text{（计算解耦权重衰减基值）} \\
   &= 0.9990 &&\text{（得出衰减后基值）} \\
   w_{\text{new}} &= 0.9990 - 0.1 \times \frac{-0.4362}{\sqrt{0.190310} + 10^{-8}} &&\text{（代入 AdamW 自适应步长）} \\
   &\approx 0.9990 - 0.1 \times (-1.0) &&\text{（第 1 步比值近似单位方向 -1.0）} \\
   &= 1.0990 &&\text{（得到更新后的权重值）}
   \end{aligned}
   $$

权重 $W_2[0, 2]$ 由 `1.0` 上升至 `1.0990`（而连接错词 `"AI"` 的 $W_2[0, 1]$ 因梯度为正 `+0.2915` 会相应下降）。随后清空 `W1.grad` 与 `W2.grad`；下一轮再输入 `"AI"` 时，`"训练"` 对应的 logit 随之提高，交叉熵损失相应下降。
:::

## 训练显存账本

跑通上面的五步循环后，从系统资源视角回头核算就会发现：每一步各自在显存里留下的或释放的张量，共同决定了这张 GPU 究竟能不能装下目标模型。这一章把训练显存拆成四块静态与动态账本，并说明为什么梯度累积只能压缩动态激活尖峰却降不掉静态模型状态。

### 四块显存构成及峰值时机

**单卡训练的峰值显存由「模型权重、反向梯度、优化器状态」三项静态模型状态，加上随批次大小与序列长度波动的「前向激活值」构成；完整训练峰值在第 2 个训练步而非第 1 个训练步才会出现。**

除去框架启动时预留的少量 CUDA 上下文与分配器缓存，GPU 显存中的训练张量严格归入四个部分（参考 [Hugging Face — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)）：

1. **模型权重（Weights）**：参与前向与反向矩阵运算的模型参数本体。
2. **反向梯度（Gradients）**：反向传播产出的各层权重参数梯度 `param.grad`，形状与对应可训练权重一一匹配。
3. **优化器状态（Optimizer States）**：AdamW 等优化器持久维护的一阶动量 $m_t$、二阶动量 $v_t$ 以及高精度主权重。
4. **前向激活值（Activations）**：前向传播暂存、反向算完该层即释放的动态中间张量。

![单卡训练显存四块构成与单步时间线水位](/images/training/single-gpu-training/training-memory-breakdown.svg)

*图 2：标准混合精度 AdamW 训练的每参数静态字节构成（左栏）及前两个训练步内的 GPU 显存水位演化（右栏）。*

观察图 2 右栏的时间线演化，能看清一个实际工程里极易踩坑的现象：模型加载完时只有蓝色权重；第 1 个训练步前向（`Fwd1`）产生橙色激活尖峰，反向（`Bwd1`）边算紫色梯度边释放激活；直到首次调用 `optimizer.step()`（`Opt1`），PyTorch 的 `AdamW` 才会**懒初始化**（Lazy Initialization）分配绿色一二阶动量张量，从此把常驻显存体积猛抬一倍以上。<mark>因此第 1 个训练步哪怕勉强塞进显存，第 2 个训练步的前向阶段（`Fwd2`）把激活叠加到常驻优化器状态上才触发真正的稳态峰值，往往也是 OOM 报错的高发点。</mark>

### 静态模型状态 16N 拆账

**在混合精度 + AdamW 标准配置下，一个拥有 $N$ 个参数的模型仅静态模型状态就固定消耗 $16N$ 字节显存（若以 FP32 存放梯度则升至 $18N$ 字节），相当于半精度推理权重的 8 至 9 倍。**

对照图 2 左栏的堆叠比例，常见混合精度配置下 $N$ 参数模型的静态模型状态字节公式如下：

$$M_{\text{static}} = \underbrace{2N}_{\text{BF16 权重}} + \underbrace{2N}_{\text{BF16 梯度}} + \underbrace{4N}_{\text{FP32 主权重}} + \underbrace{8N}_{\text{AdamW } m_t, v_t} = 16N \text{ Bytes} \tag{9}$$

| 运行或训练模式 | 计算权重 | 梯度 | FP32 主权重 | 优化器动量 | 静态总字节 | $1\text{B}$ 模型理论占用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 推理只读（不含 KV）** | $2N$ | $0$ | $0$ | $0$ | $2N$ | $2.0\text{ GB}$（$1.86\text{ GiB}$） |
| **纯 FP32 AdamW** | $4N$ | $4N$ | 与计算权重共用 | $8N$ | $16N$ | $16.0\text{ GB}$（$14.90\text{ GiB}$） |
| **混合精度（BF16 梯度）** | $2N$ | $2N$ | $4N$ | $8N$ | $16N$ | $16.0\text{ GB}$（$14.90\text{ GiB}$） |
| **混合精度（FP32 梯度）** | $2N$ | $4N$ | $4N$ | $8N$ | $18N$ | $18.0\text{ GB}$（$16.76\text{ GiB}$） |

若框架在多微步之间保留 `FP32` 梯度以维持更高数值精度，静态部分对应升至 `18N`。按式 (9) 即可一眼划定单卡规模红线：对一个 $7\text{B}$ 模型，半精度推理只需 `14 GB` 权重，标准混合精度 AdamW 训练仅静态模型状态便需要 $16 \times 7 \times 10^9 = 112\text{ GB}$——还没计入任何前向激活就已经是 24 GB 级消费显卡容量的 4 倍以上。<mark>其中 FP32 主权重与一二阶动量（合占 $12N$）独自吞掉了静态显存的 $75\%$。</mark>

::: details 点击展开：1B 与 7B 静态模型状态显存核算
代入 $N = 10^9$（1B）与 $N = 7 \times 10^9$（7B）按式 (9) 核算静态模型状态：
$$
\begin{aligned}
M_{\text{static}}(1\text{B}) &= (2 + 2 + 4 + 8) \times 10^9 &&\text{（按 16N 逐项求和）} \\
&= 16 \times 10^9\text{ Bytes} &&\text{（展开字节总量）} \\
&= 16.0\text{ GB} &&\text{（换算十进制 GB）} \\
&\approx 14.90\text{ GiB} &&\text{（除以 } 1024^3 \text{ 得 GiB）}
\end{aligned}
$$
同理代入 $N = 7 \times 10^9$：
$$
\begin{aligned}
M_{\text{static}}(7\text{B}) &= 16 \times 7 \times 10^9 &&\text{（代入 7B 参数量）} \\
&= 112 \times 10^9\text{ Bytes} &&\text{（得出字节总量）} \\
&= 112.0\text{ GB} &&\text{（换算十进制 GB）} \\
&\approx 104.31\text{ GiB} &&\text{（除以 } 1024^3 \text{ 得 GiB）}
\end{aligned}
$$
:::

### 动态激活及梯度累积

**前向激活显存随单卡微批次大小 $b$ 线性膨胀；梯度累积通过用 $K$ 轮小微批串行叠加代替单次大批量，在不抬高激活峰值的前提下保持等效大 Batch 的训练收敛性。**

权重、梯度与优化器状态这三项静态模型状态在模型规模确定后就固定了，而训练中**前向传播阶段**在显存里暂存的激活值直接取决于单次送入显卡的数据体积：设 Transformer 网络层数为 $L$、隐藏维 $d$、微批次大小 $b$、序列长度 $S$（单次送入的词元总数 $b \cdot S$ 对应前文 DataLoader 章节的 $B \cdot T$），每一层都要留下供反向求导使用的中间特征，激活占用随 $L \cdot b \cdot S \cdot d$ 快速膨胀。当显卡装得下模型与优化器却因为 `device_batch_size` 太大而 OOM 时，直接调小 $b$ 可以立刻削平激活尖峰；但如果把有效批量缩得太小，每步梯度噪声会明显加剧、拖累收敛。

工程上使用**梯度累积**（Gradient Accumulation）化解这个矛盾：将单步更新期望吃下的全局词元批大小 $B_{\text{total}}$ 拆分为 $K$ 个小微批次依次执行：

$$K = \frac{B_{\text{total}}}{b \cdot S} \tag{10}$$

![梯度累积原理：多轮微批次前反向累加进同一份梯度张量后再更新](/images/training/single-gpu-training/hf-grad-accumulation.png)

*图 3：梯度累积执行示意图。连续 3 个微批次先后完成前向与反向（蓝线与橙线），梯度持续相加到同一份红色梯度张量上；第 3 个微步完成并释放自身激活后，统一执行一次绿色优化器更新。来源：[Hugging Face — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。*

对照图 3 编写梯度累积代码时，必须守住两条边界：
- **反向前损失先除以 $K$**：因为交叉熵默认对当前微批的 $b \cdot S$ 个词元取均值，而 `.backward()` 会直接把多次反向算出的梯度相加；只有写成 `loss = loss / grad_accum_steps; loss.backward()`，累计 $K$ 轮后的总梯度才与单次跑完大批量 $B_{\text{total}}$ 严格相等。
- **静态模型状态体积不会缩小**：梯度累积把单步瞬时激活峰值压缩到 $\frac{1}{K}$，但**不会减少哪怕 1 字节权重或优化器状态**；一旦 $16N$ 本身已经超出显存容量，只能转入多卡分片或参数卸载。

::: details 点击展开：算法 1（单卡混合精度与梯度累积标准训练步伪代码）
> **算法 1：单卡混合精度与梯度累积训练步**（参考 [PyTorch AMP Examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) 与 `nanochat/scripts/base_train.py`）
> - **输入**：模型参数 $\theta$，优化器 $\text{Opt}$，微批次大小 $b$，序列长度 $S$，累积步数 $K$，缩放器 $\text{Scaler}$（仅 `FP16` 时启用）
> - **输出**：完成一次等效全局批量 $K \cdot b \cdot S$ 更新后的参数 $\theta$
>
> 1. $\text{Opt.zero\_grad}(\text{set\_to\_none}=\text{True})$
> 2. **for** $k = 1$ **to** $K$ **do**
> 3. &emsp;从 DataLoader 读取第 $k$ 组微批次 $(x_k, y_k)$，形状均为 $[b, S]$
> 4. &emsp;在低精度上下文执行前向并计算平均损失 $\mathcal{L}_k \leftarrow \text{Loss}(f_\theta(x_k), y_k)$
> 5. &emsp;按累积步数归一化 $\tilde{\mathcal{L}}_k \leftarrow \mathcal{L}_k / K$
> 6. &emsp;**if** 使用 `FP16` **then** $\text{Scaler.scale}(\tilde{\mathcal{L}}_k).\text{backward}()$ **else** $\tilde{\mathcal{L}}_k.\text{backward}()$
> 7. **end for**
> 8. **if** 使用 `FP16` **then** $\text{Scaler.step}(\text{Opt})$ 并 $\text{Scaler.update}()$ **else** $\text{Opt.step}()$
:::

## 混合精度训练

对照前面显存账本里列出的混合精度配置（图 2 及 `16N` 拆账表）会自然产生一个疑问：为什么同一个模型要在显存里同时存两份不同数据类型的权重——一份是 16 位的计算权重（`2N`），另一份是 `FP32` 主权重（`4N`）？同样占 16 个比特，`BF16` 和 `FP16` 在训练稳定性上又为什么截然不同？

### 浮点精度分工

**混合精度训练用「16 位半精度执行前反向矩阵乘 + 32 位 `FP32` 主权重承接更新累加」，既保住计算加速与激活显存减半，又避免微小梯度更新在参数加法里被舍入。**

按照 IEEE 浮点表示，任意浮点数均可拆解为**尾数**（Mantissa）与**指数**（Exponent）两部分：十进制科学计数法中写作 $1.0976 \times 10^{-9}$，计算机硬件底层则采用二进制科学计数法 $(-1)^s \times (1.\text{尾数}) \times 2^{\text{指数}}$。其中，**尾数**（对应 $1.0976$ 的有效数字部分；二进制格式隐含首位 `1` 仅存储小数比特）决定单个数值的相对精度，**指数**（对应 $-9$ 次幂部分；二进制格式表示 `2` 的幂次）决定数值跨越的数量级范围及最小非零正数下限：

![科学计数法 1.0976×10^-9 中的尾数与指数分工示意图](/images/training/single-gpu-training/float-mantissa-exponent.svg)

*图 4：以科学计数法数值 $1.0976 \times 10^{-9}$ 为例，分别用箭头标出决定有效数字精度的尾数部分（$1.0976$）与决定数量级及最小非零下限的指数部分（$-9$）。*

对照图 4 的职责分工，即可理解为何不能仅保存一份 16 位权重同时负责计算与更新。在优化器更新算式 `w_new = w - 1e-5` 中，单步调整量通常比权重本体小四到五个数量级；浮点数相加前需先对齐两个操作数的指数（将较小操作数的尾数右移），16 位格式较短的尾数在移位后无法保留微小数额的有效位，导致 `1e-5` 在舍入中被抹去，权重原地踏步。因此，**混合精度训练（Mixed-Precision Training）**（参考 [NVIDIA Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)）将同一参数拆分为两份职责：计算量最大的前反向矩阵乘法使用 16 位计算权重（`2N`），以减半激活显存并释放硬件矩阵加速单元；第 5 步优化器微更新累加以及交叉熵损失归约则保留在拥有 23 位尾数的 `FP32` 主权重（`4N`）上完成。

同为 16 比特，`BF16` 与 `FP16` 在指数和尾数上的比特位宽分配截然不同，直接决定了两者截然不同的数值表现：

| 浮点格式 | 总位宽（字节） | 位宽分配（符号 / 指数 / 尾数） | 数值动态范围 | 混合精度中的职责定位 |
| :--- | :---: | :---: | :---: | :--- |
| **FP32（单精度）** | 32 bit（4 B） | 1 / 8 / 23 | $\approx \pm 3.4 \times 10^{38}$ | 精度与范围兼备，担任主权重、Loss 与动量基准 |
| **BF16（Brain Float 16）** | 16 bit（2 B） | 1 / 8 / 7 | $\approx \pm 3.4 \times 10^{38}$ | 保留完整 8 位指数对齐 FP32，现代架构前反向首选 |
| **FP16（IEEE 半精度）** | 16 bit（2 B） | 1 / 5 / 10 | 最大 $\pm 65504$，最小正规数 $6.1 \times 10^{-5}$ | 尾数较密但仅 5 位指数，梯度幅值过小时易下溢归零 |

决定极小梯度是否下溢归零的关键因素是指数位宽提供的数量级下限，而非尾数位数提供的有效数字精度。`BF16` 保留了与 `FP32` 相同的 8 位指数（负指数最低至 $-126$），最小正规数可延伸至 $2^{-126} \approx 1.18 \times 10^{-38}$；即使其尾数仅占 7 位，单独存放 $10^{-10}$ 量级的梯度时，只需将指数设定为 $2^{-33}$，仍可借助 7 位有效数字将其稳定保留在 $10^{-10}$ 附近而不归零。相比之下，`FP16` 仅有 5 位指数（正规数负指数最低仅 $-14$），最小正规数为 $2^{-14} \approx 6.10 \times 10^{-5}$，即使借助借位次正规数，最小非零正数仍止步于 $2^{-24} \approx 5.96 \times 10^{-8}$——因此 `BF16` 的非零表示下限比 `FP16` 低 30 个数量级，而 `BF16` 短尾数在大权重加微更新上的精度局限已由 `FP32` 主权重解决。

<mark>决定训练能否收敛的核心是指数位宽赋予的动态范围，而非尾数密度：`BF16` 保留 8 位指数将非零下限对齐至 `FP32` 水平，从而稳定容纳跨度极大的反向激活梯度。</mark>

### FP16 损失缩放及 BF16 实现

**具备硬件支持的 GPU 应优先选用免缩放的 `BF16`；仅在不支持 `BF16` 的旧架构显卡上改用 `FP16`，并必须配套动态损失缩放（Loss Scaling）抢救过小的梯度。**

当硬件只提供 `FP16` 矩阵单元时，反向传播产出的大批激活梯度绝对值远低于 `FP16` 最小正规数（$6.1 \times 10^{-5}$）甚至跌破次正规数下限（$5.96 \times 10^{-8}$），落入左端的数值被硬件直接截断成 `0.0`，参数彻底丧失训练信号：

![FP16 激活梯度分布与可表示范围边界](/images/training/single-gpu-training/nvidia-fp16-gradients.png)

*图 5：模型激活梯度绝对值的对数分布与 FP16 可表示范围边界，红线左侧的大片梯度在 FP16 下直接下溢归零。来源：[NVIDIA Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)。*

解决该下溢边界的手段是**损失缩放（Loss Scaling）**（参考 [PyTorch AMP Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)）：在调用 `.backward()` 前先把标量 `loss` 乘以一个较大的缩放因子 $S$（例如 $65536$），利用链式法则将整条反向路径上的所有梯度同步右移 $S$ 倍拉进 `FP16` 安全区间；随后在 `optimizer.step()` 前，由 `GradScaler` 先把梯度乘以 $1/S$ 还原成真实尺度并检测是否存在 `Inf` 或 `NaN`——一旦溢出则跳过本次参数更新并自动把 $S$ 减半重试。

::: details 点击展开：FP16 损失缩放单步数值示例（低精度与 FP32 分工追踪）
以两层线性网络（$Y_1 = X_1 W_1$，$Y_2 = Y_1 W_2$）的单个权重轨迹为例，设输入 $X_1 = 1.0$，显存中常驻的 **`FP32` 主权重**初值为 $W_1 = W_2 = 2^{-13} \approx 1.2207 \times 10^{-4}$。追踪单个训练步中「哪些计算停留在低精度 `FP16`、哪些部分切回 `FP32`」：

1. **前向矩阵乘法（运行在低精度 `FP16`）**：
   进入 `FP16` 上下文后，框架将 `FP32` 主权重 $W_1$、$W_2$ 临时转为 **`FP16`** 计算副本，在 `FP16` 矩阵单元中执行前向乘法并输出 **`FP16`** 中间激活 $Y_1$ 与特征 $Y_2$，使激活显存减半。
2. **输出打分归约与损失计算（切回 `FP32`）**：
   末端计算 Softmax 概率与交叉熵时极易因指数求和或对数计算溢出失真，因此框架先将 `logits` **切回 `FP32`**（如 `.float()`），在 **`FP32`** 下算出标量损失 $\mathcal{L}$。
3. **放大损失并反向求导（缩放乘法在 `FP32`，反向图传递运行在低精度 `FP16`）**：
   设第 2 层收到的未缩放上游输出梯度为 $\frac{\partial \mathcal{L}}{\partial Y_2} = 2^{-13} \approx 1.2207 \times 10^{-4}$（`FP16`）。
   - **若不做损失缩放**：反向传播在 **`FP16`** 内把误差递回第 1 层输出：
     $$
     \begin{aligned}
     \frac{\partial \mathcal{L}}{\partial Y_1} &= \frac{\partial \mathcal{L}}{\partial Y_2} \cdot W_2 &&\text{（第 2 层权重把误差传回第 1 层）} \\
     &= 2^{-13} \times 2^{-13} &&\text{（代入上游梯度与第 2 层权重）} \\
     &= 2^{-26} &&\text{（真实梯度幂次已降至负 26 次方）} \\
     &\approx 1.4901 \times 10^{-8} &&\text{（低于 FP16 下限，硬件截断为 0.0）}
     \end{aligned}
     $$
     因低于 `FP16` 最小可表示非零正数（$2^{-24} \approx 5.96 \times 10^{-8}$），硬件直接将其截断为 `0.0`，写入 `W1.grad` 全变为零，训练信号彻底消失。
   - **启用损失缩放（$S = 65536 = 2^{16}$）**：先在 **`FP32`** 中把标量损失乘以 $S$ 得到 $S \cdot \mathcal{L}$，随后 `.backward()` 沿计算图在 **`FP16`** 中逆推：
     $$
     \begin{aligned}
     \frac{\partial (S\mathcal{L})}{\partial Y_2} &= 2^{16} \times 2^{-13} &&\text{（起点梯度随损失同步放大 S 倍）} \\
     &= 8.0 &&\text{（稳稳留在 FP16 安全区间）} \\
     \frac{\partial (S\mathcal{L})}{\partial Y_1} &= 8.0 \times 2^{-13} &&\text{（穿过第 2 层权重传回第 1 层）} \\
     &= 2^{-10} &&\text{（仍处于 FP16 正规数范围内）} \\
     g_{\text{scaled}} &= 1.0 \times 2^{-10} &&\text{（代入输入 X1 算得放大后权重梯度）} \\
     &= 0.0009765625 &&\text{（不再下溢归零，顺利保留数值）}
     \end{aligned}
     $$
4. **反缩放与溢出排查（切回 `FP32`）**：
   反向算出梯度并汇总进参数梯度 `param.grad`（在 `autocast` 配置下写入 `FP32` 的 `param.grad`；若此前为 `FP16` 梯度缓冲也会在此先转为 `FP32`）后，`GradScaler` 在 **`FP32`** 中将梯度乘以 $\frac{1}{S}$ 还原出真实尺度：
   $$
   \begin{aligned}
   g_{\text{true}} &= \frac{g_{\text{scaled}}}{S} &&\text{（在 FP32 中还原缩放前的真实梯度）} \\
   &= \frac{0.0009765625}{65536} &&\text{（代入缩放后梯度与缩放因子 S）} \\
   &\approx 1.4901 \times 10^{-8} &&\text{（完整找回未缩放时在 FP16 归零的信号）}
   \end{aligned}
   $$
   同时在 **`FP32`** 下检查全部参数梯度是否因放大 $S$ 倍产生 `Inf` 或 `NaN`，若安全则允许更新。
5. **优化器更新主权重（保持在 `FP32`，下步前向再转为 `FP16`）**：
   AdamW 全程在 **`FP32`** 中读取真实梯度 $g_{\text{true}} \approx 1.4901 \times 10^{-8}$ 与 **`FP32`** 一二阶动量，改写 **`FP32` 主权重** $W_1$、$W_2$，避免微更新被低精度舍入吞没；待进入下一轮前向传播时，再将更新后的主权重转换为 `FP16` 计算副本。

| 计算阶段 | 运行精度 | 核心原因 |
| :--- | :---: | :--- |
| **前向矩阵乘法与中间激活** | `FP16`（低精度） | 激活显存减半并调用半精度矩阵单元加速 |
| **末端 `logits`、Softmax 与交叉熵 `loss`** | `FP32`（回升） | 防止 `exp` 与对数求和溢出并保持损失精度 |
| **放大标量损失（`loss * S`）** | `FP32` | 确保缩放后的损失标量精确传入计算图 |
| **反向传播各层算子与梯度传递** | `FP16`（低精度） | 复用半精度算子并靠 $S$ 倍放大跨越下溢区 |
| **`GradScaler` 反缩放、查溢出与 AdamW 更新** | `FP32`（回升） | 还原真实小梯度并精确累加进主权重 |
:::

而在 Ampere（SM 80）及更新架构 GPU 上，`BF16` 拥有与 `FP32` 完全相同的 8 位指数（最小正规数约 $1.18 \times 10^{-38}$），直接覆盖图 5 左侧整块分布，**完全免去损失缩放及 `GradScaler` 检查的额外耗时**。在实际代码落地中存在两种等价风格：PyTorch 标准脚本习惯包裹 `with torch.autocast(device_type="cuda", dtype=torch.bfloat16):` 上下文由框架自动分流算子精度；而极简仓库 `nanochat` 则不依赖 `autocast`，在 `Linear.forward` 内部把 `FP32` 主权重按输入激活 `x.dtype` 显式转为半精度执行矩阵乘法，并在输出 `logits.float()` 处切回 `FP32` 计算损失。

::: details 点击展开：PyTorch autocast 标准写法及 nanochat 显式精度代码对照
1. **PyTorch `autocast`（BF16，无需 GradScaler）**：
   ```python
   model = Model().cuda()
   optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

   for inputs, targets in loader:
       optimizer.zero_grad(set_to_none=True)
       with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
           loss = model(inputs, targets)
       loss.backward()
       optimizer.step()
   ```
2. **PyTorch `autocast`（FP16，必须搭配 GradScaler）**：
   ```python
   scaler = torch.amp.GradScaler("cuda")
   for inputs, targets in loader:
       optimizer.zero_grad(set_to_none=True)
       with torch.autocast(device_type="cuda", dtype=torch.float16):
           loss = model(inputs, targets)
       scaler.scale(loss).backward()  # 放大损失，把梯度整体推入 FP16 安全区间
       scaler.step(optimizer)         # 先还原梯度尺度并排查溢出，安全时再更新
       scaler.update()                # 动态调节下一轮缩放因子 S
   ```
3. **`nanochat` 显式转换层（`nanochat/gpt.py`）**：
   ```python
   class Linear(nn.Linear):
       def forward(self, x):
           # 主权重保留 FP32，前向乘法前按输入激活 x.dtype 临时转换
           return F.linear(x, self.weight.to(dtype=x.dtype))
   ```
   这种写法使每层张量精度显式可见，并在通过环境变量切换至 `float16` 时继续配合 `GradScaler` 完成稳定缩放。
:::

## 入门动手实战

至此已经把「数据准备 $\to$ 前向传播 $\to$ 损失与输出梯度 $\to$ 反向传播 $\to$ 更新权重」五步闭环、显存账本与混合精度训练全部讲透，下面在极简开源仓库 [`nanochat`](https://github.com/karpathy/nanochat) 上跑通一组单卡对照实验，直接用实时日志和峰值显存验证每一条理论结论。

### 环境搭建及数据准备

**实战仅假定本机已安装基础 Python（3.10+）与 NVIDIA CUDA 驱动，通过独立工作目录拉取 `nanochat`、同步 GPU 依赖、下载最小 ClimbMix 分片并训练轻量级 BPE 分词器。**

先在工作区创建独立目录，避免污染全局 Python 环境：

```bash
mkdir -p ~/compute_factory_lab
cd ~/compute_factory_lab
```

- **路径说明**：请将 `~/compute_factory_lab` 按需替换为本机实际工作路径。

克隆 `nanochat` 仓库并进入项目根目录：

```bash
git clone https://github.com/karpathy/nanochat.git
cd nanochat
```

- **核心文件对应**：单卡预训练入口位于 `scripts/base_train.py`，Transformer 定义位于 `nanochat/gpt.py`，打包数据加载器位于 `nanochat/dataloader.py`，混合优化器位于 `nanochat/optim.py`。

安装包管理工具 `uv` 并同步 GPU 环境：

```bash
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv
uv sync --extra gpu
source .venv/bin/activate
```

- **环境提示**：`uv sync --extra gpu` 会按锁文件安装 PyTorch 及依赖；若本机已针对较新驱动手动配置兼容 CUDA 的 `.venv`（如 CUDA 13 轮子），请直接激活已有虚拟环境，避免覆盖驱动匹配版本。

设置独立的实验缓存根目录与离线保护变量：

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-single-card"
mkdir -p "$NANOCHAT_BASE_DIR"
export HF_HUB_OFFLINE=1
```

- **环境变量解读**：`NANOCHAT_BASE_DIR` 隔离存放数据分片与词表目录；`HF_HUB_OFFLINE=1` 用于在非 Hopper 架构 GPU 上跳过首次导入注意力模块时向 Hugging Face Hub 拉取大型预编译 kernel 包，直接回退使用 PyTorch 原生 SDPA 后端（不影响下方 `nanochat.dataset` 直接拉取数据分片）。

验证 PyTorch 与 CUDA、BF16 可用性：

```bash
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

- **检查要点**：确认打印 `cuda: True` 以及 `bf16: True`（SM 80 及以上显卡）。

下载最小 ClimbMix 数据分片（1 个训练分片 + 1 个固定验证分片，合计约 180 MB）并训练 `vocab_size=4096` 轻量分词器：

```bash
python -m nanochat.dataset -n 1
python -m scripts.tok_train --max-chars=20000000 --vocab-size=4096
```

- **命令说明**：`-n 1` 下载训练分片 `shard_00000.parquet` 与固定末位验证分片 `shard_06542.parquet`；`tok_train` 基于前 `2000` 万字符快速训练出 `tokenizer.pkl`。

### 单卡对照实验及运行

**通过保持 6 层模型（1848 万参数）及全局批大小（8192 tokens）恒定，依次切换微批次大小与计算精度，即可在单卡上直接测量激活膨胀与混合精度加速效果。**

先运行**基线实验**（`bfloat16`、`device_batch_size=4`、`grad_accum_steps=4`）：

```bash
python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=4 \
  --total-batch-size=8192 \
  --eval-every=10 \
  --eval-tokens=8192 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=-1 \
  --num-iterations=20 \
  --model-tag=lab-d6-bf16-dbs4 \
  --run=dummy
```

- **参数解读**：`--depth=6 --head-dim=64` 构造 6 层、宽度 `384`、6 头的 GPT（共 `18,481,406` 参数）；`--window-pattern=L` 确保在 SDPA 后端维持高效全上下文注意力；单微批 `4 × 512 = 2,048` 词元配合 `--total-batch-size=8192` 自动设定 `grad_accum_steps = 4`。

再运行**微批次放大 4 倍对照**（将 `--device-batch-size` 增至 `16`，梯度累积自动降为 `1` 步，总批仍为 `8192`）：

```bash
python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=16 \
  --total-batch-size=8192 \
  --eval-every=-1 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=-1 \
  --num-iterations=20 \
  --model-tag=lab-d6-bf16-dbs16 \
  --run=dummy
```

- **控制变量说明**：模型参数量与每步更新的全局词元总量保持完全一致，唯一放大的变量只有单次前向留存的激活张量体积。

接着运行**全单精度 `float32` 对照**（如需观测损失缩放 `GradScaler`，也可将该命令开头替换为 `NANOCHAT_DTYPE=float16`）：

```bash
NANOCHAT_DTYPE=float32 python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=4 \
  --total-batch-size=8192 \
  --eval-every=-1 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=-1 \
  --num-iterations=20 \
  --model-tag=lab-d6-fp32-dbs4 \
  --run=dummy
```

- **精度对照作用**：对比脱离半精度后峰值显存抬升及放弃 Tensor Core 带来的单步耗时翻倍。

### 实测输出及账本核对

**以下实测数据采集自单卡 NVIDIA GeForce RTX 5070（12 GiB 显存、Driver 595.99.02、CUDA 13.0、PyTorch 2.9.1+cu130、Python 3.11.16），峰值显存口径为 `torch.cuda.max_memory_allocated()`（对应输出中的 `Peak memory usage`）。**

基线实验的关键原始输出截选：

```text
Autodetected device type: cuda
COMPUTE_DTYPE: torch.bfloat16 (auto-detected: CUDA SM 120 (bf16 supported))
...
Vocab size: 4,096
Parameter counts:
wte                     : 1,572,864
value_embeds            : 4,718,592
lm_head                 : 1,572,864
transformer_matrices    : 10,617,048
scalars                 : 38
total                   : 18,481,406
...
Tokens / micro-batch / rank: 4 x 512 = 2,048
Tokens / micro-batch: 2,048
Total batch size 8,192 => gradient accumulation steps: 4
Step 00000 | Validation bpb: 3.367695
step 00000/00020 (0.00%) | loss: 8.318115 | lrm: 0.03 | dt: 16383.40ms | tok/sec: 500 | bf16_mfu: 0.00 | epoch: 1 pq: 0 rg: 1 | total time: 0.00m
step 00001/00020 (5.00%) | loss: 8.317985 | lrm: 0.05 | dt: 24.95ms | tok/sec: 328,289 | bf16_mfu: 0.00 | epoch: 1 pq: 0 rg: 1 | total time: 0.00m
...
Step 00010 | Validation bpb: 3.342850
step 00010/00020 (50.00%) | loss: 8.289472 | lrm: 0.28 | dt: 24.36ms | tok/sec: 336,220 | bf16_mfu: 0.00 | epoch: 1 pq: 0 rg: 1 | total time: 0.00m
...
step 00019/00020 (95.00%) | loss: 8.142300 | lrm: 0.50 | dt: 23.31ms | tok/sec: 351,455 | bf16_mfu: 0.00 | epoch: 1 pq: 0 rg: 1 | total time: 0.00m | eta: 0.0m
Step 00020 | Validation bpb: 3.461195
Peak memory usage: 437.95MiB
```

**执行结果分析**：
1. **首步图编译与稳态吞吐**：第 0 步包含 `torch.compile` 首次构图耗时（`16383.40 ms`），进入第 1 步稳态后每步耗时稳定在 `23.3–25.0 ms`（`328k–351k tok/sec`）。
2. **微批词元与梯度累积验证**：单微批 `4 × 512 = 2,048` 词元配合总批 `8,192`，脚本按式 (10) 自动拆分为 `4` 轮梯度累积执行。

下表进一步汇总同台机器跨越 `d6`（`18.48M`）与 `d12`（`110.10M`）两组规模的实测结果：

| 实验配置 | 总参数量 | `device_batch_size` | 梯度累积步数 | 实测稳态单步耗时（不含首步编译） | 实测峰值显存（`max_memory_allocated`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`d6` · `bfloat16`（基线）** | `18.48M` | `4` | `4` | ~`23.3 ms` | `437.95 MiB` |
| **`d6` · `bfloat16`（4× 微批）** | `18.48M` | `16` | `1` | ~`19.7 ms` | `943.75 MiB`（**+115.5%**） |
| **`d6` · `float16` + `GradScaler`** | `18.48M` | `4` | `4` | ~`25.2 ms` | `485.05 MiB`（**+10.8%**） |
| **`d6` · `float32`（全单精度）** | `18.48M` | `4` | `4` | ~`45.5 ms`（**2.0× 慢**） | `655.35 MiB`（**+49.6%**） |
| **`d12` · `bfloat16`（小微批）** | `110.10M` | `4` | `4` | ~`135.9 ms` | `2193.39 MiB` |
| **`d12` · `bfloat16`（4× 微批）** | `110.10M` | `16` | `1` | ~`129.2 ms` | `3804.80 MiB`（**+1611.41 MiB**） |

对照上表可见三条实测结论：
1. **激活显存随微批大小陡增**：保持全局批量 `8192` 恒定，仅将 `device_batch_size` 从 `4` 提至 `16`，`d6` 峰值显存即从 `437.95 MiB` 翻倍至 `943.75 MiB`，而 `d12` 更暴增 `1611.41 MiB` 冲上 `3804.80 MiB`。
2. **`bfloat16` 同时领先速度与显存**：全单精度 `float32` 脱离 Tensor Core 半精度路径后稳态单步耗时直接翻倍（`45.5 ms` vs `23.3 ms`），峰值显存也升至 `655.35 MiB`；`float16` 因额外维护 `FP32` 嵌入及 `GradScaler` 检查，在延迟（`25.2 ms`）与显存（`485.05 MiB`）上均略逊于原生 `bfloat16`。
3. **静态模型状态随模型规模同步抬升**：从 `d6`（`18.48M`）放大至 `d12`（`110.10M`，`5.96` 倍参数量），在同样 `dbs=4` 下峰值显存直接从 `437.95 MiB` 抬升至 `2193.39 MiB`。

::: details 点击展开：标准 PyTorch AdamW 四块显存逐阶段实测对账（91.35M 模型）
为了直观印证图 2 右栏的四块显存演化轨迹与理论 $16N$ 静态公式，在同台机器上使用标准 12 层 `nn.TransformerEncoder`（总参数 `91,345,920`，`vocab=4096, d=768, L=12, B=4, T=512`）配合 `torch.autocast('cuda', dtype=torch.bfloat16)` 与 `torch.optim.AdamW` 逐阶段记录 `torch.cuda.memory_allocated()`：

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = model(x, y)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

实测输出：

```text
n_params: 91,345,920
Theory 4N (FP32 weights):  348.46 MiB
Theory 8N (+FP32 grads):   696.91 MiB
Theory 16N (+AdamW m,v):   1393.83 MiB
Measured init alloc:       348.46 MiB
Measured step1 fwd alloc:  1351.63 MiB (peak=1373.78 MiB)
Measured step1 bwd alloc:  724.20 MiB (peak=1383.63 MiB)
Measured step1 opt alloc:  1429.61 MiB (peak=1778.07 MiB)
Measured zero_grad alloc:  1071.15 MiB
Measured step2 fwd alloc:  2069.17 MiB
Measured step2 bwd alloc:  1427.24 MiB
Measured step2 peak alloc: 2101.17 MiB
```

**逐阶段对账分析**：
1. `Measured init alloc = 348.46 MiB` 与 `4N` 理论权重显存精确一致。
2. `step1 fwd` 写入 `1003.17 MiB` 激活张量；`step1 bwd` 算完梯度后激活全部释放，水位回落至 `724.20 MiB`（`8N` 权重与梯度加少许缓存）。
3. `step1 opt` 首次执行 `optimizer.step()` 懒分配 AdamW 动量，常驻显存体积跃升至 `1429.61 MiB`（贴合 `16N = 1393.83 MiB` 理论值）；`zero_grad(set_to_none=True)` 交还梯度后回落至 `1071.15 MiB` 常驻水位。
4. 进入 `step2 fwd` 时，在 `1071.15 MiB` 常驻显存上再度叠加 `998.02 MiB` 激活，全局峰值突破 **`2101.17 MiB`**（明显高于第 1 个训练步峰值 `1778.07 MiB`），完整复现图 2 右栏「第 2 个训练步才触发真峰值」的现象。
:::

## 小结

走完单卡训练的五步闭环与系统扩展，单卡训练的基础原理与工程抓手可以收束为三条主线：

1. **五步闭环串联张量生命周期**：单次迭代严格依次推进「DataLoader 裁出错位输入输出 $\to$ 前向算 `logits` 并暂存激活 $\to$ 交叉熵算 `loss` 与起点梯度 $p - y^*$ $\to$ 反向求导写入各层参数梯度 `param.grad` 并释放激活 $\to$ 优化器改写权重并清空梯度」。
2. **显存账本分为静态模型状态与动态激活**：混合精度 AdamW 的权重、梯度、主权重与动量合占 $16N$–$18N$ 静态字节，而激活显存随微批次大小 $b$ 线性膨胀，且第 2 个训练步叠加上懒初始化优化器状态后才出现稳态最高峰。
3. **梯度累积与混合精度各司其职**：梯度累积用 $K$ 轮微批串行（配合 `loss / K`）在不抬高激活尖峰的条件下维持等效大批量，但无法压减静态模型状态；`BF16` 依靠完整 8 位指数取代需要 `GradScaler` 的 `FP16`，兼具半精度加速与稳定收敛。

跑通单卡基准训练之后，可以继续前往 [训练测量与瓶颈定位](/guide/training/training-profiling) 剖析吞吐与算力瓶颈，或进入 [显存与激活值优化](/guide/training/memory-optimization) 学习激活重计算等更进阶的显存压缩技术，如需工程化的断点保存与数据吞吐调优可继续查看 [数据流水线与 Checkpoint 工程](/guide/training/data-and-checkpoint)。

## 延伸阅读

- [PyTorch Learn the Basics — Datasets & Optimization](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)：PyTorch 官方基础教程，涵盖 DataLoader、自动微分与优化器步进机制。
- [PyTorch Automatic Mixed Precision Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)：PyTorch 官方 `torch.autocast`、`GradScaler` 与梯度累积标准配合范例。
- [NVIDIA — Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)：NVIDIA 官方混合精度指南，详述 FP16 梯度下溢统计特性与动态损失缩放原理。
- [Hugging Face — The Ultra-Scale Playbook (First Steps: Training on One GPU)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：系统拆解单卡显存时间线、16N 静态账本与梯度累积原理的开源教材。
- [karpathy/nanochat](https://github.com/karpathy/nanochat)：极简全流程 LLM 训练仓库，可对照阅读 `scripts/base_train.py`、`nanochat/dataloader.py` 与 `nanochat/gpt.py`。
- [Stanford CS336 — Assignment 1: Language Modeling from Scratch](https://github.com/stanford-cs336/assignment1-basics)：从零手写训练循环、交叉熵与 AdamW 的经典课程实践。
