---
title: 推理原理
description: 拆解大语言模型单次生成的底层流程：自回归采样策略、Prefill 与 Decode 两阶段特征、KV Cache 容量核算，以及 MHA、MQA 与 GQA 的结构演进。
---

# 推理原理

调用推理接口时，一次生成表面上只是把提示词传给模型并等它吐出回复，但在 AI Infra 视角下，这一次调用横跨了概率筛选、两种截然相反的硬件负载，以及随上下文线性膨胀的显存缓存。看懂单次推理的内部账本，是后续理解连续批处理、PagedAttention、模型量化与张量并行的前提。下文理论核算部分统一以一个 8B 参数量级、32 层、头维度 $d_{\text{head}} = 128$、Query 头数 $H_q = 32$、KV 头数 $H_{kv} = 8$（BF16 精度）的典型解码器模型作为贯穿示例。

---

## 自回归生成与采样策略

大语言模型的前向传播并不会直接输出汉字或单词，而是在词表上输出一维原始分数向量。要把这组分数变成连贯的文本，推理循环必须先完成概率映射与候选筛选，再把选出的词元拼回输入末尾继续下一轮计算。

### 自回归生成原理

**自回归（Autoregressive）生成每次只预测紧邻序列末尾的 1 个新词元，并将其追加到历史序列末尾作为下一步输入，直至触发停止条件。**

在进入采样之前，模型先把输入文本切分为 **词元（Token）**（模型词表中的最小离散计算单元，编号为整数 ID）。假设当前输入序列包含 $S$ 个词元，模型经过最后一层线性映射（LM Head）后，会输出形状为 $[S, V]$ 的 **未归一化对数概率（Logits）**（$V$ 为词表大小，现代多语言模型通常在 $10^5$ 量级）。

推理引擎只取最后一个位置的向量 $\mathbf{z}_S \in \mathbb{R}^V$，通过 **Softmax 函数** 映射为概率分布 $P(x_{S+1} \mid x_{1..S})$，再按采样策略从中选出第 $S+1$ 个词元 $x_{S+1}$。当 $x_{S+1}$ 命中 **结束符（End of Sequence, EOS）** 或累计长度达到预设上限 `max_new_tokens` 时，本轮请求结束。

::: details 点击展开：算法 1（自回归生成主循环）
> **算法 1：自回归文本生成主循环**
> - **输入**：提示词词元序列 $X = [x_1, \dots, x_S]$，最大生成步数 $M$，采样参数 $(T, k, p)$
> - **输出**：完整生成序列 $X$
>
> 1. **for** $step = 1$ **to** $M$ **do**
> 2. &emsp;$\mathbf{z} \leftarrow \text{ModelForward}(X)[-1]$ &emsp;（仅取末位词元的 Logits，形状为 $[V]$）
> 3. &emsp;$P \leftarrow \text{FilterAndNormalize}(\mathbf{z}, T, k, p)$ &emsp;（依次执行温度缩放、Top-k 与 Top-p 过滤）
> 4. &emsp;$x_{\text{next}} \sim P$ &emsp;（按概率分布采样或取最大值）
> 5. &emsp;$X \leftarrow \text{Concat}(X, [x_{\text{next}}])$
> 6. &emsp;**if** $x_{\text{next}} = \text{EOS}$ **then break**
> 7. **end for**
> 8. **return** $X$
:::

### 典型采样策略

得到末位词元的 Logits 后，不同解码参数会改变候选词元的概率分布形态，决定输出偏向确定性还是多样性。

#### 贪心解码（Greedy Decoding）

**贪心解码** 每步直接选取 Logits 数值最大的词元 $x_{\text{next}} = \arg\max_i z_i$。它的计算开销最低且相同输入下的输出完全可复现，适合代码生成、数值提取等确定性任务；但在开放式文本生成中容易陷入局部重复循环。

#### 温度缩放（Temperature）

**温度缩放（Temperature）** 在 Softmax 之前将所有 Logits 除以温度系数 $T > 0$，即 $z'_i = z_i / T$（参考 [Hugging Face 生成策略文档](https://huggingface.co/docs/transformers/en/generation_strategies)）。

- **$T < 1.0$**：拉大高分与低分词元之间的差距，概率分布更尖锐，输出更保守稳定。
- **$T > 1.0$**：压平各候选词元的分数差异，尾部低概率词元获得更高被选中机会，输出更具随机性。
- **$T \to 0$**：分布坍缩为单点，等价于贪心解码。

#### Top-k 采样

**Top-k 采样** 先将词表按概率从高到低排序，仅保留排名前 $k$ 个候选词元，把其余词元的概率强制置零后重新归一化。例如设置 `top_k=50` 可以截断十万词表里的长尾噪声词；但固定截断个数在分布极度集中（有效候选仅 2 个）或极度分散（有效候选上百个）时缺乏自适应能力。

#### Top-p 核采样（Nucleus Sampling）

**Top-p 核采样（Nucleus Sampling）**（出自 [Holtzman et al., 2020](https://arxiv.org/abs/1904.09751)）按概率降序累加，取累计概率刚刚达到或超过阈值 $p \in (0, 1]$ 的最小候选子集，再对该子集重新归一化后采样。相比固定个数的 Top-k，Top-p 能随上下文确定性动态伸缩候选池规模。

### 采样策略的执行顺序与工程边界

**主流推理框架在每步采样时严格按照 `Temperature → Top-k → Top-p → 多项式采样` 的顺序串联过滤，避免参数相互干扰。**

| 策略 | 核心超参 | 候选池大小 | 典型适用场景 |
| :--- | :--- | :--- | :--- |
| 贪心解码 | `do_sample=False` | 固定为 1 | 单元测试、精确抽取、基线对比 |
| 温度缩放 | `temperature` ($T$) | 全词表重加权 | 调节整体随机度与创造性 |
| Top-k 采样 | `top_k` ($k$) | 固定最多 $k$ 个 | 截断长尾无效词元 |
| Top-p 采样 | `top_p` ($p$) | 随概率分布动态变化 | 开放对话、长文本续写 |

具体执行时，推理引擎先用 $T$ 缩放原始 Logits（保持词元大小排名不变），再用 `top_k` 把候选范围截断到局部 $k$ 个（大幅降低后续排序的数据量），最后用 `top_p` 按累计概率裁掉尾部并执行抽样。

如果需要固定、可复现的确定性输出，**直接关闭采样（`do_sample=False`）走 `argmax` 贪心解码**，不要通过把 `temperature` 调成极小值（如 `1e-5`）或把 `top_p` 压到接近 `0` 来变相实现。只要开启采样路径，框架每步就必须完整执行温度除法、Softmax 指数归一化、词表排序以及随机数抽样（调用 `torch.multinomial` 生成随机数并按概率分布抽取词元）；不仅会白白消耗额外的 GPU 计算与排序时间，极小的温度分母还容易触发浮点溢出。直接走 `argmax` 只需对原始 Logits 扫描一次最大值下标，既稳定又省去了整套过滤与随机数抽样流程。

---

## Prefill 与 Decode 两阶段

虽然自回归生成在数学上是一个统一的循环，但在实际 GPU 硬件上，处理用户输入的第 1 步与后续逐个生成词元的每 1 步呈现出完全相反的计算特征。

### 两阶段划分原理

**一次完整的推理请求被划分为并行处理全部提示词的 Prefill 阶段，与每次仅推进 1 个新词元的 Decode 阶段。**

- **预填充（Prefill）**：请求到达后，模型一次性接收全部 $S_{\text{in}}$ 个输入提示词词元，并行完成所有层的前向计算并输出第 1 个生成词元。Prefill 耗时直接决定了用户感知的 **首词元延迟（Time To First Token, TTFT）**。
- **解码（Decode）**：从第 2 个生成词元开始，每次只把上一步刚产出的 1 个新词元输入模型，依次循环直到生成结束。Decode 阶段平均每步的耗时对应 **单词元生成延迟（Time Per Output Token, TPOT）**。

![Prefill 并行预填充与 Decode 逐词元解码对比及 KV Cache 复用路径](/images/inference/inference-principles/prefill-decode-kv-cache.svg)

*图 1：Prefill 与 Decode 两阶段的输入粒度、KV Cache 读写流向及硬件瓶颈对照。*

对照图 1 左栏与右栏，两个阶段的连接枢纽是中间绿色的 **KV Cache 持久化复用通道**：Prefill 阶段把提示词对应的全部历史键、值向量算好并写入 **高带宽显存（High Bandwidth Memory, HBM）**；Decode 阶段每步只算当前这 1 个新词元的键、值向量并追加进去，同时把历史所有缓存读出来参与注意力计算。

### 算力特征与硬件瓶颈对比

**Prefill 阶段属于计算受限（Compute-Bound），而单并发 Decode 阶段受制于权重复用率为 1 与历史缓存读取，属于访存带宽受限（Memory-Bound）。**

衡量算子在硬件上受限于计算还是受限于显存搬运，体系结构中采用 **算术强度（Arithmetic Intensity, AI）**（详见 [JAX Scaling Book · Roofline](https://jax-ml.github.io/scaling-book/roofline/)），即每从 HBM 读写 1 字节数据所完成的浮点运算次数：

$$
\text{AI} = \frac{\text{总浮点运算量（FLOPs）}}{\text{HBM 读写总字节数（Bytes）}} \tag{1}
$$

| 阶段 | 单步输入词元数 | 核心矩阵形态 | 权重复用率 | 硬件瓶颈 | 主导延迟指标 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| Prefill | $S_{\text{in}}$（数百至上万） | GEMM（矩阵-矩阵乘） | $S_{\text{in}}$ 次 | 计算受限 | TTFT |
| Decode（单并发） | $1$ | GEMV（矩阵-向量乘） | $1$ 次 | 访存带宽受限 | TPOT |

在 Prefill 阶段，一批 $S_{\text{in}} = 1024$ 的词元只需从 HBM 搬运一次模型权重就能完成 $1024$ 倍的乘加运算，算术强度轻松越过现代 GPU 的硬件脊点，计算单元接近满载。到了单并发 Decode 阶段，每生成一个词元都要把整个模型数十 GB 的权重（外加不断变长的 KV Cache）重新从 HBM 搬进片上计算单元，却只服务于 1 个词元向量，算力利用率往往不足 $1\%$。<mark>优化 Prefill 靠提高算力利用率与分块调度，优化 Decode 则必须压低 HBM 读写字节数或通过批处理摊薄权重搬运。</mark>

---

## KV Cache 的组成与容量

如果 Decode 阶段每次只输入 1 个新词元，那么计算当前词元的注意力输出时，从哪里获取前面已经生成过的所有词元信息？答案就是把历史计算的中间结果缓存在显存里。

### KV Cache 原理

**因果掩码保证了历史词元的 Key 与 Value 向量在后续生成步中永远不会改变，KV Cache 通过缓存这些中间张量把单步注意力计算复杂度从 $O(S^2)$ 降至 $O(S)$。**

在单向语言模型的自注意力层中，位置 $i$ 的查询向量 $\mathbf{q}_i$ 只允许关注位置 $1 \dots i$ 的键向量 $\mathbf{k}_j$ 与值向量 $\mathbf{v}_j$（即下三角因果掩码 Causal Mask）。当序列从长度 $S$ 增长到 $S+1$ 时：

- 第 $1 \dots S$ 个词元的隐藏状态只依赖它们各自之前的词元，因此它们经线性投影得到的 $\mathbf{K}_{1..S}$ 和 $\mathbf{V}_{1..S}$ **与新词元完全无关**，数值保持绝对不变。
- 第 $S+1$ 步真正需要新算的，只有第 $S+1$ 个词元自己的 $\mathbf{q}_{S+1}, \mathbf{k}_{S+1}, \mathbf{v}_{S+1}$。

**键值缓存（Key-Value Cache, KV Cache）** 在 HBM 中为每一层的 Key 和 Value 张量预留或动态分配缓存空间：每推进 1 步，只需把新算出的 $\mathbf{k}_{S+1}, \mathbf{v}_{S+1}$ 追加到缓存末尾，再让 $\mathbf{q}_{S+1}$ 与拼接后的 $\mathbf{K}_{1..S+1}, \mathbf{V}_{1..S+1}$ 做点积加权。如果不开启 KV Cache，每生成 1 个词元都必须把长度为 $S$ 的整段历史重新输入模型算一遍，总计算量呈平方级 $O(S^2)$ 暴涨。

### 容量核算与显存膨胀

**KV Cache 的总显存占用与层数、KV 头数、头维度、序列总长度及并发批大小呈严格线性正比，长上下文与高并发下会迅速超越模型权重本身的显存。**

对于一个批大小为 $B$、当前总序列长度（输入加输出）为 $S$ 的推理请求，整个模型的 KV Cache 理论字节数为：

$$
M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_{\text{head}} \cdot S \cdot B \cdot b_{\text{dtype}} \tag{2}
$$

其中系数 $2$ 代表同时存储 Key 与 Value 两份张量，$L$ 为 Transformer 解码层数，$H_{kv}$ 为每层缓存的 KV 注意力头数，$d_{\text{head}}$ 为单头维度，$b_{\text{dtype}}$ 为每个元素的字节数（FP16 与 BF16 均为 $2\text{ Bytes}$，FP8 为 $1\text{ Byte}$）。

代入贯穿示例（8B 模型，$L = 32$，$H_{kv} = 8$，$d_{\text{head}} = 128$，BF16 下 $b_{\text{dtype}} = 2$）：<mark>每增加 1 个词元（$B=1, S=1$），KV Cache 固定消耗 $131{,}072\text{ Bytes} = 128\text{ KiB}$。</mark>当并发数 $B = 32$ 且上下文长度 $S = 8192$ 时，仅 KV Cache 一项就需要 $32\text{ GiB}$ 显存，已经相当于 8B 模型 BF16 权重（约 $15\text{ GiB}$）的两倍以上。

::: details 点击展开：8B 示例模型单 Token 与高并发 KV Cache 容量分步核算
1. **单 Token 单并发占用（$B = 1, S = 1$）**：
   $$
   \begin{aligned}
   M_{\text{token}} &= 2 \times 32 \times 8 \times 128 \times 1 \times 1 \times 2\text{ Bytes} &&\text{（代入公式 2 各参数）} \\
   &= 64 \times 1024 \times 2\text{ Bytes} &&\text{（合并层数与头维度项）} \\
   &= 131{,}072\text{ Bytes} &&\text{（精确字节数）} \\
   &= 128\text{ KiB} &&\text{（除以 1024 换算为 KiB）}
   \end{aligned}
   $$
2. **高并发长上下文场景（$B = 32, S = 8192$）**：
   $$
   \begin{aligned}
   M_{\text{total}} &= 128\text{ KiB} \times 8192 \times 32 &&\text{（单 Token 容量乘以长度与并发）} \\
   &= 1{,}048{,}576\text{ KiB} \times 32 &&\text{（单请求 8K 上下文占 1 GiB）} \\
   &= 32\text{ GiB} &&\text{（32 并发总计占用 32 GiB）}
   \end{aligned}
   $$
3. **对照标准 MHA（假设 $H_{kv} = H_q = 32$）**：
   若该 8B 模型未采用 GQA 而保留 32 个 KV 头，单 Token 容量将扩大 $4$ 倍至 $512\text{ KiB}$，同一场景下 KV Cache 显存直接飙升至 $128\text{ GiB}$，单张 80GB 显卡将无法容纳。
:::

---

## 注意力头结构演进：MHA、MQA 与 GQA

从公式 (2) 可以看到，层数 $L$ 和总隐藏维度 $H_q \cdot d_{\text{head}}$ 由模型规模决定，序列长度 $S$ 和并发 $B$ 由业务需求决定，因此模型架构层面最直接压缩 KV Cache 的抓手就是减少 $H_{kv}$。

### 注意力头共享原理

**Query 头负责从多个语义子空间提取不同特征，必须保留完整头数；Key 与 Value 头则承担信息索引与内容供给角色，可通过跨头共享大幅压缩缓存。**

在标准多头注意力中，每个头各自维护一套独立的 $W_Q, W_K, W_V$ 投影。研究与工程实践表明，不同 Query 头关注不同语法或长距离依赖关系，砍掉 Query 头会直接损伤模型能力；但多个相邻的 Query 头在检索上下文时，往往可以复用同一组 Key 与 Value 表示，从而把缓存规模与 $H_{kv}$ 绑定脱钩。

![GQA 原论文中的 MHA、GQA 与 MQA 结构对比](/images/inference/inference-principles/gqa-paper-architecture.png)

*图 2：标准多头注意力（Multi-head）、分组查询注意力（Grouped-query）与多查询注意力（Multi-query）的头部映射关系。来源：[Ainslie et al., 2023 (arXiv:2305.13245)](https://arxiv.org/abs/2305.13245)。*

### 三种典型注意力头结构

结合图 2 与图 3，从左到右可以看出 KV 头数逐步收拢的三代结构演进。

#### 多头注意力（Multi-Head Attention, MHA）

**多头注意力（Multi-Head Attention, MHA）**（出自 [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)）要求每个 Query 头都配备 1 对专属的 Key 头和 Value 头，即 $H_{kv} = H_q$。在 8B 示例模型中，$H_q = H_{kv} = 32$，表征自由度最高，但每个词元必须缓存全部 32 份 K 和 V，导致显存与 Decode 带宽开销处于上限。

#### 多查询注意力（Multi-Query Attention, MQA）

**多查询注意力（Multi-Query Attention, MQA）**（出自 [Shazeer, 2019](https://arxiv.org/abs/1911.02150)）走向另一端极限：整层保留全部 $H_q$ 个 Query 头，但**所有 Query 头共享唯一 1 对 Key 头与 Value 头**（$H_{kv} = 1$）。在 8B 示例下，KV Cache 直接压缩 32 倍至每词元 $16\text{ KiB}$，Decode 带宽压力降到最低；但单一 KV 头承载全部语义检索会导致训练过程易不稳定，且部分任务上出现模型质量退化。

#### 分组查询注意力（Grouped-Query Attention, GQA）

**分组查询注意力（Grouped-Query Attention, GQA）**（出自 [Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)）取两者的折中：把 $H_q$ 个 Query 头均匀划分为 $G = H_{kv}$ 组（$1 < H_{kv} < H_q$），每组内的 $H_q / H_{kv}$ 个 Query 头共享同一对 Key 与 Value 头。原论文还验证了将已有 MHA 权重各组 K/V 头做均值池化后，仅用约 $5\%$ 的原预训练计算量继续微调（Uptraining），即可恢复接近 MHA 的精度并保留 MQA 级别的推理速度。

![8B 模型视角下 MHA、GQA 与 MQA 的 KV Cache 容量对照](/images/inference/inference-principles/mha-gqa-mqa-comparison.svg)

*图 3：以 8B 示例模型（$L=32, H_q=32, d_{\text{head}}=128$, BF16）为基准，三种注意力头结构的映射比例与单 Token KV Cache 容量对比。*

### 容量压缩与系统收益边界

**GQA 以极小的质量代价把 KV Cache 容量和 Decode 访存带宽同时压低了 $H_q / H_{kv}$ 倍，成为 Llama-3、Qwen3 等现代开源大模型的主流标配。**

| 结构 | $H_q$ 与 $H_{kv}$ 关系 | 8B 示例单 Token KV 占用 | 相对 MHA 压缩比 | 模型质量与工程特性 |
| :--- | :--- | :---: | :---: | :--- |
| MHA | $H_{kv} = H_q = 32$ | $512\text{ KiB}$ | $1\times$ | 表达能力最强，但长上下文显存与带宽受限最严重 |
| GQA | $H_{kv} = 8$（分组比 $4:1$） | $128\text{ KiB}$ | $4\times$ | 精度接近 MHA，显著释放并发空间与带宽 |
| MQA | $H_{kv} = 1$（全局共享） | $16\text{ KiB}$ | $32\times$ | 压缩达到极限，但易出现质量退化或训练不稳 |

工程落地时，GQA 的分组数 $H_{kv}$ 还会与多卡 **张量并行（Tensor Parallelism, TP）** 产生直接约束：当并行卡数 $N_{\text{TP}}$ 小于等于 $H_{kv}$ 时，每张卡可以均匀分到 $H_{kv} / N_{\text{TP}}$ 个 KV 头；一旦 $N_{\text{TP}} > H_{kv}$（例如 $H_{kv} = 4$ 却切分到 $8$ 张卡），推理引擎就必须把 KV 头在多卡间复制一份才能对齐 Query 头数，此时多卡切分不再继续线性摊薄单卡 KV Cache。

---

## 入门动手实战

下面在单卡 GPU 上使用 Hugging Face Transformers 加载一个原生采用 GQA 的轻量模型，验证两个核心结论：第一，关闭与开启 KV Cache 在长上下文下的生成耗时差异；第二，直接读取缓存张量形状，核对实测显存与公式 (2) 是否一字节不差。

### 环境搭建

首先创建独立的 Python 虚拟环境并安装支持 CUDA 的 PyTorch 与 `transformers` 库（如本地已有可用环境可跳过新建步骤）：

```bash
# 创建并激活独立实验虚拟环境
python -m venv ~/venvs/infer-lab
source ~/venvs/infer-lab/bin/activate
```

在隔离环境内安装推理验证所需的基础依赖：

```bash
# 安装 PyTorch 与 Hugging Face Transformers
pip install torch transformers accelerate
```

新建工作目录并准备模型权重（可将示例中的 `Qwen/Qwen3-0.6B` 替换为本地已下载的模型目录 `/path/to/models/Qwen3-0.6B`）：

```bash
# 创建实验目录并进入
mkdir -p ~/infer-principles-lab && cd ~/infer-principles-lab
```

### 脚本编写

在当前目录下新建文件 `verify_kv_cache.py`，写入以下脚本。代码先读取模型配置中的层数与 GQA 头数，再分别在 `use_cache=True` 与 `use_cache=False` 下运行预热和计时，最后遍历 `past_key_values` 统计真实显存占用。

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 可替换为本地模型目录，例如 "/path/to/models/Qwen3-0.6B"
model_path = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    device_map="cuda",
)
model.eval()

cfg = model.config
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}, Transformers: {__import__('transformers').__version__}")
print(
    f"Config: layers={cfg.num_hidden_layers}, "
    f"H_q={cfg.num_attention_heads}, "
    f"H_kv={cfg.num_key_value_heads}, "
    f"head_dim={cfg.head_dim}"
)

# 构造长度为 2048 个词元的输入提示词，放大无缓存时的重复计算代价
prompt = "大型语言模型推理包含预填充和解码两个阶段，键值缓存能够避免重复计算历史词元的键与值。" * 120
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
input_ids = inputs["input_ids"][:, :2048]
attention_mask = torch.ones_like(input_ids)
print(f"Input shape: {tuple(input_ids.shape)}")


def bench_generate(use_cache: bool, max_new_tokens: int = 128) -> tuple[float, object]:
    # 预热一次，消除首次内核编译与显存分配抖动
    with torch.inference_mode():
        _ = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=16,
            do_sample=False,
            use_cache=use_cache,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()

    # 正式计时：关闭采样以保证两种模式执行路径一致
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) * 1000.0
    return elapsed, out


ms_cache, out_cache = bench_generate(use_cache=True, max_new_tokens=128)
ms_nocache, _ = bench_generate(use_cache=False, max_new_tokens=128)

print(f"use_cache=True  (128 tokens): {ms_cache:.2f} ms ({ms_cache / 128:.2f} ms/token)")
print(f"use_cache=False (128 tokens): {ms_nocache:.2f} ms ({ms_nocache / 128:.2f} ms/token)")
print(f"Speedup: {ms_nocache / ms_cache:.2f}x")

# 统计所有层的实际 KV Cache 字节数（兼容新版 DynamicCache 与旧版 tuple）
pkv = out_cache.past_key_values
if hasattr(pkv, "key_cache"):
    k0, v0 = pkv.key_cache[0], pkv.value_cache[0]
    kv_pairs = zip(pkv.key_cache, pkv.value_cache)
elif hasattr(pkv, "layers"):
    k0, v0 = pkv.layers[0].keys, pkv.layers[0].values
    kv_pairs = [(layer.keys, layer.values) for layer in pkv.layers]
else:
    k0, v0 = pkv[0][0], pkv[0][1]
    kv_pairs = pkv

total_bytes = sum(
    k.numel() * k.element_size() + v.numel() * v.element_size()
    for k, v in kv_pairs
)

print(f"Layer 0 Key shape: {tuple(k0.shape)}, dtype: {k0.dtype}")
print(f"Layer 0 Value shape: {tuple(v0.shape)}, dtype: {v0.dtype}")
print(f"Actual KV Cache size: {total_bytes / (1024**2):.2f} MiB ({total_bytes} bytes)")
```

执行脚本开始对比测试：

```bash
# 运行 KV Cache 耗时与形状验证脚本
python verify_kv_cache.py
```

### 实验结果分析

以下实测输出采集自单卡 NVIDIA GeForce RTX 5070（12 GB 显存），软件环境为 PyTorch `2.13.0+cu130`、Transformers `5.17.0`（加载 BF16 精度的 `Qwen3-0.6B` 模型，用 `...` 省略权重加载进度日志）：

```text
Loading weights: 100%|██████████| 311/311 [00:00<00:00, 3163.72it/s]
GPU: NVIDIA GeForce RTX 5070
PyTorch: 2.13.0+cu130, Transformers: 5.17.0
Config: layers=28, H_q=16, H_kv=8, head_dim=128
Input shape: (1, 2048)
use_cache=True  (128 tokens): 1517.90 ms (11.86 ms/token)
use_cache=False (128 tokens): 6957.15 ms (54.35 ms/token)
Speedup: 4.58x
Layer 0 Key shape: (1, 8, 2175, 128), dtype: torch.bfloat16
Layer 0 Value shape: (1, 8, 2175, 128), dtype: torch.bfloat16
Actual KV Cache size: 237.89 MiB (249446400 bytes)
```

- **加速比与复杂度验证**：在 2048 词元输入、生成 128 词元的设定下，关闭缓存的总耗时从 $1517.90\text{ ms}$ 跃升至 $6957.15\text{ ms}$（$4.58\times$ 加速），单步平均延迟由 $11.86\text{ ms}$ 恶化为 $54.35\text{ ms}$；随着序列继续拉长，无缓存模式会呈二次方继续放大。
- **GQA 张量形状核对**：模型配置显示 $H_q = 16$、$H_{kv} = 8$（分组比 $2:1$）。第 0 层缓存形状 `(1, 8, 2175, 128)` 中第 2 维正是 $H_{kv} = 8$ 而非 $16$，证明显存中只保留了分组后的键值头。
- **字节数精确对齐**：`Qwen3-0.6B` 共 28 层，输入 2048 词元并生成 128 个词元后，缓存覆盖前 2175 个词元（最后一个生成词元本身不再继续前向）。代入公式 (2)：$2 \times 28 \times 8 \times 128 \times 2175 \times 1 \times 2 = 249{,}446{,}400\text{ Bytes} \approx 237.89\text{ MiB}$，与输出 `Actual KV Cache size` 完全一致。

---

## 小结

1. **采样流程与参数顺序**：模型每步只输出词表上的 Logits，推理引擎按 `Temperature → Top-k → Top-p` 依次过滤后选出 1 个词元并拼回序列末尾，形成自回归循环。
2. **两阶段硬件瓶颈分化**：Prefill 并行处理全部输入提示词，算术强度高、属于计算受限，决定 TTFT；Decode 每次只输入 1 个词元，权重复用率为 1 且需重读历史缓存，属于显存带宽受限，决定 TPOT。
3. **KV Cache 压缩与 GQA 选型**：KV Cache 利用因果掩码不变性将单步注意力复杂度从 $O(S^2)$ 降至 $O(S)$，但容量随 $L \cdot H_{kv} \cdot d_{\text{head}} \cdot S \cdot B$ 线性膨胀；GQA 通过让多组 Query 头共享少量 KV 头，在保持接近 MHA 精度的同时将缓存与带宽开销直接压缩 $H_q / H_{kv}$ 倍。

---

## 延伸阅读

- **GQA 原论文**：[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (arXiv:2305.13245)](https://arxiv.org/abs/2305.13245) — 提出分组查询注意力及 MHA 到 GQA 的均值池化微调转换方法。
- **MQA 原论文**：[Fast Transformer Decoding: One Write-Head is All You Need (arXiv:1911.02150)](https://arxiv.org/abs/1911.02150) — 首次系统分析 Decode 阶段的内存带宽瓶颈并提出多查询注意力。
- **理论性能建模**：[How to Scale Your Model · Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) — 详尽推导了 Prefill 与 Decode 的算术强度、Roofline 脊点及 KV Cache 显存账本。
- **采样策略官方文档**：[Hugging Face Transformers · Generation Strategies](https://huggingface.co/docs/transformers/en/generation_strategies) — 核对 `temperature`、`top_k`、`top_p` 与 `use_cache` 的标准实现及参数说明。
- **配套开源课程**：[Datawhale × RadixArk · zero-to-sglang Part I 第 2、4 章](https://github.com/datawhalechina/zero-to-sglang) — 从零实现简化推理循环并直观追踪 KV Cache 数据结构。
