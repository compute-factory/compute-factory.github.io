---
title: 推理引擎与服务
description: 拆解推理引擎从 HTTP 入口、多进程调度到 GPU 执行与流式返回的分工，并动手跑通第一个 OpenAI 兼容推理服务。
---

# 推理引擎与服务

在《推理原理》中，模型完成一次自回归生成需要经历预填充（Prefill）与解码（Decode）两个阶段，并用键值缓存（KV Cache）保存历史注意力状态。然而，在终端脚本里用 PyTorch 或 Hugging Face `transformers` 跑通单条提示词，距离对外提供低延迟、高并发的在线服务还有一条很宽的工程鸿沟。面向多用户并发请求时，谁负责承接网络长连接、谁负责在显存有限的前提下动态组批、谁负责把权重与 KV Cache 常驻显存并隔离 CPU 调度开销，决定了推理系统的吞吐上限与服务稳定性。

本章围绕一条贯穿全文的具体请求 `请用一句话解释什么是 KV Cache。`，逐层拆解现代大语言模型推理引擎的架构边界：先厘清推理引擎的核心职责，再顺着请求旅程剖析 API Server、EngineCore 与 GPU Worker 三个进程域的协作契约，接着讲解 Worker 启动时的模型加载与显存预分配机制、批处理接口与流式输出协议（SSE），最后横向对比主流推理引擎定位并从零搭建一个本地 OpenAI 兼容推理服务。

## 推理引擎的核心职责

很多初学者在第一次部署模型时，会直接用 FastAPI 包一层 `model.generate()` 暴露成 HTTP 接口。单人调试时这套做法能正常工作，一旦同时涌入几十条长短不一的请求，GPU 利用率会剧烈抖动，甚至因为显存碎片直接触发显存溢出（Out of Memory, OOM）。为什么通用深度学习训练框架不能直接充当高并发在线服务底座？核心矛盾藏在并发调度与显存管理两件事里。

### 在线服务的并发矛盾

**通用模型脚本面向「单请求同步执行」设计，而在线推理服务必须同时处理异步到达、长度各异、随时终止的多路并发流。**

若直接把 `transformers.generate()` 放进 Web 接口，系统会立刻撞上三堵墙：

1. **串行排队阻塞**：单条请求在解码阶段每步只算一个词元，GPU 算力大部分时间处于闲置状态；如果用锁把并发请求串行化，后续用户只能干等前面请求全部生成结束。
2. **显存静态膨胀**：每条请求的输入长度与输出长度在到达时都是未知的。如果按最大上下文长度预先为每条请求分配连续 KV Cache 张量，显存很快会被未使用的预留空间占满。
3. **Python 主线程争抢**：HTTP 协议解析、JSON 序列化、分词（Tokenization）与反分词（Detokenization）都在 CPU 上运行。若与 GPU 调度循环挤在同一个 Python 进程里，全局解释器锁（Global Interpreter Lock, GIL）会让 CPU 预处理直接卡住下一轮 GPU 内核发射。

<mark>推理引擎的本质，是把「网络接入、请求排队、显存池化、动态组批、算子执行」封装为一套专用的运行时系统</mark>，让上层业务只需面对标准的 HTTP 接口，底层硬件则尽可能持续满载。

### 推理引擎的四层架构

**为了同时兼顾离线批量推理与在线低延迟服务，现代推理引擎普遍采用「入口层 → 引擎核心层 → 分布式执行层 → 硬件算子后端」的四层分层架构。**

以工业界广泛采用的 [vLLM](https://docs.vllm.ai/en/latest/design/arch_overview/) 为例，外部调用主要通过两条入口接入底层引擎：

- **离线推理入口（Offline Inference）**：在 Python 脚本中直接实例化 `LLM` 类，一次性传入一批提示词，适合离线评测、批量数据清洗与合成。
- **在线服务入口（Online Serving）**：启动兼容 OpenAI 协议的 HTTP 服务（OpenAI-Compatible API Server），暴露 `/v1/chat/completions`、`/v1/completions` 等标准端点，内部通过异步封装层（`AsyncLLM` / `AsyncLLMEngine`）把高并发网络请求持续喂入底层引擎。

![vLLM 官方入口与引擎分层示意图](/images/inference/inference-engine/vllm-official-entrypoints.png)

*图 1：vLLM 的两条外部入口（离线 `LLM` 类与在线 OpenAI 兼容 API 服务）汇聚至底层引擎核心。来源：[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)。*

对照图 1 可以看清入口层与引擎层的职责边界：左侧离线模式直接驱动同步引擎循环，无需维护网络套接字；右侧在线服务在入口层引入异步事件循环，允许请求在任意时刻动态加入、取消或流式吐字，而底层共享同一套调度器与执行器。

| 架构层级 | 核心模块 | 负责的核心工作 | 典型关注指标 |
| :--- | :--- | :--- | :--- |
| 服务入口层 | API Server、协议路由、聊天模板 | 校验 HTTP 请求、渲染对话模板、维护客户端 SSE 长连接 | 连接并发度、反序列化开销 |
| 引擎核心层 | 请求队列、调度器、KV Cache 管理器 | 维护等待/运行队列、按步组批、分配与回收显存块号 | 队列等待时长、显存利用率 |
| 执行器层 | Worker、ModelRunner、采样器 | 持有关联 GPU 的权重与物理显存池、组装张量并触发前向计算 | 批前向耗时、内核启动空泡 |
| 算子后端层 | Attention Backend、线性层与通信库 | 执行 FlashAttention/FlashInfer 等定制 CUDA 内核 | 显存带宽占比、算力利用率 |

这张职责表也划清了本板块各章的边界：引擎框架搭起四层骨架并定义模块接口；具体的延迟与吞吐压测方法见《测量与定位》，分页缓存、连续批处理与前缀缓存的内部算法见《缓存与调度优化》，算子融合与图捕获见《执行与解码加速》，跨卡并行与 P/D 分离见《多卡推理》。

## 单个请求的完整旅程

理清四层分工后，最直观的学习方式是跟踪一条真实请求穿越整个引擎的过程。假设客户端向本地推理服务发送了一条流式对话请求，输入提示词为 `请用一句话解释什么是 KV Cache。`，并设置 `stream=True`。这条请求从离开客户端网卡到收到最终结束帧，会跨越哪些进程边界？每个组件又对它做了哪些数据变换？

### 多进程解耦架构

**现代高性能推理引擎（如 vLLM V1 与 SGLang）将网络前端、调度核心与 GPU 执行拆分为独立操作系统进程，通过进程间通信（Inter-Process Communication, IPC）彻底隔离 CPU 预处理与 GPU 计算循环。**

在早期单进程架构中，API Server 的事件循环与 GPU 调度共享同一个 Python 解释器。当并发连接数上升时，高频的 JSON 编解码与分词操作会抢占主线程时间片，导致 GPU 在相邻两个解码步之间出现明显空转。为根治这一瓶颈，[vLLM V1 架构](https://docs.vllm.ai/en/latest/design/arch_overview/)引入了清晰的三类进程分工：

![vLLM V1 多进程架构图](/images/inference/inference-engine/vllm-official-v1-arch.png)

*图 2：vLLM V1 的多进程分离架构（以 4 卡张量并行配置为例，单卡部署时对应 1 个 GPU Worker 进程）。来源：[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)。*

对照图 2 中的三个进程域，可以看到数据跨进程流转的清晰边界：

1. **API Server 进程**：运行 FastAPI / Uvicorn 异步服务，专注处理 HTTP 请求、聊天模板渲染、分词与流式反分词；通过 **ZeroMQ（ZMQ，一种轻量级高性能异步消息队列库）** 套接字与后端通信。
2. **EngineCore 进程**：独占一个 Python 进程运行紧密的调度主循环（Busy Loop），内部持有调度器（Scheduler）与 KV Cache 管理器，只做纯内存的队列调度与块号账本计算，不碰任何 HTTP 协议栈。
3. **GPU Worker 进程**：每个 GPU 绑定一个执行单元（单卡时可与调度器同进程或独立子进程，多卡张量并行时每卡一个独立进程），内部由 `ModelRunner` 驱动 PyTorch 与 CUDA 内核完成实际前向运算。

> **对比参考**：[SGLang](https://docs.sglang.io/) 同样采用多进程 + ZMQ 解耦思路，将链路划分为 `TokenizerManager`（HTTP 入口与分词）、`Scheduler`（调度与执行协调）以及独立的 `DetokenizerManager`（专职增量反分词），进一步把文本解码开销从前台服务中剥离出来。

### 请求流转的六个阶段

**一条流式生成请求在推理引擎内并非「一去一回」的单次调用，而是在 EngineCore 与 GPU Worker 之间按词元步进循环多次，每产出一个新词元即异步推回前端。**

下面沿用贯穿示例 `请用一句话解释什么是 KV Cache。`，结合图 3 的编号 ① 至 ⑥ 逐步拆解它经历的数据形态变换。

![单条流式请求在推理引擎内的六阶段流转路径](/images/inference/inference-engine/request-lifecycle.svg)

*图 3：单条流式请求穿越 API Server、EngineCore 与 GPU Worker 三个进程域的六阶段数据流转路径。*

1. **① 路由解析与校验（API Server）**：FastAPI 收到 `POST /v1/chat/completions` 请求，校验模型名、采样参数（`temperature`、`max_tokens`、`stream`）合法性，并为该请求分配全局唯一标识 `request_id`。
2. **② 模板渲染与分词（API Server）**：前端按模型自带的聊天模板（Chat Template）将多轮 `messages` 拼接为带角色标记的字符串，调用 Tokenizer 将文本切分为整型词元序列 `token_ids`（例如本例在 Qwen3 词表下被编码为 20 个输入词元）。随后封装为内部请求消息，经 ZMQ 异步投递给 EngineCore。
3. **③ 请求入队与组批调度（EngineCore）**：EngineCore 将新请求放入等待队列（`waiting_queue`）。在下一轮调度步开始时，调度器（Scheduler）检查当前显存块余量，决定把哪些等待请求纳入本次计算批次（Batch），并向 KV Cache 管理器申请对应的逻辑块映射表，生成本步的调度计划（Scheduler Output）。
4. **④ 模型前向执行与词元采样（GPU Worker）**：Worker 收到调度计划后，由 `ModelRunner` 把本批次所有请求的输入词元 ID、位置索引与 KV Cache 块表整理为 GPU 张量，送入 Transformer 各层完成前向计算（首步执行 Prefill 计算全部 20 个输入词元的 KV 状态，后续每步执行 Decode 仅算 1 个新词元）。最后采样器（Sampler）根据输出 Logits 与采样参数选出下一个词元 ID（`next_token_id`）。
5. **⑤ 状态更新与终止判定（EngineCore）**：Worker 将本步采样得到的 `next_token_id` 回传给 EngineCore。EngineCore 将其追加到对应请求的生成序列中，检查是否命中终止词元（End-of-Sequence, EOS）或达到 `max_tokens` 上限：若已终止，立刻归还该请求占用的全部 KV Cache 显存块并移出运行队列；若未终止，则沿图 3 中心紫色虚线留在运行队列中等待下一轮步进。同时，本步新产出的 `token_id` 会立刻经 ZMQ 异步发回 API Server。
6. **⑥ 增量反分词与 SSE 推流（API Server）**：API Server 收到 `token_id` 后，调用增量反分词器将其还原为新增文本片段（例如 `"KV"`、`" Cache"`），包装成一条标准的事件流帧推送给客户端。全部词元生成完毕后，再发送包含 `finish_reason: "stop"` 的结束帧与 `data: [DONE]` 标记，关闭本次流式响应。

::: details 点击展开：算法 1（EngineCore 主调度循环的最小抽象）

> **算法 1：推理引擎核心步进循环（EngineCore Step Loop）**（综合参考：[vLLM V1 EngineCore](https://docs.vllm.ai/en/latest/design/arch_overview/) 与 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)）
> - **输入**：来自 ZMQ 的新到达请求流 $\mathcal{Q}_{\text{in}}$，最大批词元预算 $B_{\max}$，空闲 KV 块池 $\mathcal{F}$
> - **输出**：每步向前端回传的增量词元输出集合 $\mathcal{O}_t$
>
> 1. 初始化等待队列 $W \leftarrow \emptyset$，运行集合 $R \leftarrow \emptyset$
> 2. **while** 服务运行中 **do**
> 3. &emsp;从 ZMQ 队列非阻塞拉取全部新到达请求，追加至 $W$
> 4. &emsp;**if** $W = \emptyset$ **and** $R = \emptyset$ **then** 短暂休眠等待事件唤醒，继续下一轮
> 5. &emsp;调度器依据 $W, R, \mathcal{F}, B_{\max}$ 计算本步调度计划 $S_t \leftarrow \text{Schedule}(W, R, \mathcal{F}, B_{\max})$
> 6. &emsp;缓存管理器为 $S_t$ 中的请求分配或追加物理 KV 块，更新空闲池 $\mathcal{F}$
> 7. &emsp;向 GPU Worker 下发 $S_t$ 并执行前向与采样，获得本步词元集合 $Y_t \leftarrow \text{ExecuteModel}(S_t)$
> 8. &emsp;初始化本步输出包 $\mathcal{O}_t \leftarrow \emptyset$
> 9. &emsp;**for** 每条参与本步的请求 $r \in S_t$ **do**
> 10. &emsp;&emsp;将新词元 $y_r \in Y_t$ 追加到请求 $r$ 的已生成序列，并加入 $\mathcal{O}_t$
> 11. &emsp;&emsp;**if** $y_r = \text{EOS}$ **or** $|r.\text{output}| \ge r.\text{max\_tokens}$ **then**
> 12. &emsp;&emsp;&emsp;将 $r$ 从 $R$ 移除，并把 $r$ 占用的物理 KV 块归还至 $\mathcal{F}$
> 13. &emsp;**end for**
> 14. &emsp;通过 ZMQ 将 $\mathcal{O}_t$ 异步发回 API Server 进行增量反分词与推流
> 15. **end while**

**主循环要点解读**：
- 整个循环以「单次模型前向步（Step）」为最小时间节拍，而不是等待某条请求全部生成完毕。
- 第 3 步与第 14 步均采用异步非阻塞 IPC，避免网络收发阻塞 GPU 发射下一轮计算。
- 第 5–6 步是引擎最核心的扩展挂钩点：分页管理、抢占策略、分块预填充与前缀缓存命中都在这两步完成决策。
:::

### 调度器、缓存管理器、执行器的协作契约

**引擎内部之所以能不断叠加新优化而不推倒重写，是因为调度器只管「谁上场」、缓存管理器只管「显存块账本」、执行器只管「怎么算」，三者之间只传递轻量元数据。**

理解三个核心组件之间的接口契约，是读懂 vLLM、SGLang 或 [Mini-SGLang](https://github.com/sgl-project/mini-sglang) 源码的钥匙：

- **调度器（Scheduler）不碰显存指针**：它只读取请求队列状态与可用块数量，输出一份纯逻辑的「本步要算哪些请求的哪些词元」清单。至于分页块表映射、抢占回退和前缀树匹配等高级调度算法，都在《缓存与调度优化》中专题展开。
- **KV Cache 管理器只管块号账本**：它在 CPU 侧维护一张空闲物理块号池（Free Block Pool），为每条请求记录「逻辑位置 → 物理块号」的映射关系，并不直接读写 GPU 显存中的浮点数。
- **执行器（Worker / ModelRunner）不关心请求从哪来**：它只认调度器下发的张量输入与块号表，在 GPU 显存中按表读写对应物理块并完成矩阵运算与采样，把结果交回上层。

<mark>控制面（CPU 账本与调度）与数据面（GPU 张量计算与显存池）的彻底分离</mark>，使引擎可以平滑支持多卡扩展，也能在不改动上层服务协议的情况下自由替换底层注意力内核。

## Worker 执行端机制

当你在终端敲下 `vllm serve` 启动服务时，往往会观察到一个反直觉的现象：明明还没有任何用户发来请求，用 `nvidia-smi` 一看，GPU 显存却已经占满了 70% 到 90%。这并不是显存泄漏，而是 Worker 启动初始化阶段刻意执行的三步显存规划策略。

### 模型加载流程

**推理引擎启动时遵循「加载只读权重 → 虚拟前向探测激活峰值 → 剩余配额全量预分配为 KV Cache 块池」的三阶段初始化流程，以此消除服务期间动态分配显存带来的碎片与延迟抖动。**

图 4 展示了单卡 Worker 从冷启动到服务就绪的完整显存切分过程。

![Worker 启动阶段的显存探测与三区预分配机制](/images/inference/inference-engine/worker-startup-memory.svg)

*图 4：GPU Worker 启动初始化三步骤与单卡显存（HBM）的三区切分布局示意。*

对照图 4 左右两栏，三个步骤的工程目的十分明确：

1. **步骤 1：加载只读模型权重**：Worker 读取模型目录中的 `config.json`（确定层数、头数、词表大小与架构类型），再将磁盘上的权重文件（主流采用 **Safetensors**——一种安全、支持零拷贝内存映射的张量存储格式）按指定精度（如 `bfloat16` 或量化格式）载入 GPU 显存，形成图 4 右侧底部的蓝色「只读模型权重区」，记为 $M_{\text{weight}}$。所有并发请求共享这份只读权重。
2. **步骤 2：虚拟前向显存探测（Memory Profiling）**：模型前向计算除了权重外，还会产生中间层激活张量、算子临时工作区以及图执行缓冲。Worker 会按允许的最大批词元数（`max_num_batched_tokens`）构造一批假输入，跑一次完整的虚拟前向（在 vLLM V1 中对应 `gpu_worker.py` 的 `determine_available_memory`），精确测出最坏情况下的临时显存峰值 $M_{\text{act}}$（图 4 右侧琥珀色区域）。
3. **步骤 3：全量预分配 KV Cache 块池**：扣除权重、激活峰值和运行时框架开销后，Worker 按启动参数 `gpu_memory_utilization`（记为 $u$，默认 `0.90`，保留 10% 给驱动与通信缓冲）算出剩余可用显存配额 $M_{\text{kv}}$，一次性向 CUDA 申请整块连续显存并切分为固定大小的物理块（Block），即图 4 右侧绿色区域：

$$M_{\text{kv}} = u \cdot M_{\text{total}} - M_{\text{weight}} - M_{\text{act}} \tag{1}$$

<mark>启动后显存立刻逼近目标配额，意味着引擎已把全部可用显存预先池化为可承载并发请求的 KV Cache 空间</mark>；服务运行期间只需在 CPU 账本里分配块号，不再频繁调用昂贵的 `cudaMalloc`。

::: details 点击展开：单卡显存三区切分核算与实机日志对账

以 0.6B 参数规模的 `Qwen/Qwen3-0.6B`（`bfloat16` 精度）为例，其 `config.json` 关键架构参数如下：
- 隐藏层数 $L = 28$
- KV 注意力头数 $H_{\text{kv}} = 8$（采用分组查询注意力 GQA，查询头数 $H_q = 16$）
- 单头维度 $d = 128$
- 数据类型字节数 $b = 2\text{ B}$（`bfloat16`）

**第一步：估算单个词元的 KV Cache 显存开销**

每个词元在每一层都需要保存 Key 和 Value 两份张量，按元素个数乘以字节数展开：

$$
\begin{aligned}
M_{\text{token}} &= 2 \times L \times H_{\text{kv}} \times d \times b &&\text{（K/V 双份展开）} \\
&= 2 \times 28 \times 8 \times 128 \times 2\text{ B} &&\text{（代入模型配置）} \\
&= 114{,}688\text{ B} &&\text{（精确字节数）} \\
&= 112\text{ KiB} &&\text{（除以 1024 换算）}
\end{aligned}
$$

**第二步：对照实机启动日志核对块池容量**

在总显存 $M_{\text{total}} = 11.5\text{ GiB}$ 的单卡设备上，以 `--gpu-memory-utilization 0.70`（目标上限 $0.70 \times 11.5\text{ GiB} = 8.05\text{ GiB}$）与 `--max-model-len 2048` 启动 `vllm serve`（vLLM `0.35.0`），启动日志实际记录如下：
- 模型权重加载占用 `1.12 GiB`（与约 $0.6 \times 10^9 \times 2\text{ B} \approx 1.12\text{ GiB}$ 吻合）；
- 含非 PyTorch 开销的常驻显存 `1.44 GiB`，虚拟前向激活峰值 `0.23 GiB`，CUDA Graph 捕获缓冲 `3.48 GiB`；
- 最终在 `8.05 GiB` 配额内划出 `376` 个 KV Cache 物理块，总容量标示为 `24,064 tokens`（即每块容纳 $24{,}064 / 376 = 64$ 个词元）。

代入上一步算出的 $M_{\text{token}} = 112\text{ KiB}$ 反推总字节数：

$$
\begin{aligned}
M_{\text{kv,actual}} &= 24{,}064 \times 112\text{ KiB} &&\text{（总词元数乘单词元占用）} \\
&= 2{,}695{,}168\text{ KiB} &&\text{（精确 KiB 数）} \\
&\approx 2.57\text{ GiB} &&\text{（除以 }1024^2\text{ 换算）}
\end{aligned}
$$

该理论值与引擎启动日志直接打印的 `376 KV cache blocks (2.57 GiB)` 精确吻合，单卡最大满长（2048 词元）并发度为 $24{,}064 / 2{,}048 = 11.75\times$。
:::

### 执行后端调度

**`ModelRunner` 并不把 Transformer 算子写死在某一套底层库上，而是在启动时依据 GPU 计算能力、模型注意力形态与量化格式自动路由到最优的执行后端（Attention Backend）。**

一次 Transformer 层前向计算中，最耗时且形态最多变的是注意力算子（Attention）与大矩阵乘法（GEMM）。在推理引擎内部，模型代码会调用一层统一的注意力抽象接口（例如 vLLM 中的 `Attention` 层），由执行后端分发器按硬件与配置自动选择底层实现：

- **FlashAttention**：面向 Hopper / Ampere / Blackwell 等主流 NVIDIA 架构的高效 I/O 感知注意力内核，同时覆盖长序列 Prefill 与分页 Decode。
- **FlashInfer**：专注推理场景的可组合注意力内核库，支持变长批处理、分页 KV Cache 以及融合采样算子，在 vLLM 与 SGLang 中均作为一等后端支持。
- **Triton / 回退后端**：当目标 GPU 架构或特殊注意力掩码暂不被预编译 CUDA 内核支持时，引擎自动回退到 Triton 编译内核或 PyTorch SDPA 实现，保证功能可用性。

此外，执行端在初始化末尾还会按需触发计算图编译与 CUDA Graphs 预热捕获，以此削减解码阶段的 CPU 内核发射空泡；这部分执行期加速机制的底层原理将在《执行与解码加速》中详细拆解。

## 批处理及流式返回

前两节已经看到：单条请求在 Decode 阶段每步只算 1 个词元，却要把整份模型权重从显存搬进计算核心一遍。如果一次只服务 1 条请求，显存带宽几乎全消耗在搬运权重上；把多条请求合并成一个批次同时前向，同一份权重搬进芯片后就能一次服务多条请求。但在线服务的请求到达时间不同、生成长度也不同，批处理接口该按什么粒度组织？生成出的词元又该怎样尽快送到用户眼前？

### 批处理接口演进

**静态批处理按「整批请求」同步进出，短请求提前结束仍被迫空等；现代推理引擎改用「迭代级调度（Iteration-Level Scheduling）」接口，每完成一步前向即重新编排活跃批次。**

假设当前 GPU 并发容量为 3 个槽位（Slot 1–3），有 5 条请求陆续等待服务：Req A 需生成 2 个词元，Req B 需生成 5 个词元，Req C 需生成 3 个词元，紧随其后的 Req D 和 Req E 各需生成 2 个词元。图 5 对比了两种批处理接口粒度在这 5 条请求上的槽位占用时间线。

![静态批处理与迭代级调度的槽位占用对比](/images/inference/inference-engine/static-vs-iteration-batching.svg)

*图 5：相同 3 槽位并发与 5 条变长请求下，静态批处理（上）与迭代级调度（下）的槽位占用与完成步数对比。*

对照图 5 上下两个面板，差异一目了然：

- **静态批处理（图 5 上半区）**：Batch 1 同时装入 Req A、Req B、Req C。Req A 在 Step 2 命中 EOS 结束，Req C 在 Step 3 命中 EOS 结束，但它们占用的槽位与显存无法提前释放，只能在红色斜线区持续做无意义的填充空等，直到最长的 Req B 在 Step 5 结束（红色虚线边界），Req D 与 Req E 才得以进入 Batch 2。完成全部 5 条请求共耗费 **7 个迭代步**，白白浪费了 5 个槽位步。
- **迭代级调度（图 5 下半区）**：引擎调度器把调度粒度从「整条请求」细化到「单个解码步」（最早由 [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) 系统化提出）。Req A 在 Step 2 结束后立刻释放 Slot 1，排队的 Req D 在 Step 3 即刻补位；Req C 在 Step 3 结束后，Req E 在 Step 4 立刻补位。全部 5 条请求仅用 **5 个迭代步**就执行完毕，空等槽位归零。

<mark>在引擎架构层面，迭代级调度只要求模型执行接口支持「每步传入动态变化的请求集合与各自独立的 KV Cache 索引」</mark>；至于高负载下的请求抢占（Preemption）、长提示词分块预填充（Chunked Prefill）以及多请求公共前缀复用，则留待《缓存与调度优化》深入展开。

### 流式输出协议（SSE）

**流式输出借助 HTTP 标准的服务器推送事件（Server-Sent Events, SSE）协议，让客户端在模型刚算出第一个词元时就立刻看到文字，而不必苦等整段回答生成完毕。**

非流式接口（`stream=False`）必须等引擎跑完最后一个解码步、命中 EOS 后，才把整段文本打包成一个 JSON 响应体返回。如果模型需要生成 500 个词元，用户在屏幕前会面对长达数秒的空白等待。开启流式输出（`stream=True`）后，API Server 会在响应头中声明：

```text
Content-Type: text/event-stream; charset=utf-8
```

随后，每当 EngineCore 经 ZMQ 推回一个新词元 ID，前端便通过这条持久 HTTP 连接立刻发出一帧以 `data: ` 开头、以空行 `\n\n` 分隔的 JSON 文本块（Chunk），直到最后发送 `data: [DONE]` 告知客户端流结束。

在实现流式输出时，推理引擎的增量反分词器（Incremental Detokenizer）必须处理一个常见工程细节：**多字节 UTF-8 字符拆分问题**。采用字节级 BPE 词表的模型（如 Qwen、Llama 3 系列）经常把一个生僻汉字或 Emoji 切分成 2 到 3 个独立的字节级 Token。如果收到第一个字节 Token 就强行解码发送，客户端会看到乱码占位符 ``。因此，增量反分词器会在内存中暂存尚未凑齐完整 UTF-8 字符的尾部 Token，待下一个 Token 到达拼成合法字符后再一并推送。

## 主流推理引擎定位对比

理解了单机推理引擎的通用骨架后，面对开源社区中数量众多的推理框架，工程师在实际选型时该如何判断各自定位？本节选取四个最具代表性的开源推理引擎，从架构重心与适用边界做横向对照。

### 引擎架构对比总览

**不同推理引擎共享「队列 → 调度 → KV Cache 管理 → 定制算子执行」的底层共性，但在实现语言、优化主攻方向与部署场景上存在清晰分化。**

下表汇总了四款主流推理引擎的核心技术定位与适用场景（依据各项目官方文档核对）：

| 推理引擎 | 核心实现语言 | 标志性架构特性 | 主要优势场景 | 典型局限 |
| :--- | :--- | :--- | :--- | :--- |
| [vLLM](https://docs.vllm.ai/en/latest/) | Python + C++/CUDA | V1 多进程分离、PagedAttention、统一多后端插件体系 | 通用云端高并发在线服务、新模型首日适配最广 | Python 调度层在极小模型超高 QPS 下仍有一定 CPU 开销 |
| [SGLang](https://docs.sglang.io/) | Python + C++/CUDA | RadixAttention 自动前缀缓存、零开销 CPU 调度器、结构化输出加速 | 多轮对话、Agent 工作流、高频共享系统提示词与 JSON 约束生成 | 部分非主流冷门模型或异构硬件适配节奏略慢于 vLLM |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/) | C++ / CUDA + Python API | 深度绑定 NVIDIA 硬件生态、FP8/FP4 极致内核与图优化 | 固定主流模型、追求单卡极致吞吐与最低延迟的 NVIDIA 数据中心 | 强绑定 NVIDIA GPU，编译与环境依赖较重 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 纯 C/C++（GGML） | 零 Python 依赖、GGUF 量化格式、CPU/Apple Silicon/CUDA 混合卸载 | 个人电脑本地部署、边缘端侧设备与无独立 GPU 环境 | 面向单机小并发优化，多卡大规模在线集群调度能力弱于服务端引擎 |

### 典型推理引擎定位

对照上表，四款引擎在工程实践中各自占据不同的生态位，按业务约束选择即可，不必盲目追求单一框架通吃。

#### vLLM

vLLM 是目前云端大模型在线服务的事实基线。它以 PagedAttention 显存分页管理打开局面，在 V1 架构重构中全面落地了 API Server、EngineCore 与 Worker 的多进程解耦，并把 OpenAI 兼容协议、多种量化格式、主流多模态模型与多种硬件后端收纳进统一的运行时框架中。如果团队需要快速上线多种开源模型、追求生态兼容性与社区排错效率，vLLM 是默认起点。

#### SGLang

SGLang 围绕「复杂大语言模型程序」的高效执行进行架构设计。它在引擎调度器内部将 KV Cache 组织为基数树（Radix Tree），天然适配多轮对话、思维链分支与 Agent 工具调用中反复出现的公共前缀；同时借助独立反分词进程与压缩有限状态机，在严格 JSON Schema 结构化输出与高共享前缀负载下具备明显吞吐优势。

#### TensorRT-LLM

TensorRT-LLM 由 NVIDIA 官方主导维护，定位是把 NVIDIA GPU（尤其是 Hopper 与 Blackwell 架构）的硬件算力与低精度张量核心压榨到极限。对于模型选型相对固定、规模大、对每瓦特吞吐和尾延迟极度敏感的生产集群，TensorRT-LLM 往往能给出极高的单卡性能上限，但代价是较高的构建、升级与排错门槛。

#### llama.cpp

llama.cpp 走的是与数据中心服务端引擎截然不同的轻量路线：它不依赖 PyTorch 或 CUDA 运行时巨型栈，仅用 C/C++ 和 GGML 张量库就能把量化后的 GGUF 模型跑在笔记本 CPU、Apple Silicon 统一内存或消费级显卡上，并支持按层灵活把权重切分到 CPU 与 GPU 混合执行。它解决的核心问题是「在受限本地硬件上低门槛跑起来」，而非承载上百路高并发在线请求。

## 入门动手实战

纸上理顺了多进程架构、显存预分配与流式协议后，最好立刻在本地 GPU 上把一套完整的 OpenAI 兼容推理服务跑起来，亲眼核对启动日志里的进程结构、KV Cache 块池容量、原始 SSE 帧以及并发批处理的耗时变化。本实战默认读者仅具备基础 Python 与 NVIDIA CUDA 驱动环境，从零安装 `vllm` 与 `openai` 客户端库开始，使用体积小巧、单卡即可轻松运行的 `Qwen/Qwen3-0.6B` 模型完成验证。

> **实验口径说明**：下文展示的实测终端输出采集自单卡 NVIDIA GeForce RTX 5070（12 GiB 显存）环境，软件版本为 Python `3.12.14`、PyTorch `2.14.0+cu130`、CUDA `13.0`、vLLM `0.35.0`、OpenAI Python SDK `3.66.0`。不同显卡与显存容量下，KV Cache 可分配块数与绝对毫秒耗时会有差异，但进程形态、SSE 协议结构与并发加速趋势完全一致。

### 环境搭建

第一步先创建独立工作目录与 Python 虚拟环境，避免推理框架的大量依赖污染系统全局 Python 环境。以下示例使用通用的 `uv` 或标准 `venv` 流程，请按本机实际情况调整虚拟环境存放路径。

```bash
# 创建独立实验目录（路径可按本机习惯自定义）
mkdir -p ~/ai-infra-lab/inference-engine
cd ~/ai-infra-lab/inference-engine

# 创建 Python 3.12 隔离虚拟环境并激活
python3 -m venv .venv
source .venv/bin/activate
```

要点说明：
- 强烈建议为推理引擎单独建立虚拟环境，因为 `vllm` 会绑定特定版本的 `torch` 与 CUDA 运行时库，与已有训练环境混装容易引发动态库冲突。
- 若本机已安装 `uv`，也可把创建命令替换为 `uv venv .venv --python 3.12`，后续依赖解析速度会快很多。

接下来在激活的虚拟环境中安装 `vllm` 推理引擎与官方 `openai` 客户端库：

```bash
# 安装 vLLM 推理引擎与 OpenAI 兼容客户端（若使用 uv 可改为 uv pip install vllm openai）
pip install -U vllm openai

# 核对核心库版本与 CUDA 可用性
python -c "import torch, vllm; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'vLLM:', vllm.__version__)"
```

要点说明：
- 安装完成后务必执行单行检查脚本，确认 `CUDA: True`；若显示 `False`，请先对照《开发环境与工具链》核查 NVIDIA 驱动与 PyTorch CUDA 版本是否匹配。
- 如果网络环境访问 Hugging Face 较慢，可提前设置镜像环境变量 `export HF_ENDPOINT=https://hf-mirror.com`，或将模型权重预先下载到本地目录 `/path/to/models/Qwen3-0.6B`。

### 启动推理服务

环境就绪后，在当前终端启动 `vllm serve`，对外暴露兼容 OpenAI 协议的 HTTP 服务。以下参数刻意将上下文上限设为 `2048`、显存配额设为 `0.70`，便于在 8 GiB 及以上显存的任意消费级或数据中心 GPU 上稳定运行。

```bash
# 启动单卡 OpenAI 兼容推理服务
# 若已提前下载本地权重，请将 Qwen/Qwen3-0.6B 替换为你的本地目录，例如 /path/to/models/Qwen3-0.6B
vllm serve Qwen/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.70
```

关键启动参数解释：
- `--served-model-name qwen3-0.6b`：指定客户端请求 JSON 中填写的 `model` 字段别名，与底层磁盘目录解耦。
- `--max-model-len 2048`：限制单条请求允许的最大总词元数（输入 + 输出），直接影响激活探测峰值与满长并发度核算。
- `--gpu-memory-utilization 0.70`：控制图 4 中的配额比例 $u = 0.70$，引擎会把扣除权重与激活峰值后的剩余配额全部预分配为 KV Cache 块池。

服务启动完成后，终端会打印出类似如下的关键初始化日志（已省略冗余的编译与环境探测刷屏行）：

```text
(EngineCore pid=67232) INFO ... Initializing a V1 LLM engine (v0.35.0) with config: ... dtype=torch.bfloat16, max_seq_len=2048, ... enable_prefix_caching=True, enable_chunked_prefill=True ...
(EngineCore pid=67232) INFO ... Using FlashAttention version 2
(EngineCore pid=67232) INFO ... Model loading took 1.12 GiB memory and 1.154286 seconds
...
(EngineCore pid=67232) INFO ... Free memory on device (11.02/11.5 GiB) on startup. Desired GPU memory utilization is (0.7, 8.05 GiB). Actual usage is 1.44 GiB for consumed memory (weights + non-torch), 0.23 GiB for peak activation, and 3.48 GiB for CUDAGraph memory. ...
(EngineCore pid=67232) INFO ... 376 KV cache blocks (2.57 GiB) fit within the requested 8.05 GiB.
(EngineCore pid=67232) INFO ... GPU KV cache size: 24,064 tokens, Maximum concurrency for 2,048 tokens per request: 11.75x
INFO:     Application startup complete.
```

日志与前文原理的逐行对应：
- 日志前缀 `(EngineCore pid=...)` 直观证实了引擎核心运行在独立子进程中；另开终端运行 `ps -ef | grep -E "vllm|EngineCore"` 可看到 `vllm serve`（API Server）与 `VLLM::EngineCore` 两个独立进程。
- `Using FlashAttention version 2` 对应执行后端自动路由结果；`Model loading took 1.12 GiB` 对应步骤 1 加载只读权重；`0.23 GiB for peak activation` 对应步骤 2 虚拟前向探测峰值；`376 KV cache blocks (2.57 GiB)` 与 `24,064 tokens` 对应步骤 3 全量预分配出的 KV Cache 块池。

### 请求验证脚本

保持上一步的 `vllm serve` 终端运行，**新开第二个终端**并激活同一虚拟环境。在实验目录 `~/ai-infra-lab/inference-engine/` 下新建文件 `verify_engine.py`，写入以下带注释的验证脚本，一次完成三项核对：非流式 JSON 响应、原始 SSE 事件流帧、以及 4 条请求串行与并发耗时对比。

```python
import asyncio
import json
import time
import urllib.request
from openai import AsyncOpenAI, OpenAI

# 本地 vLLM OpenAI 兼容服务地址（如修改了 --port 请同步修改）
BASE_URL = "http://127.0.0.1:8000/v1"
MODEL_NAME = "qwen3-0.6b"
PROMPT = "请用一句话解释什么是 KV Cache。"


def check_non_stream() -> None:
    """验证 1：非流式请求，核对完整响应文本、词元用量与终止原因。"""
    # vLLM 本地服务默认无需鉴权，api_key 填任意非空占位符即可
    client = OpenAI(base_url=BASE_URL, api_key="EMPTY")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=0.0,  # 贪心解码，保证结果可复现
        max_tokens=128,
        # 关闭 Qwen3 默认思考标签，直接输出最终回答便于观察
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print("[NON-STREAM]")
    print(f"elapsed_ms: {elapsed_ms:.1f}")
    print("usage:", resp.usage.model_dump())
    print("finish_reason:", resp.choices[0].finish_reason)
    print("content:", resp.choices[0].message.content)


def check_raw_sse() -> None:
    """验证 2：直接用标准库发流式请求，观察原始 HTTP 响应头与 SSE 事件帧。"""
    payload = json.dumps(
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0.0,
            "max_tokens": 128,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    first_delta_ms = None
    raw_lines = []
    with urllib.request.urlopen(req) as resp:
        print("\n[SSE-HEADERS] Content-Type:", resp.headers.get("Content-Type"))
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            raw_lines.append(line)
            # 解析 data 帧，记录收到第一个非空增量文本的时间点
            if line.startswith("data: ") and line != "data: [DONE]":
                obj = json.loads(line[6:])
                delta = obj["choices"][0]["delta"].get("content")
                if delta and first_delta_ms is None:
                    first_delta_ms = (time.perf_counter() - t_start) * 1000
    total_ms = (time.perf_counter() - t_start) * 1000
    print(
        f"[STREAM-SUMMARY] first_delta_ms: {first_delta_ms:.1f} "
        f"total_ms: {total_ms:.1f} total_sse_events: {len(raw_lines)}"
    )
    print("[SSE-FIRST-3]")
    for line in raw_lines[:3]:
        print(" ", line)
    print("[SSE-LAST-2]")
    for line in raw_lines[-2:]:
        print(" ", line)


async def check_serial_vs_concurrent() -> None:
    """验证 3：对比 4 条请求串行发送与并发发送的总耗时，验证引擎动态批处理收益。"""
    prompts = [
        "请用两句话说明推理引擎中调度器的作用。",
        "请用两句话说明什么是连续批处理。",
        "请用两句话说明流式输出 SSE 的优点。",
        "请用两句话说明模型加载到显存的过程。",
    ]
    aclient = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY")

    async def call_once(text: str) -> int:
        res = await aclient.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": text}],
            temperature=0.0,
            max_tokens=96,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return res.usage.completion_tokens

    # 先执行一次预热请求，消除首次运行的冷启动波动
    await call_once(prompts[0])

    # 串行顺序发送 4 条请求（引擎每次只能服务 batch_size=1）
    t_s0 = time.perf_counter()
    serial_tokens = [await call_once(p) for p in prompts]
    t_s1 = time.perf_counter()

    # 并发同时发送 4 条请求（EngineCore 自动将它们合并进同一批次）
    t_c0 = time.perf_counter()
    concurrent_tokens = await asyncio.gather(*(call_once(p) for p in prompts))
    t_c1 = time.perf_counter()

    serial_ms = (t_s1 - t_s0) * 1000
    concurrent_ms = (t_c1 - t_c0) * 1000
    print("\n[BATCH-COMPARE]")
    print(f"serial_4_ms: {serial_ms:.1f} total_tokens: {sum(serial_tokens)}")
    print(f"concurrent_4_ms: {concurrent_ms:.1f} total_tokens: {sum(concurrent_tokens)}")
    print(f"speedup: {serial_ms / concurrent_ms:.2f}x")


if __name__ == "__main__":
    check_non_stream()
    check_raw_sse()
    asyncio.run(check_serial_vs_concurrent())
```

脚本要点说明：
- 脚本第 1 部分调用标准 `openai.OpenAI` 客户端，验证推理引擎与 OpenAI SDK 的无缝协议兼容；修改 `base_url` 即可对接任意兼容 OpenAI 规范的引擎（如 vLLM、SGLang、TensorRT-LLM）。
- 脚本第 2 部分刻意绕过 SDK 封装、改用标准库 `urllib.request` 读取原始响应流，直接暴露底层的 `Content-Type: text/event-stream` 与逐行 `data: {...}` 帧结构。
- 脚本第 3 部分在正式计时前安排了预热请求，避免把首次算子缓存或连接池建立耗时算进对比结果中。

### 结果核对分析

在第二个终端中运行验证脚本：

```bash
# 激活同一虚拟环境并运行验证脚本
source .venv/bin/activate
python verify_engine.py
```

在前述实测环境中，脚本返回的完整关键输出如下（为版面整洁，单行 JSON 字段保留核心键值）：

```text
[NON-STREAM]
elapsed_ms: 142.9
usage: {'completion_tokens': 31, 'prompt_tokens': 20, 'total_tokens': 51, ...}
finish_reason: stop
content: KV Cache 是一种用于缓存键值对（Key-Value）数据的内存结构，用于减少重复访问和提高数据访问效率。

[SSE-HEADERS] Content-Type: text/event-stream; charset=utf-8
[STREAM-SUMMARY] first_delta_ms: 31.5 total_ms: 136.9 total_sse_events: 33
[SSE-FIRST-3]
  data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
  data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"KV"},"finish_reason":null}]}
  data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":" Cache"},"finish_reason":null}]}
[SSE-LAST-2]
  data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}]}
  data: [DONE]

[BATCH-COMPARE]
serial_4_ms: 431.7 total_tokens: 113
concurrent_4_ms: 199.1 total_tokens: 124
speedup: 2.17x
```

结合输出逐项核对，可以得到三条清晰的系统级印证：

1. **流式首字感知延迟大幅提前**：面对完全相同的提示词与模型，非流式请求必须等满 `142.9 ms` 才吐出全部 31 个词元；开启 `stream=True` 后，客户端仅等 `31.5 ms` 就收到了首个非空增量文本 `"KV"`，用户首字等待时间压缩至非流式的约 1/4.5。33 条 SSE 事件帧正好对应「1 帧角色头 + 31 帧词元增量/结束标记 + 1 帧 `[DONE]`」。
2. **动态批处理摊薄权重搬运成本**：顺序串行执行 4 条请求耗时 `431.7 ms`；通过 `asyncio.gather` 同时投递 4 条请求后，EngineCore 调度器自动将它们编排进同一执行批次，总耗时直接降至 `199.1 ms`（生成总词元数甚至略多，124 vs 113），整批完成速度提升至 **`2.17x`**。原因在于解码阶段受限于显存带宽，4 条请求合批后每步只需把 1.12 GiB 权重从显存读入芯片一次，即可同时推进 4 条序列。
3. **常见排查方向**：若运行 `vllm serve` 时报错 `Engine core initialization failed` 并提示 `Initial free memory ... current free memory ...`，说明同一张 GPU 上有其他进程正在动态分配或释放显存，干扰了步骤 2 的显存探测；清空其他 GPU 进程或适当调低 `--gpu-memory-utilization` 后重启即可解决。验证完毕后，回到第一个终端按 `Ctrl+C` 即可优雅关闭推理服务并释放显存。

## 小结

围绕「把模型从单次脚本变成高并发在线服务」这一核心工程问题，本章建立了单机推理引擎的系统级心智模型：

1. **职责分层与多进程隔离**：推理引擎把网络入口、队列调度、显存池化与算子执行拆分为独立层级；通过将 API Server、EngineCore 与 GPU Worker 拆成独立进程并用 ZMQ 异步通信，彻底避免 Python 前台预处理阻塞 GPU 内核发射。
2. **启动期显存三区预分配**：Worker 在冷启动时按「加载只读权重 → 虚拟前向探测激活峰值 → 剩余配额全量切分为 KV Cache 块池」完成规划，以启动期占满配额为代价换取服务期零碎片与低抖动。
3. **迭代级调度与 SSE 推流**：调度器按单个解码步重排活跃批次，消除了静态批处理中短请求空等长请求的槽位浪费；前端通过 HTTP SSE 协议配合增量反分词逐词元推送文本，把用户首字等待提前到 Prefill 结束瞬间。
4. **向后续专题的衔接**：本章搭建起单机推理引擎的骨架与协作契约。接下来，《测量与定位》将用严谨的延迟、吞吐口径与 Profiler 工具回答「系统现在慢在哪」，《缓存与调度优化》则会深入 EngineCore 内部，拆解 PagedAttention、连续批处理抢占、Chunked Prefill 与前缀缓存的完整算法。

## 延伸阅读

- **vLLM 官方架构文档**：[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) — 官方对入口层、V1 多进程分离与 Worker 执行端的权威结构说明。
- **vLLM 深度剖析博文**：[Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html) — 结合源码细节拆解 vLLM V1 请求生命周期与调度循环。
- **推理引擎入门课程**：[Datawhale × RadixArk · zero-to-sglang（Part II 第 2 章：一个请求的旅程）](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/第2章_一个请求的旅程.md) — 以单条请求视角串联 `TokenizerManager`、`Scheduler` 与 `DetokenizerManager` 的中文教学讲义。
- **轻量源码走读仓库**：[Mini-SGLang](https://github.com/sgl-project/mini-sglang) 与 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) — 剥离庞杂特性、保留队列/调度/KV 块管理/执行器核心骨架的精简实现，适合逐行通读。
- **迭代级调度奠基论文**：[Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu) — 首次系统提出迭代级调度（Iteration-Level Scheduling）以突破静态批处理瓶颈。
- **SGLang 官方文档**：[SGLang Documentation](https://docs.sglang.io/) — 查阅 SGLang 架构、服务启动参数与 OpenAI 兼容接口规范。
