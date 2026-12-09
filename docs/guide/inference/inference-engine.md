---
title: 推理引擎
description: 拆解推理引擎从 HTTP 入口、多进程调度到 GPU 执行与流式返回的分工，并动手跑通第一个 OpenAI 兼容推理服务。
---

# 推理引擎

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

- **① 路由解析与校验（API Server）**：FastAPI 收到 `POST /v1/chat/completions` 请求，校验模型名、采样参数（`temperature`、`max_tokens`、`stream`）合法性，并为该请求分配全局唯一标识 `request_id`。
- **② 模板渲染与分词（API Server）**：模型内部只能对整数和浮点张量做矩阵运算，无法直接读取原始 JSON 或文本。这一步包含两个连续动作：先按模型自带的聊天模板（Chat Template）把结构化的 `messages` 拼接为带角色边界标记的字符串；再调用分词器（Tokenizer），按词表把字符串切分为子词片段并查表映射成整型编号序列 `token_ids`。以本例在 Qwen3 词表下的处理为例，原始对话先被渲染为 `<|im_start|>user\n请用一句话解释什么是 KV Cache。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`，其中正文部分被切分为 `['请', '用', '一句话', '解释', '什么是', ' KV', ' Cache', '。']`，查表映射为 `[14880, 11622, 105321, 104136, 106582, 84648, 19479, 1773]`；连同前后控制与角色标记，整条请求最终编码为 20 个整数词元 `[151644, 872, 198, 14880, ..., 151668, 271]`。随后前端将其封装为内部请求消息，经 ZMQ 异步投递给 EngineCore。
- **③ 请求入队与组批调度（EngineCore）**：EngineCore 将新请求放入等待队列（`waiting_queue`）。在下一轮调度步开始时，调度器（Scheduler）检查当前显存块余量，决定把哪些等待请求纳入本次计算批次（Batch），并向 KV Cache 管理器申请对应的逻辑块映射表，生成本步的调度计划（Scheduler Output）。
- **④ 模型前向执行与词元采样（GPU Worker）**：Worker 收到调度计划后，由 `ModelRunner` 把本批次所有请求的输入词元 ID、位置索引与 KV Cache 块表整理为 GPU 张量，送入 Transformer 各层完成前向计算（首步执行 Prefill 计算全部 20 个输入词元的 KV 状态，后续每步执行 Decode 仅算 1 个新词元）。最后采样器（Sampler）根据输出 Logits 与采样参数选出下一个词元 ID（`next_token_id`）。
- **⑤ 状态更新与终止判定（EngineCore）**：Worker 将本步采样得到的 `next_token_id` 回传给 EngineCore。EngineCore 将其追加到对应请求的生成序列中，检查是否命中终止词元（End-of-Sequence, EOS）或达到 `max_tokens` 上限：若已终止，立刻归还该请求占用的全部 KV Cache 显存块并移出运行队列；若未终止，则沿图 3 中心紫色虚线留在运行队列中等待下一轮步进。同时，本步新产出的 `token_id` 会立刻经 ZMQ 异步发回 API Server。
- **⑥ 增量反分词与 SSE 推流（API Server）**：API Server 收到 `token_id` 后，调用增量反分词器将其还原为新增文本片段（例如 `"KV"`、`" Cache"`），包装成一条标准的事件流帧推送给客户端。全部词元生成完毕后，再发送包含 `finish_reason: "stop"` 的结束帧与 `data: [DONE]` 标记，关闭本次流式响应。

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

**静态批处理按「整批请求」同步进出，短请求提前结束仍被迫空等；现代推理引擎改用「连续批处理（Continuous Batching，在 [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) 论文中称为迭代级调度 Iteration-Level Scheduling）」，每完成一步前向即重新编排活跃批次。**

假设当前单次前向批次最多同时承载 3 条请求——即拥有 3 个**并发请求槽位（Batch Slot，对应批张量中可承载一条请求的席位，如 vLLM 中的 `max_num_seqs`）**（Slot 1–3），此时有 5 条请求陆续等待服务：Req A 需生成 2 个词元，Req B 需生成 5 个词元，Req C 需生成 3 个词元，紧随其后的 Req D 和 Req E 各需生成 2 个词元。图 5 对比了静态批处理与连续批处理在这 5 条请求上的槽位占用时间线。

![静态批处理与连续批处理的槽位占用对比](/images/inference/inference-engine/static-vs-iteration-batching.svg)

*图 5：相同 3 槽位并发与 5 条变长请求下，静态批处理（上）与连续批处理（下）的槽位占用与完成步数对比。*

对照图 5 上下两个面板，差异一目了然：

- **静态批处理（图 5 上半区）**：Batch 1 同时装入 Req A、Req B、Req C。Req A 在 Step 2 命中 EOS 结束，Req C 在 Step 3 命中 EOS 结束，但它们占用的槽位与显存无法提前释放，只能在红色斜线区持续做无意义的填充空等，直到最长的 Req B 在 Step 5 结束（红色虚线边界），Req D 与 Req E 才得以进入 Batch 2。完成全部 5 条请求共耗费 **7 个迭代步**，白白浪费了 5 个槽位步。
- **连续批处理（图 5 下半区）**：引擎调度器把调度粒度从「整条请求」细化到「单个解码步」。Req A 在 Step 2 结束后立刻释放 Slot 1，排队的 Req D 在 Step 3 即刻补位；Req C 在 Step 3 结束后，Req E 在 Step 4 立刻补位。全部 5 条请求仅用 **5 个迭代步**就执行完毕，空等槽位归零。

<mark>在引擎架构层面，连续批处理只要求模型执行接口支持「每步传入动态变化的请求集合与各自独立的 KV Cache 索引」</mark>；至于高负载下的请求抢占（Preemption）、长提示词分块预填充（Chunked Prefill）以及多请求公共前缀复用，则留待《缓存与调度优化》深入展开。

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

理顺了推理引擎的分层骨架与主流定位后，最直接的建立体感方式是在同一台机器上亲手把 `llama.cpp`、`vLLM`、`SGLang` 三套开源引擎全部跑通。本实战只默认读者具备基础 Python（3.12）与 NVIDIA CUDA 工具链，选用体积小巧的 `Qwen3-0.6B`（全 BF16 精度）与网上可公开下载的真实指令语料 `alpaca-cleaned`（取前 20 条真实用户请求），用**完全同一份客户端脚本和相同并发设置**（4 并发、单条上限 128 词元、贪心解码）依次驱动三个引擎，完成一次同口径耗时对比。

> **实验口径说明**：下文展示的实测输出采集自单卡 NVIDIA GeForce RTX 5070（12 GiB 显存）环境，软件版本为 CUDA `13.4`（PyTorch 运行时 CUDA `13.0`）、Python `3.12.14`、`llama.cpp` `1.1.1-dev`（CUDA 编译）、`vLLM` `0.35.0`、`SGLang` `1.0.0`。不同显卡型号下的绝对耗时会随显存带宽变化，但三款引擎的安装步骤、统一 OpenAI 接口调用方式以及相对趋势完全一致。

### 准备真实语料及评测脚本

第一步创建统一实验目录，并直接从 Hugging Face 公开仓库下载经典真实指令语料 `alpaca_data_cleaned.json`。

```bash
# 创建统一实验工作目录（路径可按本机习惯自定义）
mkdir -p ~/ai-infra-lab/inference-engine/data
cd ~/ai-infra-lab/inference-engine

# 下载公开真实语料 alpaca_data_cleaned.json（约 43 MB）
# 若访问 Hugging Face 较慢，可将域名替换为 https://hf-mirror.com
curl -fL "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json" \
  -o data/alpaca_data_cleaned.json
```

要点说明：
- `alpaca_data_cleaned.json` 包含 5 万余条真实问答与指令数据，每条记录含 `instruction`（任务说明）和可选 `input`（补充上下文）。本实验固定抽取前 20 条作为统一测试集，确保三款引擎面对完全相同的真实负载。

接着创建一个专用于运行评测脚本的轻量客户端虚拟环境，并安装官方 `openai` Python SDK：

```bash
# 创建轻量客户端环境并安装 OpenAI 异步客户端
python3 -m venv .venv-client
source .venv-client/bin/activate
pip install -U openai
```

要点说明：
- 三款推理引擎均兼容 OpenAI HTTP 协议，因此评测脚本只需依赖一个 `openai` 客户端包，无需与后端引擎耦合在同一个虚拟环境中。

在工作目录 `~/ai-infra-lab/inference-engine/` 下新建文件 `bench_engines.py`，写入以下统一评测脚本：

```python
import argparse
import asyncio
import json
import time
from openai import AsyncOpenAI


def load_prompts(path: str, limit: int) -> list[str]:
    """从 alpaca_data_cleaned.json 读取前 limit 条真实用户指令。"""
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    prompts = []
    for item in rows[:limit]:
        inst = item.get("instruction", "").strip()
        inp = item.get("input", "").strip()
        prompts.append(f"{inst}\n\n{inp}" if inp else inst)
    return prompts


async def run_bench(args: argparse.Namespace) -> None:
    prompts = load_prompts(args.data, args.num_requests)
    # 本地开源服务默认无需鉴权，api_key 填写任意占位符即可
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(args.concurrency)

    async def send_one(prompt: str) -> tuple[float, int, int, str]:
        async with sem:
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,  # 贪心解码，保证三款引擎生成路径一致
                max_tokens=args.max_tokens,
                # 关闭 Qwen3 默认思考标签，避免额外推理词元干扰对比
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            dt_ms = (time.perf_counter() - t0) * 1000
            usage = resp.usage
            text = (resp.choices[0].message.content or "").strip()
            return dt_ms, usage.prompt_tokens, usage.completion_tokens, text

    # 先发 1 条预热请求，排除首次连接与内核冷启动波动
    await send_one(prompts[0])

    # 以固定并发数跑完 20 条真实语料并记录总挂钟耗时
    t_start = time.perf_counter()
    results = await asyncio.gather(*(send_one(p) for p in prompts))
    wall_s = time.perf_counter() - t_start

    latencies = [r[0] for r in results]
    total_prompt = sum(r[1] for r in results)
    total_comp = sum(r[2] for r in results)

    print(f"engine_url       : {args.base_url}")
    print(f"requests         : {len(prompts)} (concurrency={args.concurrency})")
    print(f"total_wall_s     : {wall_s:.2f} s")
    print(f"avg_req_ms       : {sum(latencies) / len(latencies):.1f} ms")
    print(f"prompt_tokens    : {total_prompt}")
    print(f"completion_tokens: {total_comp}")
    print(f"output_throughput: {total_comp / wall_s:.1f} tok/s")
    print(f"sample_reply[0]  : {results[0][3][:80]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--data", default="data/alpaca_data_cleaned.json")
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    asyncio.run(run_bench(parser.parse_args()))
```

要点说明：
- 后续切换测试 `llama.cpp`、`vLLM`、`SGLang` 时，**脚本代码一行不改**，只需通过 `--base-url` 指向对应引擎监听的本地端口即可。
- 每次实测前请确保只运行当前被测的那一个引擎，跑完后按 `Ctrl+C` 关闭服务释放显存，再启动下一个引擎。

### 跑通 llama.cpp 服务

`llama.cpp` 基于纯 C/C++ 构建，运行服务端二进制 `llama-server` 无需 Python 依赖。第一步克隆源码并开启 CUDA 开关编译 `llama-server`（若本机尚未安装 `cmake`，可先通过系统包管理器或 `pip install cmake` 获取）：

```bash
# 在实验目录下拉取 llama.cpp 源码并启用 CUDA 编译 llama-server
cd ~/ai-infra-lab/inference-engine
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j $(nproc)
```

要点说明：
- `-DGGML_CUDA=ON` 用于开启 NVIDIA GPU 加速；`--target llama-server` 只编译服务端可执行文件，避免构建无关示例工具，编译产物位于 `llama.cpp/build/bin/llama-server`。

第二步下载同源、未量化的 `Qwen3-0.6B` BF16 GGUF 权重文件（约 1.2 GB），确保与后续 vLLM 和 SGLang 加载的 BF16 权重保持相同精度：

```bash
# 回到实验目录，下载 Qwen3-0.6B 的 BF16 GGUF 权重
cd ~/ai-infra-lab/inference-engine
curl -fL "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf" \
  -o data/Qwen3-0.6B-BF16.gguf
```

要点说明：
- `llama.cpp` 消费 GGUF 格式权重文件；选择 `BF16` 版本而不是 4-bit 量化版，是为了让三款引擎在相同精度下做公平对比。

第三步在当前终端启动 `llama-server`（全层加载到 GPU、开启 4 路并发槽位、总上下文 `8192` 即每槽位 `2048`）：

```bash
# 启动 llama.cpp OpenAI 兼容服务端，监听 8002 端口
./llama.cpp/build/bin/llama-server \
  -m data/Qwen3-0.6B-BF16.gguf \
  --alias qwen3-0.6b \
  --host 127.0.0.1 \
  --port 8002 \
  -ngl 99 \
  -np 4 \
  -c 8192 \
  --jinja
```

要点说明：
- `-ngl 99` 将全部网络层卸载到 GPU；`-np 4` 配置 4 个并发请求槽位；`--jinja` 启用模型自带聊天模板解析以支持 `chat_template_kwargs`。看到服务监听日志后，即可在第二个终端运行统一评测脚本：

```bash
# 在第二个终端激活客户端环境，向 llama-server 发送 20 条真实语料请求
source ~/ai-infra-lab/inference-engine/.venv-client/bin/activate
cd ~/ai-infra-lab/inference-engine
python bench_engines.py --base-url http://127.0.0.1:8002/v1
```

实测输出如下：

```text
engine_url       : http://127.0.0.1:8002/v1
requests         : 20 (concurrency=4)
total_wall_s     : 2.16 s
avg_req_ms       : 406.5 ms
prompt_tokens    : 707
completion_tokens: 1933
output_throughput: 893.8 tok/s
sample_reply[0]  : 1. **Eat a balanced diet** – Include fruits, vegetables, whole grains, lean prot...
```

要点分析：`llama-server` 冷启动仅耗时约 3 秒即就绪，在 4 并发下用 `2.16 s` 跑完 20 条真实指令，输出吞吐达到 `893.8 tok/s`。测试完成后，回到服务端终端按 `Ctrl+C` 关闭 `llama-server`。

### 跑通 vLLM 服务

`vLLM` 与 `SGLang` 各自绑定了不同版本的底层算子包，**强烈建议分别建立独立的 Python 虚拟环境**。第一步创建 `.venv-vllm` 并安装 `vllm`：

```bash
# 创建 vLLM 专属虚拟环境并安装（若使用 uv 可改为 uv pip install vllm）
cd ~/ai-infra-lab/inference-engine
python3 -m venv .venv-vllm
source .venv-vllm/bin/activate
pip install -U vllm
```

要点说明：
- `vllm` 安装包会自动拉取匹配版本的 PyTorch 与 CUDA 运行时库，无需手动拼装依赖。

第二步在同一终端启动 `vllm serve`（直接传入 Hugging Face 模型名 `Qwen/Qwen3-0.6B`，若已提前下载到本地请替换为 `/path/to/models/Qwen3-0.6B`）：

```bash
# 启动 vLLM OpenAI 兼容服务端，监听 8000 端口
# 国内网络可在启动前执行：export HF_ENDPOINT=https://hf-mirror.com
vllm serve Qwen/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.70
```

要点说明：
- 等待终端打印 `Application startup complete.` 表示权重加载、显存探测与 KV Cache 预分配全部完成（模型已在本地缓存时实测约 28 秒就绪）。

第三步在第二个终端复用同一个 `bench_engines.py` 向 8000 端口发起评测：

```bash
# 复用同一评测脚本，仅将端口指向 vLLM 的 8000 端口
python bench_engines.py --base-url http://127.0.0.1:8000/v1
```

实测输出如下：

```text
engine_url       : http://127.0.0.1:8000/v1
requests         : 20 (concurrency=4)
total_wall_s     : 1.54 s
avg_req_ms       : 290.6 ms
prompt_tokens    : 707
completion_tokens: 1905
output_throughput: 1234.1 tok/s
sample_reply[0]  : 1. **Eat a balanced diet** – Include fruits, vegetables, whole grains, lean prot...
```

要点分析：总输入词元数同为 `707`，首条回答文本与 `llama.cpp` 完全一致，20 条请求总耗时缩短至 `1.54 s`，整体输出吞吐达到 `1234.1 tok/s`。测试完成后，按 `Ctrl+C` 关闭 `vllm serve` 释放显存。

### 跑通 SGLang 服务

第一步为 `SGLang` 新建独立虚拟环境 `.venv-sglang` 并安装完整运行时包 `sglang[all]`：

```bash
# 创建 SGLang 专属虚拟环境并安装
cd ~/ai-infra-lab/inference-engine
python3 -m venv .venv-sglang
source .venv-sglang/bin/activate
pip install -U "sglang[all]"
```

要点说明：
- 务必通过 `source .venv-sglang/bin/activate` 激活环境后再启动服务，确保底层即时编译（JIT）所需的 `ninja` 与系统 `nvcc` 均在 `PATH` 中。

第二步启动 SGLang 服务，使用与 vLLM 对齐的上下文长度 `2048` 和显存配额 `0.70`：

```bash
# 启动 SGLang OpenAI 兼容服务端，监听 8001 端口
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --host 127.0.0.1 \
  --port 8001 \
  --context-length 2048 \
  --mem-fraction-static 0.70
```

要点说明：
- 首次启动时 SGLang 会为当前 GPU 编译部分注意力内核，需要稍作等待；后续启动会直接复用本地缓存（实测二次启动约 21 秒就绪）。看到服务就绪日志后，在第二个终端再次运行同一评测脚本：

```bash
# 复用同一评测脚本，将端口指向 SGLang 的 8001 端口
python bench_engines.py --base-url http://127.0.0.1:8001/v1
```

实测输出如下：

```text
engine_url       : http://127.0.0.1:8001/v1
requests         : 20 (concurrency=4)
total_wall_s     : 1.70 s
avg_req_ms       : 318.0 ms
prompt_tokens    : 707
completion_tokens: 1890
output_throughput: 1111.5 tok/s
sample_reply[0]  : 1. **Eat a balanced diet** – Include fruits, vegetables, whole grains, lean prot...
```

要点分析：总输入词元数同样精确为 `707`，首条回复与前两款引擎完全一致，20 条并发请求耗时 `1.70 s`，整体输出吞吐达到 `1111.5 tok/s`。测试完成后按 `Ctrl+C` 关闭服务。

### 三引擎耗时对比

将三款引擎在完全相同的模型（`Qwen3-0.6B` BF16）、相同真实语料（`alpaca_data_cleaned.json` 前 20 条）与相同并发设置（4 并发、`max_tokens=128`）下的实测结果汇总如下：

| 推理引擎 | 缓存后启动耗时 | 20 条总耗时 | 平均单请求耗时 | 总输入词元数 | 总输出词元数 | 整体输出吞吐 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp`（CUDA） | 3 s | 2.16 s | 406.5 ms | 707 | 1933 | 893.8 tok/s |
| `vLLM` | 28 s | 1.54 s | 290.6 ms | 707 | 1905 | 1234.1 tok/s |
| `SGLang` | 21 s | 1.70 s | 318.0 ms | 707 | 1890 | 1111.5 tok/s |

从这组实测结果可以直观看到三点工程结论：

1. **协议层完全解耦**：三款底层实现截然不同的引擎，通过标准 `/v1/chat/completions` 接口都能被同一份 70 行 Python 脚本无缝驱动，且输入词元计数（`707`）与生成内容严格对齐。
2. **启动速度与稳态吞吐的取舍**：`llama.cpp` 凭借纯 C/C++ 实现，冷启动只需 `3 s`，远快于两个 Python 服务端引擎；而 `vLLM` 与 `SGLang` 在启动阶段多花二十余秒完成显存探测与图捕获预热后，在 4 并发稳态下的总耗时分别比 `llama.cpp` 缩短了 `28.7%`（`1.54 s`）和 `21.3%`（`1.70 s`），输出吞吐突破 `1100–1230 tok/s`。
3. **测试结果随负载形态变化**：本次 20 条语料彼此独立且并发度仅为 4，主要验证单卡跑通与基础并发性能；当并发度继续攀升或业务包含大量重复系统提示词前缀时，各引擎的差距还会进一步拉开，更系统的压测指标与定位方法将在下一章《测量与定位》中展开。

## 小结

围绕「把模型从单次脚本变成高并发在线服务」这一核心工程问题，本章建立了单机推理引擎的系统级心智模型：

1. **职责分层与多进程隔离**：推理引擎把网络入口、队列调度、显存池化与算子执行拆分为独立层级；通过将 API Server、EngineCore 与 GPU Worker 拆成独立进程并用 ZMQ 异步通信，彻底避免 Python 前台预处理阻塞 GPU 内核发射。
2. **启动期显存三区预分配**：Worker 在冷启动时按「加载只读权重 → 虚拟前向探测激活峰值 → 剩余配额全量切分为 KV Cache 块池」完成规划，以启动期占满配额为代价换取服务期零碎片与低抖动。
3. **连续批处理与 SSE 推流**：调度器按单个解码步重排活跃批次，消除了静态批处理中短请求空等长请求的槽位浪费；前端通过 HTTP SSE 协议配合增量反分词逐词元推送文本，把用户首字等待提前到 Prefill 结束瞬间。
4. **向后续专题的衔接**：本章搭建起单机推理引擎的骨架与协作契约。接下来，《测量与定位》将用严谨的延迟、吞吐口径与 Profiler 工具回答「系统现在慢在哪」，《缓存与调度优化》则会深入 EngineCore 内部，拆解 PagedAttention、连续批处理抢占、Chunked Prefill 与前缀缓存的完整算法。

## 延伸阅读

- **vLLM 官方架构文档**：[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) — 官方对入口层、V1 多进程分离与 Worker 执行端的权威结构说明。
- **vLLM 深度剖析博文**：[Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html) — 结合源码细节拆解 vLLM V1 请求生命周期与调度循环。
- **推理引擎入门课程**：[Datawhale × RadixArk · zero-to-sglang（Part II 第 2 章：一个请求的旅程）](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/第2章_一个请求的旅程.md) — 以单条请求视角串联 `TokenizerManager`、`Scheduler` 与 `DetokenizerManager` 的中文教学讲义。
- **轻量源码走读仓库**：[Mini-SGLang](https://github.com/sgl-project/mini-sglang) 与 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) — 剥离庞杂特性、保留队列/调度/KV 块管理/执行器核心骨架的精简实现，适合逐行通读。
- **连续批处理奠基论文**：[Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu) — 首次系统提出迭代级调度（工业界通称连续批处理）以突破静态批处理瓶颈。
- **SGLang 官方文档**：[SGLang Documentation](https://docs.sglang.io/) — 查阅 SGLang 架构、服务启动参数与 OpenAI 兼容接口规范。
