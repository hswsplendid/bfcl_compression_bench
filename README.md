# BFCL Compression Benchmark

测试 **上下文压缩对多轮函数调用准确率的影响**，为 split inference 中 KV cache 复用方案提供精度评估数据。

## 目录

- [背景](#背景)
- [工作原理](#工作原理)
- [目录结构](#目录结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [详细使用说明](#详细使用说明)
- [压缩策略详解](#压缩策略详解)
- [输出数据格式](#输出数据格式)
- [KV Cache 复用分析](#kv-cache-复用分析)
- [配置参考](#配置参考)
- [FAQ](#faq)

---

## 背景

在 OpenClaw、Claude Code 等 agent 系统中，当对话上下文超过上下文窗口时会触发**上下文压缩**：将早期对话摘要化，保留最近几轮对话原文。

对于 split inference + agent 场景，如果能**复用压缩前的 KV cache** 来加速压缩后 prompt 的推理，可以显著降低 TTFT（Time To First Token）。但前提是：**压缩后的 prompt 仍能产生正确的函数调用结果**。

本工具基于 [BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard.html)（Berkeley Function Call Leaderboard）数据集，系统性地测试上下文压缩对多轮函数调用准确率的影响。

## 工作原理

```
┌─────────────────────────────────────────────────────────────────┐
│                      BFCL 多轮推理循环                           │
│                                                                 │
│  Turn 0: [system + tools + user_0]  ──→ model ──→ func calls   │
│  Turn 1: [... + tool_results + user_1] ──→ model ──→ func calls│
│  Turn 2: [... + tool_results + user_2] ──→ model ──→ func calls│
│  Turn 3: [... + tool_results + user_3] ──→ model ──→ func calls│
│                                                                 │
│  ┌────────── Baseline 模式 ──────────┐                          │
│  │ 每轮正常累积上下文，收集完整prompt  │                          │
│  └───────────────────────────────────┘                          │
│                                                                 │
│  ┌────────── Compressed 模式 ─────────────────────────────────┐ │
│  │ Turn 0-1: 正常                                              │ │
│  │ Turn 2 开始前:                                              │ │
│  │   ① 保存压缩前的 formatted prompt (P_before)               │ │
│  │   ② 调用 LLM 将 Turn 0 的对话摘要化                        │ │
│  │   ③ 替换消息列表: [system][summary][recent_turns]           │ │
│  │   ④ 保存压缩后的 formatted prompt (P_after)                │ │
│  │   ⑤ 用压缩后的 prompt 继续推理                              │ │
│  └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘

比较: Baseline 准确率 vs Compressed 准确率
分析: P_before 与 P_after 的公共前缀长度 → KV cache 复用潜力
```

## 目录结构

```
bfcl_compression_bench/
├── config.py              # 所有配置项（模型路径、压缩参数、输出目录）
├── compressor.py          # 上下文压缩引擎（LLM 摘要生成）
├── handler.py             # 自定义 BFCL handler（prompt 收集 + 压缩注入）
├── model_patch.py         # 将自定义 handler 注册到 BFCL 框架
├── run.py                 # 主 CLI 入口
├── compare.py             # 结果对比分析
├── run_all.sh             # 一键运行脚本
├── README.md              # 本文件
└── results/               # 输出目录（运行后自动创建）
    ├── baseline/
    │   ├── bfcl_results/  # BFCL 标准结果文件
    │   ├── bfcl_scores/   # BFCL 评分 CSV
    │   └── prompt_logs/   # 每步的完整 prompt 日志
    ├── compressed/
    │   ├── bfcl_results/
    │   ├── bfcl_scores/
    │   └── prompt_logs/   # 包含压缩前后 prompt 对
    └── comparison/
        └── comparison_report.json
```

## 环境要求

### 软件依赖

```bash
# 1. BFCL v4 评测框架
cd /root/gorilla/berkeley-function-call-leaderboard
pip install -e .

# 2. 额外依赖
pip install python-dotenv openai
```

### 模型服务

需要一个正在运行的 vLLM 实例，serving 目标模型（如 Qwen3-30B-A3B）：

```bash
# 本地启动示例
vllm serve /root/share/models/Qwen3-30B-A3B \
    --port 8005 \
    --tensor-parallel-size 4 \
    --trust-remote-code

# 或通过代理访问
export VLLM_API_BASE="http://your-proxy:port/v1"
```

## 快速开始

### 方式一：一键运行

```bash
cd /root/bfcl_compression_bench

# 默认配置：Qwen3-30B-A3B, multi_turn_base
./run_all.sh

# 自定义模型和类别
MODEL=Qwen3-235B-A22B CATEGORIES="multi_turn_base multi_turn_long_context" ./run_all.sh

# 自定义压缩参数
COMPRESS_AFTER_TURN=1 KEEP_RECENT_TURNS=2 ./run_all.sh
```

### 方式二：分步运行

```bash
cd /root/bfcl_compression_bench

# Step 1: 生成 baseline 和 compressed 的模型响应
python run.py generate --mode both \
    --model Qwen3-30B-A3B \
    --test-category multi_turn_base \
    --compress-after-turn 2 \
    --keep-recent-turns 1

# Step 2: 使用 BFCL 评估器评分
python run.py evaluate --mode both \
    --model Qwen3-30B-A3B \
    --test-category multi_turn_base

# Step 3: 对比分析
python run.py compare \
    --model Qwen3-30B-A3B
```

### 方式三：全流程一键

```bash
python run.py all \
    --model Qwen3-30B-A3B \
    --test-category multi_turn_base multi_turn_long_context \
    --compress-after-turn 2 \
    --keep-recent-turns 1
```

## 详细使用说明

### `run.py generate` — 生成模型响应

在 BFCL 的多轮推理循环中注入 prompt 收集和上下文压缩：

```bash
python run.py generate \
    --model Qwen3-30B-A3B \
    --test-category multi_turn_base \
    --mode both \
    --compress-after-turn 2 \
    --keep-recent-turns 1 \
    --compress-mode turn \
    --temperature 0.001 \
    --allow-overwrite
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | 模型名（需在 `config.py` 的 `MODEL_REGISTRY` 中注册） | `Qwen3-30B-A3B` |
| `--test-category` | BFCL 测试类别（可多个） | `multi_turn_base` |
| `--mode` | `baseline` \| `compressed` \| `both` | `both` |
| `--compress-after-turn` | 从第 N 轮开始压缩（0-based） | `2` |
| `--keep-recent-turns` | 保留最近 K 轮不压缩 | `1` |
| `--compress-mode` | `turn`（固定轮次触发）\| `auto`（token阈值触发） | `turn` |
| `--token-threshold` | auto 模式下的 token 阈值 | `2000` |
| `--summary-max-tokens` | 摘要最大 token 数 | `1024` |
| `--temperature` | 模型推理温度 | `0.001` |
| `--num-threads` | 并发线程数 | `None`（BFCL默认） |

### `run.py evaluate` — 评估结果

使用 BFCL 的标准评估器（multi_turn_checker 等）对生成结果打分：

```bash
python run.py evaluate --mode both \
    --model Qwen3-30B-A3B \
    --test-category multi_turn_base
```

### `run.py compare` — 对比分析

对比 baseline 和 compressed 的准确率差异，分析压缩效果和 KV cache 复用潜力：

```bash
python run.py compare --model Qwen3-30B-A3B
```

输出包括：
1. **准确率对比表**：逐类别的精度差异
2. **结果匹配率**：entry 级别的一致性
3. **压缩统计**：token 节省比例、摘要生成时间
4. **KV cache 复用分析**：公共前缀长度、可复用比例

### 推荐的测试类别

| 类别 | 描述 | 适合原因 |
|------|------|----------|
| `multi_turn_base` | 4 轮基础多轮函数调用（200条） | 最核心，上下文逐轮增长 |
| `multi_turn_long_context` | 长上下文多轮测试 | 压缩收益最大 |
| `multi_turn_miss_func` | 缺失函数场景 | 测试压缩后鲁棒性 |
| `multi_turn_miss_param` | 缺失参数场景 | 测试压缩后鲁棒性 |

## 压缩策略详解

### 压缩引擎架构（忠实还原 OpenClaw）

`compressor.py` 完整还原了 OpenClaw / pi-coding-agent 的两层压缩架构：

#### 核心层（对应 compaction.js）

| 特性 | OpenClaw | compressor.py | 还原度 |
|------|---------|--------------|--------|
| Token 预算触发 | `shouldCompact(contextTokens > contextWindow - reserveTokens)` | `should_compact()` 完全一致 | ✅ 100% |
| 切割点算法 | `findCutPoint()` 从末尾倒扫累加 token，不切 toolResult | `find_cut_point()` 完全一致 | ✅ 100% |
| Split-turn 处理 | 切在 turn 中间时生成 `TURN_PREFIX_SUMMARIZATION_PROMPT` | `_generate_turn_prefix_summary()` 完全一致 | ✅ 100% |
| 迭代摘要更新 | 有 previousSummary 时用 `UPDATE_SUMMARIZATION_PROMPT` | `_generate_summary_llm()` 自动选择 initial / update | ✅ 100% |
| Token 估算 | `chars / 4` | `estimate_message_tokens()` 完全一致 | ✅ 100% |
| 消息序列化 | `[User]:` / `[Assistant]:` / `[Tool result]:` + 2000 字符截断 | `serialize_conversation()` 完全一致 | ✅ 100% |

#### 增强层（对应 OpenClaw pi-embedded safeguard）

| 特性 | OpenClaw | compressor.py | 还原度 |
|------|---------|--------------|--------|
| 结构化摘要指令 | `## Decisions / ## Open TODOs / ## Constraints/Rules / ## Pending user asks / ## Exact identifiers` | `STRUCTURED_INSTRUCTIONS` 完全一致 | ✅ 100% |
| 分块摘要 | `summarizeInStages` → 拆分 + 合并 | `_summarize_in_stages()` 完全一致 | ✅ 100% |
| 渐进降级 | `summarizeWithFallback`: full → partial → text | `_summarize_with_fallback()` 完全一致 | ✅ 100% |
| 重试机制 | `retryAsync()` 3 次指数退避 + jitter | `retry_call()` 完全一致 | ✅ 100% |
| 质量卫士 | `auditSummaryQuality()`: section + identifier + ask overlap | `audit_summary_quality()` 完全一致 | ✅ 100% |
| 标识符提取 | `extractOpaqueIdentifiers()`: hex ID / URL / 文件路径 | `extract_opaque_identifiers()` 完全一致 | ✅ 100% |
| 工具失败追踪 | `collectToolFailures()` → `## Tool Failures` | `collect_tool_failures()` + `format_tool_failures_section()` | ✅ 100% |
| 摘要截断 | `capCompactionSummary()` 16000 字符限制 | `cap_summary()` 完全一致 | ✅ 100% |
| Prompt 注入防护 | `sanitizeForPromptLiteral()` + `wrapUntrustedPromptDataBlock()` | `sanitize_for_prompt()` + `wrap_untrusted_data_block()` | ✅ 100% |
| 多语言支持 | "Write the summary body in the primary language" | 包含在 `STRUCTURED_INSTRUCTIONS` 中 | ✅ 100% |
| 自适应分块比 | `computeAdaptiveChunkRatio()` | `_adaptive_chunk_ratio()` | ✅ 100% |

#### 未还原的 OpenClaw 特有功能（BFCL 场景不需要）

| 特性 | 原因 |
|------|------|
| 文件操作追踪 (`<read-files>` / `<modified-files>`) | BFCL 是函数调用场景，不涉及文件操作 |
| 近期轮次文本保留 (`## Recent turns preserved verbatim`) | BFCL 的 recent turns 已原文保留在消息列表中 |
| 工作区规则注入 (`readWorkspaceContextForSummary`) | 不适用于 BFCL 评测 |
| Session 事件系统 (`session_before_compact` hook) | compressor.py 是独立模块，无需事件系统 |

### 三种压缩触发模式

#### 1. `turn` 模式（默认，适合基准测试）

```
compress_after_turn=2, keep_recent_turns=1
→ 在 Turn 2 开始前触发，摘要 Turn 0，保留 Turn 1
→ 在 Turn 3 开始前再触发，增量更新摘要，保留 Turn 2
```

⚠️ 每次压缩会传递 `previous_summary`，后续压缩使用 `UPDATE_SUMMARIZATION_PROMPT` 增量更新。

#### 2. `auto` 模式（token 阈值触发）

```
token_threshold=2000
→ 同时满足: turn_idx >= compress_after_turn AND tokens >= threshold
→ 摘要使用迭代更新
```

#### 3. `token_budget` 模式（OpenClaw 原生模式！🆕）

```bash
python run.py generate --mode compressed \
    --compress-mode token_budget \
    --model Qwen3-30B-A3B \
    --test-category multi_turn_base
```

工作流程与 OpenClaw 完全一致：

```
1. should_compact(): contextTokens > contextWindow - reserveTokens?
2. find_cut_point(): 从末尾倒扫, 累加 token 直到 >= keepRecentTokens
   - 切点只能在 user/assistant 上, 永远不切 tool 结果
   - 如果切在 turn 中间 → is_split_turn = True
3. 生成摘要:
   - 历史部分: _summarize_messages() (带 quality guard + retry + fallback)
   - Split-turn 前缀: _generate_turn_prefix_summary()
   - 合并: "{history}\n---\n**Turn Context (split turn):**\n{prefix}"
4. 工具失败追踪: collect_tool_failures() → ## Tool Failures section
5. 截断: cap_summary() → 16000 字符上限
6. 注入: 替换为 [summary user msg] + [assistant ack] + [kept messages]
```

### 迭代摘要更新机制（🆕）

当对话需要多次压缩时（如 5+ 轮的长对话），每次压缩会保留上一次的摘要：

```
第一次压缩 (Turn 2):
  输入: Turn 0 的对话
  Prompt: SUMMARIZATION_PROMPT (初始)
  输出: summary_v1

第二次压缩 (Turn 3):
  输入: Turn 1 的对话
  previous_summary: summary_v1
  Prompt: UPDATE_SUMMARIZATION_PROMPT + <previous-summary>summary_v1</previous-summary>
  输出: summary_v2 (增量合并)
```

规则：
- PRESERVE 所有已有信息
- ADD 新进展、决策和上下文
- UPDATE Progress: 将「In Progress」移到「Done」
- PRESERVE 精确的文件路径、函数名和错误消息

### 质量卫士机制（🆕）

启用 `quality_guard_enabled=True` 后，每次摘要生成后会自动审计：

1. **必需 Section 检查**: 验证 `## Decisions`, `## Open TODOs`, `## Constraints/Rules`, `## Pending user asks`, `## Exact identifiers` 五个 section 是否都存在
2. **标识符保留检查**: 提取对话中的 opaque identifiers（hex ID、URL、文件路径、端口号），验证摘要中是否包含
3. **用户请求覆盖检查**: 检查最后一个用户请求的关键词是否在摘要中反映

如果质量不通过，附加反馈（"Quality issues found: missing_section:## Exact identifiers, missing_identifiers:..."）后重试。

## 输出数据格式

### BFCL 结果文件

标准 BFCL JSONL 格式，额外包含 `prompt_snapshots` 字段：

```json
{
  "id": "multi_turn_base_42",
  "result": [["func_call_1(...)"], ["func_call_2(...)"]],
  "prompt_snapshots": [
    {"type": "query", "turn": 0, "step": 0, "prompt_tokens_est": 1200, "message_count": 3},
    {"type": "query", "turn": 0, "step": 1, "prompt_tokens_est": 1450, "message_count": 5},
    {"type": "compression", "turn": 2, "pre_tokens_est": 3200, "post_tokens_est": 1100, ...},
    {"type": "query", "turn": 2, "step": 0, "prompt_tokens_est": 1350, "message_count": 6}
  ]
}
```

### Prompt 日志文件

每个 test case 一个 JSONL 文件（`results/{mode}/prompt_logs/{test_id}.jsonl`）：

**Query 事件**：
```json
{
  "type": "query",
  "test_id": "multi_turn_base_42",
  "turn": 0,
  "step": 0,
  "formatted_prompt": "<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...",
  "message_count": 3,
  "prompt_char_len": 4800,
  "prompt_tokens_est": 1200
}
```

**Compression 事件**（仅 compressed 模式）：
```json
{
  "type": "compression",
  "test_id": "multi_turn_base_42",
  "turn": 2,
  "pre_formatted_prompt": "...(压缩前的完整 formatted prompt)...",
  "post_formatted_prompt": "...(压缩后的完整 formatted prompt)...",
  "pre_prompt_char_len": 12800,
  "post_prompt_char_len": 4400,
  "pre_prompt_tokens_est": 3200,
  "post_prompt_tokens_est": 1100,
  "compression_info": {
    "original_message_count": 15,
    "compressed_message_count": 7,
    "messages_summarized": 8,
    "turns_summarized": 1,
    "turns_kept": 1,
    "summary_char_length": 600,
    "summary_generation_time_s": 2.3
  }
}
```

## KV Cache 复用分析

compression 事件中的 `pre_formatted_prompt` 和 `post_formatted_prompt` 是进行 KV cache 复用分析的核心数据。

### 分析方法

压缩前后的 prompt 通常共享一段公共前缀（system prompt + tool definitions），这部分的 KV cache 可以直接复用：

```
pre:  [system+tools(3000 tokens)] [turn0(800)] [turn1(600)] [turn2_user]
post: [system+tools(3000 tokens)] [summary(200)] [ack(50)] [turn1(600)] [turn2_user]
      ⌊───── 公共前缀 ─────⌋      ⌊── 不同 ──⌋
```

`compare.py` 会自动计算：
- **公共前缀长度**（字符/token）
- **复用比率**（相对于 pre 和 post prompt）
- 汇总统计

### 集成到 Split Inference

拿到 prompt 对后，可以：

1. 将 `pre_formatted_prompt` 发送到 vLLM，获取 KV cache
2. 将 `post_formatted_prompt` 发送到 vLLM，但指示复用前 N 个 token 的 KV cache
3. 比较两种方式的输出 logits（KL 散度）
4. 比较解码结果（精确匹配率）

## 配置参考

### `config.py` 主要配置

```python
# 模型注册表
MODEL_REGISTRY = {
    "Qwen3-30B-A3B": {
        "model_path": "/root/share/models/Qwen3-30B-A3B",
        "tokenizer_path": "/root/share/models/Qwen3-30B-A3B",
    },
    # 添加更多模型...
}

# vLLM 端点
VLLM_API_BASE = "http://localhost:8005/v1"

# 基础压缩参数
COMPRESS_MODE = "turn"        # "turn" | "auto" | "token_budget"
COMPRESS_AFTER_TURN = 2       # 从第 2 轮开始 (turn/auto 模式)
KEEP_RECENT_TURNS = 1         # 保留最近 1 轮 (turn/auto 模式)
TOKEN_THRESHOLD = 2000        # auto 模式阈值
SUMMARY_MAX_TOKENS = 1024     # 摘要最大长度

# OpenClaw token_budget 模式参数
CONTEXT_WINDOW = 131072       # 模型上下文窗口 (tokens)
RESERVE_TOKENS = 16384        # 预留 tokens (触发条件)
KEEP_RECENT_TOKENS_BUDGET = 20000  # 保留近期多少 tokens

# 质量卫士
QUALITY_GUARD_ENABLED = True         # 启用摘要质量审计
QUALITY_GUARD_MAX_RETRIES = 1        # 质量不通过时最多重试几次
USE_STRUCTURED_INSTRUCTIONS = True   # 使用 OpenClaw 结构化指令
```

### 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `VLLM_API_BASE` | vLLM 服务地址 | `http://localhost:8005/v1` |
| `VLLM_API_KEY` | vLLM API Key | `EMPTY` |
| `PROXY_URL` | 代理地址（优先于 VLLM_API_BASE） | 空 |
| `REMOTE_OPENAI_BASE_URL` | BFCL 使用的 OpenAI 兼容端点 | 由脚本自动设置 |
| `REMOTE_OPENAI_TOKENIZER_PATH` | tokenizer 路径 | 由脚本自动设置 |

### 添加新模型

1. 在 `config.py` 的 `MODEL_REGISTRY` 中添加模型信息
2. 如果模型不是 Qwen 系列，需要在 `handler.py` 中创建对应的 handler 类（继承该模型的 BFCL handler）
3. 在 `model_patch.py` 中调整注册逻辑

## 与 OpenClaw 源码的对应关系

以下是 `compressor.py` 中每个关键函数与 OpenClaw 源码的对应：

| compressor.py | OpenClaw 源码位置 | 功能 |
|--------------|-------------------|------|
| `should_compact()` | `compaction.js:shouldCompact()` | Token 预算触发判断 |
| `find_cut_point()` | `compaction.js:findCutPoint()` | 切割点算法 |
| `find_valid_cut_points()` | `compaction.js:findValidCutPoints()` | 有效切点（排除 tool） |
| `find_turn_start()` | `compaction.js:findTurnStartIndex()` | 找 turn 起始 user 消息 |
| `estimate_message_tokens()` | `compaction.js:estimateTokens()` | chars/4 token 估算 |
| `serialize_conversation()` | `utils.js:serializeConversation()` | [User]: 格式序列化 |
| `truncate_for_summary()` | `utils.js:truncateForSummary()` | 2000 字符截断 |
| `SUMMARIZATION_PROMPT` | `compaction.js:SUMMARIZATION_PROMPT` | 初始摘要模板 |
| `UPDATE_SUMMARIZATION_PROMPT` | `compaction.js:UPDATE_SUMMARIZATION_PROMPT` | 增量更新模板 |
| `TURN_PREFIX_SUMMARIZATION_PROMPT` | `compaction.js:TURN_PREFIX_SUMMARIZATION_PROMPT` | Split-turn 前缀模板 |
| `STRUCTURED_INSTRUCTIONS` | `pi-embedded:buildCompactionStructureInstructions()` | 结构化 Section 指令 |
| `_summarize_with_fallback()` | `pi-embedded:summarizeWithFallback()` | 渐进降级 |
| `_summarize_in_stages()` | `pi-embedded:summarizeInStages()` | 分块摘要 |
| `_summarize_chunks()` | `pi-embedded:summarizeChunks()` | 逐块迭代 |
| `retry_call()` | `pi-embedded:retryAsync()` | 指数退避重试 |
| `audit_summary_quality()` | `pi-embedded:auditSummaryQuality()` | 质量卫士 |
| `extract_opaque_identifiers()` | `pi-embedded:extractOpaqueIdentifiers()` | 标识符提取 |
| `collect_tool_failures()` | `pi-embedded:collectToolFailures()` | 工具失败收集 |
| `cap_summary()` | `pi-embedded:capCompactionSummary()` | 摘要截断 |
| `sanitize_for_prompt()` | `pi-embedded:sanitizeForPromptLiteral()` | Prompt 注入防护 |
| `build_structured_fallback()` | `pi-embedded:buildStructuredFallbackSummary()` | 结构化兜底 |

OpenClaw 源码路径：
- 核心层: `/root/share/npm-global/lib/node_modules/openclaw/node_modules/@mariozechner/pi-coding-agent/dist/core/compaction/`
- 增强层: `/root/share/npm-global/lib/node_modules/openclaw/dist/pi-embedded-BYdcxQ5A.js`

---

## FAQ

### Q: 为什么压缩模式下某些 test case 的准确率会下降？

A: 摘要不可避免地会丢失一些细节信息。常见原因：
- 函数返回值被摘要概括而非保留精确值
- 多步操作的中间状态未在摘要中完整记录
- 文件路径、ID 等标识符在摘要中被截断

### Q: `compress_after_turn` 和 `keep_recent_turns` 该怎么设？

A: 对于 4 轮的 BFCL multi_turn_base：
- `compress_after_turn=2, keep_recent_turns=1`：在 turn 2 压缩 turn 0，保留 turn 1。最常用。
- `compress_after_turn=1, keep_recent_turns=1`：更激进，从 turn 1 就开始压缩。
- `compress_after_turn=2, keep_recent_turns=2`：更保守，保留 2 轮原文。

### Q: 摘要生成会增加多少延迟？

A: 每次压缩需要一次额外的 LLM 推理调用（约 1-5 秒，取决于上下文长度和模型速度）。这是离线评测开销，不影响实际部署测试。

### Q: 如何只收集 prompt 不做压缩？

A:
```bash
python run.py generate --mode baseline --model Qwen3-30B-A3B \
    --test-category multi_turn_base
```
baseline 模式只收集每步的完整 prompt，不做任何修改。

### Q: 如何扩展到其他 BFCL 类别（如 memory、web_search）？

A:
```bash
python run.py generate --mode both \
    --test-category multi_turn_base multi_turn_long_context memory_rec_sum
```

注意：memory 类别有专门的 prereq 阶段（预填充记忆），压缩对其影响值得关注。
