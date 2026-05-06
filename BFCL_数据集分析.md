# BFCL v4 数据集详细分析

## 概述

BFCL（Berkeley Function Call Leaderboard）v4 是一个**函数调用能力评估基准**，测试 LLM 在给定工具/函数定义后，能否正确生成函数调用（Function Calling）。涵盖从简单单函数调用到复杂多轮 Agent 交互的完整谱系。

**数据位置**: `/root/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/`

---

## 1. 完整类别体系

### 1.1 数据文件与条目数

| 文件名 | 条目数 | 类别分组 |
|--------|--------|----------|
| `BFCL_v4_simple_python.json` | 399 | Single-turn (Non-Live) |
| `BFCL_v4_simple_java.json` | 99 | Single-turn (Non-Live) |
| `BFCL_v4_simple_javascript.json` | 49 | Single-turn (Non-Live) |
| `BFCL_v4_multiple.json` | 199 | Single-turn (Non-Live) |
| `BFCL_v4_parallel.json` | 199 | Single-turn (Non-Live) |
| `BFCL_v4_parallel_multiple.json` | 199 | Single-turn (Non-Live) |
| `BFCL_v4_irrelevance.json` | 239 | Single-turn (Non-Live) |
| `BFCL_v4_live_simple.json` | 257 | Single-turn (Live) |
| `BFCL_v4_live_multiple.json` | 1,052 | Single-turn (Live) |
| `BFCL_v4_live_parallel.json` | 15 | Single-turn (Live) |
| `BFCL_v4_live_parallel_multiple.json` | 23 | Single-turn (Live) |
| `BFCL_v4_live_irrelevance.json` | 884 | Single-turn (Live) |
| `BFCL_v4_live_relevance.json` | 16 | Single-turn (Live) |
| `BFCL_v4_multi_turn_base.json` | 200 | Multi-turn |
| `BFCL_v4_multi_turn_miss_func.json` | 200 | Multi-turn |
| `BFCL_v4_multi_turn_miss_param.json` | 200 | Multi-turn |
| `BFCL_v4_multi_turn_long_context.json` | 200 | Multi-turn |
| `BFCL_v4_web_search.json` | 99 | Agentic |
| `BFCL_v4_memory.json` | 155 | Agentic |
| `BFCL_v4_format_sensitivity.json` | 9 | 非计分 |
| **总计** | **~4,493** | |

### 1.2 类别分组

```
BFCL v4
├── Single-turn
│   ├── Non-Live (合成数据)
│   │   ├── simple_python (399)     # 单函数调用 (Python)
│   │   ├── simple_java (99)        # 单函数调用 (Java)
│   │   ├── simple_javascript (49)  # 单函数调用 (JavaScript)
│   │   ├── multiple (199)          # 多函数串行调用
│   │   ├── parallel (199)          # 多函数并行调用
│   │   ├── parallel_multiple (199) # 并行 + 串行混合
│   │   └── irrelevance (239)       # 无关函数识别
│   │
│   └── Live (用户真实贡献)
│       ├── live_simple (257)
│       ├── live_multiple (1,052)
│       ├── live_parallel (15)
│       ├── live_parallel_multiple (23)
│       ├── live_irrelevance (884)
│       └── live_relevance (16)
│
├── Multi-turn (多轮)
│   ├── multi_turn_base (200)        # 基础多轮
│   ├── multi_turn_miss_func (200)   # 缺失函数后追加
│   ├── multi_turn_miss_param (200)  # 缺失参数场景
│   └── multi_turn_long_context (200)# 长上下文版
│
├── Agentic (代理)
│   ├── web_search (99 × 2 变体)    # Web 搜索推理
│   │   ├── web_search_base          # 带搜索摘要
│   │   └── web_search_no_snippet    # 不带搜索摘要
│   └── memory (155 × 3 后端)       # 记忆管理
│       ├── memory_kv                # 键值存储
│       ├── memory_vector            # 向量数据库
│       └── memory_rec_sum           # 递归摘要
│
└── format_sensitivity (9)           # 格式敏感性（非计分）
```

---

## 2. 各类别数据格式

### 2.1 Single-turn（simple / multiple / parallel）

```json
{
  "id": "simple_python_0",
  "question": [[{"role": "user", "content": "Find the area of a triangle..."}]],
  "function": [
    {
      "name": "calculate_triangle_area",
      "description": "Calculate the area of a triangle given base and height.",
      "parameters": {
        "type": "dict",
        "properties": {
          "base": {"type": "integer", "description": "The base of the triangle."},
          "height": {"type": "integer", "description": "The height of the triangle."},
          "unit": {"type": "string", "description": "Unit of measurement."}
        },
        "required": ["base", "height"]
      }
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | str | 样本唯一 ID |
| `question` | `list[list[dict]]` | 二维数组：外层=turns（single-turn 只有 1 个），内层=messages |
| `function` | `list[dict]` | 函数定义列表，每个含 `name`, `description`, `parameters` |

**Ground truth** 在 `possible_answer/` 目录的对应 JSONL 文件中。

#### Simple vs Multiple vs Parallel 的区别

| 子类别 | 期望输出 | 示例 |
|--------|----------|------|
| **simple** | 调用 **1 个**函数 | `calculate_area(base=5, height=10)` |
| **multiple** | **串行**调用多个函数 | `search(q="A") → filter(results, type="B")` |
| **parallel** | **并行**调用多个函数 | `get_weather("NYC")` 和 `get_weather("LA")` 同时 |
| **parallel_multiple** | 并行 + 串行混合 | 多组并行调用，各组内部串行 |

#### Irrelevance / Relevance

- **irrelevance**: 提供的函数与用户问题**无关**，模型应**不输出**任何函数调用
- **relevance**: 至少有一个函数与问题相关，模型应**输出**函数调用

### 2.2 Multi-turn（多轮）

```json
{
  "id": "multi_turn_base_0",
  "question": [
    [{"role": "user", "content": "Move 'final_report.pdf' to 'temp' directory..."}],
    [{"role": "user", "content": "Search for 'budget analysis' in the file..."}],
    [{"role": "user", "content": "Sort the file by line..."}],
    [{"role": "user", "content": "Compare with 'previous_report.pdf'..."}]
  ],
  "initial_config": {
    "GorillaFileSystem": {"root": {"workspace": {"type": "directory", "contents": {...}}}},
    "TwitterAPI": {"username": "test_user", "password": "test123"}
  },
  "involved_classes": ["TwitterAPI", "GorillaFileSystem"],
  "path": ["GorillaFileSystem.find", "GorillaFileSystem.mv", ...],
  "excluded_function": [...]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `question` | `list[list[dict]]` | 每个 turn 是一组 user messages |
| `initial_config` | dict | 各 API 类的初始状态（文件系统内容、已有消息等） |
| `involved_classes` | list[str] | 涉及的 API 类名 |
| `path` | list[str] | 期望调用的函数路径（参考信息） |
| `excluded_function` | list | 排除的函数（不提供给模型） |

**关键特点**：
- 数据文件中**没有** `function` 字段
- 工具定义在运行时由 `populate_test_cases_with_predefined_functions()` 根据 `involved_classes` 从预定义文档目录动态加载
- 每个 turn 内模型可能需要多步函数调用（step loop）

**Ground truth** 格式（在 `possible_answer/` 中）：
```json
{
  "id": "multi_turn_base_0",
  "ground_truth": [
    ["cd(folder='document')", "mkdir(dir_name='temp')", "mv(source='final_report.pdf', destination='temp')"],
    ["cd(folder='temp')", "grep(file_name='final_report.pdf', pattern='budget analysis')"],
    ["sort('final_report.pdf')"],
    ["cd('..')", "mv(source='previous_report.pdf', destination='temp')", "diff(file_name1='final_report.pdf', file_name2='previous_report.pdf')"]
  ]
}
```

每个 turn 一组函数调用字符串列表。

#### Multi-turn 子类别差异

| 子类别 | 特殊机制 | 说明 |
|--------|----------|------|
| **base** | 无 | 标准多轮 |
| **miss_func** | 缺失函数追加 | 某轮的 `question` 为空，推理时追加缺失函数并提示 "I have updated some more functions..." |
| **miss_param** | 缺失参数场景 | 函数参数不完整，测试模型在缺失信息下的行为 |
| **long_context** | 长上下文 | 同 base 结构但使用更大的 `initial_config` 导致上下文更长 |

### 2.3 Agentic — Web Search

```json
{
  "id": "web_search_0",
  "question": [[{"role": "user", "content": "Some countries are known for producing luxury goods..."}]],
  "involved_classes": ["WebSearchAPI"]
}
```

| 特点 | 说明 |
|------|------|
| 只有 **1 个 turn** | 但需要多步函数调用（multi-step） |
| 工具集 | `web_search`(搜索), `get_page_content`(获取页面) |
| Ground truth | **答案字符串列表**（如 `["Zhang Yiming"]`），不是函数调用 |
| `num_hops` | 指示需要几跳推理 |
| 双变体 | `web_search_base`（带搜索摘要）/ `web_search_no_snippet`（不带） |

### 2.4 Agentic — Memory

```json
{
  "id": "memory_0-customer-0",
  "question": [[{"role": "user", "content": "What is my first name?"}]],
  "involved_classes": ["MemoryAPI"],
  "scenario": "customer"
}
```

| 特点 | 说明 |
|------|------|
| 5 个场景 | `student`, `customer`, `finance`, `healthcare`, `notetaker` |
| 3 种后端 | `kv`（键值存储）, `vector`（向量数据库）, `rec_sum`（递归摘要） |
| Prereq 对话 | 先通过 prereq 条目写入记忆，再进行正式问答 |
| Ground truth | **答案字符串列表**（如 `["Michael"]`） |

---

## 3. 函数定义体系

### 3.1 Multi-turn / Agentic 使用的 API 类

工具定义文件位于 `bfcl_eval/data/multi_turn_func_doc/`：

| API 类名 | 文件名 | 函数数 | 业务场景 |
|----------|--------|--------|----------|
| GorillaFileSystem | `gorilla_file_system.json` | 18 | 文件系统操作 |
| MathAPI | `math_api.json` | 17 | 数学计算 |
| MessageAPI | `message_api.json` | 10 | 消息发送/接收 |
| TwitterAPI | `posting_api.json` | 14 | 社交媒体发布 |
| TicketAPI | `ticket_api.json` | 9 | 工单管理 |
| TradingBot | `trading_bot.json` | 20 | 交易操作 |
| TravelAPI | `travel_booking.json` | 18 | 旅行预订 |
| VehicleControlAPI | `vehicle_control.json` | 22 | 车辆控制 |
| WebSearchAPI | `web_search.json` | 2 | Web 搜索 |
| MemoryAPI_kv | `memory_kv.json` | 15 | 键值记忆 |
| MemoryAPI_vector | `memory_vector.json` | 12 | 向量记忆 |
| MemoryAPI_rec_sum | `memory_rec_sum.json` | 5 | 递归摘要记忆 |

### 3.2 函数定义格式

```json
{
  "name": "cat",
  "description": "This tool belongs to the Gorilla file system. Display the contents of a file...",
  "parameters": {
    "type": "dict",
    "properties": {
      "file_name": {
        "type": "string",
        "description": "The name of the file to display."
      }
    },
    "required": ["file_name"]
  },
  "response": {
    "type": "dict",
    "properties": {
      "file_content": {
        "type": "string",
        "description": "The content of the file."
      }
    }
  }
}
```

Multi-turn 函数定义比 Single-turn 多了 `response` 字段（描述返回值格式）。

### 3.3 后端实现

每个 API 类都有对应的 **可执行 Python 类**：

```
bfcl_eval/eval_checker/multi_turn_eval/func_source_code/
├── gorilla_file_system.py   # GorillaFileSystem 类
├── math_api.py              # MathAPI 类
├── message_api.py           # MessageAPI 类
├── posting_api.py           # TwitterAPI 类
├── ticket_api.py            # TicketAPI 类
├── trading_bot.py           # TradingBot 类
├── travel_booking.py        # TravelAPI 类
├── vehicle_control.py       # VehicleControlAPI 类
├── web_search.py            # WebSearchAPI 类
├── memory_kv.py             # MemoryAPI_kv 类
├── memory_vector.py         # MemoryAPI_vector 类
└── memory_rec_sum.py        # MemoryAPI_rec_sum 类
```

评估时实例化这些类，**真实执行**模型生成的函数调用，然后对比执行后的状态。

---

## 4. 多轮执行流程

### 4.1 FC（Function Calling）模式执行循环

```python
# 伪代码 (base_handler.py → inference_multi_turn_FC)

# 初始化实例
instances = execute_multi_turn_func_call([], initial_config, involved_classes)

# 动态填充函数定义
inference_data = compile_tools(test_entry)

for turn_idx, user_messages in enumerate(test_entry["question"]):
    # 处理 miss_func: 追加缺失函数
    if turn_idx in holdout_function:
        add_holdout_functions(inference_data)
        user_messages = ["I have updated some more functions..."]

    # 添加用户消息
    add_user_message(inference_data, user_messages)

    step_count = 0
    while True:  # ← Step loop (一个 turn 内的多步)
        # 1. 查询模型
        api_response = query_FC(inference_data)
        
        # 2. 解析函数调用
        model_responses = parse_response(api_response)
        decoded_calls = decode_to_executable(model_responses)
        
        # 3. 无函数调用 → 当前 turn 结束
        if empty(decoded_calls):
            break
        
        # 4. 执行函数调用
        execution_results = execute_multi_turn_func_call(
            decoded_calls, initial_config, involved_classes
        )
        
        # 5. 将执行结果加入聊天历史
        add_execution_results(inference_data, execution_results)
        
        step_count += 1
        if step_count > MAXIMUM_STEP_LIMIT:  # = 20
            force_quit = True  # 整个 entry 标记失败
            break
```

### 4.2 Turn 结束条件

1. 模型输出**无法解码**为函数调用（decode 异常 → break）
2. 解码结果**为空**（模型给出文本回复而非函数调用 → break）
3. 超过 **20 步**限制（force_quit → 整个 entry 失败）

### 4.3 Force Quit 机制

- `MAXIMUM_STEP_LIMIT = 20`
- 超过 20 步后 `force_quit = True`，**跳过剩余所有 turns**
- 评估时如果 `len(model_results) != len(ground_truth)`，返回 `multi_turn:force_terminated` 错误
- **整个 entry 判为失败**（accuracy = 0）

---

## 5. 评估体系

### 5.1 评估路由

```python
# eval_runner.py → evaluate_task()
if is_relevance_or_irrelevance(category):
    → relevance_file_runner()      # 判断模型是否（不）输出函数调用
elif is_multi_turn(category):
    → multi_turn_runner()           # 执行状态比较
elif is_agentic(category):
    → agentic_runner()              # 答案字符串匹配
else:
    → ast_file_runner()             # AST 结构匹配
```

### 5.2 Single-turn AST 评估

**入口**: `ast_checker.py`

**流程**：
1. `handler.decode_ast()` 解析模型输出为结构化函数调用
2. 根据类别分派检查器：
   - `simple` → `simple_function_checker()`
   - `multiple` → `multiple_function_checker()`（要求顺序）
   - `parallel` → `parallel_function_checker_no_order()`（不要求顺序）

**`simple_function_checker` 检查项**：
1. **函数名匹配**（支持 `.` → `_` 转换）
2. **必需参数存在**
3. **参数类型正确**（支持 Python/Java/JavaScript 类型映射）
4. **参数值匹配**（字符串标准化后忽略大小写和标点）

**得分**: 0 或 1（全匹配=1，任一不匹配=0）

### 5.3 Multi-turn 评估

**入口**: `multi_turn_checker.py`

**流程**：
1. **解码**: 将模型每步输出 decode 为可执行函数调用
2. **逐 turn 执行**:
   - 执行模型函数调用 → 得到 `model_instances`（模型执行后的实例状态）
   - 执行 ground truth 函数调用 → 得到 `ground_truth_instances`（标准执行后的状态）
3. **两种检查**:

| 检查类型 | 方法 | 说明 |
|----------|------|------|
| **State Check** | 比较所有实例属性 | 模型执行后 vs ground truth 执行后的**所有公开属性**是否一致 |
| **Response Check** | 返回值子序列匹配 | 模型函数调用的返回值是否**包含** ground truth 的所有返回值（无序） |

4. **Irrelevance Check**: 对于 `miss_func`/`miss_param` 中 ground truth 为空的 turn，检查模型是否**未输出**任何有效函数调用

**核心特点**: 这是**基于执行结果的状态比较**，不是函数调用字符串的字面比较。模型可以用不同的函数调用序列达到相同的状态，仍然判为正确。

### 5.4 Agentic 评估

**入口**: `agentic_checker.py`

**流程**：
1. 解码模型输出，区分**函数调用**和**文本消息**
2. 找到**最后一条非函数调用消息**（模型的最终回答）
3. 标准化处理（去标点、空格、小写化）
4. 判断 `possible_answer` 中任一答案是否作为**完整单词**出现在回答中

```python
# 匹配逻辑
re.search(rf"\b{re.escape(possible_answer)}\b", response)
```

**本质**: Agentic 是 **single-turn multi-step** — 只有 1 个 turn，但需要多步函数调用来获取信息，最终给出文本答案。

### 5.5 Irrelevance / Relevance 评估

- **Irrelevance**: 模型不应输出任何函数调用
  - 判定正确: decode 失败 或 解码为空
- **Relevance**: 模型应输出函数调用
  - 判定正确: decode 成功且非空

---

## 6. 总分计算

### 6.1 各子类别评分

每个类别: $\text{Accuracy} = \frac{\text{correct\_count}}{\text{total\_count}}$

### 6.2 分组聚合

| 分组 | 聚合方式 | 包含类别 |
|------|----------|----------|
| **Non-Live Overall** | Unweighted (等权平均) | simple, multiple, parallel, parallel_multiple |
| **Live Overall** | Weighted (按样本数加权) | live_simple, live_multiple, live_parallel, live_parallel_multiple |
| **Multi-turn Overall** | Unweighted (等权平均) | base, miss_func, miss_param, long_context |
| **Agentic Overall** | Unweighted (等权平均) | web_search_summary, memory_summary |

其中:
- `simple` = unweighted_avg(simple_python, simple_java, simple_javascript)
- `web_search_summary` = unweighted_avg(web_search_base, web_search_no_snippet)
- `memory_summary` = unweighted_avg(memory_kv, memory_vector, memory_rec_sum)

### 6.3 总分公式

$$\text{Total Score} = \sum_{g} w_g \times \text{Overall}_g$$

| 分组 $g$ | 权重 $w_g$ | 说明 |
|----------|-----------|------|
| Non-Live | 10% | 合成数据单轮 |
| Live | 10% | 真实用户单轮 |
| Irrelevance | 10% | 无关函数识别 |
| **Multi-turn** | **30%** | 多轮交互 |
| **Agentic** | **40%** | 代理任务 |

> **Multi-turn + Agentic 占 70%**，反映 BFCL v4 对复杂交互能力的重视。

---

## 7. 与压缩测试的关联

### 压缩实验使用的数据类别

在 `bfcl_compression_bench` 中，压缩测试主要针对 **Multi-turn Long Context**（200 条），原因：

| 特点 | 说明 |
|------|------|
| 多轮交互 | 4 个 turn，每个 turn 可能多步函数调用 |
| 长上下文 | `initial_config` 较大，模拟环境状态导致上下文自然较长 |
| 工具结果累积 | 每步执行结果追加到聊天历史，上下文持续增长 |
| 真实执行 | 函数调用在可执行后端上执行，返回真实结果 |
| 状态敏感 | 评估基于执行后状态比较，压缩不能丢失关键上下文 |

### 上下文增长模式

```
Turn 0: [system] + [tools] + [user_msg_0]
        ↓ model generates function call(s)
        ↓ execute → tool_result appended
        ↓ (possibly multiple steps)
Turn 1: ... + [user_msg_1] + [tool_calls + tool_results] × N
Turn 2: ... + [user_msg_2] + [tool_calls + tool_results] × N
Turn 3: ... + [user_msg_3] + [tool_calls + tool_results] × N
                    ↑
         上下文在每步都在增长，工具结果可能很长
```

### 与 AgentBench / τ-bench 的对比

| 特性 | BFCL v4 | AgentBench | τ-bench |
|------|---------|------------|---------|
| **评估粒度** | per-turn 状态比较 | per-task 最终结果 | per-task 多维乘积 |
| **评估方式** | 执行后状态/返回值对比 | 字符串/哈希/脚本匹配 | DB 哈希 + 断言 + LLM 判断 |
| **函数调用** | 核心（每步都是 FC） | 部分（SQL/bash/SPARQL） | 是（丰富的领域工具集） |
| **多轮深度** | 4 turns × ~5 steps | 8-25 turns | ~10-25 turns |
| **上下文增长驱动** | 工具执行结果累积 | 对话历史 + 环境反馈 | 对话 + 工具结果 + 策略文本 |
| **max_tokens 限制** | FC 模式不设限 / Prompting min(4096, leftover) | 1024 | 1024-2048 |
| **用户模拟** | 无（预定义 user messages） | 部分（LTP Host LLM） | LLM 驱动用户模拟器 |
| **总分权重** | Multi-turn 30% + Agentic 40% | 各任务独立 | pass^k per domain |
