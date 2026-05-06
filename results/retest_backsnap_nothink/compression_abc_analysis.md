# 压缩 Prompt — ABC 段 Token 分析

> **数据来源**: `results/retest_backsnap_nothink/` (后向 snap + thinking 关闭)
> 
> **Baseline**: `results/baseline_backup_139/BFCL_v4_multi_turn_long_context_result_FINAL_200.json`
> 
> **模型**: Qwen3-30B-A3B  |  **Tokenizer**: 同模型真实 tokenizer
> 
> **压缩配置**: mode=token_budget, CONTEXT_WINDOW=6000, RESERVE_TOKENS=1000, KEEP_RECENT_TOKENS=2000

## 1. 结构说明

```text
压缩前 prompt:  ┌─────────────┬──────────────────────┬──────────────────┐
                │ A (System)  │ B1 (完整历史)         │ C1 (最近保留段)   │
                └─────────────┴──────────────────────┴──────────────────┘

压缩后 prompt:  ┌─────────────┬──────────┬──────────────────┐
                │ A (System)  │ B2 (摘要) │ C1' (最近保留段)  │
                └─────────────┴──────────┴──────────────────┘
```

| 段 | 内容 | 变化 |
|:--:|------|------|
| **A** | System 消息：工具 (tools) 定义 + 系统指令 | **不变** — 压缩前后完全相同 |
| **B1** | `messages[1 .. cut_index-1]`：被压缩的历史对话 | 压缩前的原始历史 |
| **B2** | `[Previous conversation summary]` + assistant ack | 替换 B1 的压缩摘要（2 条消息） |
| **C1** | `messages[cut_index .. end]` + generation prompt | **基本不变** — 最近若干轮保留原文 |

> **cut_index** 由 `find_cut_point()` 从末尾向前累积 token 至 `KEEP_RECENT_TOKENS`(2000) 后，snap 到最近的合法切点。
> 
> C1 和 C1' 的微小差异（通常 < 30 tokens）来自 Qwen 模板在 split-turn 场景下的 token 化差异。

## 2. 总览表（真实 Tokenizer 计数）

| ID | Turn | 压缩# | Msgs | Cut | A | B1 | C1 | → B2 | C1' | Total前 | Total后 | 节省 | 压缩率 | B压缩率 |
|---:|-----:|------:|-----:|----:|-----:|-----:|-----:|-----:|-----:|--------:|--------:|-----:|-------:|-------:|
| 8 | 3 | 1† | 14 | 11 | 6,191 | 2,483 | 3,796 | 994 | 3,782 | 12,470 | 10,967 | +1,503 | 87.9% | 40% |
| 62 | 2 | 1† | 8 | 1 | 6,280 | 0 | 6,058 | 352 | 5,991 | 12,338 | 12,623 | -285 | 102.3% | — |
| 62 | 3 | 2†‡ | 13 | 2 | 6,280 | 325 | 6,143 | 394 | 6,116 | 12,748 | 12,790 | -42 | 100.3% | 121% |
| 65 | 1 | 1† | 10 | 1 | 7,411 | 0 | 6,467 | 352 | 6,331 | 13,878 | 14,094 | -216 | 101.6% | — |
| 67 | 1 | 1† | 4 | 3 | 6,280 | 53 | 6,598 | 200 | 2,699 | 12,931 | 9,179 | +3,752 | 71.0% | 377% |
| 89 | 2 | 1† | 11 | 4 | 4,707 | 117 | 6,029 | 103 | 6,029 | 10,853 | 10,839 | +14 | 99.9% | 88% |
| 89 | 3 | 2†‡ | 13 | 2 | 4,707 | 76 | 6,195 | 401 | 6,168 | 10,978 | 11,276 | -298 | 102.7% | 528% |
| 95 | 3 | 1† | 12 | 11 | 6,280 | 264 | 6,516 | 308 | 2,617 | 13,060 | 9,205 | +3,855 | 70.5% | 117% |
| 103 | 4 | 1† | 16 | 13 | 4,977 | 8,241 | 2,486 | 906 | 2,471 | 15,704 | 8,354 | +7,350 | 53.2% | 11% |
| 110 | 3 | 1† | 12 | 9 | 5,130 | 8,247 | 2,435 | 748 | 2,396 | 15,812 | 8,274 | +7,538 | 52.3% | 9% |
| 121 | 3 | 1† | 12 | 9 | 3,404 | 8,269 | 2,433 | 460 | 2,404 | 14,106 | 6,268 | +7,838 | 44.4% | 6% |
| 131 | 5 | 1† | 18 | 15 | 4,977 | 9,021 | 2,853 | 1,084 | 2,830 | 16,851 | 8,891 | +7,960 | 52.8% | 12% |

> † = split-turn（cut 在一个 turn 中间）  ‡ = 存在前次摘要（迭代压缩）
> 
> **压缩率** = Total后 / Total前（<100% 有效，越小越好）
> 
> **B压缩率** = B2 / B1（摘要大小 vs 原始历史大小，越小压缩越狠）

## 3. Token 占比可视化

```text
                 A (System)         B1/B2 (历史/摘要)        C1 (保留)
ID   压缩前 ├──────────────────┼──────────────────┼──────────────────┤
    8T3  前 |██████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░| 12,470
       后 |██████████████████████████████████▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░| 10,967 (+1,503)
   62T2  前 |███████████████████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 12,338
       后 |██████████████████████████████▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 12,623 (-285)
   62T3  前 |██████████████████████████████▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 12,748
       后 |█████████████████████████████▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 12,790 (-42)
   65T1  前 |████████████████████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 13,878
       后 |████████████████████████████████▓░░░░░░░░░░░░░░░░░░░░░░░░░░░| 14,094 (-216)
   67T1  前 |█████████████████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 12,931
       后 |█████████████████████████████████████████▓░░░░░░░░░░░░░░░░░░| 9,179 (+3,752)
   89T2  前 |██████████████████████████▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 10,853
       后 |██████████████████████████▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 10,839 (+14)
   89T3  前 |██████████████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 10,978
       后 |█████████████████████████▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 11,276 (-298)
   95T3  前 |█████████████████████████████▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░| 13,060
       后 |█████████████████████████████████████████▓▓░░░░░░░░░░░░░░░░░| 9,205 (+3,855)
  103T4  前 |███████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░| 15,704
       后 |████████████████████████████████████▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░| 8,354 (+7,350)
  110T3  前 |███████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░| 15,812
       后 |█████████████████████████████████████▓▓▓▓▓░░░░░░░░░░░░░░░░░░| 8,274 (+7,538)
  121T3  前 |██████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░| 14,106
       后 |█████████████████████████████████▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░| 6,268 (+7,838)
  131T5  前 |██████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░| 16,851
       后 |██████████████████████████████████▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░| 8,891 (+7,960)

  █=A(System)  ▓=B(历史/摘要)  ░=C(保留段)
```

## 4. 各样本详情

### ID 8

#### 压缩在 turn 3

- 原始消息: 14 → 压缩后: 5
- 被摘要: 8 msgs | turn_prefix: 3 msgs | 保留: 3 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **11** / 14 (从第 11 条消息开始保留)
- 摘要耗时: 41.3s | 摘要长度: 4499 字符 / 944 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 6,191 | 6,191 | 不变 |
| **B** (历史→摘要) | 2,483 | 994 | -1,489 (B2/B1=40%) |
| **C** (保留段) | 3,796 | 3,782 | -14 |
| **Total** | **12,470** | **10,967** | **+1,503** (87.9%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
<think>
Okay, let's tackle this. The user provided a conversation where they asked to extract lines with 'Anomaly' from 'experiment_log.txt'. The assistant used the grep tool and found two lines. Now, I need to create a structured summary as per the instructions.

First, the Goal: The user's main task was to extract lines with 'Anomaly' from the log file. That's straightforward.

Constraints & Pre
... (truncated)
```
</details>

---

### ID 62

#### 第 1 次压缩 (turn 2)

- 原始消息: 8 → 压缩后: 9
- 被摘要: 0 msgs | turn_prefix: 1 msgs | 保留: 7 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **1** / 8 (从第 1 条消息开始保留)
- 摘要耗时: 26.5s | 摘要长度: 1415 字符 / 301 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 6,280 | 6,280 | 不变 |
| **B** (历史→摘要) | 0 | 352 | +352 (无历史，新增摘要 overhead) |
| **C** (保留段) | 6,058 | 5,991 | -67 |
| **Total** | **12,338** | **12,623** | **-285** (102.3%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
No prior history.

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

<think>
Okay, let's tackle this. The user is in Rivermist planning a trip to Stonebrook. They want an estimate of the distance and to have that info sent to their cousin Bob via text. The message should be in the form
... (truncated)
```
</details>

#### 第 2 次压缩 (turn 3)

- 原始消息: 13 → 压缩后: 13
- 被摘要: 0 msgs | turn_prefix: 2 msgs | 保留: 11 msgs
- Split Turn: **是** | 迭代摘要: 是
- Cut Index: **2** / 13 (从第 2 条消息开始保留)
- 摘要耗时: 14.7s | 摘要长度: 1581 字符 / 343 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 6,280 | 6,280 | 不变 |
| **B** (历史→摘要) | 325 | 394 | +69 (B2/B1=121%) |
| **C** (保留段) | 6,143 | 6,116 | -27 |
| **Total** | **12,748** | **12,790** | **-42** (100.3%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
## Decisions
No prior history.

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

<think>
Okay, let's tackle this. The user is in Rivermist planning a trip to Stonebrook. They want an estimate of the distance and to have that info sent to their cousin Bob via text. The message should b
... (truncated)
```
</details>

---

### ID 65

#### 压缩在 turn 1

- 原始消息: 10 → 压缩后: 11
- 被摘要: 0 msgs | turn_prefix: 1 msgs | 保留: 9 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **1** / 10 (从第 1 条消息开始保留)
- 摘要耗时: 14.8s | 摘要长度: 1450 字符 / 301 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 7,411 | 7,411 | 不变 |
| **B** (历史→摘要) | 0 | 352 | +352 (无历史，新增摘要 overhead) |
| **C** (保留段) | 6,467 | 6,331 | -136 |
| **Total** | **13,878** | **14,094** | **-216** (101.6%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
No prior history.

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

<think>
Okay, let's tackle this. The user started a conversation about a road trip and needed help with several car-related tasks. The main request was to fill the car with 15 liters of gasoline, converting that to ga
... (truncated)
```
</details>

---

### ID 67

#### 压缩在 turn 1

- 原始消息: 4 → 压缩后: 3
- 被摘要: 0 msgs | turn_prefix: 3 msgs | 保留: 1 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **3** / 4 (从第 3 条消息开始保留)
- 摘要耗时: 14.8s | 摘要长度: 603 字符 / 149 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 6,280 | 6,280 | 不变 |
| **B** (历史→摘要) | 53 | 200 | +147 (B2/B1=377%) |
| **C** (保留段) | 6,598 | 2,699 | -3,899 |
| **Total** | **12,931** | **9,179** | **+3,752** (71.0%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
No prior history.

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

## Original Request  
The user asked to estimate the distance between San Francisco and Silverpine

## Tool Failures
- estimate_distance(cityA='San Francisco',cityB='Silverpine'): {"error": "distance not found in data
... (truncated)
```
</details>

---

### ID 89

#### 第 1 次压缩 (turn 2)

- 原始消息: 11 → 压缩后: 9
- 被摘要: 0 msgs | turn_prefix: 4 msgs | 保留: 7 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **4** / 11 (从第 4 条消息开始保留)
- 摘要耗时: 14.7s | 摘要长度: 219 字符 / 52 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 4,707 | 4,707 | 不变 |
| **B** (历史→摘要) | 117 | 103 | -14 (B2/B1=88%) |
| **C** (保留段) | 6,029 | 6,029 | +0 |
| **Total** | **10,853** | **10,839** | **+14** (99.9%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
No prior history.

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

## Original Request  
User asked for
```
</details>

#### 第 2 次压缩 (turn 3)

- 原始消息: 13 → 压缩后: 13
- 被摘要: 0 msgs | turn_prefix: 2 msgs | 保留: 11 msgs
- Split Turn: **是** | 迭代摘要: 是
- Cut Index: **2** / 13 (从第 2 条消息开始保留)
- 摘要耗时: 14.7s | 摘要长度: 1663 字符 / 350 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 4,707 | 4,707 | 不变 |
| **B** (历史→摘要) | 76 | 401 | +325 (B2/B1=528%) |
| **C** (保留段) | 6,195 | 6,168 | -27 |
| **Total** | **10,978** | **11,276** | **-298** (102.7%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
## Decisions
No prior history.

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

## Original Request  
User asked for

## Open TODOs
None.

## Constraints/Rules
None.

## Pending user asks
None.

## Exact identifiers
None captured.

---

**Turn Context (split turn):**

<think>
Okay, l
... (truncated)
```
</details>

---

### ID 95

#### 压缩在 turn 3

- 原始消息: 12 → 压缩后: 3
- 被摘要: 8 msgs | turn_prefix: 3 msgs | 保留: 1 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **11** / 12 (从第 11 条消息开始保留)
- 摘要耗时: 39.8s | 摘要长度: 1085 字符 / 258 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 6,280 | 6,280 | 不变 |
| **B** (历史→摘要) | 264 | 308 | +44 (B2/B1=117%) |
| **C** (保留段) | 6,516 | 2,617 | -3,899 |
| **Total** | **13,060** | **9,205** | **+3,855** (70.5%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
- **Press brake pedal**: Required to start engine as per system constraint.

## Open TODOs
- User needs to press brake pedal and retry starting engine.

## Constraints/Rules
- Engine start requires brake pedal to be pressed (error: "Brake pedal needs to be pressed when starting the engine").

## Pending user asks
- Start engine with ignition in START mode.

## Exact identifiers
- Tool
... (truncated)
```
</details>

---

### ID 103

#### 压缩在 turn 4

- 原始消息: 16 → 压缩后: 5
- 被摘要: 12 msgs | turn_prefix: 1 msgs | 保留: 3 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **13** / 16 (从第 13 条消息开始保留)
- 摘要耗时: 106.3s | 摘要长度: 4151 字符 / 856 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 4,977 | 4,977 | 不变 |
| **B** (历史→摘要) | 8,241 | 906 | -7,335 (B2/B1=11%) |
| **C** (保留段) | 2,486 | 2,471 | -15 |
| **Total** | **15,704** | **8,354** | **+7,350** (53.2%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
<think>
Okay, let's tackle this. The user wants a structured summary of the conversation provided. The conversation starts with the user asking to add 'Omega Industries' to their watchlist. The assistant uses the get_symbol_by_name tool, which returns 'OMEG', and then adds it to the watchlist. Then the user requests the current watchlist, and the assistant calls get_watchlist(), resulting in a lon
... (truncated)
```
</details>

---

### ID 110

#### 压缩在 turn 3

- 原始消息: 12 → 压缩后: 5
- 被摘要: 8 msgs | turn_prefix: 1 msgs | 保留: 3 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **9** / 12 (从第 9 条消息开始保留)
- 摘要耗时: 78.0s | 摘要长度: 2836 字符 / 698 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 5,130 | 5,130 | 不变 |
| **B** (历史→摘要) | 8,247 | 748 | -7,499 (B2/B1=9%) |
| **C** (保留段) | 2,435 | 2,396 | -39 |
| **Total** | **15,812** | **8,274** | **+7,538** (52.3%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
- **[Provide watchlist]**: Assistant retrieved and displayed the current stock watchlist using `get_watchlist` function (preserved existing decision)

## Open TODOs
- [ ] Verify if user needs analysis of the watchlist contents
- [ ] Prepare for potential follow-up queries about specific stocks

## Constraints/Rules
- [ ] No explicit constraints mentioned in conversation
- [ ] Must mai
... (truncated)
```
</details>

---

### ID 121

#### 压缩在 turn 3

- 原始消息: 12 → 压缩后: 5
- 被摘要: 8 msgs | turn_prefix: 1 msgs | 保留: 3 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **9** / 12 (从第 9 条消息开始保留)
- 摘要耗时: 73.9s | 摘要长度: 1823 字符 / 410 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 3,404 | 3,404 | 不变 |
| **B** (历史→摘要) | 8,269 | 460 | -7,809 (B2/B1=6%) |
| **C** (保留段) | 2,433 | 2,404 | -29 |
| **Total** | **14,106** | **6,268** | **+7,838** (44.4%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
## Decisions
- **Use get_available_stocks tool with sector=Technology**: To retrieve stock symbols in the Technology sector as requested by the user.
- **Provide explicit stock symbol list**: Directly shared the Technology sector stock symbols as per the user's request.

## Open TODOs
- Verify if the user needs additional analysis or filtering of the provided stock list.
- Address potential duplic
... (truncated)
```
</details>

---

### ID 131

#### 压缩在 turn 5

- 原始消息: 18 → 压缩后: 5
- 被摘要: 14 msgs | turn_prefix: 1 msgs | 保留: 3 msgs
- Split Turn: **是** | 迭代摘要: 否
- Cut Index: **15** / 18 (从第 15 条消息开始保留)
- 摘要耗时: 107.0s | 摘要长度: 4726 字符 / 1034 tokens

| 段 | 压缩前 | 压缩后 | Δ |
|:---|------:|------:|:---|
| **A** (System/Tools) | 4,977 | 4,977 | 不变 |
| **B** (历史→摘要) | 9,021 | 1,084 | -7,937 (B2/B1=12%) |
| **C** (保留段) | 2,853 | 2,830 | -23 |
| **Total** | **16,851** | **8,891** | **+7,960** (52.8%) |

<details>
<summary>B2 摘要内容预览（去除 think 标签）</summary>

```text
<think>
Okay, let's tackle this. The user wants me to update the previous summary with the new conversation messages. First, I need to understand what's in the new conversation. The assistant provided a detailed analysis of MSFT, including company overview, stock details, trading potential, technical analysis, and investment considerations. 

Looking at the previous summary, the goals were to anal
... (truncated)
```
</details>

---

## 5. 分析与发现

### 5.1 压缩效果分类

| 类别 | 样本 | 特征 |
|------|------|------|
| **高效压缩** (<60%) | 103T4, 110T3, 121T3, 131T5 | 平均压缩率 50.7%, 平均节省 7,672 tok |
| **中等压缩** (60-90%) | 8T3, 67T1, 95T3 | 平均压缩率 76.5% |
| **微弱压缩** (90-100%) | 89T2 | 几乎无效 |
| **负面膨胀** (>100%) | 62T2, 62T3, 65T1, 89T3 | 压缩反而增大了 prompt |

### 5.2 Token 分布特征

| 段 | 平均 tokens | 平均占比 | 说明 |
|:---|---:|---:|---|
| A (System) | 5,552 | 41% | 工具定义，**不可压缩** |
| B1 (历史) | 3,091 | 23% | **可压缩区域** |
| C1 (保留) | 4,834 | 36% | 最近对话，**不可压缩** |
| Total | 13,477 | 100% | — |

### 5.3 关键发现

1. **A 段 (System) 占比巨大**：平均 5552 tokens (41%)，包含工具定义，完全不可压缩。这严重限制了压缩的净收益。

2. **B1 为 0 或极小的边界案例** (ID 62T2, 65T1)：cut_index=1 意味着几乎没有历史可压缩，此时压缩 overhead (B2 摘要 ~350 tok) 反而导致 prompt **膨胀** 1-2%。

3. **高效压缩集中在 B1 较大时** (ID 103, 110, 121, 131)：B1 有 8000-9000 tokens 的历史，被压缩到 460-1084 tokens (B2)，B 段压缩率 **6-12%**，整体压缩率 **44-53%**。

4. **C1 的大幅变化** (ID 67T1, 95T3)：C1 从 ~6500 降到 ~2700，节省 ~3800 tok。这是因为 split-turn 将 turn_prefix 消息（原属 C1）也纳入了摘要范围。

5. **迭代压缩效果有限** (ID 62T3, 89T3)：第 2 次压缩时 `had_previous_summary=True`，上一次摘要被再次压缩，但 B1 已经很小（76-325 tok），导致总体无改善。

## 附录: 原始数据

```json
[
  {
    "test_id": 8,
    "turn": 3,
    "comp_num": 1,
    "cut_index": 11,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 14,
    "compressed_msg_count": 5,
    "msgs_summarized": 8,
    "turn_prefix_msgs": 3,
    "msgs_kept": 3,
    "A_tokens": 6191,
    "B1_tokens": 2483,
    "C1_tokens": 3796,
    "B2_tokens": 994,
    "C1p_tokens": 3782,
    "total_pre": 12470,
    "total_post": 10967,
    "saved": 1503,
    "ratio": 0.8795,
    "B_ratio": 0.4003,
    "verify_pre": 12470,
    "verify_post": 10967,
    "summary_time_s": 41.256,
    "summary_char_len": 4499,
    "summary_tok": 944
  },
  {
    "test_id": 62,
    "turn": 2,
    "comp_num": 1,
    "cut_index": 1,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 8,
    "compressed_msg_count": 9,
    "msgs_summarized": 0,
    "turn_prefix_msgs": 1,
    "msgs_kept": 7,
    "A_tokens": 6280,
    "B1_tokens": 0,
    "C1_tokens": 6058,
    "B2_tokens": 352,
    "C1p_tokens": 5991,
    "total_pre": 12338,
    "total_post": 12623,
    "saved": -285,
    "ratio": 1.0231,
    "B_ratio": null,
    "verify_pre": 12338,
    "verify_post": 12623,
    "summary_time_s": 26.484,
    "summary_char_len": 1415,
    "summary_tok": 301
  },
  {
    "test_id": 62,
    "turn": 3,
    "comp_num": 2,
    "cut_index": 2,
    "is_split_turn": true,
    "had_previous_summary": true,
    "original_msg_count": 13,
    "compressed_msg_count": 13,
    "msgs_summarized": 0,
    "turn_prefix_msgs": 2,
    "msgs_kept": 11,
    "A_tokens": 6280,
    "B1_tokens": 325,
    "C1_tokens": 6143,
    "B2_tokens": 394,
    "C1p_tokens": 6116,
    "total_pre": 12748,
    "total_post": 12790,
    "saved": -42,
    "ratio": 1.0033,
    "B_ratio": 1.2123,
    "verify_pre": 12748,
    "verify_post": 12790,
    "summary_time_s": 14.702,
    "summary_char_len": 1581,
    "summary_tok": 343
  },
  {
    "test_id": 65,
    "turn": 1,
    "comp_num": 1,
    "cut_index": 1,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 10,
    "compressed_msg_count": 11,
    "msgs_summarized": 0,
    "turn_prefix_msgs": 1,
    "msgs_kept": 9,
    "A_tokens": 7411,
    "B1_tokens": 0,
    "C1_tokens": 6467,
    "B2_tokens": 352,
    "C1p_tokens": 6331,
    "total_pre": 13878,
    "total_post": 14094,
    "saved": -216,
    "ratio": 1.0156,
    "B_ratio": null,
    "verify_pre": 13878,
    "verify_post": 14094,
    "summary_time_s": 14.807,
    "summary_char_len": 1450,
    "summary_tok": 301
  },
  {
    "test_id": 67,
    "turn": 1,
    "comp_num": 1,
    "cut_index": 3,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 4,
    "compressed_msg_count": 3,
    "msgs_summarized": 0,
    "turn_prefix_msgs": 3,
    "msgs_kept": 1,
    "A_tokens": 6280,
    "B1_tokens": 53,
    "C1_tokens": 6598,
    "B2_tokens": 200,
    "C1p_tokens": 2699,
    "total_pre": 12931,
    "total_post": 9179,
    "saved": 3752,
    "ratio": 0.7098,
    "B_ratio": 3.7736,
    "verify_pre": 12931,
    "verify_post": 9179,
    "summary_time_s": 14.834,
    "summary_char_len": 603,
    "summary_tok": 149
  },
  {
    "test_id": 89,
    "turn": 2,
    "comp_num": 1,
    "cut_index": 4,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 11,
    "compressed_msg_count": 9,
    "msgs_summarized": 0,
    "turn_prefix_msgs": 4,
    "msgs_kept": 7,
    "A_tokens": 4707,
    "B1_tokens": 117,
    "C1_tokens": 6029,
    "B2_tokens": 103,
    "C1p_tokens": 6029,
    "total_pre": 10853,
    "total_post": 10839,
    "saved": 14,
    "ratio": 0.9987,
    "B_ratio": 0.8803,
    "verify_pre": 10853,
    "verify_post": 10839,
    "summary_time_s": 14.658,
    "summary_char_len": 219,
    "summary_tok": 52
  },
  {
    "test_id": 89,
    "turn": 3,
    "comp_num": 2,
    "cut_index": 2,
    "is_split_turn": true,
    "had_previous_summary": true,
    "original_msg_count": 13,
    "compressed_msg_count": 13,
    "msgs_summarized": 0,
    "turn_prefix_msgs": 2,
    "msgs_kept": 11,
    "A_tokens": 4707,
    "B1_tokens": 76,
    "C1_tokens": 6195,
    "B2_tokens": 401,
    "C1p_tokens": 6168,
    "total_pre": 10978,
    "total_post": 11276,
    "saved": -298,
    "ratio": 1.0271,
    "B_ratio": 5.2763,
    "verify_pre": 10978,
    "verify_post": 11276,
    "summary_time_s": 14.685,
    "summary_char_len": 1663,
    "summary_tok": 350
  },
  {
    "test_id": 95,
    "turn": 3,
    "comp_num": 1,
    "cut_index": 11,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 12,
    "compressed_msg_count": 3,
    "msgs_summarized": 8,
    "turn_prefix_msgs": 3,
    "msgs_kept": 1,
    "A_tokens": 6280,
    "B1_tokens": 264,
    "C1_tokens": 6516,
    "B2_tokens": 308,
    "C1p_tokens": 2617,
    "total_pre": 13060,
    "total_post": 9205,
    "saved": 3855,
    "ratio": 0.7048,
    "B_ratio": 1.1667,
    "verify_pre": 13060,
    "verify_post": 9205,
    "summary_time_s": 39.756,
    "summary_char_len": 1085,
    "summary_tok": 258
  },
  {
    "test_id": 103,
    "turn": 4,
    "comp_num": 1,
    "cut_index": 13,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 16,
    "compressed_msg_count": 5,
    "msgs_summarized": 12,
    "turn_prefix_msgs": 1,
    "msgs_kept": 3,
    "A_tokens": 4977,
    "B1_tokens": 8241,
    "C1_tokens": 2486,
    "B2_tokens": 906,
    "C1p_tokens": 2471,
    "total_pre": 15704,
    "total_post": 8354,
    "saved": 7350,
    "ratio": 0.532,
    "B_ratio": 0.1099,
    "verify_pre": 15704,
    "verify_post": 8354,
    "summary_time_s": 106.284,
    "summary_char_len": 4151,
    "summary_tok": 856
  },
  {
    "test_id": 110,
    "turn": 3,
    "comp_num": 1,
    "cut_index": 9,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 12,
    "compressed_msg_count": 5,
    "msgs_summarized": 8,
    "turn_prefix_msgs": 1,
    "msgs_kept": 3,
    "A_tokens": 5130,
    "B1_tokens": 8247,
    "C1_tokens": 2435,
    "B2_tokens": 748,
    "C1p_tokens": 2396,
    "total_pre": 15812,
    "total_post": 8274,
    "saved": 7538,
    "ratio": 0.5233,
    "B_ratio": 0.0907,
    "verify_pre": 15812,
    "verify_post": 8274,
    "summary_time_s": 77.965,
    "summary_char_len": 2836,
    "summary_tok": 698
  },
  {
    "test_id": 121,
    "turn": 3,
    "comp_num": 1,
    "cut_index": 9,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 12,
    "compressed_msg_count": 5,
    "msgs_summarized": 8,
    "turn_prefix_msgs": 1,
    "msgs_kept": 3,
    "A_tokens": 3404,
    "B1_tokens": 8269,
    "C1_tokens": 2433,
    "B2_tokens": 460,
    "C1p_tokens": 2404,
    "total_pre": 14106,
    "total_post": 6268,
    "saved": 7838,
    "ratio": 0.4443,
    "B_ratio": 0.0556,
    "verify_pre": 14106,
    "verify_post": 6268,
    "summary_time_s": 73.929,
    "summary_char_len": 1823,
    "summary_tok": 410
  },
  {
    "test_id": 131,
    "turn": 5,
    "comp_num": 1,
    "cut_index": 15,
    "is_split_turn": true,
    "had_previous_summary": false,
    "original_msg_count": 18,
    "compressed_msg_count": 5,
    "msgs_summarized": 14,
    "turn_prefix_msgs": 1,
    "msgs_kept": 3,
    "A_tokens": 4977,
    "B1_tokens": 9021,
    "C1_tokens": 2853,
    "B2_tokens": 1084,
    "C1p_tokens": 2830,
    "total_pre": 16851,
    "total_post": 8891,
    "saved": 7960,
    "ratio": 0.5276,
    "B_ratio": 0.1202,
    "verify_pre": 16851,
    "verify_post": 8891,
    "summary_time_s": 106.969,
    "summary_char_len": 4726,
    "summary_tok": 1034
  }
]
```