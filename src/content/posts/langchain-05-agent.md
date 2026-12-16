---
title: "LangChain 从入门到掌握（05）：Agent——从模型调用到 Agent 执行"
pubDatetime: 2026-08-31T10:40:00+08:00
description: "LangChain 系列第 5 篇：从模型调用到 Agent 执行，理解 create_agent 的执行循环、消息历史，以及它和 LangGraph 的关系。"
tags: [LangChain]
---
## 一、为什么需要 Agent？

前面几篇文章，我们已经学习了 LangChain 的几个核心能力：

- Model：调用大语言模型。
- Messages：组织对话消息。
- Prompt：构造模型输入。
- Tools：为模型提供外部能力。
- Structured Output：约束模型输出结构。

这些能力可以组合起来完成很多任务，但还存在一个问题：

**如果一个任务需要根据中间结果动态决定下一步操作，应该由谁来控制执行流程？**

例如，我们有两个简单的工具：

- `add`：计算两个数字的和。
- `multiply`：计算两个数字的乘积。

现在提出一个问题：

```text
先计算 12 + 8，再将结果乘以 3。
```

如果使用普通模型调用，程序需要自己安排执行顺序：

```python
result1 = add(12, 8)
result2 = multiply(result1, 3)
```

这种方式没有问题，但执行流程是开发者提前写好的。

如果任务变得复杂，程序可能需要：

1. 先让模型理解用户意图。
2. 根据任务选择合适的工具。
3. 执行工具。
4. 将工具结果交给模型。
5. 根据结果决定是否继续调用其他工具。
6. 最后生成回答。

这时候，固定的调用流程就不够灵活了。

我们需要一种能够根据模型判断动态执行工具的机制。

这就是 Agent。

## 二、什么是 Agent？

Agent（智能体）可以理解为：

**以大语言模型为决策核心，通过工具与外部环境交互，并根据执行结果持续调整行动，直到任务完成的一种执行系统。**

在 LangChain 1.x 中，官方对 Agent 的核心描述是：

模型在一个循环中持续调用工具，直到任务完成。

可以抽象成：

```mermaid
flowchart TD
    A[接收用户输入] --> B[调用模型]
    B --> C{模型是否请求工具调用}
    C -->|是| D[执行对应工具]
    D --> E[将工具结果加入消息]
    E --> B
    C -->|否| F[返回最终回答]
```

这个循环是 Agent 最核心的运行机制。

普通模型调用通常是：

```text
输入 → 模型 → 输出
```

Agent 则是：

```text
输入
  ↓
模型判断
  ↓
是否需要工具？
  ├── 是 → 执行工具 → 返回结果 → 再次调用模型
  │                         ↑
  └── 否 → 返回最终答案
```

需要注意：

Agent 并不是一个新的大语言模型，也不是单独的一种模型能力。

它是在模型调用能力的基础上，增加了工具管理、执行循环和状态管理等机制。

## 三、Agent 的核心组成

LangChain 1.x 中，一个 Agent 可以从几个核心部分理解。

### 3.1 Model：决策核心

Model 负责理解用户输入，并根据当前上下文决定下一步行为。

它可能做出两种选择：

- 直接生成最终回答。
- 返回一个或多个工具调用请求。

例如：

```text
用户：计算 (12 + 8) × 3

模型判断：
需要先调用 add 工具。
```

模型返回的并不是已经执行完成的计算结果，而是一个工具调用请求。

### 3.2 Tools：外部能力

Tool 是 Agent 可以使用的外部能力。

例如：

- 数学计算。
- 文件读取。
- 数据查询。
- HTTP 请求。
- 数据库操作。

工具本质上是由应用程序提供的可执行函数。

模型负责决定是否调用工具，但真正执行工具的是 Agent Runtime 所管理的执行过程。

### 3.3 Agent Loop：执行循环

Agent Loop 是连接模型和工具的核心机制。

它负责：

1. 将当前消息和上下文交给模型。
2. 获取模型返回结果。
3. 判断是否存在工具调用。
4. 执行工具。
5. 将工具结果加入消息历史。
6. 再次调用模型。
7. 判断是否结束。

### 3.4 State：执行状态

Agent 执行过程中需要保存当前状态。

最重要的内容是消息历史：

```python
{
    "messages": [
        ...
    ]
}
```

消息历史不仅包含用户输入和模型回答，也包含工具调用请求和工具执行结果。

后续我们会专门学习 Agent State、短期记忆和 Checkpointer。

### 3.5 Harness：Agent 运行环境

LangChain 官方文档还使用了 Harness 这个概念。

可以把它理解为围绕 Agent 执行循环的一组配置和运行机制。

它通常包括：

- System Prompt：指导模型如何工作。
- Tools：模型能够使用哪些工具。
- Middleware：在执行过程中的扩展和控制逻辑。

可以理解为：

```text
Agent
├── Model
└── Harness
    ├── System Prompt
    ├── Tools
    └── Middleware
```

因此，Agent 不只是 Model + Tools，还需要一个负责组织和控制执行过程的运行环境。

## 四、LangChain 1.x 的 create_agent

在 LangChain 1.x 中，创建 Agent 的主要入口是：

```python
from langchain.agents import create_agent
```

最简单的创建方式：

```python
agent = create_agent(
    model="openai:gpt-4.1",
    tools=[]
)
```

其中：

| 参数 | 作用 |
|---|---|
| model | 指定 Agent 使用的模型 |
| tools | 指定 Agent 可以使用的工具 |
| system_prompt | 设置 Agent 的系统提示词 |
| middleware | 扩展 Agent 执行过程 |
| response_format | 指定 Agent 的结构化输出格式 |
| state_schema | 扩展 Agent State |

这里的模型名称仅为示例，实际使用时需要根据模型提供商和当前可用模型进行配置。

### 4.1 使用 ChatOpenAI 初始化模型

也可以直接传入已经初始化的模型实例：

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent


model = ChatOpenAI(
    model="gpt-4.1",
    temperature=0
)

agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个严谨的助手，请准确回答问题。"
)
```

这种方式可以更灵活地配置：

- API Key
- Base URL
- Temperature
- 超时时间
- 重试次数

### 4.2 调用 Agent

Agent 创建完成后，可以通过 `invoke` 执行：

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "你好，请介绍一下自己。"
        }
    ]
})
```

获取最终消息：

```python
messages = result["messages"]

final_message = messages[-1]

print(final_message.content)
```

这里有一个重要区别：

普通模型调用的结果通常是一个 AIMessage。

而 Agent 调用返回的是执行完成后的状态，其中包含消息历史等状态数据。

## 五、Agent 是如何执行工具调用的？

这是本篇最重要的内容。

前面我们已经知道，Tool 本质上是一个可执行函数。

现在将 Tool 与 Agent 结合起来，观察完整的执行过程。

### 5.1 定义工具

先定义两个简单的计算工具：

```python
from langchain.tools import tool


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b
```

这里与上一篇 Tool 的内容一致。

每个工具都包含：

- 工具名称。
- 工具描述。
- 参数定义。
- 实际执行逻辑。

### 5.2 创建 Agent

将工具交给 Agent：

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI


model = ChatOpenAI(
    model="gpt-4.1",
    temperature=0
)

agent = create_agent(
    model=model,
    tools=[add, multiply],
    system_prompt=(
        "你是一个数学助手。"
        "遇到计算任务时，优先使用提供的计算工具。"
    )
)
```

此时，Agent 已经拥有两个可以使用的工具。

### 5.3 发起任务

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "先计算 12 + 8，再将结果乘以 3。"
        }
    ]
})
```

模型需要根据用户输入决定如何使用工具。

它可能先生成：

```python
AIMessage(
    content="",
    tool_calls=[
        {
            "name": "add",
            "args": {
                "a": 12,
                "b": 8
            },
            "id": "call_001"
        }
    ]
)
```

这表示模型请求调用 `add` 工具。

注意：

这里的 `tool_calls` 只是模型提出的调用请求，并不代表工具已经执行。

### 5.4 Agent Runtime 执行工具

Agent Runtime 获取工具调用请求后，会根据工具名称找到对应的工具实现。

然后执行：

```python
add.invoke({
    "a": 12,
    "b": 8
})
```

得到：

```python
20
```

执行结果会被包装成 ToolMessage。

例如：

```python
ToolMessage(
    content="20",
    tool_call_id="call_001"
)
```

其中 `tool_call_id` 用于关联模型之前发出的工具调用请求。

### 5.5 将工具结果交给模型

工具执行完成后，Agent 会将工具结果追加到消息历史中，再次调用模型。

此时模型可以看到：

```text
HumanMessage:
先计算 12 + 8，再将结果乘以 3。

AIMessage:
调用 add(a=12, b=8)。

ToolMessage:
20
```

模型根据工具结果继续判断：

还需要调用 `multiply` 工具。

于是再次生成工具调用请求：

```python
{
    "name": "multiply",
    "args": {
        "a": 20,
        "b": 3
    },
    "id": "call_002"
}
```

Agent Runtime 执行：

```python
multiply.invoke({
    "a": 20,
    "b": 3
})
```

得到：

```python
60
```

随后再次将结果交给模型。

### 5.6 模型返回最终回答

模型发现任务已经完成，不再请求调用工具，而是直接生成自然语言回答：

```text
先计算 12 + 8，结果是 20。

再计算 20 × 3，最终结果是 60。
```

Agent 检测到模型没有继续请求工具调用，于是结束本轮执行。

完整流程：

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant M as Model
    participant T as Tool Runtime

    U->>A: 计算 (12 + 8) × 3
    A->>M: 用户消息 + 当前状态
    M-->>A: tool_call: add(12, 8)
    A->>T: 执行 add
    T-->>A: 20
    A->>M: 消息历史 + ToolMessage(20)
    M-->>A: tool_call: multiply(20, 3)
    A->>T: 执行 multiply
    T-->>A: 60
    A->>M: 消息历史 + ToolMessage(60)
    M-->>A: 最终回答
    A-->>U: 结果是 60
```

从这个过程可以看出：

**Agent 的核心不是一次工具调用，而是模型决策、工具执行、结果反馈之间不断循环的过程。**

## 六、Agent 的完整消息历史

前面我们看到，Agent 在执行过程中会不断追加消息。

我们可以直接查看最终状态：

```python
for message in result["messages"]:
    print("消息类型：", type(message).__name__)
    print("消息内容：", message.content)
    print("工具调用：", getattr(message, "tool_calls", None))
    print("-" * 30)
```

一个典型的消息序列如下：

```text
HumanMessage
    用户提出计算任务

AIMessage
    请求调用 add

ToolMessage
    add 返回 20

AIMessage
    请求调用 multiply

ToolMessage
    multiply 返回 60

AIMessage
    返回最终答案
```

需要理解四种核心消息：

| 消息类型 | 作用 |
|---|---|
| HumanMessage | 保存用户输入 |
| AIMessage | 保存模型输出和工具调用请求 |
| ToolMessage | 保存工具执行结果 |
| SystemMessage | 保存系统级指令 |

这也是为什么 Agent 需要维护消息历史。

模型每次决策时，都需要知道之前发生了什么。

## 七、Agent 与普通模型调用有什么区别？

这是一个很容易混淆的问题。

假设我们直接调用模型：

```python
response = model.invoke(
    "计算 12 + 8"
)
```

模型可能直接回答：

```text
20
```

也可能生成工具调用请求，但如果没有应用程序执行工具，工具调用就不会真正发生。

再看 Agent：

```python
agent = create_agent(
    model=model,
    tools=[add, multiply]
)
```

Agent 不仅能够让模型知道有哪些工具，还会管理工具调用请求的执行过程。

对比：

| 维度 | 普通 Model | Agent |
|---|---|---|
| 模型调用 | 支持 | 支持 |
| 工具定义 | 可以绑定工具 | 可以注册工具 |
| 工具选择 | 模型可以提出调用请求 | 模型可以提出调用请求 |
| 工具执行 | 需要应用程序自行处理 | Agent Runtime 管理 |
| 执行循环 | 需要自行实现 | 内置执行循环 |
| 消息状态 | 通常由调用方维护 | 由 Agent State 管理 |
| 扩展机制 | Runnable 等 | Middleware 等 |

这里需要特别区分两个概念：

**bind_tools 与 create_agent 并不等价。**

例如：

```python
model_with_tools = model.bind_tools(
    [add, multiply]
)
```

它只是将工具定义绑定到模型，使模型具备生成工具调用请求的能力。

而：

```python
agent = create_agent(
    model=model,
    tools=[add, multiply]
)
```

则进一步构建了 Agent 执行环境，负责管理模型调用、工具执行和循环控制。

可以记住：

- `bind_tools`：让模型知道可以调用哪些工具。
- `create_agent`：构建一个能够执行工具调用循环的 Agent。

## 八、Agent 是不是一定要调用工具？

不是。

Agent 并不意味着每次请求都必须调用工具。

例如：

```text
用户：什么是 Python？
```

如果模型能够直接回答，就可以不调用任何工具。

执行过程：

```mermaid
flowchart TD
    A[用户输入] --> B[调用模型]
    B --> C{是否需要工具}
    C -->|不需要| D[生成最终回答]
    C -->|需要| E[执行工具]
    E --> F[返回工具结果]
    F --> B
```

因此，Agent 可以根据任务动态选择：

- 直接回答。
- 调用一个工具。
- 连续调用多个工具。
- 根据工具结果调整后续动作。

这也是 Agent 与固定工作流的一个重要区别。

不过，Agent 并不是完全不受约束的自主系统。它仍然受到模型能力、工具权限、Prompt、Middleware 和运行时配置的限制。

## 九、Agent 执行中的几个关键问题

理解基本执行流程后，还需要关注一些工程问题。

### 9.1 工具调用次数与循环控制

如果模型持续请求工具调用，Agent 就可能持续执行。

因此，实际应用中必须考虑执行边界：

- 限制最大执行步数。
- 设置模型调用超时。
- 设置工具执行超时。
- 对异常工具调用进行处理。
- 对高成本工具增加调用限制。

LangChain Agent 基于 LangGraph 执行，可以通过运行配置中的 `recursion_limit` 设置递归执行上限。

例如：

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "计算 12 + 8。"
            }
        ]
    },
    config={
        "recursion_limit": 10
    }
)
```

这里的 `recursion_limit` 是执行图的递归限制，不应简单理解为精确的模型调用次数或工具调用次数。

### 9.2 工具执行异常

工具可能因为各种原因执行失败：

- 参数不合法。
- 网络请求失败。
- 外部服务不可用。
- 数据不存在。
- 权限不足。

工具执行异常需要被合理处理。

例如：

```python
@tool
def divide(a: float, b: float) -> float:
    """计算两个数字相除的结果。"""
    if b == 0:
        raise ValueError("除数不能为 0")

    return a / b
```

这里除数为 0 时会抛出异常。

实际工程中，需要根据工具类型设计错误处理策略：

- 可恢复错误：允许重试。
- 参数错误：反馈错误信息。
- 权限错误：拒绝执行。
- 不可恢复错误：终止当前任务并返回错误。

不能简单地把所有异常都交给模型处理。

### 9.3 工具权限控制

模型能够看到某个工具，不意味着它就应该拥有无限制的执行权限。

例如：

- 查询操作与修改操作应该区分。
- 敏感操作需要权限校验。
- 高风险操作需要人工确认。
- 工具参数需要服务端再次校验。

尤其需要注意：

**不能把模型生成的参数直接视为可信输入。**

模型只负责提出调用请求，真正执行前仍然需要由应用程序进行权限验证和参数校验。

### 9.4 工具调用不一定是串行的

如果模型在一次响应中提出多个相互独立的工具调用，Agent Runtime 可以根据执行机制并行处理它们。

例如：

```text
调用 A：计算 10 + 20
调用 B：计算 30 + 40
```

这两个调用没有依赖关系，可以并行执行。

但如果是：

```text
调用 A：计算 10 + 20
调用 B：将 A 的结果乘以 3
```

那么 B 依赖 A 的结果，必须等待 A 完成。

所以工具执行是否可以并行，取决于任务之间是否存在数据依赖，以及具体运行时的调度方式。

## 十、create_agent 与 LangGraph 是什么关系？

这是理解 LangChain 1.x 架构时非常重要的一点。

LangChain 1.x 的 `create_agent` 并不是从零开始实现一套独立的 Agent 执行引擎。

它构建在 LangGraph 的运行机制之上。

可以简单理解为：

```text
LangChain
    │
    ├── Model
    ├── Messages
    ├── Tools
    ├── Prompt
    ├── Middleware
    │
    └── create_agent
            │
            ▼
        LangGraph
            │
            ├── State
            ├── Node
            ├── Edge
            ├── Execution
            └── Checkpointer
```

LangChain 提供更高层的 Agent 开发接口。

LangGraph 则提供底层的状态图执行能力。

`create_agent` 将模型调用、工具执行和状态流转组织成一个可执行的 Agent 图。

从概念上看，可以把 Agent 的执行过程理解为两个主要节点：

```mermaid
flowchart TD
    A([Start]) --> B[Model Node]
    B --> C{是否存在工具调用}
    C -->|是| D[Tools Node]
    D --> B
    C -->|否| E([End])
```

这里的 Model Node 负责调用模型，Tools Node 负责执行工具。

当工具执行完成后，再回到 Model Node。

当模型不再请求工具调用时，执行结束。

这就是 LangChain Agent 的核心执行图。

后续学习 LangGraph 时，我们会进一步理解 State、Node、Edge 和 Checkpointer，而不只是使用 `create_agent` 这个高级接口。

## 十一、本篇总结

本篇主要学习了 LangChain Agent 的核心运行机制。

需要掌握的知识点：

1. Agent：以模型为决策核心，通过工具完成任务的执行系统。
2. `create_agent`：LangChain 1.x 创建 Agent 的主要入口。
3. Model：负责理解输入并决定下一步动作。
4. Tools：为 Agent 提供外部能力。
5. Agent Loop：连接模型调用、工具执行和结果反馈的循环。
6. Agent State：保存当前执行状态和消息历史。
7. ToolMessage：保存工具执行结果，并通过 `tool_call_id` 关联工具调用。
8. Harness：围绕 Agent 执行循环的 Prompt、Tools 和 Middleware 等运行配置。
9. LangGraph：为 LangChain Agent 提供底层状态图执行机制。

最后记住一个核心流程：

```text
用户输入
   ↓
Agent 调用模型
   ↓
模型判断下一步动作
   ↓
是否需要工具？
   ├── 是 → 执行工具 → 更新状态 → 再次调用模型
   │
   └── 否 → 返回最终结果
```

理解了这个循环，就真正理解了 LangChain Agent 的基本工作原理。

## 参考资料

- [LangChain 官方文档：Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain 官方文档：Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain 官方文档：Models](https://docs.langchain.com/oss/python/langchain/models)
- [LangGraph 官方文档](https://docs.langchain.com/oss/python/langgraph/overview)

---

**下一篇：LangChain Agent 状态管理与上下文管理**

下一篇将重点讲解 Agent State、消息历史、短期记忆、Thread、Checkpointer，以及 Agent 如何在多轮调用中保留和恢复执行状态。