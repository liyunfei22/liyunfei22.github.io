---
title: "LangChain Tools：工具定义、注册与调用机制"
pubDatetime: 2026-12-16T10:20:00+08:00
description: "LangChain 系列第 3 篇：Tool 的定义与参数 Schema，模型如何选择和调用工具，并手动实现完整的工具调用流程。"
tags: [LangChain]
---
> 系列：LangChain 从入门到掌握
>
> 第一阶段：认识 LangChain
>
> 技术版本：LangChain 1.x
>
> 编程语言：Python

## 一、前言

在上一篇文章中，我们介绍了 LangChain 的三个基础概念：Models、Messages 和 Prompts。

通过这些能力，我们已经可以完成基本的大模型交互：

```python
response = model.invoke(
    "解释一下 Python 的装饰器"
)
```

但模型本身有一个明显的限制：它主要依赖训练过程中获得的知识以及当前输入的上下文生成内容，并不能天然访问外部系统或执行任意程序。

例如：

- 读取某个文件。
- 执行一段 Python 代码。
- 查询数据库。
- 调用 HTTP API。
- 执行特定的计算逻辑。

如果希望模型具备这些能力，就需要将外部功能封装成模型可以使用的工具。

这就是 Tools 要解决的问题。

LangChain 提供了标准化的 Tool 抽象，使开发者可以将普通 Python 函数封装成工具，并将工具提供给模型使用。

本文将重点介绍 Tool 的定义、参数 Schema、工具绑定、工具调用流程，以及工具执行与模型决策之间的关系。

## 二、什么是 Tool？

### 2.1 Tool 的定义

Tool 是对外部功能的一种封装。

从程序设计的角度来看，一个 Tool 通常包含：

- 名称：工具的唯一标识。
- 描述：告诉模型工具的用途。
- 参数：定义工具需要哪些输入。
- 执行逻辑：真正完成任务的代码。
- 返回值：执行完成后返回的数据。

例如，定义一个加法工具：

```python
def add(a: int, b: int) -> int:
    return a + b
```

这是一个普通 Python 函数。

经过 LangChain 的 Tool 封装后，它就可以作为工具提供给模型。

### 2.2 Tool 的整体结构

```mermaid
flowchart TB
    A[Tool] --> B[Name]
    A --> C[Description]
    A --> D[Args Schema]
    A --> E[Execution Function]
    A --> F[Return Value]
```

其中最重要的是 Name、Description 和 Args Schema。

因为模型主要依赖这些信息理解工具的用途以及如何构造调用参数。

需要注意：模型通常不会直接执行工具函数。模型生成的是结构化的工具调用请求，真正执行函数的是应用侧的工具运行机制。

## 三、定义 Tool

LangChain 提供了 `@tool` 装饰器，可以将普通 Python 函数转换为 Tool。

### 3.1 使用 @tool 定义工具

```python
from langchain.tools import tool

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

这里完成了一个简单的工具定义。

我们可以查看工具的基本信息：

```python
print(add.name)
print(add.description)
print(add.args)
```

输出结果大致如下：

```text
add
计算两个整数的和
{
    'a': {'type': 'integer'},
    'b': {'type': 'integer'}
}
```

其中：

- `name`：工具名称。
- `description`：工具描述。
- `args`：工具参数 Schema。

### 3.2 函数名称

默认情况下，工具名称来自 Python 函数名称。

也可以显式指定：

```python
@tool("calculate_sum")
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

此时工具名称为 `calculate_sum`。

工具名称应当具有明确的语义，方便模型理解和选择。

### 3.3 工具描述

工具描述是模型理解工具的重要依据。

例如：

```python
@tool
def calculate(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

与下面的描述相比：

```python
@tool
def calculate(a: int, b: int) -> int:
    """执行加法运算，接收两个整数，返回两个整数相加后的结果"""
    return a + b
```

第二种描述更加清晰。

因为模型需要根据工具描述判断当前工具是否适合解决用户的问题。

因此，工具描述不仅仅是代码注释，也是模型工具选择的重要信息。

## 四、Tool 参数 Schema

### 4.1 什么是参数 Schema？

参数 Schema 用于定义工具接受什么样的输入。

例如：

```python
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

根据 Python 类型注解，LangChain 可以生成对应的参数结构。

概念上可以表示为：

```json
{
  "type": "object",
  "properties": {
    "a": {
      "type": "integer"
    },
    "b": {
      "type": "integer"
    }
  },
  "required": ["a", "b"]
}
```

模型会根据这个 Schema 构造工具调用参数。

### 4.2 使用 Pydantic 定义参数

对于参数比较复杂的工具，可以使用 Pydantic 定义输入结构。

```python
from pydantic import BaseModel, Field
from langchain.tools import tool

class CalculateInput(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")

@tool(args_schema=CalculateInput)
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

这样可以更明确地定义参数类型和描述。

### 4.3 参数校验

Pydantic 可以提供结构化的数据校验。

例如：

```python
class UserInput(BaseModel):
    name: str = Field(min_length=1)
    age: int = Field(ge=0, le=150)
```

可以定义：

- 字段类型。
- 必填要求。
- 字符串长度。
- 数值范围。
- 自定义校验规则。

需要注意，参数 Schema 描述的是工具输入约束，具体的安全校验、权限判断和业务规则仍然应该由工具执行层负责。

## 五、Tool 的调用方式

工具定义完成后，可以通过不同方式执行。

### 5.1 直接调用 Tool

Tool 本身可以通过 invoke 执行。

```python
result = add.invoke({
    "a": 10,
    "b": 20
})

print(result)
```

返回：

```text
30
```

这里没有调用大语言模型。

而是由程序直接传入参数，执行工具函数。

这是理解 Tool 的第一个关键点：

**Tool 既可以被程序直接调用，也可以交给模型决定是否调用。**

### 5.2 使用模型绑定工具

LangChain 提供了 `bind_tools` 方法，可以将工具定义绑定到模型。

```python
model_with_tools = model.bind_tools([
    add
])
```

绑定工具后，模型在生成响应时就可以根据工具定义提出调用请求。

例如：

```python
response = model_with_tools.invoke(
    "计算 10 加 20"
)

print(response.tool_calls)
```

模型可能返回：

```python
[
    {
        "name": "add",
        "args": {
            "a": 10,
            "b": 20
        },
        "id": "call_123",
        "type": "tool_call"
    }
]
```

这里需要注意：

`bind_tools` 并不是执行工具。

它主要是将工具的名称、描述和参数 Schema 提供给模型，使模型能够生成符合工具定义的调用请求。

工具是否真正执行，还需要应用侧处理。

## 六、模型如何选择工具？

这是理解 Tool Calling 的核心。

### 6.1 工具选择过程

假设我们定义了两个工具：

```python
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积"""
    return a * b
```

将两个工具绑定到模型：

```python
model_with_tools = model.bind_tools([
    add,
    multiply
])
```

然后发送请求：

```python
response = model_with_tools.invoke(
    "计算 10 和 20 的乘积"
)
```

模型会根据：

- 用户输入。
- 工具名称。
- 工具描述。
- 工具参数 Schema。

判断是否需要调用工具，以及应该调用哪个工具。

这里的工具选择通常由模型完成，而不是 LangChain 根据关键词进行硬编码匹配。

### 6.2 工具调用并不等于工具执行

这是一个非常容易混淆的地方。

调用：

```python
response = model_with_tools.invoke(
    "计算 10 和 20 的乘积"
)
```

如果模型返回了工具调用请求，那么此时只代表模型提出了调用意图。

并不意味着 `multiply` 函数已经执行。

整个过程可以表示为：

```mermaid
sequenceDiagram
    participant A as Application
    participant M as Model
    participant T as Tool

    A->>M: 用户输入 + 工具定义
    M-->>A: AIMessage(tool_calls)
    Note over A: 解析工具调用请求
    A->>T: 执行工具
    T-->>A: 返回执行结果
```

应用侧负责接收模型生成的工具调用请求，并根据工具名称找到对应的工具执行。

## 七、手动实现完整工具调用流程

理解工具调用机制，最好的方式是自己实现一次完整流程。

### 7.1 定义工具

```python
from langchain.tools import tool

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

### 7.2 绑定工具

```python
model_with_tools = model.bind_tools([
    add
])
```

### 7.3 获取模型工具调用请求

```python
from langchain.messages import HumanMessage

response = model_with_tools.invoke([
    HumanMessage(content="计算 10 加 20")
])

print(response.tool_calls)
```

### 7.4 执行工具

```python
tool_map = {
    add.name: add
}

for tool_call in response.tool_calls:
    selected_tool = tool_map[tool_call["name"]]

    result = selected_tool.invoke(
        tool_call["args"]
    )

    print(result)
```

此时工具才真正执行。

### 7.5 将结果交还模型

完整的工具交互还需要将工具执行结果反馈给模型。

```python
from langchain.messages import ToolMessage

tool_messages = []

for tool_call in response.tool_calls:
    selected_tool = tool_map[tool_call["name"]]

    result = selected_tool.invoke(
        tool_call["args"]
    )

    tool_messages.append(
        ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"]
        )
    )

final_response = model_with_tools.invoke(
    [
        HumanMessage(content="计算 10 加 20"),
        response,
        *tool_messages
    ]
)

print(final_response.content)
```

完整过程：

```mermaid
flowchart TD
    A[用户输入] --> B[模型接收工具定义]
    B --> C[模型生成 AIMessage]
    C --> D{是否存在 tool_calls}
    D -->|否| E[返回最终结果]
    D -->|是| F[解析工具调用]
    F --> G[根据名称查找工具]
    G --> H[执行工具函数]
    H --> I[生成 ToolMessage]
    I --> J[将消息重新发送给模型]
    J --> K[模型生成最终回答]
```

这就是 Tool Calling 最基础的执行机制。

实际生产代码还需要处理工具不存在、参数错误、执行异常、权限校验以及多个工具调用等情况。

## 八、多个工具的执行

模型可能一次返回多个工具调用请求。

例如：

```python
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积"""
    return a * b
```

绑定：

```python
model_with_tools = model.bind_tools([
    add,
    multiply
])
```

模型可能返回：

```python
response.tool_calls
```

其中包含多个工具调用。

应用侧可以根据每个调用的工具名称，分别执行对应工具。

需要注意：

- 模型可以在一次响应中提出多个工具调用。
- 应用可以选择串行或并行执行。
- 是否可以并行执行，取决于工具之间是否存在依赖关系。
- 多个工具调用的执行结果都需要正确关联各自的 `tool_call_id`。

对于有依赖关系的工具，应该按照依赖顺序执行，而不能简单地全部并行。

## 九、Tool 与 Agent 的关系

前面已经介绍了 Tool 的定义和调用机制。

那么 Tool 与 Agent 又是什么关系？

可以从职责上理解：

**Tool 负责提供能力，Agent 负责决定如何使用这些能力。**

Tool 本身不需要知道整个任务的执行过程。

它只负责接收参数、执行逻辑和返回结果。

Agent 则负责围绕模型决策组织整个执行流程。

例如：

```mermaid
flowchart TD
    A[用户输入] --> B[Agent]
    B --> C[调用模型]
    C --> D{是否需要工具}
    D -->|是| E[选择 Tool]
    E --> F[执行工具]
    F --> G[返回 ToolMessage]
    G --> C
    D -->|否| H[返回最终结果]
```

两者的主要区别：

| 对比 | Tool | Agent |
|---|---|---|
| 核心职责 | 执行具体功能 | 决定执行策略 |
| 是否需要模型 | 不一定 | 通常需要 |
| 是否负责工具选择 | 否 | 是 |
| 是否维护执行流程 | 否 | 是 |
| 是否可以独立使用 | 可以 | 依赖模型及运行机制 |

理解这个区别后，就可以进一步学习 LangChain 的 Agent 执行机制。

## 十、工具开发中的几个重要问题

在实际开发中，工具并不只是定义一个 Python 函数那么简单。

还需要考虑一些工程问题。

### 10.1 工具描述设计

工具描述应当清晰说明：

- 工具的用途。
- 适用场景。
- 参数含义。
- 返回结果。

描述不清晰，模型就可能选错工具或者生成错误参数。

### 10.2 参数校验

不能完全信任模型生成的参数。

即使定义了 Schema，也需要在执行层进行必要的校验。

特别是涉及外部系统操作时，应当校验数据类型、取值范围和业务约束。

### 10.3 权限控制

工具调用意味着模型可能触发外部操作。

因此，不能将所有能力都无条件开放给模型。

例如：

- 读取数据的工具。
- 修改数据的工具。
- 删除数据的工具。
- 涉及资金或权限变更的工具。

这些工具应该具备不同的授权和审批策略。

**模型决定调用哪个工具，不代表模型有权执行该工具。**

### 10.4 异常处理

工具执行过程中可能出现：

- 参数不合法。
- 外部 API 超时。
- 数据库连接失败。
- 权限不足。
- 业务规则校验失败。

应用应该对异常进行合理处理，并根据情况将可理解的错误信息反馈给模型，或者直接终止执行。

### 10.5 工具幂等性

对于具有写入性质的工具，需要考虑重复调用问题。

例如，一个工具执行失败后可能被重新调用。

如果没有幂等控制，就可能产生重复操作。

因此，对于有副作用的工具，应当结合业务标识、幂等键和执行状态进行保护。

## 十一、本篇总结

本文介绍了 LangChain Tools 的核心概念和工具调用机制。

主要知识点：

1. Tool 是对外部能力的封装。
2. `@tool` 可以将普通 Python 函数转换为 LangChain Tool。
3. 工具的名称、描述和参数 Schema 会影响模型的工具选择和参数生成。
4. `bind_tools` 用于将工具定义提供给模型，并不直接执行工具。
5. 模型通过 AIMessage 中的 `tool_calls` 表达工具调用请求。
6. 应用侧负责真正执行工具，并通过 ToolMessage 将结果反馈给模型。
7. Agent 在 Tool 的基础上进一步负责模型决策和工具执行流程。

**最重要的理解：Tool Calling 是一个由模型提出调用请求、应用执行工具、模型继续处理结果的协作过程。**

下一篇将介绍 LangChain 的结构化输出能力，重点学习 Pydantic、JSON Schema、`with_structured_output`，以及 Agent 中的 `response_format`，理解如何让模型输出可以被程序稳定消费的数据结构。

---

## 参考资料

- [LangChain Tools 官方文档](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Models 官方文档](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain Tool Calling](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Core API Reference](https://reference.langchain.com/python/langchain_core/tools/)