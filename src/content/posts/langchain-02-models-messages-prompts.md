---
title: "LangChain 核心基础：模型、消息与 Prompt"
pubDatetime: 2026-08-10T10:10:00+08:00
description: "LangChain 系列第 2 篇：Models、Messages 和 Prompts 三个核心概念，以及连接它们的 Runnable 接口。"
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

在上一篇文章中，我们介绍了 LangChain 的定位、核心能力以及生态体系。

从实际开发的角度来看，LangChain 应用最基础的执行过程可以概括为：

1. 接收用户输入。
2. 组织模型需要的消息。
3. 将消息发送给大语言模型。
4. 接收模型响应。
5. 解析并处理响应结果。

在这个过程中，涉及三个非常重要的概念：

- Models：负责模型接入与调用。
- Messages：负责组织模型交互数据。
- Prompts：负责构建模型输入内容。

这三个概念构成了 LangChain 模型交互的基础。

本文将从它们各自的职责出发，介绍核心 API、数据结构和运行机制。

## 二、Models：模型接入与调用

### 2.1 什么是 Model？

Model 是 LangChain 中用于统一接入和调用大语言模型的抽象。

不同模型提供商可能使用不同的 SDK 和 API，但在 LangChain 中，可以通过统一的模型接口完成常见操作。

例如：

```python
response = model.invoke("Hello")
```

无论底层连接的是哪一家模型服务，应用都可以使用类似的调用方式。

需要注意，LangChain 的模型抽象并不会消除不同模型之间的能力差异。例如，模型是否支持工具调用、多模态输入、结构化输出，仍然取决于底层模型和集成实现。

### 2.2 Chat Model 与传统 LLM 的区别

在 LangChain 中，需要区分两类常见模型接口。

**LLM：文本输入与文本输出**

传统 LLM 接口主要处理字符串：

```python
response = llm.invoke(
    "请解释什么是递归"
)
```

输入是字符串，返回通常也是字符串。

**Chat Model：消息输入与消息输出**

Chat Model 主要处理结构化消息：

```python
response = model.invoke([
    HumanMessage(content="请解释什么是递归")
])
```

返回的是 AIMessage 对象。

二者的主要区别：

| 对比 | LLM | Chat Model |
|---|---|---|
| 输入 | 字符串 | 消息列表 |
| 输出 | 字符串 | AIMessage |
| 多角色消息 | 通常需要自行组织 | 原生支持 |
| 工具调用 | 不是主要交互形式 | 支持模型工具调用能力 |
| 常见用途 | 文本补全 | 对话式应用 |

现代 LLM 应用通常优先使用 Chat Model。

### 2.3 初始化 Chat Model

LangChain 通过不同的模型集成包接入具体模型。

例如使用 OpenAI 兼容接口：

```bash
pip install langchain langchain-openai
```

初始化模型：

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="your-model-name",
    temperature=0,
    api_key="your-api-key",
    base_url="your-base-url",
)
```

主要参数：

| 参数 | 说明 |
|---|---|
| model | 模型名称 |
| temperature | 控制生成随机性 |
| api_key | API 认证密钥 |
| base_url | 模型服务地址 |
| timeout | 请求超时时间 |
| max_retries | 请求失败重试次数 |

具体参数是否可用，取决于对应的模型集成实现。

### 2.4 模型调用方式

LangChain 的模型通常支持三种主要调用方式。

**invoke：同步调用**

```python
response = model.invoke(
    "解释一下 Python 装饰器"
)

print(response.content)
```

特点：

- 发起一次模型调用。
- 等待模型返回完整结果。
- 适合普通请求响应场景。

**ainvoke：异步调用**

```python
import asyncio

async def main():
    response = await model.ainvoke(
        "解释一下 Python 装饰器"
    )

    print(response.content)

asyncio.run(main())
```

特点：

- 使用 Python async/await。
- 不需要阻塞当前事件循环等待模型请求完成。
- 适合异步应用和并发请求场景。

**stream：流式调用**

```python
for chunk in model.stream(
    "介绍一下 Python 的异步编程"
):
    print(chunk.content, end="", flush=True)
```

特点：

- 模型逐步返回响应。
- 应用可以边接收边处理。
- 适合需要实时展示生成内容的场景。

异步流式调用还可以使用 `astream`：

```python
async def stream_response():
    async for chunk in model.astream(
        "介绍一下 Python 的异步编程"
    ):
        print(chunk.content, end="", flush=True)
```

### 2.5 模型调用的返回结果

Chat Model 通常返回 AIMessage，而不是简单字符串。

```python
response = model.invoke("Hello")

print(type(response))
print(response.content)
print(response.response_metadata)
print(response.usage_metadata)
```

AIMessage 中包含的信息不仅有文本内容，还可能包含：

- content：模型返回的内容。
- tool_calls：模型请求执行的工具。
- response_metadata：模型响应元数据。
- usage_metadata：Token 使用统计信息。

因此，AIMessage 是模型交互中的重要数据结构，后续工具调用和 Agent 执行也会使用它。

## 三、Messages：消息管理

### 3.1 为什么需要 Messages？

大语言模型的对话接口通常不是简单地传入一段文本，而是传入一组带有角色信息的消息。

例如：

```python
messages = [
    SystemMessage(content="你是一个技术助手"),
    HumanMessage(content="什么是 Python？"),
    AIMessage(content="Python 是一种编程语言")
]
```

不同消息具有不同的职责。

LangChain 使用结构化消息对象来表示这些内容。

### 3.2 常见消息类型

**SystemMessage**

系统消息，用于定义模型的整体行为和约束。

```python
from langchain.messages import SystemMessage

message = SystemMessage(
    content="你是一个专业的技术助手"
)
```

**HumanMessage**

用户消息，表示用户提供的输入。

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    content="什么是递归？"
)
```

**AIMessage**

AI 消息，表示模型生成的响应。

```python
from langchain.messages import AIMessage

message = AIMessage(
    content="递归是一种函数调用自身的技术"
)
```

**ToolMessage**

工具消息，用于表示工具执行后的返回结果。

```python
from langchain.messages import ToolMessage

message = ToolMessage(
    content="计算结果为 30",
    tool_call_id="call_123"
)
```

其中 `tool_call_id` 用于关联模型之前发起的工具调用。

### 3.3 消息之间的关系

一次完整的模型工具交互可能包含以下消息：

```python
messages = [
    HumanMessage(content="计算 10 + 20"),
    AIMessage(
        content="",
        tool_calls=[
            {
                "name": "add",
                "args": {"a": 10, "b": 20},
                "id": "call_123",
                "type": "tool_call"
            }
        ]
    ),
    ToolMessage(
        content="30",
        tool_call_id="call_123"
    ),
    AIMessage(content="计算结果是 30")
]
```

整个过程可以理解为：

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant T as Tool

    U->>M: HumanMessage
    M-->>T: AIMessage(tool_calls)
    T-->>M: ToolMessage
    M-->>U: AIMessage
```

需要注意：

- 模型不会直接执行工具。
- AIMessage 中的 tool_calls 表示模型提出了工具调用请求。
- 应用侧执行工具后，才会产生 ToolMessage。
- 工具结果会重新交给模型，供其继续生成响应。

这也是后续学习 Tools 和 Agent 时需要理解的基础。

### 3.4 消息的 Content 结构

消息的 content 不一定只是字符串。

简单文本：

```python
HumanMessage(
    content="你好"
)
```

也可以使用多模态内容块：

```python
HumanMessage(
    content=[
        {
            "type": "text",
            "text": "描述一下这张图片"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": "https://example.com/image.jpg"
            }
        }
    ]
)
```

具体多模态内容格式与模型集成和模型提供商有关，并不是所有模型都支持相同的数据格式。

### 3.5 消息列表

模型的输入通常是一组消息：

```python
messages = [
    SystemMessage(content="你是一个技术助手"),
    HumanMessage(content="什么是闭包？"),
]

response = model.invoke(messages)
```

对于多轮对话，可以持续维护消息列表：

```python
messages = [
    SystemMessage(content="你是一个技术助手")
]

messages.append(
    HumanMessage(content="什么是闭包？")
)

response = model.invoke(messages)

messages.append(response)

messages.append(
    HumanMessage(content="它有什么特点？")
)

response = model.invoke(messages)

print(response.content)
```

这里通过保留历史消息，让模型在后续调用时获得之前的对话上下文。

但需要注意：这种方式只是手动维护消息列表，并不等于 LangChain 已经实现了完整的会话持久化。

真正的 Agent 状态管理和 Checkpointer 会在后续文章中介绍。

## 四、Prompts：提示词管理

### 4.1 什么是 Prompt？

Prompt 是发送给大语言模型的输入指令。

它可以包含：

- 系统级指令
- 用户输入
- 上下文信息
- 任务要求
- 输出格式约束

一个简单的 Prompt：

```text
你是一个专业的技术助手。

请解释以下技术概念：

Python 装饰器
```

在实际应用中，Prompt 通常需要动态组合不同的输入参数。

如果每次都通过字符串拼接的方式构建 Prompt，代码会逐渐变得难以维护。

因此，LangChain 提供了 Prompt Template。

### 4.2 PromptTemplate

PromptTemplate 用于构建字符串类型的提示词模板。

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "请解释一下 {topic}"
)

result = prompt.invoke({
    "topic": "Python 装饰器"
})

print(result.text)
```

其中：

- `{topic}` 是动态参数。
- `invoke()` 负责将参数填充到模板中。
- 返回结果是 PromptValue。

PromptTemplate 适合处理简单的文本提示词。

### 4.3 ChatPromptTemplate

在 Chat Model 场景下，通常更适合使用 ChatPromptTemplate。

它支持组织不同角色的消息。

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的技术助手"),
    ("human", "请解释一下 {topic}")
])

messages = prompt.invoke({
    "topic": "Python 装饰器"
})

response = model.invoke(messages)

print(response.content)
```

这里的执行过程是：

1. 定义消息模板。
2. 提供动态参数。
3. 生成结构化消息列表。
4. 将消息发送给模型。
5. 获取模型响应。

### 4.4 多轮消息模板

ChatPromptTemplate 也可以组织更复杂的消息结构。

例如：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个技术助手"),
    ("human", "什么是 {concept}？"),
    ("ai", "{answer}"),
    ("human", "请进一步解释它的 {detail}")
])

messages = prompt.invoke({
    "concept": "闭包",
    "answer": "闭包是函数及其相关环境的组合",
    "detail": "执行机制"
})
```

通过模板可以将不同角色的消息组织在一起。

### 4.5 MessagesPlaceholder

有时，历史消息并不是固定的，而是需要在运行时动态传入。

这时可以使用 MessagesPlaceholder。

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个技术助手"),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])
```

调用：

```python
messages = prompt.invoke({
    "history": [
        HumanMessage(content="什么是闭包？"),
        AIMessage(content="闭包是函数及其相关环境的组合")
    ],
    "question": "它是如何形成的？"
})
```

MessagesPlaceholder 的作用是将动态消息列表插入模板中的指定位置。

它本身不会负责历史消息的存储，也不会自动管理会话。

### 4.6 Prompt 的执行流程

```mermaid
flowchart TD
    A[定义 Prompt Template] --> B[传入动态参数]
    B --> C[填充模板]
    C --> D[生成 PromptValue]
    D --> E[转换为模型消息]
    E --> F[调用 Chat Model]
    F --> G[返回 AIMessage]
```

通过 Prompt Template，可以将提示词定义与运行时参数分离，使提示词更加清晰、可维护。

## 五、Runnable：连接模型与 Prompt 的统一接口

前面介绍了 Model 和 Prompt。

在 LangChain 中，还有一个非常重要的基础抽象：Runnable。

### 5.1 什么是 Runnable？

Runnable 是 LangChain Core 中用于统一组件执行方式的接口抽象。

它让不同组件可以采用相似的调用方式。

常见方法包括：

| 方法 | 作用 |
|---|---|
| invoke | 同步执行 |
| ainvoke | 异步执行 |
| stream | 同步流式执行 |
| astream | 异步流式执行 |
| batch | 批量执行 |
| abatch | 异步批量执行 |

例如，Prompt Template 和 Chat Model 都可以使用 invoke。

```python
messages = prompt.invoke({
    "concept": "闭包",
    "answer": "闭包是函数及其相关环境的组合",
    "detail": "执行机制"
})

response = model.invoke(messages)
```

这种统一接口为组件组合提供了基础。

### 5.2 使用 LCEL 组合组件

LangChain 提供了 Runnable 相关组合能力，其中常见的方式是使用管道操作符 `|`。

```python
chain = prompt | model

response = chain.invoke({
    "topic": "Python 装饰器"
})

print(response.content)
```

这里的执行过程是：

```mermaid
flowchart LR
    A[输入参数] --> B[ChatPromptTemplate]
    B --> C[生成消息]
    C --> D[Chat Model]
    D --> E[AIMessage]
```

`|` 表示将前一个组件的输出传递给后一个组件。

因此，`prompt | model` 可以理解为：

1. 接收输入参数。
2. 执行 Prompt 模板。
3. 将生成的消息传给模型。
4. 返回模型响应。

这类组件组合方式通常称为 LCEL（LangChain Expression Language）。

需要注意，LangChain 1.x 的 Agent 开发主线已经转向 `create_agent`，但 Runnable 仍然是理解 LangChain 组件组合和执行接口的重要基础。

## 六、三个核心概念之间的关系

现在将 Models、Messages、Prompts 放在一起看。

它们之间的职责关系如下：

| 组件 | 核心职责 |
|---|---|
| Models | 负责与模型交互 |
| Messages | 负责表达模型输入和输出 |
| Prompts | 负责构建模型输入 |

一个完整的模型调用过程：

```mermaid
flowchart TD
    A[应用输入参数] --> B[Prompt Template]
    B --> C[Messages]
    C --> D[Chat Model]
    D --> E[AIMessage]
    E --> F[应用处理结果]
```

可以将它们理解为：

- Prompt 决定发送什么内容。
- Message 决定内容以什么结构组织。
- Model 负责处理输入并生成结果。

三者共同构成了 LangChain 最基础的模型交互链路。

## 七、本篇总结

本文介绍了 LangChain 中三个最基础的核心概念。

**Models**

负责模型接入与调用，常用方法包括 invoke、ainvoke、stream 和 astream。

**Messages**

负责组织模型交互数据，常见类型包括 SystemMessage、HumanMessage、AIMessage 和 ToolMessage。

**Prompts**

负责构建模型输入，常见组件包括 PromptTemplate、ChatPromptTemplate 和 MessagesPlaceholder。

除此之外，还介绍了 Runnable 和 LCEL，它们为不同组件提供了统一的执行与组合方式。

理解这些基础内容后，就可以进一步学习 LangChain 的工具调用机制。

下一篇将重点介绍 Tools：如何将普通 Python 函数封装为工具、模型如何选择工具，以及应用如何执行模型发起的工具调用请求。

---

## 参考资料

- [LangChain Models](https://docs.langchain.com/oss/python/langchain/models)
- [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- [Prompt Templates](https://docs.langchain.com/oss/python/langchain/prompts)
- [Runnable Interface](https://reference.langchain.com/python/langchain_core/runnables/)
- [LangChain Core API](https://reference.langchain.com/python/langchain_core/)