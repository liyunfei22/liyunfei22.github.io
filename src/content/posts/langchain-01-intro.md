---
title: "LangChain 入门：它是什么，解决了什么问题？"
pubDatetime: 2026-12-16T10:00:00+08:00
description: "LangChain 系列第 1 篇：它是什么，解决什么问题，1.x 的核心能力与架构，环境搭建和第一个程序。"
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

随着大语言模型（LLM）的发展，开发一个 AI 应用已经不再局限于简单地调用模型 API。

最初，我们只需要向模型发送一段 Prompt，然后获取模型返回的文本。但随着应用复杂度增加，开发过程中会逐渐遇到更多问题：

- 如何统一接入不同厂商的大语言模型？
- 如何管理 System、Human、AI 等不同类型的消息？
- 如何组织 Prompt 和上下文？
- 如何让模型调用外部工具？
- 如何让模型根据执行结果决定下一步操作？
- 如何维护多轮对话的状态？
- 如何控制 Agent 的执行过程？

这些问题意味着：**模型调用只是 LLM 应用开发的起点，而不是终点。**

为了降低这些开发工作的复杂度，LangChain 提供了一套面向 LLM 应用开发的框架，将模型、消息、Prompt、工具、Agent 等能力组织起来，让开发者能够更方便地构建完整的 AI 应用。

本文从 LangChain 的定位出发，介绍它解决的问题、核心能力、生态关系，以及如何使用 LangChain 1.x 完成第一次模型调用。

## 二、大模型应用开发面临的问题

### 2.1 直接调用大模型 API

在没有使用任何框架的情况下，我们可以直接调用模型提供商的 API。

一个典型的模型调用流程如下：

```mermaid
flowchart TD
    A[用户输入] --> B[应用接收请求]
    B --> C[构建 Prompt]
    C --> D[调用 LLM API]
    D --> E[接收模型响应]
    E --> F[解析响应]
    F --> G[返回用户]
```

这个过程非常简单，适合一些基础的文本生成任务。

但当应用逐渐复杂时，开发者就需要自行处理更多事情。

### 2.2 模型接入问题

目前有很多大语言模型提供商，例如 OpenAI、Anthropic、Google，以及各种兼容 OpenAI API 协议的模型服务。

不同模型提供商可能存在以下差异：

- API 地址不同
- 认证方式不同
- 请求参数不同
- 消息格式存在差异
- 模型能力存在差异
- 工具调用协议存在差异

如果应用直接依赖某个厂商的 SDK，那么切换模型时就可能需要修改大量业务代码。

因此，我们需要一层相对统一的模型调用抽象，降低应用与模型提供商之间的耦合。

### 2.3 消息与上下文管理问题

大模型通常通过消息列表理解对话内容。

例如：

```python
messages = [
    {"role": "system", "content": "你是一个助手"},
    {"role": "user", "content": "什么是 Python？"},
    {"role": "assistant", "content": "Python 是一种编程语言"}
]
```

随着对话轮数增加，消息列表会不断增长。

应用需要处理：

- 不同角色消息的组织
- 历史消息的保存
- 上下文长度控制
- 消息裁剪
- 多轮对话之间的隔离

如果完全依赖手动实现，这些逻辑会逐渐分散到应用代码中。

### 2.4 工具调用问题

大语言模型本身并不直接拥有访问外部系统的能力。

例如，模型无法仅凭自身知识直接执行某个 Python 函数，也不能自动读取本地文件。

如果希望模型具备这些能力，就需要引入工具调用机制。

典型流程如下：

```mermaid
flowchart TD
    A[用户输入] --> B[调用模型]
    B --> C{模型是否请求工具}
    C -->|否| D[返回模型结果]
    C -->|是| E[解析工具调用请求]
    E --> F[执行对应工具]
    F --> G[将结果返回模型]
    G --> B
```

应用不仅需要实现工具本身，还需要处理工具注册、参数校验、工具执行、结果反馈和异常处理。

### 2.5 Agent 执行控制问题

当模型可以调用多个工具时，应用就不再是简单的请求与响应关系。

模型可能需要：

1. 分析当前输入。
2. 选择合适的工具。
3. 等待工具执行结果。
4. 根据结果决定下一步操作。
5. 多次调用工具。
6. 判断任务是否完成。

这就形成了一个具有循环执行特征的 Agent。

此时，开发者还需要考虑状态管理、执行中断、错误恢复、流式输出等问题。

### 2.6 小结

从上面几个问题可以看出，LLM 应用开发涉及的不仅仅是模型调用，还包括模型抽象、消息管理、工具执行、Agent 编排和状态管理。

这也是 LangChain 这类框架存在的主要价值。

## 三、LangChain 是什么？

### 3.1 LangChain 的定义

LangChain 是一个用于构建基于大语言模型应用的开发框架。

它提供了一系列标准化的抽象和集成组件，帮助开发者连接模型、组织消息、管理 Prompt、定义工具以及构建 Agent。

它的核心价值可以概括为：

**将大语言模型以及相关能力进行组件化和标准化，降低 LLM 应用的开发复杂度。**

LangChain 并不是一个大语言模型，也不是一个模型提供商。

它本身不负责训练基础模型，而是负责帮助应用开发者更方便地使用模型及其周边能力。

### 3.2 LangChain 主要解决什么问题？

| 问题 | LangChain 提供的能力 |
|---|---|
| 不同模型接口不统一 | Models |
| 消息组织复杂 | Messages |
| Prompt 管理不方便 | Prompts |
| 工具调用需要自行实现 | Tools |
| Agent 执行逻辑复杂 | Agents |
| Agent 执行过程需要扩展 | Middleware |
| 对话状态需要管理 | State、Checkpointer |

需要注意，这些能力并不是彼此独立的。

例如，一个 Agent 通常会同时使用模型、消息、工具和状态管理能力。

### 3.3 LangChain 不负责什么？

理解一个框架，不仅要知道它能做什么，也要明确它不负责什么。

LangChain 并不意味着：

- 不需要理解大语言模型的基本原理。
- 不需要了解模型提供商的 API。
- 不需要设计应用自身的业务架构。
- 不需要考虑数据库、缓存和权限管理。
- 不需要处理生产环境中的稳定性和安全性。

LangChain 解决的是 LLM 应用开发中的一部分通用技术问题，而不是替代整个后端应用架构。

## 四、LangChain 的核心能力

LangChain 1.x 提供了多种核心能力，可以从以下几个方面理解。

### 4.1 Models：模型接入与调用

Models 负责提供统一的模型交互接口。

开发者可以通过统一的调用方式接入不同模型提供商，而不必在每个应用模块中直接处理底层 SDK 的差异。

主要涉及：

- Chat Model
- 模型初始化
- 同步与异步调用
- 流式输出
- 模型参数配置
- 模型响应

### 4.2 Messages：消息管理

Messages 用于表示模型交互过程中的消息。

常见消息类型包括：

| 类型 | 含义 |
|---|---|
| SystemMessage | 系统级指令 |
| HumanMessage | 用户消息 |
| AIMessage | 模型返回的消息 |
| ToolMessage | 工具执行结果 |

通过统一的消息结构，可以更清晰地组织模型输入和输出。

### 4.3 Prompts：提示词管理

Prompt 用于定义发送给模型的指令和输入内容。

LangChain 提供了 Prompt Template 等能力，可以将固定提示词和动态参数组合起来。

例如：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的技术助手"),
    ("human", "请解释一下 {topic}")
])

messages = prompt.invoke({
    "topic": "Python 异步编程"
})
```

这里的 `{topic}` 是动态参数，可以在运行时传入不同内容。

### 4.4 Tools：工具定义与调用

Tools 用于将外部能力封装成模型可以使用的工具。

一个工具通常包含：

- 工具名称
- 工具描述
- 输入参数
- 执行逻辑
- 返回结果

例如，可以定义一个简单的计算工具：

```python
from langchain.tools import tool

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b
```

这里通过 `@tool` 将普通 Python 函数转换成 LangChain Tool。

模型可以根据工具名称、描述和参数定义决定是否调用它。

需要注意：模型负责提出工具调用请求，真正执行 Python 函数的是应用侧的工具执行机制。

### 4.5 Agents：智能体执行

Agent 是 LangChain 中非常重要的能力。

与普通模型调用不同，Agent 可以根据模型的决策动态选择工具，并根据工具返回结果继续执行。

典型执行过程：

```mermaid
flowchart TD
    A[接收输入] --> B[调用模型]
    B --> C{是否需要工具}
    C -->|需要| D[执行工具]
    D --> E[更新消息与状态]
    E --> B
    C -->|不需要| F[生成最终结果]
```

Agent 的核心不是简单地调用模型，而是围绕模型决策、工具执行和结果反馈构建执行循环。

### 4.6 Middleware：执行过程扩展

Middleware 用于扩展和控制 Agent 的执行生命周期。

它允许开发者在模型调用、工具调用等关键节点插入自定义逻辑。

例如：

- 模型调用前处理
- 模型调用后处理
- 工具调用前后的拦截
- 重试与异常处理
- 执行过程监控
- 动态修改执行行为

Middleware 使 Agent 的执行逻辑具备更好的扩展性。

### 4.7 State：状态管理

Agent 在执行过程中需要维护状态。

例如：

- 当前消息列表
- 工具调用记录
- 中间执行结果
- 自定义状态字段

LangChain 的 Agent 基于 LangGraph 的运行时能力，可以通过 State 和 Checkpointer 管理执行状态。

其中，Checkpointer 可以将执行过程中的状态持久化，使应用能够在后续请求中恢复对应线程的状态。

## 五、LangChain 生态体系

在学习 LangChain 时，经常会遇到三个概念：

- LangChain
- LangGraph
- Deep Agents

它们之间存在关联，但定位并不相同。

### 5.1 LangChain

LangChain 是面向 LLM 应用和 Agent 开发的高层框架。

它主要提供：

- 模型集成
- 消息与 Prompt 抽象
- 工具集成
- Agent 创建接口
- Middleware 扩展机制

如果希望快速构建一个具备工具调用能力的 Agent，可以从 LangChain 开始。

### 5.2 LangGraph

LangGraph 是面向有状态 Agent 和工作流编排的底层框架。

它重点解决：

- 图结构执行
- 节点与边的定义
- 条件路由
- 状态传递
- 循环执行
- Checkpoint 持久化
- 中断与恢复
- 人工介入

如果需要对 Agent 的执行流程进行更精细的控制，LangGraph 会更加合适。

### 5.3 Deep Agents

Deep Agents 是建立在 LangChain 和 LangGraph 生态之上的更高层 Agent 框架。

它提供了更完整的 Agent 能力，例如：

- 任务规划
- 子 Agent
- 文件系统操作
- 上下文管理
- 长时间运行任务

它面向的是更加复杂的任务执行场景。

### 5.4 三者之间的关系

```mermaid
flowchart TB
    DA[Deep Agents<br/>高层任务执行框架]
    LC[LangChain<br/>LLM 应用与 Agent 开发]
    LG[LangGraph<br/>状态化执行与流程编排]

    DA --> LG
    LC --> LG

    LG --> R[Graph Runtime]
    R --> S[State]
    R --> C[Checkpoint]
    R --> I[Interrupt / Resume]
```

可以简单理解：

| 框架 | 核心定位 |
|---|---|
| LangChain | 快速构建 LLM 应用和 Agent |
| LangGraph | 控制 Agent 执行过程与状态 |
| Deep Agents | 构建更复杂的自主任务执行系统 |

这三个框架并不是相互替代的关系，而是面向不同抽象层次和复杂度的技术选择。

## 六、LangChain 1.x 的架构与工作方式

### 6.1 核心架构

从应用开发的角度，可以将 LangChain 1.x 的主要能力抽象为以下结构：

```mermaid
flowchart TB
    APP[LLM Application]

    subgraph LC[LangChain]
        MODEL[Models]
        MESSAGE[Messages]
        PROMPT[Prompts]
        TOOL[Tools]
        AGENT[Agent]
        MIDDLEWARE[Middleware]
    end

    subgraph LG[LangGraph Runtime]
        STATE[State Management]
        CHECK[Checkpoint]
        EXEC[Execution Control]
    end

    PROVIDER[Model Providers]
    EXT[External Tools]

    APP --> AGENT
    APP --> PROMPT
    AGENT --> MODEL
    AGENT --> TOOL
    AGENT --> MESSAGE
    MIDDLEWARE --> AGENT

    MODEL --> PROVIDER
    TOOL --> EXT

    AGENT --> LG
    LG --> STATE
    LG --> CHECK
    LG --> EXEC
```

这是一张逻辑架构图，用于理解不同能力之间的关系，并非严格的 Python 包依赖图。

### 6.2 Agent 的基本工作流程

以一个包含工具调用的 Agent 为例：

1. 应用接收用户输入。
2. Agent 将用户输入加入当前消息状态。
3. Agent 调用模型。
4. 模型判断是否需要调用工具。
5. 如果需要工具，Agent 执行对应工具。
6. 工具执行结果被写入消息状态。
7. Agent 再次调用模型。
8. 模型生成最终回答。
9. Agent 返回执行结果。

这也是后续深入学习 Agent 时需要重点理解的执行机制。

## 七、LangChain 1.x 与旧版本的变化

LangChain 经历过多次版本迭代，尤其是 1.0 版本，对 API 和开发方式进行了比较明显的调整。

如果阅读旧版本教程，可能会看到很多现在不再推荐作为主线使用的 API。

主要变化如下：

| 旧版本常见方式 | LangChain 1.x 主线方式 |
|---|---|
| AgentExecutor | `create_agent` |
| 传统 Chains | 核心能力与 `langchain-classic` 分离 |
| 自定义 Agent 执行逻辑 | Middleware 扩展 |
| 手动组织复杂 Agent 流程 | LangGraph 提供底层运行时 |

其中需要特别关注三个变化。

**第一，Agent 创建方式。**

LangChain 1.x 推荐使用 `create_agent` 创建 Agent。

**第二，Middleware 成为重要扩展机制。**

开发者可以通过 Middleware 在 Agent 执行生命周期中插入自定义逻辑。

**第三，核心包更加聚焦。**

部分旧版 Chains、Retrievers 等功能被迁移到 `langchain-classic`，新项目应优先学习现代 API。

因此，学习时建议以官方 LangChain 1.x 文档为准，避免将旧版教程中的 API 与新版代码混用。

## 八、环境搭建与第一个 LangChain 程序

前面介绍了 LangChain 的定位和核心能力，接下来通过一个最简单的程序完成第一次模型调用。

### 8.1 环境准备

建议使用 Python 3.11 或更高版本。

创建项目：

```bash
mkdir langchain-learning
cd langchain-learning

python -m venv .venv
source .venv/bin/activate
```

Windows 环境可以使用：

```powershell
.venv\Scripts\activate
```

### 8.2 安装依赖

安装 LangChain 核心包和 OpenAI 模型集成包：

```bash
pip install langchain langchain-openai
```

### 8.3 配置环境变量

建议通过环境变量管理 API Key：

```bash
export OPENAI_API_KEY="your-api-key"
```

如果使用 OpenAI 兼容接口，还可以配置：

```bash
export OPENAI_BASE_URL="your-base-url"
```

### 8.4 编写第一个程序

创建 `main.py`：

```python
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage

model = ChatOpenAI(
    model="your-model-name",
    temperature=0,
)

response = model.invoke([
    HumanMessage(
        content="什么是 LangChain？"
    )
])

print(response.content)
```

如果使用兼容 OpenAI API 的模型服务，可以配置对应的 `base_url`：

```python
model = ChatOpenAI(
    model="your-model-name",
    temperature=0,
    base_url="your-base-url",
    api_key="your-api-key",
)
```

### 8.5 代码分析

**1. ChatOpenAI**

```python
model = ChatOpenAI(
    model="your-model-name",
    temperature=0,
)
```

`ChatOpenAI` 是 LangChain 提供的模型集成实现，用于接入兼容 OpenAI Chat Completions 接口的模型服务。

**2. HumanMessage**

```python
HumanMessage(content="什么是 LangChain？")
```

HumanMessage 表示用户发送的消息。

LangChain 使用结构化消息对象，而不是只能通过普通字符串表达所有消息。

**3. invoke**

```python
response = model.invoke(messages)
```

`invoke` 是 Runnable 接口提供的同步调用方法。

模型接收到消息后，返回 AIMessage 对象。

**4. content**

```python
print(response.content)
```

`response.content` 用于获取模型返回的内容。

至此，我们完成了第一次 LangChain 模型调用。

## 九、总结

本文从 LLM 应用开发面临的问题出发，介绍了 LangChain 的定位、核心能力以及生态体系。

可以总结为以下几点：

1. LangChain 是面向 LLM 应用开发的框架，不是大语言模型。
2. LangChain 通过统一抽象和组件集成，降低模型接入、消息管理和工具调用的复杂度。
3. Agent 是 LangChain 的重要能力，它将模型决策与工具执行结合起来。
4. Middleware 用于扩展和控制 Agent 的执行生命周期。
5. LangGraph 提供有状态的图执行与编排能力，是理解现代 Agent 运行机制的重要基础。
6. Deep Agents 则面向更加复杂的自主任务执行场景。

**从技术学习的角度来看，LangChain 的核心并不只是记住 API，而是理解模型、消息、工具、状态和执行机制之间的关系。**

下一篇将从 LangChain 最基础的模型交互开始，深入介绍 Chat Model、Messages 和 Prompt Template，理解 LangChain 是如何组织模型输入和处理模型输出的。

---

## 参考资料

- [LangChain 官方文档](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangGraph 官方文档](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangChain v1 Migration Guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)