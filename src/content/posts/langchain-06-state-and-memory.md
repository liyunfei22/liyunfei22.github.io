---
title: "LangChain 从入门到掌握（06）：Agent 状态管理与上下文管理——State、Thread、Checkpointer 与 Memory"
pubDatetime: 2026-09-07T10:50:00+08:00
description: "LangChain 系列第 6 篇：State、Thread、Checkpointer 和 Memory，理清 Agent 的状态持久化、短期与长期记忆和上下文管理。"
tags: [LangChain]
---
## 一、为什么 Agent 需要状态管理？

上一篇我们学习了 Agent 的执行循环：

```text
用户输入
   ↓
模型调用
   ↓
模型判断是否需要工具
   ↓
执行工具
   ↓
将工具结果返回模型
   ↓
再次调用模型
   ↓
生成最终回答
```

这个过程能够完成单次任务，但如果我们希望 Agent 支持多轮交互，就会遇到一个问题：

**模型如何知道之前发生过什么？**

例如：

```text
第一轮：

用户：我叫张三。
模型：你好，张三。

第二轮：

用户：我叫什么？
模型：你叫张三。
```

第二轮请求本身并没有包含姓名信息。

如果每次调用模型都只传入当前用户消息，模型就无法知道上一轮对话的内容。

所以，我们需要在多次调用之间保存和恢复执行状态。

这就是 Agent 状态管理要解决的问题。

从 LangChain 1.x 的角度来看，需要先理解五个核心概念：

| 概念 | 作用 |
|---|---|
| State | 保存 Agent 当前执行状态 |
| Thread | 标识一条持续的会话 |
| Checkpointer | 保存和恢复 Thread 的状态 |
| Store | 保存跨会话的长期数据 |
| Runtime Context | 向当前运行过程提供配置和上下文 |

它们共同构成了 Agent 的状态与上下文管理体系。

## 二、State：Agent 的运行状态

### 2.1 什么是 State？

State 可以理解为 Agent 在执行过程中共享的一份状态数据。

它不仅可以保存消息历史，还可以保存其他执行过程中需要使用的数据。

例如：

```python
{
    "messages": [
        ...
    ],
    "current_step": 2,
    "task_status": "running",
    "tool_results": [
        ...
    ]
}
```

其中：

- `messages`：当前消息历史。
- `current_step`：当前执行步骤。
- `task_status`：当前任务状态。
- `tool_results`：工具执行结果。

Agent 每执行一个步骤，都可能读取或更新 State。

可以将它理解为 Agent 的运行时数据容器。

### 2.2 State 与 Messages 的关系

在 LangChain 1.x 中，Agent 默认使用包含 `messages` 字段的 Agent State。

例如：

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "你好"
        }
    ]
})
```

这里传入的 `messages` 就是 State 中的一个字段。

Agent 执行过程中，模型消息、工具调用消息和工具返回消息都会进入消息历史。

需要注意：

**Messages 是 State 的一部分，而不是整个 State。**

State 还可以包含其他业务数据和执行信息。

### 2.3 消息为什么需要特殊的更新机制？

假设当前 State 中已经有：

```python
{
    "messages": [
        "消息 A",
        "消息 B"
    ]
}
```

现在 Agent 产生了新消息：

```python
{
    "messages": [
        "消息 C"
    ]
}
```

如果直接使用普通字典更新，可能会将原来的消息覆盖掉。

但消息历史通常需要追加，而不是整体替换。

因此，LangGraph 为消息字段提供了专门的更新机制。

例如，在自定义 LangGraph State 中，可以使用 `add_messages`：

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[
        list,
        add_messages
    ]
```

这里的 `add_messages` 是一个 Reducer（归约函数）。

它负责定义 State 更新时应该如何合并新旧数据。

对于消息列表，它支持追加消息，也支持根据消息 ID 更新或删除消息。

可以理解为：

```text
原始 State：

messages = [A, B]

更新：

messages = [C]

Reducer 合并：

messages = [A, B, C]
```

需要注意，LangChain 的 `create_agent` 已经内置了消息状态管理机制。这里展示 `add_messages`，主要是为了理解 LangGraph State 的底层更新思想。

## 三、Thread：如何区分不同会话？

State 解决了数据保存的问题。

但如果有多个用户，或者一个用户同时打开多个会话，就需要区分不同的状态。

这就是 Thread 的作用。

### 3.1 什么是 Thread？

Thread 可以理解为一条独立的持续会话。

例如：

```text
用户 A
├── Thread 001
│   ├── 第一轮消息
│   ├── 第二轮消息
│   └── 第三轮消息
│
└── Thread 002
    ├── 第一轮消息
    └── 第二轮消息

用户 B
└── Thread 003
    ├── 第一轮消息
    └── 第二轮消息
```

每个 Thread 都有独立的状态。

因此：

- 同一个 Thread：可以延续之前的对话。
- 不同 Thread：默认不会共享短期状态。
- 同一个用户：可以拥有多个 Thread。

### 3.2 thread_id

在 LangChain Agent 中，通过 `thread_id` 指定当前会话。

例如：

```python
config = {
    "configurable": {
        "thread_id": "conversation-001"
    }
}
```

这个配置告诉 Agent：

本次执行属于 `conversation-001` 这条会话。

后续只要继续使用相同的 `thread_id`，就可以访问对应的状态。

### 3.3 Thread 与 State 的关系

可以这样理解：

```text
Thread 001
    │
    ├── State Snapshot 1
    │
    ├── State Snapshot 2
    │
    └── State Snapshot 3


Thread 002
    │
    ├── State Snapshot 1
    │
    └── State Snapshot 2
```

Thread 是会话标识，State 是会话中的运行状态。

一个 Thread 可以随着多次调用不断产生新的状态版本。

但是，仅仅指定 `thread_id` 还不够。

如果没有配置 Checkpointer，Agent 就没有可用的持久化机制来保存和恢复这些状态。

## 四、Checkpointer：状态持久化机制

### 4.1 什么是 Checkpointer？

Checkpointer 是 LangGraph 提供的状态持久化机制。

它负责将 Agent 执行过程中的 State 保存为 Checkpoint（检查点）。

可以理解为：

```text
Agent 执行
    ↓
State 更新
    ↓
Checkpointer
    ↓
保存 Checkpoint
    ↓
后续调用恢复状态
```

例如：

```text
Thread: conversation-001

Checkpoint 1：
messages = [用户消息 1, AI 回复 1]

Checkpoint 2：
messages = [用户消息 1, AI 回复 1, 用户消息 2, AI 回复 2]

Checkpoint 3：
messages = [..., 用户消息 3, AI 回复 3]
```

这样，即使一次 Agent 调用已经结束，后续仍然可以继续使用之前保存的状态。

### 4.2 为什么需要 Checkpointer？

它主要解决几个问题：

1. 多轮对话：保存之前的消息历史。
2. 中断恢复：任务暂停后可以继续执行。
3. 故障恢复：在合适的检查点恢复执行。
4. 状态检查：查看某个 Thread 的历史状态。
5. 时间旅行：访问历史检查点，支持状态回溯等操作。

Checkpointer 不只是一个聊天记录存储工具，它保存的是图执行状态。

### 4.3 InMemorySaver

LangGraph 提供了内存检查点实现：

```python
from langgraph.checkpoint.memory import InMemorySaver
```

使用方式：

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


agent = create_agent(
    model="openai:gpt-4.1",
    tools=[],
    checkpointer=InMemorySaver()
)
```

这里：

- `create_agent` 创建 Agent。
- `checkpointer` 指定状态持久化实现。
- `InMemorySaver` 将检查点保存在当前进程的内存中。

它适合学习、测试和简单开发场景。

但需要注意：

**InMemorySaver 不是生产级持久化方案。**

应用进程重启后，内存中的检查点会丢失。

### 4.4 使用 thread_id 实现多轮对话

现在完整实现一个多轮对话。

第一轮：

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


agent = create_agent(
    model="openai:gpt-4.1",
    tools=[],
    checkpointer=InMemorySaver()
)

config = {
    "configurable": {
        "thread_id": "conversation-001"
    }
}

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "我叫张三。"
            }
        ]
    },
    config=config
)

print(result["messages"][-1].content)
```

第二轮：

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "我叫什么？"
            }
        ]
    },
    config=config
)

print(result["messages"][-1].content)
```

第二轮仍然使用：

```python
"thread_id": "conversation-001"
```

因此 Agent 能够恢复之前的消息历史。

模型就可以根据上一轮对话回答：

```text
你叫张三。
```

### 4.5 不同 Thread 之间互相隔离

再创建一个新的 Thread：

```python
another_config = {
    "configurable": {
        "thread_id": "conversation-002"
    }
}
```

调用：

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "我叫什么？"
            }
        ]
    },
    config=another_config
)
```

由于这是一个新的 Thread，Agent 不会自动获得 `conversation-001` 中的消息历史。

这就实现了会话之间的状态隔离。

## 五、生产环境中的 Checkpointer

前面的 `InMemorySaver` 只适合开发和测试。

生产环境通常需要使用数据库持久化检查点。

LangGraph 提供了多种 Checkpointer 实现，例如：

| 实现 | 存储位置 | 适用场景 |
|---|---|---|
| InMemorySaver | 进程内存 | 学习、测试 |
| SqliteSaver | SQLite | 本地开发、小型应用 |
| PostgresSaver | PostgreSQL | 生产环境 |
| AsyncPostgresSaver | PostgreSQL | 异步应用 |

### 5.1 PostgreSQL Checkpointer

安装依赖：

```bash
pip install -U langgraph langgraph-checkpoint-postgres "psycopg[binary,pool]"
```

使用同步版本：

```python
from langgraph.checkpoint.postgres import PostgresSaver


DB_URI = (
    "postgresql://postgres:password"
    "@localhost:5432/langgraph"
    "?sslmode=disable"
)

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()

    agent = create_agent(
        model="openai:gpt-4.1",
        tools=[],
        checkpointer=checkpointer
    )

    config = {
        "configurable": {
            "thread_id": "conversation-001"
        }
    }

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "你好"
                }
            ]
        },
        config=config
    )
```

这里的 `setup()` 用于初始化 Checkpointer 所需的数据表和索引。

实际生产环境中，还需要根据应用生命周期管理数据库连接，不应在每次请求时反复初始化连接池。

如果使用异步应用，可以选择 `AsyncPostgresSaver`，并配合异步数据库连接使用。

### 5.2 Checkpointer 保存的是什么？

一个常见误区是认为 Checkpointer 只保存聊天记录。

实际上，它保存的是图执行状态的检查点，可能包括：

- Agent State。
- 消息历史。
- 工具执行过程中的状态数据。
- 图执行位置和恢复所需的元数据。
- 检查点版本信息。

因此，它更接近一个执行状态持久化系统，而不只是一个聊天记录表。

## 六、短期记忆与长期记忆

现在我们已经掌握了：

- State：保存当前执行状态。
- Thread：标识一条会话。
- Checkpointer：持久化当前 Thread 的状态。

这几个概念主要解决的是短期记忆。

但还有一个问题：

如果用户结束当前会话，重新创建一个 Thread，Agent 是否还能记住之前的信息？

默认情况下，不会。

因为不同 Thread 的短期状态是隔离的。

如果希望跨会话保存信息，就需要长期记忆。

### 6.1 短期记忆

Short-term Memory 是 Thread 级别的记忆。

例如：

```text
Thread 001

用户：我叫张三。
模型：你好，张三。

用户：我叫什么？
模型：你叫张三。
```

这些信息保存在当前 Thread 的 State 中。

特点：

- 与某条会话关联。
- 通过 Checkpointer 持久化。
- 随着会话持续更新。
- 不会自动共享给其他 Thread。

### 6.2 长期记忆

Long-term Memory 是跨 Thread 的持久化数据。

例如：

```text
用户偏好：

{
    "language": "zh-CN",
    "response_style": "concise",
    "preferred_format": "markdown"
}
```

即使用户开启新的 Thread，也可以读取这些信息。

长期记忆通常用于保存：

- 用户偏好。
- 长期事实。
- 历史信息。
- 跨会话需要复用的数据。

### 6.3 Checkpointer 与 Store 的区别

LangGraph 提供了两种互补的持久化机制：

- Checkpointer：保存某个 Thread 的图执行状态。
- Store：保存跨 Thread 的应用数据。

对比：

| 维度 | Checkpointer | Store |
|---|---|---|
| 保存内容 | 图执行状态快照 | 应用定义的数据 |
| 数据范围 | 单个 Thread | 多个 Thread 之间 |
| 主要用途 | 短期记忆 | 长期记忆 |
| 数据组织 | Checkpoint | Namespace + Key |
| 典型数据 | 消息历史、执行状态 | 用户偏好、长期事实 |

可以用下面的结构理解：

```text
用户
│
├── Thread 001
│   └── Checkpointer
│       └── 对话状态
│
├── Thread 002
│   └── Checkpointer
│       └── 对话状态
│
└── Store
    ├── 用户偏好
    ├── 长期事实
    └── 历史信息
```

它们并不是二选一的关系。

一个 Agent 可以同时使用 Checkpointer 和 Store。

## 七、Store：跨会话数据存储

### 7.1 什么是 Store？

Store 是 LangGraph 提供的长期数据存储抽象。

它可以在不同 Thread 之间保存和读取数据。

例如：

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
```

Store 使用 Namespace 和 Key 来组织数据。

可以理解为：

```text
Namespace
    └── Key
        └── Value
```

例如：

```python
namespace = (
    "users",
    "user-001",
    "preferences"
)

key = "profile"
```

这样就可以将不同用户的数据隔离开来。

### 7.2 写入 Store

```python
store.put(
    namespace,
    "profile",
    {
        "language": "zh-CN",
        "response_style": "concise"
    }
)
```

这里：

- `namespace`：数据所属的命名空间。
- `profile`：数据 Key。
- 最后一个参数：实际保存的数据。

### 7.3 读取 Store

```python
item = store.get(
    namespace,
    "profile"
)

if item:
    print(item.value)
```

读取的数据可以在不同 Thread 中复用。

### 7.4 Store 与 Agent 结合

可以在创建 Agent 时传入 Store：

```python
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore


store = InMemoryStore()

agent = create_agent(
    model="openai:gpt-4.1",
    tools=[],
    store=store
)
```

现在 Agent 就具备了访问长期数据存储的能力。

需要注意：

仅仅传入 Store，并不意味着模型会自动记住所有历史信息。

应用仍然需要决定：

- 什么信息应该被保存。
- 什么时候保存。
- 什么时候读取。
- 哪些信息需要提供给模型。

Store 负责持久化和检索数据，不负责自动判断所有记忆策略。

## 八、Runtime Context：运行时上下文

前面学习的 State 和 Store 都与数据持久化有关。

但 Agent 执行时，还有一些数据并不适合保存到 State 或 Store。

例如：

- 当前用户 ID。
- 用户角色。
- 数据库连接。
- API Key。
- 当前环境。
- 请求级配置。

这些数据通常属于当前运行环境。

LangChain 1.x 将这类信息称为 Runtime Context。

### 8.1 为什么需要 Runtime Context？

假设 Agent 需要调用一个工具。

这个工具需要知道当前用户的 ID，才能执行对应的数据查询。

如果将用户 ID 直接写在 Prompt 中，就会混淆模型输入和应用运行配置。

更合理的方式是：

由应用程序在调用 Agent 时传入 Runtime Context。

### 8.2 定义 Context Schema

可以使用 Python dataclass 定义上下文结构：

```python
from dataclasses import dataclass


@dataclass
class Context:
    user_id: str
    user_role: str
```

这里定义了两个字段：

- `user_id`：当前用户 ID。
- `user_role`：当前用户角色。

### 8.3 在 create_agent 中注册 Context Schema

```python
from langchain.agents import create_agent


agent = create_agent(
    model="openai:gpt-4.1",
    tools=[],
    context_schema=Context
)
```

### 8.4 调用 Agent 时传入 Context

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "你好"
            }
        ]
    },
    context=Context(
        user_id="user-001",
        user_role="admin"
    )
)
```

这样，当前 Agent 执行过程就可以访问这些上下文数据。

### 8.5 在 Tool 中读取 Runtime Context

LangChain 提供了 `ToolRuntime`，让工具能够访问运行时上下文。

例如：

```python
from langchain.tools import tool, ToolRuntime


@tool
def get_current_user(
    runtime: ToolRuntime[Context]
) -> str:
    """获取当前用户信息。"""

    user_id = runtime.context.user_id
    user_role = runtime.context.user_role

    return (
        f"user_id={user_id}, "
        f"user_role={user_role}"
    )
```

创建 Agent：

```python
agent = create_agent(
    model="openai:gpt-4.1",
    tools=[get_current_user],
    context_schema=Context
)
```

调用：

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "获取当前用户信息"
            }
        ]
    },
    context=Context(
        user_id="user-001",
        user_role="admin"
    )
)
```

这里有一个重要设计：

**Runtime Context 是由应用程序提供的运行配置，不应该让模型自行决定用户身份或权限。**

例如，用户角色应该由后端认证和权限系统确定，而不是相信模型从用户输入中推断出来的角色。

## 九、State、Store、Runtime Context 的区别

到这里，我们已经接触了三种不同的数据来源。

它们很容易混淆。

可以从数据生命周期和使用目的来区分。

| 维度 | State | Store | Runtime Context |
|---|---|---|---|
| 主要用途 | 当前执行状态 | 跨会话持久数据 | 当前运行配置 |
| 数据范围 | Thread | 跨 Thread | 当前运行 |
| 是否持久化 | 配合 Checkpointer | 由 Store 实现 | 通常不作为记忆持久化 |
| 典型数据 | 消息、工具结果 | 用户偏好、长期事实 | 用户 ID、角色、连接 |
| 主要访问方式 | Agent State | Store API | Runtime Context |

可以记住：

```text
State
    当前会话正在发生什么？

Store
    跨会话需要长期保留什么？

Runtime Context
    当前这次运行需要哪些外部配置？
```

从整体架构看：

```mermaid
flowchart TD
    A[Agent 执行] --> B[Context 管理]

    B --> C[State]
    B --> D[Store]
    B --> E[Runtime Context]

    C --> F[Checkpointer]
    F --> G[Thread 级状态持久化]

    D --> H[跨 Thread 长期数据]

    E --> I[当前运行配置]
```

这三类数据共同构成 Agent 的上下文基础。

## 十、上下文管理：不是保存越多越好

到这里，我们已经知道如何保存消息和状态。

但还有一个重要问题：

如果一个 Thread 持续运行，消息历史不断增长，会发生什么？

例如：

```text
第一轮：10 条消息
第二轮：20 条消息
第三轮：50 条消息
第四轮：100 条消息
...
```

如果每次调用模型都把全部消息发送过去，就可能出现：

- 超出模型上下文窗口。
- Token 消耗不断增加。
- 请求延迟变高。
- 历史信息过多，影响模型判断。
- 无关内容干扰当前任务。

因此：

**持久化不等于无限制地把所有历史内容都传给模型。**

我们需要区分两个概念：

- State 管理：决定哪些数据需要保存。
- Context Engineering：决定当前模型调用应该获得哪些信息。

### 10.1 消息裁剪

最直接的方式是只保留最近的部分消息。

例如：

```text
原始消息：

M1 → M2 → M3 → M4 → M5 → M6 → M7

裁剪后：

M1 → M5 → M6 → M7
```

其中 M1 可以是必要的初始上下文，后面只保留最近的消息。

LangChain 可以通过 Middleware 在模型调用前处理消息。

例如，使用 `before_model`：

```python
from typing import Any
from langchain.agents import create_agent
from langchain.agents.middleware import before_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import RemoveMessage


@before_model
def trim_messages(state, runtime) -> dict[str, Any] | None:
    messages = state["messages"]

    if len(messages) <= 5:
        return None

    recent_messages = messages[-4:]

    return {
        "messages": [
            RemoveMessage(id=message.id)
            for message in messages[:-4]
        ]
    }


agent = create_agent(
    model="openai:gpt-4.1",
    tools=[],
    middleware=[trim_messages],
    checkpointer=InMemorySaver()
)
```

这里展示的是一种简化的裁剪思路。

生产环境中，不能简单地随意删除消息，尤其要注意：

- System Message 是否需要保留。
- Tool Call 与 ToolMessage 是否完整配对。
- 多模态消息是否能够正确处理。
- 是否需要保留任务关键结果。

裁剪策略应根据消息结构和模型上下文限制设计。

### 10.2 消息摘要

如果历史对话很长，直接删除旧消息可能丢失重要信息。

另一种方式是对旧消息进行摘要。

例如：

```text
原始历史：

M1：我喜欢使用 Python。
M2：我正在学习 LangChain。
M3：我希望示例尽量简单。
M4：我正在学习 Agent。
M5：我希望了解 Checkpointer。
```

摘要：

```text
用户正在学习 Python 和 LangChain。
偏好简单、抽象的技术示例。
当前学习主题是 Agent 状态管理。
```

然后：

```text
摘要 + 最近消息
```

一起提供给模型。

这样可以在降低上下文长度的同时保留重要信息。

### 10.3 使用 SummarizationMiddleware

LangChain 1.x 提供了 `SummarizationMiddleware`，用于在消息历史达到指定条件时进行摘要管理。

示例：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware


agent = create_agent(
    model="openai:gpt-4.1",
    tools=[],
    middleware=[
        SummarizationMiddleware(
            model="openai:gpt-4.1",
            trigger=("tokens", 4000),
            keep=("messages", 20)
        )
    ]
)
```

这里：

- `trigger`：达到指定条件时触发摘要。
- `keep`：摘要后保留的消息范围。
- `model`：执行摘要的模型。

具体配置应结合当前 LangChain 版本和模型上下文窗口进行调整。

需要注意，摘要本身也可能丢失细节，因此不能把摘要当成原始历史的完整替代品。

## 十一、完整架构：Agent 的状态与上下文管理

现在把前面所有概念放在一起。

```mermaid
flowchart TB
    U[用户请求] --> A[Agent]

    subgraph RUNTIME[Agent Runtime]
        A --> S[State]
        A --> C[Runtime Context]
        A --> M[Model Context]
        A --> T[Tools]

        S --> CP[Checkpointer]
        CP --> DB[(持久化存储)]

        T --> S
        T --> ST[Store]
        ST --> DB2[(长期数据存储)]

        S --> M
        ST --> M
        C --> M
    end

    M --> LLM[LLM]
    LLM --> A

    CP -. thread_id .-> TH[Thread]
```

可以把它分成四个层次：

**第一层：执行状态**

由 State 保存当前 Agent 的消息、工具结果和执行数据。

**第二层：会话持久化**

由 Checkpointer 保存 Thread 的状态快照，使 Agent 可以在后续调用中恢复状态。

**第三层：长期数据**

由 Store 保存跨 Thread 的长期数据。

**第四层：运行时上下文**

由 Runtime Context 提供当前执行所需的用户信息、权限和外部配置。

它们之间的关系可以总结为：

```text
State
  ↓
Checkpointer
  ↓
Thread 状态持久化

Store
  ↓
跨 Thread 长期数据

Runtime Context
  ↓
当前运行配置

Context Engineering
  ↓
选择、组织并提供模型真正需要的信息
```

## 十二、本篇总结

本篇学习了 LangChain Agent 状态管理与上下文管理的核心知识。

需要掌握以下内容：

1. State：保存 Agent 当前运行状态。
2. Messages：State 中最重要的组成部分之一。
3. Reducer：定义 State 更新时的数据合并规则。
4. Thread：标识一条持续的会话。
5. `thread_id`：指定当前 Agent 调用属于哪条会话。
6. Checkpointer：持久化和恢复 Thread 的执行状态。
7. InMemorySaver：基于内存的检查点实现。
8. PostgresSaver：基于 PostgreSQL 的检查点实现。
9. Store：保存跨 Thread 的长期数据。
10. Runtime Context：向当前 Agent 运行过程提供配置和上下文。
11. Context Engineering：决定模型每次调用应该获得哪些信息。
12. 消息裁剪与摘要：控制上下文长度，避免历史消息无限增长。

最重要的是理解这三个问题：

- **State 和 Checkpointer 解决的是 Agent 当前会话如何保存和恢复。**
- **Store 解决的是跨会话的数据如何长期保存和复用。**
- **Context Engineering 解决的是每次模型调用应该看到什么。**

它们不是同一个概念，也不能互相替代。

## 参考资料

- [LangChain 官方文档：Short-term Memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain 官方文档：Context Engineering](https://docs.langchain.com/oss/python/langchain/context-engineering)
- [LangGraph 官方文档：Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph 官方文档：Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointing)
- [LangGraph 官方文档：Stores](https://docs.langchain.com/oss/python/langgraph/stores)

---

**下一篇：LangChain Middleware——Agent 中间件机制**

下一篇将进入 Agent 的扩展机制，重点讲解 Middleware 的生命周期、`before_model`、`after_model`、`wrap_model_call`、`wrap_tool_call`，以及如何在不修改 Agent 核心执行逻辑的情况下扩展能力。