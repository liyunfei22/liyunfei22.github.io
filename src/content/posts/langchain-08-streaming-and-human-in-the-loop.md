---
title: "LangChain 进阶实践：流式输出、人工介入与运行控制"
pubDatetime: 2026-09-21T11:10:00+08:00
description: "LangChain 系列第 8 篇：流式输出与 SSE，HumanInTheLoopMiddleware 人工介入，以及 Interrupt 和 Resume 的暂停恢复机制。"
tags: [LangChain]
---
在前面的文章中，我们已经了解了 LangChain Agent 的基本执行流程、状态管理和 Middleware 机制。

但一个能够在真实环境中运行的 Agent，除了能够调用模型和工具，还需要具备三个重要能力：

1. **流式交互**：执行过程中持续返回模型输出和运行进度，而不是等全部执行结束后才返回结果。
2. **人工介入**：在执行特定操作之前暂停，等待外部人员审批、修改或拒绝。
3. **运行控制**：限制模型调用次数、工具调用次数和图执行步数，避免执行过程失控。

这篇文章围绕这三个方向展开。

> 本文基于 LangChain 1.x 与 LangGraph 当前 API。LangChain Agent 的执行底层由 LangGraph 提供，因此流式、Checkpoint 和 Interrupt 等能力需要结合 LangGraph 的执行模型理解。

---

## 一、Agent 为什么需要流式交互？

先看普通调用的执行方式：

```python
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "分析这组数据"}
    ]
})

print(result)
```

`invoke()` 会等待 Agent 完成整个执行过程，再返回最终结果。

如果 Agent 需要经过多轮模型调用、工具执行和结果整理，调用方可能需要等待较长时间。

这会带来几个问题：

- 用户无法及时看到模型生成的内容。
- 用户无法知道 Agent 当前执行到了哪个阶段。
- 工具执行时间较长时，调用方难以感知进度。
- 前端无法及时展示中间结果。

流式交互的核心就是：**将 Agent 执行过程中产生的事件逐步发送给调用方。**

它不仅可以传输模型生成的 Token，也可以传输 Agent 的节点更新和自定义事件。

## 二、LangChain 的流式输出机制

LangChain Agent 提供了两种常用流式调用方式：

```python
agent.stream(...)
```

同步流式调用。

```python
agent.astream(...)
```

异步流式调用。

对于异步 Web 服务，通常优先考虑 `astream()`，再由接口层将事件转换为 SSE 等传输格式。

### 2.1 三种核心 Stream Mode

LangGraph 提供了多种流式输出模式，其中最常用的是：

| 模式 | 作用 | 适合观察什么 |
|---|---|---|
| `updates` | 输出 Agent 每个执行步骤的状态更新 | Agent 执行进度 |
| `messages` | 输出模型生成的消息块和元数据 | Token 流式内容 |
| `custom` | 输出开发者自定义的数据 | 工具执行进度、业务事件 |

这三种模式关注的层次不同。

**updates：观察 Agent 执行过程**

当 Agent 执行一个步骤后，`updates` 会输出对应节点的状态更新。

例如，一个简单的 Agent 执行过程：

```text
模型节点
  ↓
工具节点
  ↓
模型节点
  ↓
执行结束
```

使用 `updates` 可以观察到模型节点和工具节点分别产生的更新。

```python
from langchain.agents import create_agent

agent = create_agent(
    model="your-model",
    tools=[],
)

for chunk in agent.stream(
    {
        "messages": [
            {"role": "user", "content": "解释一下递归"}
        ]
    },
    stream_mode="updates",
):
    print(chunk)
```

它关注的是 Agent 的执行步骤和状态变化，而不是单纯的文本 Token。

**messages：观察模型生成内容**

如果希望逐步获取模型生成的消息内容，可以使用 `messages`。

```python
for token, metadata in agent.stream(
    {
        "messages": [
            {"role": "user", "content": "解释一下递归"}
        ]
    },
    stream_mode="messages",
):
    print(token)
```

这里返回的是模型消息块及其元数据。

需要注意：

- 一个完整的 AIMessage 可以由多个消息块组成。
- 消息块可能包含文本，也可能包含其他内容。
- Agent 内部不同模型节点产生的消息也可能进入流。
- 工具调用请求同样可能体现在模型消息块中。

因此，不能简单地认为 `messages` 中的每个 Chunk 都是最终展示给用户的普通文本。

**custom：输出自定义事件**

有时我们希望输出的不是模型文本，而是执行进度。

例如：

```text
开始处理
读取数据完成
正在计算
计算完成
```

这类数据可以通过自定义流式事件输出。

在工具或节点中，可以使用 `get_stream_writer()` 获取流式写入器。

```python
from langchain.tools import tool
from langgraph.config import get_stream_writer


@tool
def calculate(value: int) -> int:
    """计算一个整数的平方。"""

    writer = get_stream_writer()

    writer({
        "event": "calculate_started",
        "value": value,
    })

    result = value * value

    writer({
        "event": "calculate_completed",
        "result": result,
    })

    return result
```

调用方可以同时监听状态更新和自定义事件：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "计算 12 的平方"}]},
    stream_mode=["updates", "custom"],
    version="v2",
):
    print(chunk["type"], chunk["data"])
```

在 `version="v2"` 模式下，流式数据统一包装为包含 `type`、`ns` 和 `data` 等字段的结构。

其中：

- `type`：当前流事件类型。
- `ns`：事件所在的图命名空间。
- `data`：事件对应的数据。

### 2.2 多种流式模式组合

实际开发中，不一定只使用一种模式。

例如：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "分析一组数据"}]},
    stream_mode=["messages", "updates", "custom"],
    version="v2",
):
    event_type = chunk["type"]
    data = chunk["data"]

    if event_type == "messages":
        print("模型消息：", data)

    elif event_type == "updates":
        print("执行状态：", data)

    elif event_type == "custom":
        print("自定义事件：", data)
```

这样就可以同时观察：

- 模型生成了什么内容。
- Agent 当前执行到了哪个节点。
- 工具或节点主动上报了什么进度。

### 2.3 stream 与 astream

同步和异步流式调用的核心区别在于调用方式。

同步：

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "解释递归"}]},
    stream_mode="messages",
):
    print(chunk)
```

异步：

```python
async for chunk in agent.astream(
    {"messages": [{"role": "user", "content": "解释递归"}]},
    stream_mode="messages",
):
    print(chunk)
```

在 FastAPI 等异步 Web 框架中，通常使用异步流式接口，避免在异步请求处理中引入不必要的同步阻塞。

---

## 三、流式输出与 SSE 的关系

这里需要区分两个概念：

- LangChain Stream：Agent 内部产生事件的机制。
- SSE：服务端向客户端持续推送数据的一种 HTTP 通信方式。

它们不是同一个东西。

一个典型的数据流转过程：

```mermaid
flowchart LR
    A[用户请求] --> B[Web API]
    B --> C[LangChain Agent]
    C --> D[模型与工具执行]
    D --> E[Stream Events]
    E --> F[事件转换层]
    F --> G[SSE]
    G --> H[前端 EventSource]
    H --> I[界面更新]
```

LangChain 负责产生流式事件，Web 服务负责将事件转换为适合客户端消费的格式。

例如，FastAPI 可以使用 `StreamingResponse`：

```python
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


async def generate_events():
    async for chunk in agent.astream(
        {"messages": [{"role": "user", "content": "解释递归"}]},
        stream_mode=["messages", "updates"],
        version="v2",
    ):
        event = {
            "type": chunk["type"],
            "data": str(chunk["data"]),
        }

        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.get("/stream")
async def stream():
    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
    )
```

这是一个简化示例。生产环境还需要考虑：

- 客户端断开后的生成任务取消。
- 心跳与连接保活。
- 异常事件和结束事件。
- 消息内容的序列化。
- Token 与工具事件的区分。
- 身份认证和访问权限。
- 多实例部署时的连接管理。

**关键理解：LangChain 不负责替你完成完整的 SSE 服务端架构。它提供事件流，应用层负责传输协议和连接生命周期。**

---

## 四、为什么 Agent 需要人工介入？

Agent 可以自主调用工具，但并不是所有工具都适合自动执行。

例如：

- 读取数据：通常可以自动执行。
- 修改文件：可能需要确认。
- 删除资源：可能需要人工审批。
- 执行不可逆操作：可能需要更严格的审批。

如果所有工具都允许 Agent 直接执行，就很难对高风险操作进行控制。

因此，需要一种机制：

1. Agent 生成工具调用请求。
2. 系统判断该工具是否需要人工介入。
3. 如果需要审批，则暂停执行。
4. 将待审批内容返回给外部系统。
5. 人工做出决定。
6. Agent 根据决定继续执行。

这就是 Human-in-the-Loop，简称 HITL。

## 五、HumanInTheLoopMiddleware

LangChain 提供了内置中间件：

```python
HumanInTheLoopMiddleware
```

它可以在工具执行之前拦截工具调用，并根据配置决定是否触发人工审批。

### 5.1 配置人工审批策略

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver


agent = create_agent(
    model="your-model",
    tools=[
        read_data,
        write_file,
        delete_file,
    ],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "read_data": False,
                "write_file": True,
                "delete_file": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "删除操作需要人工审批",
                },
            },
        ),
    ],
    checkpointer=InMemorySaver(),
)
```

这里定义了三种策略：

| 工具 | 策略 | 说明 |
|---|---|---|
| `read_data` | 自动执行 | 不需要审批 |
| `write_file` | 人工审批 | 允许审批、修改、拒绝等决策 |
| `delete_file` | 人工审批 | 只允许批准或拒绝 |

其中：

- `True`：允许全部支持的人工决策。
- `False`：自动执行，不触发人工审批。
- 配置对象：指定允许的决策类型和审批说明。

### 5.2 支持哪些人工决策？

HITL 常见的决策类型包括：

| 决策 | 含义 |
|---|---|
| `approve` | 批准原始工具调用 |
| `edit` | 修改工具参数后执行 |
| `reject` | 拒绝工具调用 |
| `respond` | 由人工直接提供响应，不执行原工具 |

例如，模型生成了一个工具调用：

```python
{
    "name": "write_file",
    "args": {
        "path": "/workspace/demo.txt",
        "content": "hello"
    }
}
```

人工审批时，可以：

- 批准：使用原始参数执行。
- 修改：将写入路径或内容调整后执行。
- 拒绝：不执行工具。
- 直接响应：由人工提供结果，跳过原工具执行。

### 5.3 执行暂停与恢复

人工介入并不是简单地在工具函数内部等待用户输入。

它依赖 LangGraph 的 Interrupt 和 Checkpoint 机制。

当 Agent 触发人工审批时：

- 执行被暂停。
- 当前图状态被 Checkpointer 保存。
- 调用方获得待审批信息。
- 后续可以通过恢复命令继续执行。

HITL 必须配置 Checkpointer，否则无法可靠地保存和恢复暂停时的执行状态。

生产环境应使用持久化 Checkpointer，而不是仅依赖进程内存。

---

## 六、Interrupt 与 Resume：理解暂停和恢复

HITL 是一种常见的人工介入方式，而 `interrupt()` 是 LangGraph 提供的底层暂停机制。

它可以让图执行在指定位置暂停，并等待外部输入。

### 6.1 定义 Interrupt

```python
from langgraph.types import interrupt


def approval_node(state):
    approved = interrupt({
        "type": "approval",
        "message": "是否允许继续执行？",
        "operation": state["operation"],
    })

    return {
        "approved": approved
    }
```

当执行到 `interrupt()` 时：

1. 当前节点暂停。
2. Interrupt 内容返回给调用方。
3. Checkpointer 保存当前执行状态。
4. 图等待外部输入。

这里的 `interrupt()` 不会像普通函数一样立即返回一个用户输入值，而是触发图执行暂停。

### 6.2 配置 Checkpointer

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
```

编译图时配置：

```python
graph = builder.compile(
    checkpointer=checkpointer
)
```

调用时需要提供 `thread_id`：

```python
config = {
    "configurable": {
        "thread_id": "thread-001"
    }
}
```

`thread_id` 用于标识需要恢复的执行线程。

同一个 `thread_id` 可以关联到之前保存的图状态。

### 6.3 恢复执行

当外部系统获得人工审批结果后，可以通过 `Command(resume=...)` 恢复：

```python
from langgraph.types import Command

result = graph.invoke(
    Command(
        resume={
            "approved": True
        }
    ),
    config=config,
)
```

恢复时，传入的 `resume` 值会成为之前 `interrupt()` 调用的返回值。

例如：

```python
approved = interrupt({
    "message": "是否允许继续执行？"
})
```

恢复后：

```python
approved == {"approved": True}
```

节点就可以根据人工决策继续执行后续逻辑。

### 6.4 一个容易混淆的地方

普通调用：

```python
graph.invoke(
    {"messages": [...]},
    config=config,
)
```

表示向图提交新的输入。

恢复调用：

```python
graph.invoke(
    Command(resume={"approved": True}),
    config=config,
)
```

表示恢复之前暂停的执行。

它们不是同一种操作。

尤其要注意：

- 恢复时必须使用原来的 `thread_id`。
- 必须使用能够读取之前状态的