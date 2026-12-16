---
title: "LangChain 从入门到掌握（07）：Middleware——Agent 中间件机制与执行流程控制"
pubDatetime: 2026-12-16T11:00:00+08:00
description: "LangChain 系列第 7 篇：Middleware 的生命周期、两类 Hooks 和组合机制，用它控制 Agent 的执行流程。"
tags: [LangChain]
---
## 一、为什么 Agent 需要 Middleware？

前面我们学习了 LangChain Agent 的基本执行流程：

```text
用户输入
   ↓
Agent 调用模型
   ↓
模型判断是否需要工具
   ↓
执行工具
   ↓
工具结果返回模型
   ↓
模型生成最终回答
```

随着 Agent 功能不断增加，我们会遇到一些新的需求：

- 每次调用模型之前，需要检查消息数量。
- 模型调用失败时，需要自动重试。
- 每次工具执行之前，需要验证参数。
- 某些工具调用需要人工确认。
- 不同用户需要使用不同的模型。
- 每次模型调用结束后，需要记录 Token 使用量。
- Agent 执行结束后，需要执行日志记录和结果处理。

如果直接修改 Agent 的执行逻辑，就会让核心代码不断增加条件判断。

例如：

```python
def execute_agent():
    # 检查用户权限
    # 检查消息数量
    # 处理 Prompt
    # 调用模型
    # 记录 Token
    # 执行工具
    # 处理工具异常
    # 保存日志
    # 返回结果
    pass
```

随着需求增加，这个函数会变得越来越复杂。

更合理的方式是将这些通用逻辑从 Agent 核心执行流程中拆分出来，在指定执行节点进行拦截和扩展。

这就是 Middleware（中间件）要解决的问题。

**Middleware 是一种在 Agent 执行生命周期中的特定位置插入自定义逻辑的扩展机制。**

它可以观察、修改甚至控制 Agent 的执行过程，而不需要重新实现整个 Agent。

## 二、Middleware 的核心设计

在 LangChain 1.x 中，Middleware 主要提供两类 Hook：

1. Node-style Hooks：在指定生命周期节点执行逻辑。
2. Wrap-style Hooks：包装模型调用或工具调用，控制被包装操作的执行。

它们解决的问题不一样。

### 2.1 Node-style Hooks

Node-style Hooks 在 Agent 执行到指定节点时触发。

主要包括：

| Hook | 执行时机 | 常见用途 |
|---|---|---|
| `before_agent` | Agent 开始执行之前 | 初始化、前置检查 |
| `before_model` | 每次调用模型之前 | 消息裁剪、状态检查 |
| `after_model` | 每次模型返回之后 | 结果检查、状态更新 |
| `after_agent` | Agent 执行结束之后 | 日志、清理、结果处理 |

它们的特点是：

- 在固定生命周期节点执行。
- 可以读取当前 State。
- 可以读取 Runtime Context。
- 可以返回 State 更新。
- 部分 Hook 可以通过跳转配置改变执行路径。

例如：

```text
Agent 开始
    ↓
before_agent
    ↓
Agent Loop
    ↓
before_model
    ↓
Model
    ↓
after_model
    ↓
Tools（如果需要）
    ↓
再次进入 Agent Loop
    ↓
after_agent
    ↓
结束
```

其中 `before_model` 和 `after_model` 会随着 Agent 的模型调用循环重复执行。

### 2.2 Wrap-style Hooks

Wrap-style Hooks 与 Node-style Hooks 不同。

它们不是简单地在某个节点执行一段逻辑，而是将原有操作包装起来。

主要包括：

| Hook | 包装对象 | 常见用途 |
|---|---|---|
| `wrap_model_call` | 模型调用 | 重试、缓存、模型切换 |
| `wrap_tool_call` | 工具调用 | 参数检查、权限验证、异常处理 |

它的核心思想是：

```text
Middleware
    ↓
执行自定义逻辑
    ↓
调用 handler
    ↓
执行原始操作
    ↓
获取执行结果
    ↓
执行后置逻辑
    ↓
返回结果
```

其中 `handler` 代表被包装的原始执行过程。

Middleware 可以决定：

- 是否调用 handler。
- 调用 handler 之前是否修改请求。
- 调用 handler 之后是否修改结果。
- 是否捕获异常并进行重试。
- 是否直接返回缓存结果。

因此，Wrap-style Hook 的控制能力比普通生命周期 Hook 更强。

## 三、理解 Middleware 的完整生命周期

先把所有 Hook 放到同一条执行链中。

```mermaid
flowchart TD
    A([Agent Start]) --> B[before_agent]
    B --> C[before_model]
    C --> D[wrap_model_call]
    D --> E[Model]
    E --> F[after_model]
    F --> G{是否需要工具}
    G -->|是| H[wrap_tool_call]
    H --> I[执行 Tool]
    I --> C
    G -->|否| J[after_agent]
    J --> K([Agent End])
```

这个图描述了主要的执行关系。

需要注意：

- `before_agent`：一次 Agent 调用通常执行一次。
- `before_model`：每次模型调用前执行。
- `wrap_model_call`：包装每次模型调用。
- `after_model`：每次模型返回后执行。
- `wrap_tool_call`：包装每次工具执行。
- `after_agent`：Agent 完成后执行一次。

实际执行还可能受到 Middleware 跳转、工具直接返回和异常等情况影响。

## 四、创建 Middleware 的两种方式

LangChain 1.x 支持两种常见的自定义 Middleware 方式：

1. 装饰器方式。
2. 类继承方式。

### 4.1 装饰器方式

装饰器适合简单、独立的 Hook。

例如：

```python
from langchain.agents.middleware import before_model


@before_model
def log_before_model(state, runtime):
    print("即将调用模型")
```

注册：

```python
agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        log_before_model
    ]
)
```

这样每次 Agent 调用模型之前，都会执行 `log_before_model`。

### 4.2 类继承方式

如果一个 Middleware 包含多个 Hook，或者需要自己的配置参数，可以使用类继承。

```python
from langchain.agents.middleware import AgentMiddleware


class LoggingMiddleware(AgentMiddleware):

    def before_agent(self, state, runtime):
        print("Agent 开始执行")

    def before_model(self, state, runtime):
        print("即将调用模型")

    def after_model(self, state, runtime):
        print("模型调用完成")

    def after_agent(self, state, runtime):
        print("Agent 执行结束")
```

注册：

```python
agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        LoggingMiddleware()
    ]
)
```

两种方式的区别：

| 对比 | 装饰器 | 类继承 |
|---|---|---|
| 适用场景 | 单个 Hook | 多个 Hook |
| 配置能力 | 简单 | 更灵活 |
| 状态管理 | 可以通过外部机制实现 | 可以组合自定义状态 |
| 代码组织 | 函数 | 类 |
| 复用方式 | 函数复用 | 实例化和继承 |

实际开发中，可以根据复杂度选择，不需要所有 Middleware 都写成类。

## 五、Node-style Hooks 实战

接下来通过几个简单的例子，理解生命周期 Hook 的使用方式。

### 5.1 before_agent：Agent 执行前

`before_agent` 在一次 Agent 调用开始时执行。

例如：

```python
from langchain.agents.middleware import before_agent


@before_agent
def log_agent_start(state, runtime):
    print("Agent 开始执行")
```

注册：

```python
agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        log_agent_start
    ]
)
```

适合用于：

- 初始化执行信息。
- 记录请求开始时间。
- 前置条件检查。
- 初始化部分 State 数据。

需要注意，`before_agent` 主要用于 Agent 级别的前置处理，不应该将它与每次模型调用之前执行的 `before_model` 混淆。

### 5.2 before_model：模型调用前

`before_model` 是非常常用的 Hook。

它在 Agent 每次调用模型之前执行。

例如：

```python
from langchain.agents.middleware import before_model


@before_model
def log_before_model(state, runtime):
    messages = state["messages"]

    print("当前消息数量：", len(messages))
```

可以使用它完成：

- 消息数量检查。
- 上下文裁剪。
- 模型调用前的数据准备。
- 自定义 State 更新。

例如，更新一个执行计数：

```python
from typing import Any
from typing_extensions import NotRequired

from langchain.agents.middleware import (
    before_model,
    AgentState
)


class CustomState(AgentState):
    model_call_count: NotRequired[int]


@before_model
def count_model_calls(state, runtime) -> dict[str, Any]:
    return {
        "model_call_count": state.get("model_call_count", 0) + 1
    }
```

注册：

```python
agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        count_model_calls
    ],
    state_schema=CustomState
)
```

每次进入模型调用之前，计数都会增加。

这里需要理解：

**Node-style Hook 通过返回字典更新 Agent State，而不是直接修改传入的 State 对象。**

具体字段如何合并，由 State 对应的 Reducer 决定。

### 5.3 after_model：模型调用后

`after_model` 在模型返回之后执行。

例如：

```python
from langchain.agents.middleware import after_model


@after_model
def log_after_model(state, runtime):
    message = state["messages"][-1]

    print("模型返回内容：", message.content)
```

适合用于：

- 记录模型响应。
- 检查模型输出。
- 检查模型是否提出工具调用。
- 更新模型调用相关的状态。
- 对模型结果进行后置处理。

例如：

```python
@after_model
def inspect_tool_calls(state, runtime):
    message = state["messages"][-1]

    if getattr(message, "tool_calls", None):
        print("模型请求调用工具")
    else:
        print("模型没有请求工具")
```

注意：这个 Hook 观察的是模型返回结果，不是工具执行结果。

如果需要拦截工具执行，应该考虑 `wrap_tool_call`。

### 5.4 after_agent：Agent 执行结束后

`after_agent` 在 Agent 执行循环结束之后执行。

例如：

```python
from langchain.agents.middleware import after_agent


@after_agent
def log_agent_finish(state, runtime):
    print("Agent 执行完成")
```

适合用于：

- 记录最终执行状态。
- 统计本次执行信息。
- 清理临时资源。
- 对最终状态进行后处理。

它与 `after_model` 的区别：

- `after_model`：每次模型调用完成后执行。
- `after_agent`：整个 Agent 执行完成后执行。

## 六、Wrap-style Hooks 实战

接下来学习两个更重要的 Hook：

- `wrap_model_call`
- `wrap_tool_call`

它们是实现模型重试、动态切换、工具权限控制等能力的关键。

### 6.1 wrap_model_call：包装模型调用

先看最简单的形式：

```python
from langchain.agents.middleware import (
    wrap_model_call,
    ModelRequest
)


@wrap_model_call
def log_model_call(request, handler):
    print("开始调用模型")

    response = handler(request)

    print("模型调用完成")

    return response
```

注册：

```python
agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        log_model_call
    ]
)
```

这里的 `handler(request)` 就是真正执行模型调用的入口。

整个过程：

```text
wrap_model_call
       ↓
打印开始日志
       ↓
handler(request)
       ↓
执行模型调用
       ↓
获得 ModelResponse
       ↓
打印结束日志
       ↓
返回 ModelResponse
```

与 `before_model` 和 `after_model` 相比，`wrap_model_call` 能够控制模型调用本身。

例如，它可以在调用前修改请求，也可以在调用失败时进行重试。

### 6.2 使用 wrap_model_call 实现重试

模型调用可能因为网络错误、服务暂时不可用等原因失败。

可以在 Middleware 中增加重试逻辑：

```python
from langchain.agents.middleware import wrap_model_call


@wrap_model_call
def retry_model_call(request, handler):

    max_retries = 3

    for attempt in range(max_retries):
        try:
            return handler(request)

        except Exception:
            if attempt == max_retries - 1:
                raise
```

这里的逻辑：

1. 最多尝试三次。
2. 每次调用 handler 执行模型请求。
3. 如果执行成功，直接返回。
4. 如果失败，继续尝试。
5. 超过次数后，向上抛出异常。

这是一个简化的同步示例。

生产环境中还需要考虑：

- 只重试可恢复错误。
- 使用指数退避。
- 增加随机抖动，避免集中重试。
- 区分超时、限流和认证错误。
- 避免对不可重试异常重复请求。

### 6.3 wrap_model_call：动态切换模型

假设我们有两个模型：

```python
from langchain_openai import ChatOpenAI


fast_model = ChatOpenAI(
    model="gpt-4.1-mini"
)

powerful_model = ChatOpenAI(
    model="gpt-4.1"
)
```

希望根据当前消息数量动态选择模型。

可以使用 `request.override()` 修改本次模型请求：

```python
from langchain.agents.middleware import wrap_model_call


@wrap_model_call
def dynamic_model(request, handler):

    messages = request.messages

    if len(messages) > 20:
        selected_model = powerful_model
    else:
        selected_model = fast_model

    return handler(
        request.override(
            model=selected_model
        )
    )
```

注册：

```python
agent = create_agent(
    model=fast_model,
    tools=[],
    middleware=[
        dynamic_model
    ]
)
```

这样，同一个 Agent 就可以在运行过程中动态选择模型。

需要注意：

这个例子只是演示动态模型选择机制。生产环境不能简单地把消息数量作为唯一依据，还需要考虑任务复杂度、Token 使用量、模型能力和调用成本。

### 6.4 wrap_tool_call：包装工具执行

现在来看工具调用。

假设有一个工具：

```python
from langchain.tools import tool


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b
```

希望每次执行工具时都记录日志。

可以使用 `wrap_tool_call`：

```python
from langchain.agents.middleware import wrap_tool_call


@wrap_tool_call
def log_tool_call(request, handler):

    print("工具名称：", request.tool_call["name"])

    print("工具参数：", request.tool_call["args"])

    result = handler(request)

    print("工具执行完成")

    return result
```

注册：

```python
agent = create_agent(
    model=model,
    tools=[add],
    middleware=[
        log_tool_call
    ]
)
```

这里的 `request.tool_call` 包含当前工具调用的信息。

而 `handler(request)` 则负责执行实际工具。

流程：

```mermaid
flowchart TD
    A[模型产生工具调用] --> B[wrap_tool_call]
    B --> C[读取工具名称和参数]
    C --> D[执行前置检查]
    D --> E[handler request]
    E --> F[执行实际工具]
    F --> G[获得工具结果]
    G --> H[执行后置逻辑]
    H --> I[返回工具结果]
```

### 6.5 使用 wrap_tool_call 进行参数检查

例如，限制 `add` 工具的输入范围：

```python
from langchain.agents.middleware import wrap_tool_call


@wrap_tool_call
def validate_tool_call(request, handler):

    tool_call = request.tool_call

    if tool_call["name"] == "add":

        args = tool_call["args"]

        if abs(args["a"]) > 1000:
            raise ValueError("参数 a 超出范围")

        if abs(args["b"]) > 1000:
            raise ValueError("参数 b 超出范围")

    return handler(request)
```

这段代码在工具执行之前检查参数。

不过，真实系统中不能只依赖模型参数的类型定义。

即使工具参数经过 Pydantic 校验，业务权限和数据范围仍然需要在服务端再次验证。

## 七、Node-style 与 Wrap-style 的区别

到这里，我们已经学习了两类 Hook。

可以通过下面的表格理解它们的差异：

| 维度 | Node-style | Wrap-style |
|---|---|---|
| 代表 Hook | before_model、after_model | wrap_model_call、wrap_tool_call |
| 执行方式 | 在指定节点执行 | 包装原始操作 |
| 是否有 handler | 没有 | 有 |
| 是否可以跳过原始操作 | 通过控制流跳转等方式 | 可以直接不调用 handler |
| 是否适合重试 | 不适合直接控制底层调用 | 适合 |
| 是否适合缓存 | 不适合直接包装调用 | 适合 |
| 是否适合日志 | 适合 | 适合 |
| 是否适合请求修改 | 可通过状态更新影响后续输入 | 可以直接修改请求 |

可以简单记忆：

- Node-style：在生命周期节点做事情。
- Wrap-style：包住原始操作，控制它如何执行。

## 八、Middleware 的组合机制

一个 Agent 通常不会只使用一个 Middleware。

例如：

```python
agent = create_agent(
    model=model,
    tools=[add],
    middleware=[
        logging_middleware,
        retry_middleware,
        validation_middleware
    ]
)
```

那么多个 Middleware 是如何执行的？

### 8.1 Node-style Hooks 的执行顺序

假设有三个 Middleware：

```text
Middleware A
Middleware B
Middleware C
```

它们的 `before_model` 会按照注册顺序执行：

```text
A.before_model
      ↓
B.before_model
      ↓
C.before_model
      ↓
Model
```

而 `after_model` 会按照相反顺序执行：

```text
Model
   ↓
C.after_model
   ↓
B.after_model
   ↓
A.after_model
```

### 8.2 Wrap-style Hooks 的执行顺序

Wrap-style Hooks 类似多层函数嵌套。

假设注册顺序是：

```python
middleware=[
    middleware_a,
    middleware_b,
    middleware_c
]
```

实际结构可以理解为：

```text
A(
    B(
        C(
            Model
        )
    )
)
```

执行过程：

```text
A 开始
  B 开始
    C 开始
      Model 执行
    C 结束
  B 结束
A 结束
```

第一个 Middleware 是最外层。

因此，它可以观察整个内部执行过程。

这对于日志、重试和缓存等功能非常有用。

### 8.3 为什么需要关注执行顺序？

假设有两个 Middleware：

- RetryMiddleware：处理模型调用失败并重试。
- LoggingMiddleware：记录模型调用。

如果 RetryMiddleware 在外层，LoggingMiddleware 在内层，那么每次重试都会经过日志 Middleware。

如果 LoggingMiddleware 在外层，它可能只观察到整个重试过程的最终结果。

所以，Middleware 的注册顺序不仅影响执行顺序，也会影响功能行为。

## 九、Middleware 如何控制 Agent 执行流程？

除了修改数据和包装操作，Middleware 还可以改变 Agent 的执行路径。

例如：

- 检查消息数量后提前结束。
- 检查某些条件后跳转到工具节点。
- 根据当前状态重新进入模型节点。

LangChain 提供了 `jump_to` 机制。

常见目标包括：

| 目标 | 含义 |
|---|---|
| `model` | 跳转到模型节点 |
| `tools` | 跳转到工具节点 |
| `end` | 结束 Agent 执行 |

使用跳转时，需要通过 `hook_config` 声明允许的目标。

例如：

```python
from typing import Any

from langchain.agents.middleware import (
    before_model,
    hook_config,
    AgentState
)
from langchain.messages import AIMessage


@before_model
@hook_config(
    can_jump_to=["end"]
)
def check_message_limit(
    state: AgentState
) -> dict[str, Any] | None:

    if len(state["messages"]) > 50:
        return {
            "messages": [
                AIMessage("消息数量已达到限制，暂时无法继续执行。")
            ],
            "jump_to": "end"
        }

    return None
```

这里的逻辑：

1. 在模型调用之前检查消息数量。
2. 如果超过限制，生成一条提示消息。
3. 将 `jump_to` 设置为 `end`。
4. Agent 结束当前执行。

这意味着 Middleware 不只是一个前置或后置处理器，还可以参与 Agent 的流程控制。

需要注意，跳转能力取决于 Hook 所声明的目标和当前图执行位置，不能随意跳转到任意节点。

## 十、内置 Middleware

除了自己编写 Middleware，LangChain 1.x 还提供了一些常用的内置 Middleware。

例如：

| Middleware | 作用 |
|---|---|
| `ModelRetryMiddleware` | 模型调用失败时进行重试 |
| `ModelFallbackMiddleware` | 主模型不可用时切换备用模型 |
| `ModelCallLimitMiddleware` | 限制模型调用次数 |
| `ToolRetryMiddleware` | 工具调用失败时进行重试 |
| `HumanInTheLoopMiddleware` | 在指定工具调用前进行人工确认 |
| `SummarizationMiddleware` | 对消息历史进行摘要管理 |
| `ContextEditingMiddleware` | 管理和编辑模型上下文 |
| `PIIMiddleware` | 对个人敏感信息进行检测和处理 |

例如，使用模型调用次数限制：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware


agent = create_agent(
    model=model,
    tools=[add],
    middleware=[
        ModelCallLimitMiddleware(
            thread_limit=10,
            run_limit=5,
            exit_behavior="end"
        )
    ]
)
```

这里：

- `thread_limit`：限制一个 Thread 内的模型调用次数。
- `run_limit`：限制一次 Agent 运行中的模型调用次数。
- `exit_behavior`：达到限制后的处理方式。

具体参数和行为应以所安装的 LangChain 版本为准。

再例如，使用工具重试：

```python
from langchain.agents.middleware import ToolRetryMiddleware


agent = create_agent(
    model=model,
    tools=[add],
    middleware=[
        ToolRetryMiddleware(
            max_retries=3
        )
    ]
)
```

内置 Middleware 可以减少重复开发。

在实际项目中，应该优先评估框架已经提供的能力，再决定是否需要自己实现。

## 十一、Middleware 的工程设计原则

Middleware 不只是一个 API 功能，它也是 Agent 工程化的重要组成部分。

在实际开发中，可以从以下几个方向组织。

### 11.1 观察与日志

负责记录 Agent 的执行过程：

- Agent 开始和结束。
- 模型调用次数。
- 模型响应时间。
- 工具调用信息。
- 异常信息。

### 11.2 安全与权限

负责执行前置安全检查：

- 用户权限验证。
- 工具调用权限。
- 工具参数校验。
- 敏感操作限制。
- 人工确认。

需要注意：隐藏工具或不向模型暴露工具定义，并不等于完成了权限控制。真正的权限检查必须发生在工具执行边界。

### 11.3 模型调用管理

负责模型调用相关的通用逻辑：

- 模型动态选择。
- 模型重试。
- 模型降级。
- 调用次数限制。
- 请求和响应处理。

### 11.4 上下文管理

负责模型调用前的上下文处理：

- 消息裁剪。
- 历史摘要。
- Prompt 动态生成。
- 上下文长度控制。

### 11.5 工具执行管理

负责工具执行过程中的通用能力：

- 工具参数检查。
- 工具执行日志。
- 工具重试。
- 工具异常处理。
- 工具权限控制。

可以形成一个简单的组织结构：

```text
Middleware
│
├── Observability
│   ├── Logging
│   └── Metrics
│
├── Security
│   ├── Permission
│   └── Validation
│
├── Model
│   ├── Retry
│   ├── Fallback
│   └── DynamicModel
│
├── Context
│   ├── Trim
│   └── Summarization
│
└── Tool
    ├── Retry
    ├── Validation
    └── Approval
```

并不是每个功能都必须单独写成一个 Middleware。

关键是让通用执行逻辑与具体任务逻辑分离，避免 Agent 主流程承担过多职责。

## 十二、本篇总结

本篇主要学习了 LangChain Middleware 的设计与运行机制。

需要掌握的知识点：

1. Middleware：在 Agent 生命周期中插入自定义逻辑的扩展机制。
2. Node-style Hooks：在指定执行节点运行逻辑。
3. Wrap-style Hooks：包装模型或工具操作。
4. `before_agent`：Agent 执行前触发。
5. `before_model`：每次模型调用前触发。
6. `after_model`：每次模型调用后触发。
7. `after_agent`：Agent 执行完成后触发。
8. `wrap_model_call`：拦截和控制模型调用。
9. `wrap_tool_call`：拦截和控制工具执行。
10. `handler`：执行被包装的原始操作。
11. `jump_to`：通过 Middleware 控制 Agent 执行路径。
12. Middleware Composition：多个 Middleware 的组合和执行顺序。

最后记住：

```text
Node-style Hooks
    ↓
在生命周期节点执行逻辑

Wrap-style Hooks
    ↓
包装原始操作
    ↓
控制操作的执行过程
```

理解这两种 Hook，就掌握了 LangChain Middleware 的核心设计。

## 参考资料

- [LangChain 官方文档：Custom Middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
- [LangChain 官方文档：Middleware](https://docs.langchain.com/oss/python/langchain/middleware)
- [LangChain Python API Reference：Middleware](https://reference.langchain.com/python/langchain/middleware)
- [LangChain 官方文档：Agents](https://docs.langchain.com/oss/python/langchain/agents)

---

**下一篇：LangChain 进阶实践——流式输出、人工介入与运行控制**

下一篇将学习 Agent 在实际运行中的交互能力，重点讲解 `stream`、`astream`、流式事件、Human-in-the-Loop（HITL）、Interrupt 和恢复执行机制。