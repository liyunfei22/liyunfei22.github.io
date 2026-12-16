---
title: "RAG 多轮对话：对话历史、Query Rewrite 与上下文管理"
pubDatetime: 2026-09-27T10:00:00+08:00
description: "RAG 系列第 9 篇：让 RAG 支持多轮对话，Query Rewrite 查询改写、对话历史保存，以及完整的多轮 RAG 架构。"
tags: [RAG]
---
## 一、为什么 RAG 需要支持多轮对话？

上一篇我们已经实现了一个完整的 RAG Chain：

```text
用户问题
   ↓
Retriever
   ↓
相关文档
   ↓
Prompt
   ↓
LLM
   ↓
最终答案
```

这个流程可以完成一次性问答，但还存在一个问题：它没有真正理解对话上下文。

例如：

```text
用户：什么是 Python？

AI：Python 是一种高级编程语言，支持面向对象编程。

用户：它支持异步编程吗？

AI：支持，可以使用 asyncio 实现异步编程。

用户：那它和多线程有什么区别？
```

最后一个问题中的「它」，实际上指的是 Python 的异步编程机制。

如果系统只把最后一句话交给 Retriever：

```text
那它和多线程有什么区别？
```

检索器就很难准确理解用户想查询什么。

因此，多轮 RAG 需要解决两个问题：

1. **对话记忆：** 保存之前的用户问题和 AI 回答。
2. **上下文检索：** 根据对话历史，将当前问题转换成独立、完整的检索查询。

这两个能力共同构成了 Conversational RAG（对话式 RAG）的基础。

## 二、对话历史是什么？

对话历史（Chat History）就是一段会话中，用户与模型之间的消息记录。

例如：

```python
chat_history = [
    HumanMessage(
        content="什么是 Python？"
    ),
    AIMessage(
        content="Python 是一种高级编程语言。"
    ),
    HumanMessage(
        content="它支持异步编程吗？"
    ),
    AIMessage(
        content="支持，可以使用 asyncio。"
    ),
]
```

LangChain 使用 Message 对象表达不同角色的消息。

常见类型：

| 类型 | 含义 |
|---|---|
| `HumanMessage` | 用户消息 |
| `AIMessage` | AI 消息 |
| `SystemMessage` | 系统指令 |
| `ToolMessage` | 工具执行结果 |

导入方式：

```python
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)
```

对话历史的核心作用是让模型获得当前问题之外的上下文。

但这里需要注意：

**保存对话历史，不等于每次检索都应该把完整历史交给 Retriever。**

对话历史主要用于理解上下文，而检索阶段通常需要一个清晰、独立的问题。

## 三、为什么不能直接使用完整对话历史检索？

假设有以下对话：

```text
用户：什么是 Python？

AI：Python 是一种高级编程语言。

用户：它支持异步编程吗？

AI：支持，可以使用 asyncio。

用户：那它和多线程有什么区别？
```

如果直接把所有历史消息拼接起来：

```text
什么是 Python？
Python 是一种高级编程语言。
它支持异步编程吗？
支持，可以使用 asyncio。
那它和多线程有什么区别？
```

然后将整段文本交给 Embedding 模型进行向量检索，会产生一些问题：

- 历史问题可能干扰当前问题。
- AI 的回答可能引入额外信息。
- 当前问题的重点不够突出。
- 历史内容越长，检索查询越复杂。

因此，更合理的方式是：

**先理解对话历史，再将当前问题改写成一个独立查询。**

这个过程称为 Query Rewrite。

## 四、Query Rewrite：查询改写

Query Rewrite 的中文通常称为查询改写。

它的作用是：

根据当前问题和对话历史，生成一个脱离历史也能独立理解的查询。

例如：

输入：

```text
历史对话：

用户：什么是 Python？

AI：Python 是一种高级编程语言。

用户：它支持异步编程吗？

AI：支持，可以使用 asyncio。

当前问题：

那它和多线程有什么区别？
```

经过 Query Rewrite：

```text
Python 的异步编程机制与多线程有什么区别？
```

这样，Retriever 就可以根据完整查询进行检索。

### 1. Query Rewrite 的执行流程

```mermaid
flowchart TD
    A[对话历史] --> C[Query Rewrite]
    B[当前用户问题] --> C
    C --> D[独立检索查询]
    D --> E[Retriever]
    E --> F[相关 Documents]
```

需要注意：

Query Rewrite 的目标不是回答用户问题，而是生成更适合检索的查询。

### 2. Query Rewrite 的 Prompt

可以使用下面的 Prompt：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder

rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
你是一个查询改写助手。

根据对话历史和当前问题，
将当前问题改写成一个独立、完整的检索查询。

要求：
1. 保留当前问题的核心意图。
2. 补充历史对话中必要的指代信息。
3. 不要回答用户的问题。
4. 不要引入历史中不存在的信息。
5. 如果当前问题已经完整，不需要改写，直接返回原问题。
6. 只输出改写后的查询。
"""
    ),
    MessagesPlaceholder(
        variable_name="chat_history"
    ),
    (
        "human",
        "{input}"
    ),
])
```

这里使用了 `MessagesPlaceholder`。

它可以在 Prompt 中插入一组消息，而不是将所有历史消息拼接成一个普通字符串。

例如：

```python
messages = rewrite_prompt.invoke({
    "chat_history": chat_history,
    "input": "那它和多线程有什么区别？",
})
```

最终 Prompt 会包含：

- 系统改写规则。
- 历史对话消息。
- 当前用户问题。

### 3. 调用模型执行改写

```python
from langchain_core.output_parsers import StrOutputParser

rewrite_chain = (
    rewrite_prompt
    | model
    | StrOutputParser()
)
```

调用：

```python
standalone_query = rewrite_chain.invoke({
    "chat_history": chat_history,
    "input": "那它和多线程有什么区别？",
})
```

预期输出：

```text
Python 的异步编程机制与多线程有什么区别？
```

这里的 `StrOutputParser` 用于将模型输出转换成普通字符串。

到这里，我们就完成了 Query Rewrite。

## 五、将 Query Rewrite 接入 Retriever

前面已经有了：

- `rewrite_chain`：负责查询改写。
- `retriever`：负责文档检索。

接下来将两者连接起来。

执行流程：

```text
当前问题 + 对话历史
        ↓
    Query Rewrite
        ↓
   独立检索查询
        ↓
     Retriever
        ↓
   相关 Documents
```

### 1. 创建检索函数

```python
def retrieve_documents(inputs):

    question = inputs["input"]
    history = inputs.get("chat_history", [])

    # 有历史消息时进行查询改写
    if history:
        search_query = rewrite_chain.invoke({
            "chat_history": history,
            "input": question,
        })
    else:
        search_query = question

    # 使用独立查询执行检索
    documents = retriever.invoke(
        search_query
    )

    return documents
```

这里有一个重要的设计：

如果没有历史消息，就直接使用用户原始问题。

如果存在历史消息，再执行 Query Rewrite。

这样可以避免每次查询都额外调用一次 LLM。

### 2. 为什么需要判断是否存在历史？

例如用户第一次提问：

```text
什么是 Python？
```

这个问题已经足够完整，没有必要让模型再改写一次。

而用户后续提问：

```text
它支持异步编程吗？
```

就需要结合历史补充上下文。

因此，Query Rewrite 并不是每次都必须执行。

## 六、构建支持多轮对话的 RAG Chain

现在需要将检索、Prompt 和模型组合起来。

与上一篇的基础 RAG Chain 相比，这里增加了两个输入：

- `input`：当前用户问题。
- `chat_history`：历史消息。

### 1. 创建对话 Prompt

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
你是一个技术知识助手。

请结合提供的知识库上下文和对话历史回答问题。

要求：
1. 优先依据知识库上下文回答。
2. 可以利用对话历史理解当前问题。
3. 不要编造上下文中不存在的信息。
4. 如果知识库没有相关内容，请明确说明。
"""
    ),
    MessagesPlaceholder(
        variable_name="chat_history"
    ),
    (
        "human",
        """
知识库上下文：

{context}

当前问题：

{input}
"""
    ),
])
```

这里的 `chat_history` 与 `context` 是两个不同的概念：

| 内容 | 来源 | 作用 |
|---|---|---|
| chat_history | 历史消息 | 理解对话上下文 |
| context | Retriever 返回的文档 | 提供知识依据 |
| input | 当前用户问题 | 明确本轮任务 |

不要把历史消息和知识库文档混为一谈。

### 2. 创建 RAG Chain

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)

def format_docs(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


rag_chain = (
    RunnablePassthrough.assign(
        context=(
            RunnableLambda(retrieve_documents)
            | RunnableLambda(format_docs)
        )
    )
    | rag_prompt
    | model
)
```

执行：

```python
response = rag_chain.invoke({
    "input": "那它和多线程有什么区别？",
    "chat_history": chat_history,
})

print(response.content)
```

现在，一个支持历史上下文的 RAG Chain 就完成了。

### 3. 完整执行流程

```mermaid
flowchart TD
    A[当前用户问题] --> B[读取对话历史]
    B --> C{是否存在历史}
    C -->|否| D[使用原始问题]
    C -->|是| E[Query Rewrite]
    E --> F[独立检索查询]
    D --> F
    F --> G[Retriever]
    G --> H[相关 Documents]
    H --> I[格式化上下文]
    I --> J[组合历史与当前问题]
    J --> K[Prompt]
    K --> L[LLM]
    L --> M[生成回答]
```

这里要特别理解：

Query Rewrite 只影响检索查询。

最终回答阶段仍然可以使用原始用户问题和历史消息。

这样既能提高检索准确性，也能保持对话的自然性。

## 七、对话历史如何保存？

目前我们可以手动传入：

```python
{
    "input": "那它和多线程有什么区别？",
    "chat_history": chat_history,
}
```

但是实际应用中，不能要求调用方每次都自己维护历史消息。

通常需要一个会话存储层。

### 1. 使用 Session ID 区分会话

例如：

```text
session_001
    ├── HumanMessage
    ├── AIMessage
    ├── HumanMessage
    └── AIMessage

session_002
    ├── HumanMessage
    └── AIMessage
```

不同 Session 的历史消息必须相互隔离。

可以使用下面的数据结构理解：

```python
conversation_store = {
    "session_001": [],
    "session_002": [],
}
```

每个会话对应一份独立的历史消息列表。

### 2. 简单实现历史管理

```python
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

conversation_store = {}


def get_history(session_id: str):
    return conversation_store.setdefault(
        session_id,
        [],
    )
```

实现一次完整对话：

```python
def chat(session_id: str, question: str):

    history = get_history(session_id)

    # 执行 RAG
    response = rag_chain.invoke({
        "input": question,
        "chat_history": history,
    })

    answer = response.content

    # 保存本轮消息
    history.append(
        HumanMessage(content=question)
    )

    history.append(
        AIMessage(content=answer)
    )

    return answer
```

调用：

```python
print(
    chat(
        "session_001",
        "什么是 Python？",
    )
)

print(
    chat(
        "session_001",
        "它支持异步编程吗？",
    )
)
```

第二次调用时，就可以读取第一次对话产生的历史消息。

这里使用内存字典只是为了展示原理。

进程重启后数据就会丢失，而且不适合多进程部署。

生产环境应该使用持久化存储。

### 3. 生产环境如何存储？

常见方案：

| 存储方式 | 特点 | 适用场景 |
|---|---|---|
| 内存 | 简单、速度快 | 本地开发、测试 |
| Redis | 读写速度快，支持过期时间 | 短期会话历史 |
| MySQL / PostgreSQL | 持久化、方便查询与审计 | 长期会话记录 |
| 专门的消息存储 | 适合大规模消息管理 | 消息量较大的系统 |

一个简单的数据模型：

**conversation**

| 字段 | 说明 |
|---|---|
| id | 会话 ID |
| user_id | 所属用户 |
| title | 会话标题 |
| created_at | 创建时间 |
| updated_at | 更新时间 |

**conversation_message**

| 字段 | 说明 |
|---|---|
| id | 消息 ID |
| conversation_id | 所属会话 |
| role | 消息角色 |
| content | 消息内容 |
| created_at | 创建时间 |

其中：

- `conversation` 用于管理会话。
- `conversation_message` 用于保存消息。

注意：实际系统还需要处理消息顺序、幂等写入、并发请求和权限隔离等问题。

## 八、长对话如何处理？

随着对话持续进行，历史消息会不断增长。

例如：

```text
第 1 轮：100 Tokens
第 2 轮：200 Tokens
第 3 轮：300 Tokens
...
第 50 轮：5000 Tokens
```

如果每次请求都将完整历史发送给模型，就会产生几个问题：

1. Token 消耗不断增加。
2. 模型输入延迟增加。
3. 可能超过模型上下文窗口。
4. 过多历史信息可能干扰当前任务。

因此，需要对历史消息进行管理。

常见方案有三种。

### 1. 滑动窗口（Sliding Window）

只保留最近 N 轮对话。

例如：

```text
完整历史：

第 1 轮
第 2 轮
第 3 轮
第 4 轮
第 5 轮

保留最近 2 轮：

第 4 轮
第 5 轮
```

简单实现：

```python
def trim_history(
    history,
    max_turns: int = 5,
):
    return history[-max_turns * 2:]
```

这里假设每轮由一条 HumanMessage 和一条 AIMessage 组成。

生产环境不能只依赖消息条数，还需要考虑消息 Token 数量以及工具消息的完整性。

### 2. 历史摘要（Conversation Summary）

当历史消息过长时，可以使用 LLM 将较早的对话压缩成摘要。

例如：

原始历史：

```text
用户询问 Python 的基础概念。
用户询问 Python 的异步编程。
用户进一步比较 asyncio 和多线程。
用户询问协程的调度机制。
```

摘要：

```text
当前讨论主题为 Python 并发与异步编程。

已经讨论：
1. Python 基础概念。
2. asyncio 异步编程。
3. asyncio 与多线程的区别。
4. 协程调度机制。
```

后续请求可以使用：

```text
历史摘要 + 最近几轮原始消息
```

这样既保留重要上下文，又能减少 Token 消耗。

### 3. 重要信息提取

并不是所有历史消息都具有相同价值。

可以将历史信息分为：

- 最近消息：保留近期对话。
- 关键事实：提取长期需要的信息。
- 历史摘要：压缩较早的对话。
- 当前任务：保留正在处理的问题。

这比单纯保留最近几轮消息更加灵活。

需要注意：对话摘要是一种有损压缩，可能丢失原始细节。涉及精确数据、原始证据或需要审计的内容时，应保留原始消息记录。

## 九、对话记忆与知识库有什么区别？

这是一个非常重要的概念。

RAG 中至少存在两类不同的信息来源：

1. 对话记忆：当前会话中用户和模型交流过的内容。
2. 知识库：提前加载、切分并建立索引的外部知识文档。

两者的区别：

| 对比 | 对话记忆 | 知识库 |
|---|---|---|
| 数据来源 | 用户与模型的历史交互 | 外部文档 |
| 数据生成时间 | 对话过程中产生 | 通常提前构建 |
| 主要用途 | 理解上下文 | 提供知识依据 |
| 更新方式 | 随对话持续更新 | 通过文档入库更新 |
| 检索方式 | 按会话读取历史 | 向量、关键词等检索 |

它们在 RAG 中可以同时发挥作用。

例如：

```mermaid
flowchart TD
    A[当前用户问题] --> B[上下文处理]

    C[(对话历史)] --> B

    B --> D[Query Rewrite]
    D --> E[知识库 Retriever]

    F[(知识库)] --> E

    E --> G[相关文档]
    G --> H[Prompt]

    B --> H
    H --> I[LLM]
    I --> J[最终回答]
```

对话历史帮助理解用户在问什么。

知识库帮助模型获得可靠的外部知识。

两者解决的是不同问题。

## 十、LangChain 1.x 中的历史管理方式

在学习过程中，可能还会遇到以下 API：

- `RunnableWithMessageHistory`
- `BaseChatMessageHistory`
- `create_history_aware_retriever`

这些接口可以帮助理解早期 LangChain 对话式 RAG 的实现方式，但需要注意当前版本的变化。

### 1. RunnableWithMessageHistory

它曾经是 LCEL 中管理对话历史的常见方式，可以包装一个 Runnable，在执行前读取历史、执行后保存消息。

不过，当前 LangChain Core 文档已经标记它为弃用接口，并建议迁移到 LangGraph 的持久化机制。

因此，新项目不建议将它作为长期架构的核心依赖。

### 2. create_history_aware_retriever

这个方法用于创建历史感知检索器：

```python
from langchain_classic.chains import (
    create_history_aware_retriever,
)
```

它的核心机制是：

- 没有历史消息时，直接使用原始问题检索。
- 有历史消息时，先通过 Prompt 和 LLM 改写查询。
- 再将改写后的查询交给 Retriever。

这个抽象能够帮助理解 Conversational RAG 的执行机制。

但它属于 `langchain_classic` 兼容体系。学习 LangChain 1.x 时，更建议先理解并掌握前面手动组合的方式。

### 3. LangGraph Checkpointer

对于需要持久化会话状态、支持多轮交互的复杂流程，可以使用 LangGraph 的 Checkpointer。

例如：

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
```

在 LangGraph 中，Checkpointer 可以保存图执行状态，并通过 `thread_id` 区分不同会话。

它不仅可以保存消息，还可以保存其他 State 字段。

不过要区分：

**Checkpointer 是工作流状态持久化机制，不等于 RAG 检索器，也不等于知识库。**

对于简单的 RAG Chain，应用层使用数据库管理对话历史也完全可行；对于复杂的多轮 Agent 或状态化工作流，LangGraph Checkpointer 会更合适。

## 十一、完整的多轮 RAG 架构

现在把本篇学习的内容组合起来。

一个完整的多轮 RAG 系统，可以分为以下几个部分：

```mermaid
flowchart TD
    A[用户请求] --> B[会话管理]
    B --> C[读取历史消息]

    C --> D[上下文管理]
    D --> E{是否需要改写}

    E -->|需要| F[Query Rewrite]
    E -->|不需要| G[原始问题]

    F --> H[独立检索查询]
    G --> H

    H --> I[Retriever]
    I --> J[知识库]

    J --> K[相关 Documents]
    K --> L[Context Builder]

    C --> M[对话上下文]
    D --> M

    L --> N[Prompt]
    M --> N
    A --> N

    N --> O[LLM]
    O --> P[最终回答]

    P --> Q[保存本轮消息]
    Q --> R[(会话存储)]
```

可以将整个过程分成四个阶段：

| 阶段 | 主要职责 |
|---|---|
| 会话管理 | 读取和保存对话历史 |
| 上下文处理 | 控制历史长度、提取重要信息 |
| 查询处理 | 根据历史改写当前问题 |
| RAG 执行 | 检索文档、构建上下文、生成答案 |

这就是从一次性 RAG 问答向多轮对话 RAG 演进的基本架构。

## 十二、总结

本文主要学习了 RAG 多轮对话的核心机制。

需要掌握：

1. Chat History 用于保存用户与模型之间的历史消息。
2. `HumanMessage`、`AIMessage` 和 `SystemMessage` 是常见消息类型。
3. 直接使用完整对话历史检索，可能引入噪声。
4. Query Rewrite 根据历史上下文将当前问题改写为独立查询。
5. `MessagesPlaceholder` 可以将历史消息注入 Prompt。
6. 对话历史与知识库是两种不同的数据来源。
7. 可以使用滑动窗口、历史摘要和重要信息提取管理长对话。
8. Session ID 用于区分不同会话。
9. 简单 RAG Chain 可以由应用层负责保存历史；复杂状态化流程可以使用 LangGraph Checkpointer。

最终，多轮 RAG 的核心流程可以概括为：

```text
用户问题
   ↓
读取对话历史
   ↓
上下文处理
   ↓
Query Rewrite
   ↓
Retriever
   ↓
知识库检索
   ↓
Prompt
   ↓
LLM
   ↓
最终回答
   ↓
保存对话历史
```

**理解多轮 RAG 的关键，是区分对话上下文与知识库上下文，并让它们在正确的阶段发挥作用。**

## 参考资料

- [LangChain - Conversational RAG](https://python.langchain.com/docs/tutorials/qa_chat_history/)
- [LangChain - Short-term Memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain - RunnableWithMessageHistory API](https://reference.langchain.com/python/langchain-core/runnables/history/RunnableWithMessageHistory)
- [LangChain - History Aware Retriever](https://reference.langchain.com/python/langchain-classic/chains/history_aware_retriever)
- [LangGraph - Memory](https://langchain-ai.github.io/langgraph/how-tos/memory/add-summary-conversation-history/)