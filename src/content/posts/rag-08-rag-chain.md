---
title: "RAG Chain：如何将 Retriever、Prompt 和 LLM 组合成完整应用？"
pubDatetime: 2026-09-26T10:00:00+08:00
description: "RAG 系列第 8 篇：把 Retriever、Prompt 和 LLM 组合成完整 RAG Chain，保留来源信息，并接入 Rerank。"
tags: [RAG]
---
## 一、从 RAG 组件到完整应用

前面的文章中，我们已经学习了 RAG 的核心组件：

| 组件 | 职责 |
|---|---|
| Document Loader | 加载原始文档 |
| Text Splitter | 切分文档 |
| Embeddings | 将文本转换为向量 |
| Vector Store | 存储和检索向量 |
| Retriever | 根据查询检索相关文档 |
| Rerank | 对候选文档重新排序 |

这些组件解决的是独立的技术问题。

但一个完整的 RAG 应用，还需要将它们组合起来：

1. 接收用户问题。
2. 根据问题检索相关文档。
3. 将检索结果组织成上下文。
4. 将问题和上下文填充到 Prompt。
5. 调用 LLM 生成答案。
6. 将答案返回给用户。

这就是 RAG Chain 要完成的事情。

从架构上看：

```mermaid
flowchart TD
    A[用户问题] --> B[Retriever]
    B --> C[相关 Documents]
    C --> D[上下文格式化]
    A --> E[Prompt]
    D --> E
    E --> F[Chat Model]
    F --> G[最终答案]
```

本文使用 LangChain 1.x 的 Runnable 组合方式实现，不再使用旧版本中常见的 `RetrievalQA` 作为主线。

## 二、RAG Chain 的核心组成

一个基础 RAG Chain 可以拆成三个核心部分。

### 1. Retriever：负责检索

Retriever 接收用户问题，返回相关文档。

```python
documents = retriever.invoke(
    "什么是 Python？"
)
```

返回结果是：

```python
list[Document]
```

Retriever 不负责生成答案，只负责找到相关内容。

### 2. Prompt：负责组织上下文

检索到文档后，需要将它们转换成模型可以理解的输入。

例如：

```text
你是一个技术问答助手。

请根据以下上下文回答问题。

上下文：
{context}

问题：
{question}

如果上下文中没有相关信息，请明确说明。
```

这里有两个变量：

- `context`：检索得到的文档内容。
- `question`：用户原始问题。

Prompt 负责组织模型输入，但不负责执行检索。

### 3. Chat Model：负责生成答案

将 Prompt 填充完成后，交给模型执行：

```python
response = model.invoke(
    messages
)
```

模型根据上下文和问题生成最终答案。

因此，基础 RAG Chain 的职责分工非常清楚：

```text
Retriever：找资料
Prompt：组织资料和问题
LLM：根据资料生成答案
```

## 三、使用 LangChain 构建基础 RAG Chain

下面从最小可运行代码开始。

假设已经准备好了：

- 一个向量数据库 `vector_store`。
- 一个 Embedding 模型。
- 一个 Chat Model。

### 1. 创建 Retriever

```python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 4,
    }
)
```

这里表示每次查询返回最相关的 4 个文档。

### 2. 创建 Prompt

使用 `ChatPromptTemplate`：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    """
你是一个技术知识助手。

请根据下面提供的上下文回答问题。

上下文：
{context}

问题：
{question}

要求：
1. 优先依据上下文回答。
2. 不要编造上下文中不存在的信息。
3. 如果上下文无法回答问题，请明确说明。
"""
)
```

### 3. 创建 Chat Model

这里以模型接口为例：

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)
```

实际使用时可以根据模型服务商调整模型名称和 API 配置。

### 4. 格式化检索文档

Retriever 返回的是 Document 对象。

而 Prompt 中的 `context` 需要的是文本。

因此需要进行格式化：

```python
def format_docs(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )
```

例如：

```python
docs = [
    Document(page_content="Python 是一种高级编程语言。"),
    Document(page_content="Python 支持面向对象编程。"),
]
```

格式化后：

```text
Python 是一种高级编程语言。

Python 支持面向对象编程。
```

这样就可以注入 Prompt。

## 四、使用 Runnable 组合完整 RAG Chain

前面已经分别准备好了：

- `retriever`
- `prompt`
- `model`
- `format_docs`

接下来使用 LangChain 的 Runnable 组合机制将它们连接起来。

### 1. RunnablePassthrough

首先认识一个重要组件：

```python
from langchain_core.runnables import RunnablePassthrough
```

`RunnablePassthrough` 的作用是将输入原样传递下去。

例如：

```python
passthrough = RunnablePassthrough()

result = passthrough.invoke(
    "Hello LangChain"
)
```

输出仍然是：

```text
Hello LangChain
```

它还可以配合 `assign()` 使用，在保留原始输入的基础上增加新的字段。

例如：

```python
chain = RunnablePassthrough.assign(
    context=lambda x: "这是新增的上下文"
)
```

执行：

```python
result = chain.invoke(
    {
        "question": "什么是 Python？"
    }
)
```

结果：

```python
{
    "question": "什么是 Python？",
    "context": "这是新增的上下文"
}
```

这对于 RAG 非常有用：

我们希望保留用户原始问题，同时增加 Retriever 检索出来的上下文。

### 2. RunnableLambda

另一个常用组件是 `RunnableLambda`：

```python
from langchain_core.runnables import RunnableLambda
```

它可以将普通 Python 函数转换为 Runnable。

例如：

```python
format_docs_runnable = RunnableLambda(
    format_docs
)
```

这样，普通函数就可以参与 Runnable 组合。

### 3. 构建 RAG Chain

现在组合所有组件：

```python
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda,
)

rag_chain = (
    RunnablePassthrough.assign(
        context=(
            RunnableLambda(
                lambda x: x["question"]
            )
            | retriever
            | RunnableLambda(format_docs)
        )
    )
    | prompt
    | model
)
```

执行：

```python
response = rag_chain.invoke(
    {
        "question": "什么是 Python？"
    }
)

print(response.content)
```

这就是一个基础 RAG Chain。

### 4. 拆解执行流程

上面的代码看起来比较复杂，我们拆开来看。

首先：

```python
RunnablePassthrough.assign(
    context=...
)
```

表示保留原始输入，并且增加一个 `context` 字段。

输入：

```python
{
    "question": "什么是 Python？"
}
```

接下来：

```python
RunnableLambda(
    lambda x: x["question"]
)
```

提取用户问题。

然后：

```python
| retriever
```

将问题交给 Retriever，获得 Document 列表。

接下来：

```python
| RunnableLambda(format_docs)
```

把 Document 列表转换成字符串。

最终得到：

```python
{
    "question": "什么是 Python？",
    "context": "Python 是一种高级编程语言..."
}
```

最后：

```python
| prompt
| model
```

将输入填充到 Prompt，然后交给模型生成答案。

整个执行过程：

```mermaid
flowchart TD
    A[输入 question] --> B[RunnablePassthrough.assign]
    B --> C[提取 question]
    C --> D[Retriever]
    D --> E[Document 列表]
    E --> F[format_docs]
    F --> G[生成 context]
    G --> H[保留 question 并合并 context]
    H --> I[ChatPromptTemplate]
    I --> J[Chat Model]
    J --> K[AIMessage]
```

这里有一个关键点：

`|` 是 LangChain Runnable 的组合操作符。

它将前一个 Runnable 的输出，作为下一个 Runnable 的输入。

这也是 LCEL（LangChain Expression Language）组合风格的基础。

## 五、RAG Chain 的完整代码

将前面的代码整理起来：

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)


# 1. 创建 Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 4,
    }
)


# 2. 创建 Prompt
prompt = ChatPromptTemplate.from_template(
    """
你是一个技术知识助手。

请根据以下上下文回答问题。

上下文：
{context}

问题：
{question}

如果上下文中没有相关信息，请明确说明。
"""
)


# 3. 创建模型
model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)


# 4. 格式化文档
def format_docs(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


# 5. 构建 RAG Chain
rag_chain = (
    RunnablePassthrough.assign(
        context=(
            RunnableLambda(
                lambda x: x["question"]
            )
            | retriever
            | RunnableLambda(format_docs)
        )
    )
    | prompt
    | model
)


# 6. 执行
response = rag_chain.invoke(
    {
        "question": "什么是 Python？"
    }
)

print(response.content)
```

到这里，一个完整的基础 RAG 流程就实现了。

## 六、为什么 RAG Chain 使用 Runnable？

如果只是简单地调用几个 Python 函数，也能实现 RAG。

例如：

```python
def rag(question):

    docs = retriever.invoke(question)

    context = format_docs(docs)

    messages = prompt.invoke({
        "question": question,
        "context": context,
    })

    return model.invoke(messages)
```

这种写法同样可以完成任务。

那么为什么还要使用 Runnable？

因为 Runnable 不只是函数调用，它还提供了统一的执行抽象。

### 1. 统一接口

Runnable 提供统一的方法：

| 方法 | 作用 |
|---|---|
| `invoke()` | 同步执行 |
| `ainvoke()` | 异步执行 |
| `batch()` | 批量执行 |
| `abatch()` | 异步批量执行 |
| `stream()` | 流式执行 |
| `astream()` | 异步流式执行 |

不同组件遵循相同的执行接口，可以更容易组合。

### 2. 组合能力

通过 `|` 可以将多个 Runnable 串联起来。

```python
chain = prompt | model
```

也可以组合多个处理步骤：

```python
chain = (
    retriever
    | RunnableLambda(format_docs)
    | prompt
    | model
)
```

不过这里要注意输入结构是否匹配。

如果 Prompt 需要同时接收 `question` 和 `context`，就不能简单地把只接收问题的 Retriever 输出直接传给 Prompt。

这也是前面使用 `RunnablePassthrough.assign()` 的原因。

### 3. 流式执行

Runnable 统一支持流式执行能力。

例如：

```python
for chunk in rag_chain.stream(
    {
        "question": "什么是 Python？"
    }
):
    print(chunk.content, end="", flush=True)
```

模型生成内容后，可以逐步返回，而不是等待整个答案生成完成。

### 4. 异步执行

如果应用运行在 FastAPI 等异步框架中，可以使用：

```python
response = await rag_chain.ainvoke(
    {
        "question": "什么是 Python？"
    }
)
```

也可以使用异步流式接口：

```python
async for chunk in rag_chain.astream(
    {
        "question": "什么是 Python？"
    }
):
    print(chunk.content)
```

这让 RAG Chain 更容易集成到异步应用中。

## 七、如何在 RAG 中保留来源信息？

目前的 `format_docs()` 只拼接了文档内容：

```python
def format_docs(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )
```

但实际 RAG 应用通常还需要知道答案来自哪些文档。

因此可以在上下文中保留 Metadata：

```python
def format_docs(docs):

    formatted = []

    for index, doc in enumerate(docs, start=1):

        source = doc.metadata.get(
            "source",
            "unknown",
        )

        content = doc.page_content

        formatted.append(
            f"""
[文档 {index}]
来源：{source}

内容：
{content}
"""
        )

    return "\n\n".join(formatted)
```

最终上下文：

```text
[文档 1]
来源：python.md

内容：
Python 是一种高级编程语言。

[文档 2]
来源：asyncio.md

内容：
Python 使用 asyncio 实现异步 I/O。
```

这样，模型就可以根据文档来源组织回答。

但需要注意：

**将来源信息放进 Prompt，不等于已经完成可信的引用溯源。**

如果要让应用准确返回引用，需要在程序侧保留原始 Document 和 Metadata，并建立答案与检索文档之间的关联。

不要完全依赖 LLM 自己生成来源名称。

## 八、如何将 Rerank 加入 RAG Chain？

前面我们已经学习了 Rerank。

现在可以将它放入 RAG Chain 的检索阶段。

整体流程：

```text
用户问题
   ↓
Retriever
   ↓
候选 Documents
   ↓
Rerank
   ↓
最终 Documents
   ↓
格式化上下文
   ↓
Prompt
   ↓
LLM
   ↓
答案
```

可以使用 LangChain 的 `ContextualCompressionRetriever` 组合基础 Retriever 和文档压缩器：

```python
from langchain.retrievers import (
    ContextualCompressionRetriever,
)

from langchain_cohere import CohereRerank


# 基础检索器
base_retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 20,
    }
)


# Rerank 模型
compressor = CohereRerank(
    model="rerank-v4.0-pro",
    top_n=5,
)


# 组合检索器
rerank_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor,
)
```

之后只需要替换原来的 Retriever：

```python
rag_chain = (
    RunnablePassthrough.assign(
        context=(
            RunnableLambda(
                lambda x: x["question"]
            )
            | rerank_retriever
            | RunnableLambda(format_docs)
        )
    )
    | prompt
    | model
)
```

这样就把 Rerank 集成到了完整 RAG 流程中。

注意：上述示例使用 Cohere 的第三方 Rerank 服务，实际使用时需要配置对应 API Key，并确认模型名称和服务可用性。

## 九、RAG Chain 的工程边界

基础 RAG Chain 主要解决的是：

```text
检索 → 上下文组织 → 模型生成
```

但一个真正可用的 RAG 应用，还需要考虑更多问题：

| 能力 | 解决的问题 |
|---|---|
| Query Rewrite | 优化用户查询表达 |
| Hybrid Search | 提高召回能力 |
| Rerank | 优化候选排序 |
| Metadata Filter | 限制检索范围 |
| Context Compression | 减少无效上下文 |
| Citation | 保留答案来源 |
| Guardrails | 限制模型输出行为 |
| Evaluation | 评估检索与生成质量 |
| Observability | 追踪每个执行步骤 |

这些能力不应该全部塞进一个巨大函数。

更合理的方式是将它们拆分成独立组件，再通过 Runnable 或更高层的工作流进行组合。

例如：

```mermaid
flowchart TD
    A[用户查询] --> B[Query Processing]
    B --> C[Retriever]

    C --> D[Hybrid Search]
    D --> E[RRF]
    E --> F[Rerank]
    F --> G[Context Builder]

    G --> H[Prompt]
    H --> I[LLM]

    I --> J[Response Processing]
    J --> K[答案与引用]

    C -.-> L[Retrieval Trace]
    F -.-> L
    I -.-> L
```

这就是从简单 RAG Chain 向工程化 RAG 应用演进的方向。

## 十、总结

本文将之前学习的 RAG 组件组合成了一个完整应用。

核心知识点：

1. RAG Chain 将 Retriever、Prompt 和 LLM 组合起来。
2. Retriever 负责根据问题检索相关文档。
3. `format_docs()` 将 Document 列表转换成上下文文本。
4. `ChatPromptTemplate` 负责组织模型输入。
5. `RunnablePassthrough.assign()` 可以保留原始输入并增加检索上下文。
6. `RunnableLambda` 可以将普通 Python 函数转换为 Runnable。
7. `|` 可以组合多个 Runnable。
8. Runnable 支持同步、异步、批量和流式执行。
9. 可以通过 `ContextualCompressionRetriever` 将 Rerank 集成到检索阶段。
10. 工程化 RAG 还需要关注引用、评估、监控和异常处理。

最终，一个基础 RAG Chain 可以概括为：

```python
rag_chain = (
    RunnablePassthrough.assign(
        context=retriever
    )
    | prompt
    | model
)
```

实际使用时，需要根据输入结构补充查询提取和文档格式化步骤。

**理解 RAG Chain 的关键，不是记住一段代码，而是理解各个组件如何通过统一接口组合起来。**

## 参考资料

- [LangChain - RAG](https://docs.langchain.com/oss/python/langchain/rag)
- [LangChain - Runnable Interface](https://reference.langchain.com/python/langchain-core/runnables/)
- [LangChain - ChatPromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)
- [LangChain - RunnablePassthrough](https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough)
- [LangChain - Contextual Compression Retriever](https://python.langchain.com/docs/how_to/contextual_compression/)