---
title: "RAG 进阶：Query Transformation、Multi-Query Retrieval 与 Self-Query Retrieval"
pubDatetime: 2026-09-28T10:00:00+08:00
description: "RAG 系列第 10 篇：Query Rewrite、Multi-Query、查询分解、Step-back 和 Self-Query，这些技术如何选择与评估。"
tags: [RAG]
---
在前面的文章中，我们已经实现了一个基础 RAG 流程：

1. 加载文档。
2. 文本切分。
3. 将文本转换为向量。
4. 将向量写入 Vector Store。
5. 使用 Retriever 检索相关文档。
6. 将检索结果交给 LLM 生成答案。

我们也学习了 Hybrid Search、Rerank、RAG Chain 和多轮对话。

但在实际使用中，还会遇到一个问题：

**用户提出的问题，不一定是最适合检索的问题。**

例如，知识库中保存的是：

```text
Python asyncio 中的 TaskGroup 用于管理一组并发任务。
TaskGroup 会在上下文退出时等待所有任务完成。
如果其中一个任务发生异常，TaskGroup 会取消其他任务。
```

用户可能会问：

```text
Python 里面那个可以统一管理多个异步任务的东西是什么？
```

这个问题表达得比较口语化，甚至没有直接出现 `TaskGroup`。

向量检索能够处理一定程度的语义差异，但并不意味着任何表达都能稳定召回目标文档。

因此，我们可以在检索之前增加一个查询处理阶段：

- 将问题改写成更适合检索的表达。
- 从不同角度生成多个查询。
- 将复杂问题拆分成多个子问题。
- 从自然语言中提取结构化过滤条件。

这一类技术通常可以归纳为 **Query Transformation（查询转换）**。

---

## 一、为什么需要 Query Transformation？

先看一个基础检索过程：

```text
用户问题
   |
   v
Embedding
   |
   v
Vector Search
   |
   v
相关文档
```

这个过程默认用户的问题可以直接用于检索。

但实际问题可能存在以下情况。

### 1. 查询表达不够准确

例如：

```text
asyncio 怎么控制任务？
```

这个问题比较宽泛。

知识库中可能包含：

- asyncio.create_task
- asyncio.gather
- asyncio.TaskGroup
- asyncio.wait
- asyncio.Semaphore

检索系统无法确定用户具体想了解哪一个方向。

### 2. 查询表达与文档表达不一致

用户可能使用口语化表达：

```text
那个统一管理异步任务的机制
```

文档中却使用：

```text
TaskGroup provides structured concurrency.
```

两者表达方式不同，可能影响检索效果。

### 3. 一个问题包含多个检索目标

例如：

```text
Python 的 asyncio.gather 和 TaskGroup 有什么区别？
```

这个问题实际上包含两个检索目标：

- asyncio.gather 的工作机制。
- asyncio.TaskGroup 的工作机制。

如果只依赖一个查询，可能无法稳定找到两部分所需的文档。

### 4. 问题包含结构化约束

例如：

```text
查找 2024 年以后关于 Python 异步编程的文档。
```

这里不仅包含语义信息，还包含明确的时间条件：

```text
year >= 2024
```

单纯进行向量相似度搜索，并不能天然理解这个结构化过滤条件。

### 5. 查询需要更高层次的背景

例如：

```text
为什么 TaskGroup 中一个任务失败后，其他任务也会被取消？
```

如果只检索 TaskGroup 的具体使用方法，可能缺少结构化并发、任务生命周期和异常传播等背景知识。

这些问题都说明：

**检索之前，我们可以先理解、改写、扩展或者结构化用户查询。**

---

## 二、Query Transformation 是什么？

Query Transformation 指的是：

在执行检索之前，使用规则、模型或者其他处理逻辑，将原始查询转换成更适合检索的查询。

整体流程：

```mermaid
flowchart TD
    A[原始用户问题] --> B[Query Transformation]
    B --> C{转换策略}
    C --> D[Query Rewrite]
    C --> E[Multi-Query]
    C --> F[Query Decomposition]
    C --> G[Step-back Query]
    C --> H[Self-Query]
    D --> I[Retriever]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[检索结果]
```

需要注意：

Query Transformation 不会直接改变知识库中的文档，也不负责生成最终答案。

它主要负责优化检索输入。

### 常见查询转换技术

| 技术 | 核心思路 |
|---|---|
| Query Rewrite | 将原始问题改写成更清晰的查询 |
| Multi-Query | 一个问题生成多个不同角度的查询 |
| Query Decomposition | 将复杂问题拆分成多个子问题 |
| Step-back Prompting | 将具体问题抽象成更高层次的问题 |
| Self-Query | 将自然语言转换为语义查询和结构化过滤条件 |

这些技术并不是互斥的，可以组合使用。

---

## 三、Query Rewrite：查询改写

Query Rewrite 是最基础的查询转换方式。

它的核心思想是：

**不直接使用原始问题，而是先让 LLM 将问题改写成更适合检索的表达。**

例如：

原始问题：

```text
Python 里面那个可以统一管理多个异步任务的东西是什么？
```

改写后的问题：

```text
Python asyncio 中用于管理一组并发任务的 TaskGroup 是什么？
```

改写前后表达的意图基本一致，但改写后的查询包含了更明确的技术术语。

### 1. Query Rewrite 的执行流程

```mermaid
flowchart TD
    A[用户问题] --> B[LLM 查询改写]
    B --> C[标准化查询]
    C --> D[Embedding]
    D --> E[Vector Search]
    E --> F[相关文档]
```

### 2. 使用 LangChain 实现

LangChain 中可以直接使用 Prompt、Chat Model 和 Runnable 组合实现查询改写。

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        你是一个查询改写器。

        请将用户的问题改写成适合知识库检索的独立查询。

        要求：
        1. 保留原始问题的真实意图。
        2. 补充必要的技术术语。
        3. 删除无意义的口语表达。
        4. 不要回答问题。
        5. 不要引入原问题中没有的信息。

        只输出改写后的查询。
        """
    ),
    ("human", "{question}")
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

result = rewrite_chain.invoke({
    "question": "Python 里面那个可以统一管理多个异步任务的东西是什么？"
})

print(result)
```

输出示例：

```text
Python asyncio 中用于管理一组并发任务的 TaskGroup 是什么？
```

这里的执行链非常简单：

```text
Prompt
  |
  v
Chat Model
  |
  v
StrOutputParser
  |
  v
改写后的字符串
```

### 3. Query Rewrite 与多轮对话中的 Query Rewrite 有什么区别？

上一篇已经介绍过多轮对话中的查询改写。

两者的核心机制相似，但目的有所区别：

| 类型 | 主要目的 |
|---|---|
| 多轮对话 Query Rewrite | 补充历史上下文，让当前问题变得完整 |
| 检索优化 Query Rewrite | 规范表达、补充术语，让查询更适合检索 |

例如：

多轮对话：

```text
第一轮：什么是 asyncio？

第二轮：它和线程有什么区别？
```

需要根据历史上下文，将第二轮问题改写为：

```text
Python asyncio 与线程的区别是什么？
```

而单轮检索优化：

```text
Python 里面那个统一管理异步任务的东西是什么？
```

可以改写为：

```text
Python asyncio TaskGroup 的作用和工作机制是什么？
```

两种改写可以组合使用：

```text
对话历史理解
      |
      v
上下文查询改写
      |
      v
检索查询优化
      |
      v
Retriever
```

---

## 四、Multi-Query Retrieval：多查询检索

Query Rewrite 是把一个问题改写成另一个问题。

但有时，一个查询无论如何改写，都可能遗漏其他检索角度。

这时可以使用 Multi-Query Retrieval。

它的核心思想是：

**让 LLM 根据一个原始问题，生成多个不同角度的查询，然后分别执行检索，最后合并检索结果。**

### 1. 为什么需要多个查询？

例如，原始问题：

```text
Python asyncio 的任务管理机制是什么？
```

可以生成多个查询：

```text
查询 1：
Python asyncio Task 的创建和执行机制是什么？

查询 2：
Python asyncio 如何管理多个并发任务？

查询 3：
Python TaskGroup 的工作原理是什么？

查询 4：
asyncio.gather 和 TaskGroup 有什么区别？
```

每个查询关注不同角度。

不同查询可能召回不同文档，合并后可以提高检索覆盖范围。

### 2. Multi-Query Retrieval 执行流程

```mermaid
flowchart TD
    A[原始问题] --> B[LLM 生成多个查询]
    B --> C[Query 1]
    B --> D[Query 2]
    B --> E[Query 3]
    C --> F[Retriever]
    D --> F
    E --> F
    F --> G[检索结果合并]
    G --> H[去重]
    H --> I[最终文档集合]
```

假设每个查询分别召回：

```text
Query 1: A、B、C

Query 2: B、C、D

Query 3: C、D、E
```

合并去重后：

```text
A、B、C、D、E
```

相比单次查询，最终得到的文档覆盖范围更广。

### 3. LangChain 的 MultiQueryRetriever

LangChain 提供了 `MultiQueryRetriever`。

在 LangChain 1.x 中，原先位于 `langchain.retrievers` 的相关 Retriever 已迁移到 `langchain-classic` 包。

安装：

```bash
pip install langchain-classic
```

使用：

```python
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm,
    include_original=True
)

docs = multi_query_retriever.invoke(
    "Python asyncio 的任务管理机制是什么？"
)

for doc in docs:
    print(doc.page_content)
```

其中：

- `retriever`：底层检索器。
- `llm`：负责生成多个查询的模型。
- `include_original`：是否将原始查询也加入检索。

MultiQueryRetriever 会针对生成的多个查询分别检索，并返回去重后的文档集合。

需要注意，它的默认合并逻辑主要是文档去重，并不等于按照不同查询的排名进行 RRF 融合。

如果希望保留不同查询的排名信息，并综合排名，可以自己实现 RRF。

### 4. Multi-Query 与 RRF

上一篇介绍过 RRF（Reciprocal Rank Fusion）。

Multi-Query 解决的是：

```text
一个问题如何生成多个查询？
```

RRF 解决的是：

```text
多个查询分别得到的排名，如何融合成一个排名？
```

RRF 的计算公式：

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

其中：

- \(d\)：某个文档。
- \(R\)：多个查询产生的检索结果集合。
- \(rank_r(d)\)：文档在某个查询结果中的排名。
- \(k\)：平滑常数。

例如：

```text
Query 1:
A、B、C

Query 2:
B、D、A

Query 3:
D、A、C
```

通过 RRF，可以综合多个查询中每个文档的排名，得到统一排序。

因此，一个更完整的流程可以是：

```text
原始问题
   |
   v
生成多个 Query
   |
   v
并行检索
   |
   v
RRF 排名融合
   |
   v
去重与筛选
   |
   v
最终文档
```

---

## 五、Query Decomposition：查询分解

Multi-Query 是从不同角度表达同一个问题。

Query Decomposition 则是把一个复杂问题拆成多个相对独立的子问题。

例如：

```text
Python asyncio.gather 和 TaskGroup 有什么区别？
它们分别如何处理任务异常？
```

这个问题包含多个检索目标：

```text
子问题 1：
asyncio.gather 的工作机制是什么？

子问题 2：
asyncio.TaskGroup 的工作机制是什么？

子问题 3：
gather 和 TaskGroup 在异常处理方面有什么区别？
```

每个子问题分别检索，再汇总结果。

### 1. 执行流程

```mermaid
flowchart TD
    A[复杂问题] --> B[LLM 问题分解]
    B --> C[子问题 1]
    B --> D[子问题 2]
    B --> E[子问题 3]
    C --> F[分别检索]
    D --> F
    E --> F
    F --> G[结果聚合]
    G --> H[统一生成答案]
```

### 2. 使用 LangChain 实现

可以使用结构化输出，让模型返回一个明确的子问题列表。

```python
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

class SubQuestions(BaseModel):
    questions: list[str] = Field(
        description="拆分后的独立检索问题"
    )

decompose_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        将用户问题拆分成多个独立的检索问题。

        要求：
        1. 每个问题只关注一个明确的信息点。
        2. 保留原始问题的核心意图。
        3. 不要回答问题。
        4. 如果原问题很简单，只返回一个问题。
        """
    ),
    ("human", "{question}")
])

decompose_chain = decompose_prompt | llm.with_structured_output(
    SubQuestions
)

result = decompose_chain.invoke({
    "question": "Python asyncio.gather 和 TaskGroup 有什么区别？它们分别如何处理异常？"
})

for question in result.questions:
    print(question)
```

得到子问题后，可以并行执行检索：

```python
import asyncio

async def retrieve_all(questions):
    tasks = [
        base_retriever.ainvoke(question)
        for question in questions
    ]

    results = await asyncio.gather(*tasks)

    return results
```

这里的 `asyncio.gather` 负责并发执行多个检索请求，与前面讨论的 RAG 查询分解不是同一个概念。

实际工程中，还需要对检索结果进行去重、排序和上下文长度控制。

### 3. Query Decomposition 与 Multi-Query 的区别

这是一个容易混淆的地方。

Multi-Query：

```text
一个问题
  |
  +--> 不同表达方式
  +--> 不同表达方式
  +--> 不同表达方式
```

Query Decomposition：

```text
一个复杂问题
  |
  +--> 子问题 A
  +--> 子问题 B
  +--> 子问题 C
```

前者强调提高同一问题的检索覆盖率。

后者强调解决一个问题中的多个信息需求。

---

## 六、Step-back Prompting：向后抽象查询

有些问题过于具体。

如果只检索具体问题，可能找不到足够的背景知识。

Step-back Prompting 的思路是：

**先将具体问题抽象成一个更高层次的问题，检索相关原理，再结合原始问题回答。**

例如：

原始问题：

```text
为什么 Python TaskGroup 中一个任务抛出异常后，其他任务会被取消？
```

Step-back 问题：

```text
结构化并发如何管理任务生命周期和异常传播？
```

原始问题关注具体行为。

Step-back 问题关注背后的通用机制。

### 执行流程

```mermaid
flowchart TD
    A[原始问题] --> B[生成 Step-back 问题]
    B --> C[抽象问题检索]
    A --> D[原始问题检索]
    C --> E[合并上下文]
    D --> E
    E --> F[LLM 生成答案]
```

这里可以同时检索两个方向：

1. 抽象问题：获取通用背景知识。
2. 原始问题：获取具体技术细节。

最后将两部分上下文一起交给模型。

### 简单实现

```python
step_back_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        请将用户的具体技术问题抽象成一个更高层次的原理问题。

        要求：
        1. 保留核心技术主题。
        2. 关注通用机制和设计原理。
        3. 不要回答问题。
        4. 只输出一个抽象问题。
        """
    ),
    ("human", "{question}")
])

step_back_chain = step_back_prompt | llm | StrOutputParser()

original_question = (
    "为什么 Python TaskGroup 中一个任务抛出异常后，"
    "其他任务会被取消？"
)

abstract_question = step_back_chain.invoke({
    "question": original_question
})

original_docs = base_retriever.invoke(original_question)
abstract_docs = base_retriever.invoke(abstract_question)

all_docs = original_docs + abstract_docs
```

这里为了展示原理，直接合并了两个结果。实际使用时，建议再执行去重和排序。

Step-back 特别适合：

- 需要先理解原理再回答的问题。
- 具体问题依赖通用背景知识的场景。
- 需要结合概念定义和具体实现的问题。

---

## 七、Self-Query Retrieval：自查询检索

前面介绍的技术主要处理查询文本。

但还有一种情况：

用户的问题不仅包含语义，还包含明确的结构化条件。

例如：

```text
查找 2024 年以后关于 Python 异步编程的文档。
```

这里实际上有两部分信息：

**语义查询：**

```text
Python 异步编程
```

**结构化过滤条件：**

```python
{
    "year": {
        "$gte": 2024
    }
}
```

如果直接将整句话转换成向量进行检索，向量检索并不能保证严格执行时间过滤。

Self-Query Retrieval 就是为了解决这类问题。

它让 LLM 将自然语言查询转换成结构化查询。

### 1. Self-Query 的核心流程

```mermaid
flowchart TD
    A[自然语言问题] --> B[LLM 查询解析]
    B --> C[语义查询]
    B --> D[结构化过滤条件]
    C --> E[向量检索]
    D --> F[Metadata Filter]
    E --> G[组合检索]
    F --> G
    G --> H[返回文档]
```

例如：

输入：

```text
查找 2024 年以后关于 Python 异步编程的文档。
```

解析结果：

```json
{
  "query": "Python 异步编程",
  "filter": {
    "year": {
      "$gte": 2024
    }
  }
}
```

然后：

1. 使用 `query` 执行语义检索。
2. 使用 `filter` 限制文档范围。
3. 返回符合条件的文档。

### 2. 文档需要提前具备 Metadata

Self-Query 并不是凭空产生过滤能力。

知识库中的文档必须提前保存相应的 Metadata。

例如：

```python
from langchain_core.documents import Document

documents = [
    Document(
        page_content="Python asyncio 的基础使用方式。",
        metadata={
            "year": 2023,
            "category": "python"
        }
    ),
    Document(
        page_content="Python TaskGroup 的工作机制。",
        metadata={
            "year": 2024,
            "category": "python"
        }
    ),
    Document(
        page_content="Python 异步任务异常处理。",
        metadata={
            "year": 2025,
            "category": "python"
        }
    )
]
```

这里的 `year` 和 `category` 就是后续可以使用的过滤字段。

### 3. LangChain SelfQueryRetriever

LangChain 提供了 `SelfQueryRetriever`。

在 LangChain 1.x 中，相关 Retriever 位于 `langchain-classic` 包。

示例：

```python
from langchain_classic.retrievers.self_query.base import (
    SelfQueryRetriever
)
from langchain_classic.chains.query_constructor.schema import (
    AttributeInfo
)

metadata_field_info = [
    AttributeInfo(
        name="year",
        description="文档发布年份",
        type="integer"
    ),
    AttributeInfo(
        name="category",
        description="文档所属技术分类",
        type="string"
    )
]

retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="技术文档的正文内容",
    metadata_field_info=metadata_field_info,
    enable_limit=True
)

docs = retriever.invoke(
    "查找 2024 年以后关于 Python 异步编程的文档"
)
```

这里有几个重要参数：

| 参数 | 作用 |
|---|---|
| `llm` | 负责解析自然语言查询 |
| `vectorstore` | 实际执行检索的向量存储 |
| `document_contents` | 描述文档正文包含什么内容 |
| `metadata_field_info` | 告诉模型有哪些 Metadata 字段 |
| `enable_limit` | 是否允许生成结果数量限制 |

需要注意，SelfQueryRetriever 还依赖对应 Vector Store 的查询转换器（Translator）。

不同向量数据库支持的过滤操作可能不同，实际使用前需要确认对应集成是否支持目标字段和操作符。

### 4. Self-Query 的关键限制

Self-Query 的结构化查询必须受到真实数据结构的约束。

例如，知识库只定义了：

```python
{
    "year": "integer",
    "category": "string"
}
```

就不应该允许模型随意生成：

```python
{
    "author_level": "senior",
    "importance": 10
}
```

因为这些字段并不存在于真实 Metadata 中。

因此，生产环境中必须做好：

- 明确声明可查询字段。
- 限制允许使用的操作符。
- 校验字段类型。
- 校验过滤条件是否合法。
- 对数据库查询条件进行安全转换。
- 对模型生成的结构化查询进行验证。

**LLM 负责理解自然语言，真正的查询执行必须由受控的检索层完成。**

---

## 八、几种 Query Transformation 技术如何选择？

前面介绍了五种技术，它们解决的问题并不相同。

| 技术 | 输入 | 输出 | 主要解决的问题 |
|---|---|---|---|
| Query Rewrite | 一个问题 | 一个改写后的问题 | 表达不清晰 |
| Multi-Query | 一个问题 | 多个不同角度的查询 | 检索覆盖不足 |
| Decomposition | 复杂问题 | 多个子问题 | 一个问题包含多个目标 |
| Step-back | 具体问题 | 更抽象的问题 | 缺少背景知识 |
| Self-Query | 自然语言问题 | 语义查询 + 过滤条件 | 需要结构化筛选 |

可以按照以下思路选择：

### 情况一：问题表达不清晰

使用 Query Rewrite。

### 情况二：问题比较宽泛，担心漏掉相关文档

使用 Multi-Query。

### 情况三：一个问题包含多个独立的信息需求

使用 Query Decomposition。

### 情况四：回答具体问题需要先理解底层原理

使用 Step-back Prompting。

### 情况五：问题包含时间、分类、作者等过滤条件

使用 Self-Query Retrieval。

这些技术可以组合使用，但不应该默认全部开启。

每增加一次 LLM 调用，都可能增加延迟和成本。

---

## 九、将 Query Transformation 接入 RAG

现在把前面介绍的技术放回完整 RAG 架构中。

一个可扩展的检索流程可以设计成：

```mermaid
flowchart TD
    A[用户问题] --> B[Query Understanding]
    B --> C{是否需要转换}
    C -->|否| D[原始查询]
    C -->|是| E[Query Transformation]
    E --> F[Rewrite / Multi-Query / Decomposition]
    F --> G[查询执行]
    D --> G
    G --> H[Vector Search / Hybrid Search]
    H --> I[RRF / Deduplication]
    I --> J[Rerank]
    J --> K[Context Construction]
    K --> L[LLM]
    L --> M[最终答案]
```

在工程实现中，我更建议将查询处理与检索执行拆开。

例如：

```python
async def retrieve_with_transform(
    question: str,
    strategy: str = "rewrite"
):
    if strategy == "rewrite":
        query = await rewrite_chain.ainvoke({
            "question": question
        })

        return await base_retriever.ainvoke(query)

    if strategy == "multi_query":
        return await multi_query_retriever.ainvoke(
            question
        )

    if strategy == "decomposition":
        result = await decompose_chain.ainvoke({
            "question": question
        })

        tasks = [
            base_retriever.ainvoke(q)
            for q in result.questions
        ]

        results = await asyncio.gather(*tasks)

        return [
            doc
            for docs in results
            for doc in docs
        ]

    return await base_retriever.ainvoke(question)
```

这个例子展示的是策略分发机制。

真实项目中，还需要统一处理：

- 文档去重。
- 结果排序。
- 超时控制。
- 并发数量限制。
- 模型调用失败时的降级。
- 检索结果数量限制。
- 查询转换耗时与 Token 统计。

不应该把所有逻辑都堆在一个 RAG Chain 中。

---

## 十、Query Transformation 如何评估？

查询转换不是生成得越多越好。

最终仍然需要通过检索结果判断效果。

可以重点关注以下指标：

| 指标 | 说明 |
|---|---|
| Recall@K | 前 K 个结果中覆盖了多少相关文档 |
| Precision@K | 前 K 个结果中有多少是真正相关的文档 |
| MRR | 第一个相关文档出现的位置 |
| NDCG@K | 考虑相关性等级后的排序质量 |
| Latency | 查询转换和检索的整体耗时 |
| Token Cost | 查询转换带来的模型调用成本 |

建议建立一组固定的测试问题：

```text
问题 A：表达清晰的简单查询

问题 B：口语化、不规范的查询

问题 C：一个问题包含多个检索目标

问题 D：需要抽象背景知识的问题

问题 E：包含 Metadata 过滤条件的问题
```

分别对比：

```text
原始查询检索
       VS
Query Rewrite
       VS
Multi-Query
       VS
其他组合策略
```

重点观察 Recall、Precision、排序质量和整体耗时。

还需要注意：查询改写可能引入原问题中不存在的信息。

例如，用户只问：

```text
Python 异步任务如何管理？
```

模型却改写成：

```text
Python 3.11 中 TaskGroup 的异常传播机制是什么？
```

这里擅自增加了版本和技术对象，可能导致检索方向发生偏移。

因此，查询转换需要遵循一个原则：

**优化查询表达，但不能改变用户原本的信息需求。**

---

## 十一、总结

本篇介绍了 RAG 检索前的查询优化技术。

核心内容：

1. Query Rewrite：将问题改写成更适合检索的表达。
2. Multi-Query Retrieval：生成多个不同角度的查询，扩大检索覆盖范围。
3. Query Decomposition：将复杂问题拆成多个子问题。
4. Step-back Prompting：先检索更高层次的背景知识。
5. Self-Query Retrieval：将自然语言转换成语义查询和 Metadata Filter。

它们共同解决的问题是：

**如何让 Retriever 获得更准确、更完整、更符合检索目标的查询输入。**

需要记住，Query Transformation 并不能替代 Embedding、Vector Store、Hybrid Search 和 Rerank。

它是 RAG 检索链路中的一个优化环节。

一个相对完整的检索系统通常需要根据问题类型，选择合适的查询转换策略，再结合召回、排序和上下文构建，最终提高整体回答质量。
