---
title: "Retriever：检索器、相似度搜索与 MMR"
pubDatetime: 2026-09-24T15:00:00+08:00
description: "RAG 系列第 6 篇：Retriever 和 Vector Store 的区别，三种常见检索方式，以及 Retriever 与 Runnable 的关系。"
tags: [RAG]
---
## 一、为什么需要 Retriever？

在上一篇中，我们已经学会使用 Vector Store 执行向量检索：

```python
results = vector_store.similarity_search(
    query="什么是 Python？",
    k=3,
)
```

通过这个方法，可以直接从向量存储中找到与查询最相似的文档。

但这里存在一个问题：

如果应用层直接依赖 Vector Store，那么上层代码就需要了解底层数据库的检索 API、参数和查询方式。

例如：

- 使用相似度搜索还是 MMR？
- 如何设置 Top-K？
- 如何设置相似度阈值？
- 如何执行 Metadata Filter？
- 如果以后更换向量数据库，上层代码是否需要修改？

LangChain 引入 Retriever，就是为了将检索能力进一步抽象。

**Retriever 是一个接收查询并返回相关 Document 的组件。**

它关注的是：如何根据输入的问题，找到相关文档。

而不是具体使用哪一种数据库。

## 二、Retriever 与 Vector Store 的区别

这两个概念容易混淆。

Vector Store 负责底层向量存储和检索能力。

Retriever 负责封装检索逻辑，为上层应用提供统一的文档检索接口。

可以通过下面的关系理解：

```mermaid
flowchart TD
    A[用户查询] --> B[Retriever]
    B --> C[检索策略]
    C --> D[Vector Store]
    D --> E[向量搜索]
    E --> F[Document 列表]
    F --> B
    B --> G[返回相关文档]
```

两者的职责区别：

| 对比 | Vector Store | Retriever |
|---|---|---|
| 核心职责 | 向量存储与搜索 | 文档检索 |
| 输入 | 查询文本或向量 | 查询字符串 |
| 输出 | 通常为 Document 列表或带分数结果 | Document 列表 |
| 是否负责向量存储 | 是 | 不一定 |
| 是否依赖 Embedding | 通常需要 | 取决于具体实现 |
| 是否可以封装其他检索方式 | 提供底层搜索能力 | 可以组合不同检索策略 |

需要注意：

Retriever 不一定依赖 Vector Store。

它可以来自：

- 向量数据库。
- 关键词搜索引擎。
- 数据库查询。
- 自定义检索逻辑。
- 多个检索器组合。

因此，Retriever 是比 Vector Store 更高一层的抽象。

## 三、LangChain 中的 Retriever

LangChain 使用 `BaseRetriever` 定义检索器的基础抽象。

```python
from langchain_core.retrievers import BaseRetriever
```

它的核心职责是：

接收一个字符串查询，返回相关的 Document 列表。

基本使用方式：

```python
documents = retriever.invoke(
    "什么是 Python？"
)
```

返回结果：

```python
[
    Document(
        page_content="Python 是一种高级编程语言。",
        metadata={"source": "python.md"}
    ),
    Document(
        page_content="Python 支持面向对象编程。",
        metadata={"source": "python.md"}
    )
]
```

Retriever 遵循 LangChain 的 Runnable 接口，因此还可以使用：

| 方法 | 作用 |
|---|---|
| `invoke()` | 同步检索 |
| `ainvoke()` | 异步检索 |
| `batch()` | 批量检索 |
| `abatch()` | 异步批量检索 |

例如：

```python
queries = [
    "什么是 Python？",
    "JavaScript 有什么特点？",
]

results = retriever.batch(queries)
```

这样就可以通过统一接口执行多次检索。

## 四、从 Vector Store 创建 Retriever

在 LangChain 中，最常见的方式是通过 Vector Store 的 `as_retriever()` 方法创建检索器。

例如：

```python
retriever = vector_store.as_retriever()
```

这样就得到了一个 Retriever。

接下来：

```python
documents = retriever.invoke(
    "什么是 Python？"
)
```

它会调用底层 Vector Store 的检索能力，并返回相关文档。

整体关系：

```mermaid
flowchart TD
    A[Vector Store] --> B[as_retriever]
    B --> C[VectorStoreRetriever]
    D[Query] --> C
    C --> E[底层检索方法]
    E --> F[Document 列表]
```

这里需要记住：

`as_retriever()` 并不会创建一个新的向量数据库，也不会复制已有向量。

它只是基于当前 Vector Store 创建一个检索器对象，封装检索策略和参数。

## 五、Retriever 的三种常见检索方式

LangChain 的 `VectorStoreRetriever` 主要支持三种常见检索方式：

1. Similarity Search：相似度搜索。
2. MMR：最大边际相关性搜索。
3. Similarity Score Threshold：相似度阈值搜索。

它们解决的问题不同。

### 1. Similarity Search：相似度搜索

这是最基础的检索方式。

它会根据查询向量与文档向量之间的相似程度进行排序，然后返回排名靠前的文档。

例如：

```text
Query：

什么是 Python？

候选文档：

A：Python 是一种高级编程语言。
B：Python 支持面向对象编程。
C：JavaScript 是一种动态类型语言。
D：今天的天气不错。
```

假设检索结果为：

```text
A：0.95
B：0.87
C：0.42
D：0.12
```

返回最相关的文档即可。

创建检索器：

```python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 3
    }
)
```

参数说明：

- `search_type`：检索方式。
- `k`：返回的文档数量。

执行：

```python
documents = retriever.invoke(
    "什么是 Python？"
)
```

这是最常见的基础检索方式。

### 2. MMR：最大边际相关性搜索

只按照相似度排序，有时会出现一个问题：

**检索结果可能高度相似，内容重复。**

例如：

```text
用户问题：

Python 有什么特点？

检索结果：

A：Python 是一种高级编程语言。
B：Python 是一种易于学习的编程语言。
C：Python 具有简洁的语法。
D：Python 支持丰富的第三方库。
```

假设 A、B、C 的内容高度相似。

如果只按照相似度排序，可能优先返回大量表达相近的文档。

但我们希望检索结果既与问题相关，又尽可能覆盖不同的信息。

这就是 MMR 要解决的问题。

MMR 全称 Maximum Marginal Relevance，即最大边际相关性。

它同时考虑两个因素：

- 文档与查询之间的相关性。
- 文档与已经选择的文档之间的差异性。

其核心思想是：

**在保证相关性的同时，尽量选择内容不重复的文档。**

#### MMR 的计算思路

MMR 的经典公式：

\[
MMR =
\arg\max_{D_i \in R \setminus S}
\left[
\lambda \cdot Sim(D_i,Q)
-
(1-\lambda)
\cdot
\max_{D_j \in S} Sim(D_i,D_j)
\right]
\]

其中：

- \(D_i\)：当前候选文档。
- \(Q\)：用户查询。
- \(S\)：已经选择的文档集合。
- \(R\)：候选文档集合。
- \(Sim(D_i,Q)\)：文档与查询的相关性。
- \(Sim(D_i,D_j)\)：文档之间的相似度。
- \(\lambda\)：相关性与多样性的权重。

可以简单理解为：

第一项希望文档与问题相关。

第二项希望文档不要与已经选择的内容过于相似。

当 \(\lambda\) 越大时，越重视相关性。

当 \(\lambda\) 越小时，越重视结果多样性。

#### 使用 LangChain 实现 MMR

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5,
    }
)
```

参数说明：

| 参数 | 含义 |
|---|---|
| `k` | 最终返回的文档数量 |
| `fetch_k` | 先从向量库中获取多少个候选文档 |
| `lambda_mult` | 相关性与多样性的权重 |

执行：

```python
documents = retriever.invoke(
    "Python 有什么特点？"
)
```

MMR 大致执行以下过程：

```mermaid
flowchart TD
    A[用户查询] --> B[向量相似度搜索]
    B --> C[获取 fetch_k 个候选文档]
    C --> D[计算文档与查询的相关性]
    D --> E[计算文档之间的相似程度]
    E --> F[MMR 选择]
    F --> G{是否达到 k 个}
    G -->|否| F
    G -->|是| H[返回最终文档]
```

需要注意：

MMR 不会直接对整个知识库进行一次完全不同的搜索。

它通常先通过相似度检索获取候选集，再从候选集中选择相关性和多样性更均衡的结果。

#### 什么时候使用 MMR？

适合：

- 候选文档内容重复较多。
- 希望覆盖多个不同知识点。
- 需要降低相似 Chunk 的重复召回。

不一定适合：

- 只需要最相关的一条结果。
- 候选文档本身已经具有较好的多样性。
- 对检索延迟非常敏感的场景。

### 3. Similarity Score Threshold：相似度阈值搜索

前面介绍的 Similarity Search 会按照相似度排序，并返回 Top-K。

但是有一个问题：

即使所有文档都不相关，也可能返回 K 条结果。

例如：

```text
用户问题：

如何配置 Kubernetes？

检索结果：

A：Python 是一种高级编程语言。
B：JavaScript 可以运行在浏览器中。
C：MySQL 是一种关系型数据库。
```

虽然这些结果都不相关，但普通 Top-K 检索仍然可能返回它们。

相似度阈值检索可以进一步限制结果：

**只有达到指定相关性标准的文档才会被返回。**

创建检索器：

```python
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,
        "score_threshold": 0.7,
    }
)
```

这里的 `score_threshold` 表示最低相关性分数。

需要注意：

这里使用的是相关性分数，而不是任意数据库返回的原始距离值。

LangChain 会调用 Vector Store 的 `similarity_search_with_relevance_scores()`，不同实现的相关性映射和分数行为仍需要确认。

执行：

```python
documents = retriever.invoke(
    "如何配置 Kubernetes？"
)
```

符合阈值的文档才会进入最终结果。

#### 阈值设置需要注意什么？

阈值不是越高越好。

阈值过高：

- 可能过滤掉一些实际相关的文档。
- 造成召回率下降。

阈值过低：

- 可能引入大量不相关文档。
- 增加后续模型处理的上下文噪声。

实际阈值应该根据 Embedding 模型、向量数据库、检索数据和评估结果进行调整。

## 六、三种检索方式对比

| 检索方式 | 核心特点 | 适用场景 |
|---|---|---|
| Similarity | 按相关性排序 | 基础语义检索 |
| MMR | 兼顾相关性与多样性 | 减少重复内容 |
| Score Threshold | 根据相关性阈值过滤 | 避免低相关结果进入上下文 |

可以这样理解：

- Similarity 解决的是找出最相关的文档。
- MMR 解决的是找出相关且不重复的文档。
- Threshold 解决的是过滤掉相关性不足的文档。

三种方式并不是互斥的所有检索算法，也不代表 RAG 的全部检索策略。

它们是 LangChain VectorStoreRetriever 提供的常用检索类型。

## 七、Retriever 不一定来自 Vector Store

前面介绍的 Retriever 都是从 Vector Store 创建的。

但 Retriever 的抽象更加通用。

例如，我们也可以自己实现一个 Retriever。

下面实现一个最简单的检索器：

```python
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class SimpleRetriever(BaseRetriever):

    documents: list[Document]

    def _get_relevant_documents(
        self,
        query: str,
    ) -> list[Document]:

        return [
            doc
            for doc in self.documents
            if query in doc.page_content
        ]
```

使用：

```python
documents = [
    Document(
        page_content="Python 是一种高级编程语言。"
    ),
    Document(
        page_content="JavaScript 是一种动态类型语言。"
    ),
]

retriever = SimpleRetriever(
    documents=documents
)

results = retriever.invoke("Python")
```

这里没有使用 Embedding，也没有使用 Vector Store。

它只是根据字符串是否包含查询内容进行简单匹配。

这个示例虽然简单，但能够说明一个关键问题：

**Retriever 定义的是检索接口，而不是限定检索算法。**

只要能够接收查询并返回相关 Document，就可以实现自己的 Retriever。

## 八、Retriever 与 Runnable 的关系

LangChain 中很多组件都遵循 Runnable 接口。

Retriever 也是如此。

因此，可以将 Retriever 放入 Runnable 组合中。

例如：

```python
documents = retriever.invoke(
    "什么是 Python？"
)
```

也可以使用异步方式：

```python
documents = await retriever.ainvoke(
    "什么是 Python？"
)
```

批量检索：

```python
queries = [
    "什么是 Python？",
    "什么是 JavaScript？",
]

results = retriever.batch(queries)
```

这些能力让 Retriever 可以与 Prompt、Model 等组件组合。

例如：

```mermaid
flowchart LR
    A[用户问题] --> B[Retriever]
    B --> C[Documents]
    C --> D[Prompt]
    D --> E[Chat Model]
    E --> F[回答]
```

这也是 LangChain 组件化设计的一个重要特点：

每个组件负责一项相对独立的能力，并通过统一接口进行组合。

## 九、Retriever 在 RAG 中的位置

到这里，我们已经学习了：

- Document Loader：加载原始文档。
- Text Splitter：切分文本。
- Embeddings：生成向量。
- Vector Store：存储和检索向量。
- Retriever：封装文档检索逻辑。

将这些组件组合起来，就是 RAG 的检索阶段。

```mermaid
flowchart TD
    subgraph INDEX[知识入库]
        A[原始文档] --> B[Document Loader]
        B --> C[Text Splitter]
        C --> D[Chunks]
        D --> E[Embedding]
        E --> F[(Vector Store)]
    end

    subgraph RETRIEVAL[检索阶段]
        G[用户问题] --> H[Retriever]
        F --> H
        H --> I[相关 Documents]
    end

    subgraph GENERATION[生成阶段]
        I --> J[Prompt]
        G --> J
        J --> K[LLM]
        K --> L[最终回答]
    end
```

这里需要特别注意：

Retriever 的职责到返回相关文档为止。

它本身不负责理解用户问题并生成最终答案。

生成答案是后续 Prompt 和 LLM 的工作。

## 十、总结

本文主要介绍了 Retriever 的概念、职责和常见检索方式。

需要掌握：

1. Retriever 是接收查询并返回相关 Document 的组件。
2. Vector Store 负责底层向量存储和搜索，Retriever 负责封装检索逻辑。
3. LangChain 使用 `BaseRetriever` 定义检索器抽象。
4. Vector Store 可以通过 `as_retriever()` 创建 Retriever。
5. Similarity Search 根据相似度返回 Top-K。
6. MMR 同时考虑相关性与多样性。
7. Similarity Score Threshold 根据相关性阈值过滤结果。
8. Retriever 遵循 Runnable 接口，可以使用 `invoke()`、`ainvoke()` 和 `batch()`。
9. Retriever 不一定依赖向量数据库，也可以实现关键词检索或其他自定义检索逻辑。

到这里，我们已经掌握了 RAG 的基础检索流程。

但是，单纯使用向量检索仍然存在一些问题：

- 关键词精确匹配能力不足。
- 复杂问题可能无法直接检索到相关内容。
- 检索结果可能存在噪声。
- 召回结果的排序不一定合理。

下一篇将继续学习：

**RAG 进阶：混合检索、Rerank 与检索优化**

重点研究如何组合关键词检索与向量检索，以及如何进一步提高检索结果的质量。

## 参考资料

- [LangChain - Retrievers](https://docs.langchain.com/oss/python/integrations/retrievers)
- [BaseRetriever API Reference](https://reference.langchain.com/python/langchain-core/retrievers/BaseRetriever)
- [VectorStore.as_retriever API Reference](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore/as_retriever)
- [LangChain - Vector Stores](https://docs.langchain.com/oss/python/integrations/vectorstores)