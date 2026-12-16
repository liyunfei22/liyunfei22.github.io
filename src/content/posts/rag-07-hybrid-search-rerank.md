---
title: "RAG 进阶：混合检索（Hybrid Search）与 Rerank"
pubDatetime: 2026-09-25T10:00:00+08:00
description: "RAG 系列第 7 篇：Hybrid Search 与 RRF 倒数排名融合，Rerank 的原理和 LangChain 实现，以及两者如何组合。"
tags: [RAG]
---
## 一、为什么需要检索优化？

在前面的文章中，我们已经搭建了基础 RAG 检索链路：

```text
用户问题
   ↓
Embedding
   ↓
Vector Store
   ↓
Retriever
   ↓
相关文档
```

这种方式主要依赖向量相似度进行检索，也就是 Dense Retrieval（稠密检索）。

它能够理解文本的语义关系，但并不意味着它能够准确处理所有查询。

例如：

```text
查询：

LangChain 1.0 中 create_agent 的参数有哪些？
```

这个问题包含一些明确的技术标识：

- LangChain
- 1.0
- create_agent

向量检索可能找到语义相近的内容，却不一定优先找到包含准确 API 名称和版本信息的文档。

再比如，向量检索返回了 20 个候选文档，其中真正回答问题的文档可能排在第 10 位。

如果直接取前 3 个文档交给 LLM，就可能遗漏真正有价值的信息。

因此，我们需要进一步优化检索过程。

常见的优化方式有两种：

1. 混合检索：组合不同检索算法，提高候选文档的召回能力。
2. Rerank：对候选文档重新评分和排序，提高最终结果的相关性。

## 二、混合检索是什么？

混合检索（Hybrid Search）是指组合多种检索方式，从不同角度寻找相关文档。

在 RAG 中，最常见的组合是：

- Dense Retrieval：基于 Embedding 的向量检索。
- Sparse Retrieval：基于关键词的稀疏检索。

两者的检索原理不同，优势也不同。

### 1. Dense Retrieval：向量检索

向量检索的核心是语义相似度。

首先将文档和查询转换成向量，然后计算它们之间的相似程度。

例如：

```text
查询：

如何提高程序的运行效率？

文档 A：

优化算法可以降低程序的时间复杂度。

文档 B：

提升代码执行性能可以从减少不必要的计算入手。
```

虽然查询和文档使用了不同的词语，但它们表达的意思比较接近。

向量检索有机会找到这些语义相关的内容。

优点：

- 能够理解一定程度的语义相似性。
- 不要求查询与文档使用完全相同的词语。
- 适合自然语言表达的查询。

不足：

- 对精确标识符、版本号、编号等内容不一定敏感。
- 可能召回语义相近但实际不匹配的文档。
- 对一些稀有关键词的匹配能力有限。

### 2. Sparse Retrieval：关键词检索

关键词检索主要根据查询中的词项，在文档中查找匹配内容。

经典算法之一是 BM25。

BM25 是一种基于词项匹配的相关性排序算法，它综合考虑：

- 查询词是否出现在文档中。
- 查询词在文档中的出现频率。
- 词项在整个文档集合中的稀有程度。
- 文档长度等因素。

可以简单理解为：

如果一个文档包含查询中的重要关键词，并且这些词在整个文档集合中具有较高区分度，那么它可能获得更高的检索分数。

例如：

```text
查询：

create_agent

文档 A：

LangChain 中使用 create_agent 创建 Agent。

文档 B：

LangChain 提供了多种 Agent 开发能力。

文档 C：

Python 是一种高级编程语言。
```

关键词检索能够直接利用 `create_agent` 这个精确标识符找到文档 A。

优点：

- 精确关键词匹配能力强。
- 适合 API 名称、类名、版本号和专有术语。
- 不需要 Embedding 模型。

不足：

- 对同义表达的理解能力有限。
- 查询词与文档词汇差异较大时，可能无法召回。
- 依赖文本分词和索引策略。

### 3. Dense 与 Sparse 的区别

| 对比 | Dense Retrieval | Sparse Retrieval |
|---|---|---|
| 核心依据 | 向量语义相似度 | 关键词匹配 |
| 主要技术 | Embedding | BM25、倒排索引 |
| 同义表达 | 较强 | 较弱 |
| 精确关键词 | 不一定稳定 | 较强 |
| 典型场景 | 自然语言语义查询 | API、编号、专有名词 |
| 索引形式 | 向量索引 | 倒排索引 |

两者不是相互替代的关系。

**Dense 负责理解语义，Sparse 负责匹配关键词。**

将两者组合，就可以得到 Hybrid Search。

## 三、Hybrid Search 的工作流程

混合检索通常会并行执行两种检索：

```mermaid
flowchart TD
    A[用户查询] --> B[Hybrid Search]

    B --> C[Dense Retrieval]
    B --> D[Sparse Retrieval]

    C --> E[向量检索结果]
    D --> F[关键词检索结果]

    E --> G[结果融合]
    F --> G

    G --> H[统一候选文档列表]
```

假设有以下查询：

```text
LangChain 1.0 中 create_agent 如何使用？
```

向量检索可能返回：

```text
Dense Retrieval：

1. Agent 创建与执行机制
2. LangChain Agent 开发指南
3. create_agent API 使用说明
```

关键词检索可能返回：

```text
Sparse Retrieval：

1. create_agent API 使用说明
2. LangChain 1.0 API 变更记录
3. create_agent 参数定义
```

可以看到：

两种检索方式返回的结果有重叠，也有各自独有的结果。

接下来就需要解决一个问题：

**如何将两组检索结果合并成一个统一的排序列表？**

## 四、RRF：倒数排名融合

RRF 全称 Reciprocal Rank Fusion，中文通常称为倒数排名融合。

它是一种将多个检索结果列表进行融合的排序算法。

RRF 不直接比较不同检索器返回的原始分数，而是根据文档在各自结果列表中的排名计算融合分数。

为什么需要这样做？

因为不同检索算法的分数通常不在同一个尺度上。

例如：

```text
向量检索：

文档 A：0.92
文档 B：0.85

关键词检索：

文档 A：12.5
文档 C：9.8
```

向量相似度和 BM25 分数不能简单相加。

RRF 使用排名解决这个问题。

### 1. RRF 计算公式

\[
RRF(d)=
\sum_{r \in R}
\frac{1}{k+rank_r(d)}
\]

其中：

- \(d\)：当前文档。
- \(R\)：所有检索结果列表。
- \(rank_r(d)\)：文档在某个检索结果中的排名。
- \(k\)：平滑常数，经典实现中通常使用 60。

如果某个文档在多个检索结果中都排名靠前，那么它就会得到更高的融合分数。

### 2. RRF 示例

假设两种检索方式分别返回：

| 排名 | 向量检索 | 关键词检索 |
|---|---|---|
| 1 | A | B |
| 2 | B | A |
| 3 | C | D |
| 4 | D | C |

采用 \(k=60\)。

文档 A 的分数：

\[
RRF(A)=\frac{1}{61}+\frac{1}{62}
\]

文档 B 的分数：

\[
RRF(B)=\frac{1}{62}+\frac{1}{61}
\]

两者分数相同。

这说明 RRF 能够综合多个检索器的排名，而不是简单相信其中一个检索器。

实际系统中，如果某个文档在一个检索器中排名靠前，在另一个检索器中排名也不错，它通常更容易获得较高的融合排名。

### 3. 使用 RRF 的好处

- 不需要统一不同检索器的原始分数。
- 可以融合多种检索算法。
- 实现相对简单。
- 能够利用不同检索器的互补优势。

需要注意：

RRF 依赖各检索器的排名质量。如果某个检索器本身质量很差，它也可能给融合结果引入噪声。

## 五、使用 LangChain 实现混合检索

LangChain 可以通过多个 Retriever 组合实现混合检索。

这里使用：

- `BM25Retriever`：关键词检索。
- `VectorStoreRetriever`：向量检索。
- 自定义 RRF：融合两个检索结果。

为了让示例更清楚，我们使用同一批 Document 构建两种检索索引。

### 1. 安装依赖

```bash
pip install -U langchain-core langchain-community langchain-text-splitters rank_bm25
```

向量数据库和 Embedding 模型依然使用上一篇的配置。

### 2. 创建关键词检索器

```python
from langchain_community.retrievers import BM25Retriever

keyword_retriever = BM25Retriever.from_documents(
    documents,
    k=10,
)
```

这里的 `documents` 是已经切分好的 Document 列表。

BM25Retriever 会基于这些文档建立关键词检索索引。

### 3. 创建向量检索器

```python
vector_retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 10,
    }
)
```

此时我们有两个独立的检索器：

```python
keyword_retriever
vector_retriever
```

它们都遵循 Retriever 接口，可以使用 `invoke()`。

### 4. 执行两个检索器

```python
query = "LangChain 1.0 中 create_agent 如何使用？"

keyword_docs = keyword_retriever.invoke(query)

vector_docs = vector_retriever.invoke(query)
```

现在得到了两组候选文档。

接下来进行融合。

### 5. 实现 RRF

```python
from collections import defaultdict
from langchain_core.documents import Document


def reciprocal_rank_fusion(
    result_lists: list[list[Document]],
    k: int = 60,
) -> list[Document]:

    scores = defaultdict(float)
    documents = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list, start=1):

            # 优先使用稳定的文档 ID
            doc_id = doc.metadata.get("chunk_id")

            if not doc_id:
                doc_id = doc.page_content

            scores[doc_id] += 1 / (k + rank)
            documents[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True,
    )

    return [
        documents[doc_id]
        for doc_id in ranked_ids
    ]
```

执行融合：

```python
hybrid_docs = reciprocal_rank_fusion(
    [
        keyword_docs,
        vector_docs,
    ]
)
```

现在就得到了融合后的检索结果。

这里有一个工程细节：

实际项目中应当为每个 Chunk 分配稳定且唯一的 ID，例如 `chunk_id`。

如果使用文本内容作为唯一标识，不同文档中内容相同的 Chunk 可能会被错误合并。

### 6. 封装为统一检索器

如果希望将混合检索继续作为一个 Retriever 使用，可以封装成自定义 `BaseRetriever`：

```python
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class HybridRetriever(BaseRetriever):

    keyword_retriever: BaseRetriever
    vector_retriever: BaseRetriever

    def _get_relevant_documents(
        self,
        query: str,
    ) -> list[Document]:

        keyword_docs = self.keyword_retriever.invoke(query)

        vector_docs = self.vector_retriever.invoke(query)

        return reciprocal_rank_fusion(
            [
                keyword_docs,
                vector_docs,
            ]
        )
```

使用：

```python
hybrid_retriever = HybridRetriever(
    keyword_retriever=keyword_retriever,
    vector_retriever=vector_retriever,
)

results = hybrid_retriever.invoke(
    "LangChain 1.0 中 create_agent 如何使用？"
)
```

这里展示的是同步教学实现。生产环境还应考虑并行执行、异步接口、异常处理、结果数量限制和检索超时。

另外，很多向量数据库本身已经支持 Dense + Sparse 混合检索。对于大规模数据，优先评估数据库原生 Hybrid Search，避免自己维护两套独立索引和融合逻辑。

## 六、Rerank 是什么？

完成混合检索之后，我们已经能够从多个检索渠道召回候选文档。

但是仍然存在一个问题：

**候选文档的初始排名，不一定代表它们与当前查询的真实相关程度。**

例如：

```text
查询：

Python 如何实现异步编程？

初次检索结果：

1. Python 多线程与并发编程
2. Python asyncio 模块介绍
3. Python 协程的运行机制
4. Python 线程池的使用
5. Python 装饰器的实现原理
```

从语义上看，这些文档都有一定关联。

但如果问题重点是异步编程，那么 asyncio 和协程相关文档应该排在更前面。

这时就需要 Rerank。

Rerank，中文称为重排序。

它的核心作用是：

**对初次检索得到的候选文档重新计算相关性，并按照新的分数进行排序。**

与向量检索不同，Rerank 通常不负责从整个知识库中寻找文档，而是处理已经召回的候选集。

## 七、Embedding 与 Rerank 的区别

这是理解 Rerank 最重要的部分。

### 1. Embedding：分别编码

Embedding 模型通常分别处理查询和文档：

```text
Query
  ↓
Embedding Model
  ↓
Query Vector

Document
  ↓
Embedding Model
  ↓
Document Vector
```

之后通过向量相似度计算相关程度。

\[
Score = Similarity(E(Q),E(D))
\]

其中：

- \(E(Q)\)：查询向量。
- \(E(D)\)：文档向量。

由于文档向量可以提前计算并保存，因此非常适合大规模检索。

### 2. Rerank：联合判断

Cross-Encoder 是常见的 Rerank 模型架构。

它会将查询和文档一起输入模型：

```text
Query + Document
       ↓
   Rerank Model
       ↓
   Relevance Score
```

例如：

```text
Query：

Python 如何实现异步编程？

Document A：

Python 使用 asyncio 模块实现异步 I/O。

Document B：

Python 是一种高级编程语言。
```

模型会直接判断查询与每个文档之间的相关性。

这种方式能够更充分地建模查询与文档之间的交互关系。

### 3. 两者对比

| 对比 | Embedding | Cross-Encoder Rerank |
|---|---|---|
| 输入 | 查询或文档分别输入 | 查询与文档共同输入 |
| 输出 | 向量 | 相关性分数 |
| 文档向量能否预计算 | 可以 | 通常不可以 |
| 大规模检索 | 适合 | 成本较高 |
| 精细相关性判断 | 相对粗粒度 | 通常更准确 |
| 典型用途 | 第一阶段召回 | 第二阶段重排序 |

可以把它们理解为：

- Embedding：快速从大量文档中找到候选。
- Rerank：仔细判断候选文档与问题的相关程度。

**先召回，再精排，是典型的两阶段检索架构。**

## 八、Rerank 的工作流程

Rerank 通常不会对整个知识库逐条评分。

假设知识库有 100 万个 Chunk。

如果每次查询都让 Rerank 模型对 100 万个 Chunk 逐一计算相关性，成本和延迟都会非常高。

因此，通常采用两阶段检索：

```mermaid
flowchart TD
    A[用户查询] --> B[第一阶段召回]
    B --> C[Embedding / BM25 / Hybrid]
    C --> D[候选文档 Top 50]

    D --> E[Rerank 模型]
    A --> E

    E --> F[重新计算相关性]
    F --> G[按分数重新排序]
    G --> H[最终 Top 5]
    H --> I[交给 LLM]
```

例如：

```text
第一阶段：

1000000 个文档
      ↓
召回 50 个候选文档

第二阶段：

50 个候选文档
      ↓
Rerank 评分和排序
      ↓
保留 Top 5
      ↓
交给 LLM
```

这就是典型的 Retrieve → Rerank 流程。

## 九、使用 LangChain 实现 Rerank

LangChain 支持通过 Document Compressor 的方式集成 Rerank 模型。

这里以 Cohere Rerank 为例。

### 1. 安装依赖

```bash
pip install -U langchain-cohere
```

配置 Cohere API Key：

```bash
export COHERE_API_KEY="your-api-key"
```

### 2. 创建 Rerank 模型

```python
from langchain_cohere import CohereRerank

reranker = CohereRerank(
    model="rerank-v4.0-pro",
    top_n=5,
)
```

其中：

- `model`：使用的重排序模型。
- `top_n`：最终保留的文档数量。

具体模型名称和可用性以服务商当前文档为准。

### 3. 获取候选文档

先通过向量检索召回更多候选：

```python
candidates = vector_store.similarity_search(
    query="Python 如何实现异步编程？",
    k=20,
)
```

这里先取 20 个候选文档。

### 4. 执行 Rerank

```python
reranked_docs = reranker.compress_documents(
    candidates,
    query="Python 如何实现异步编程？",
)
```

Rerank 会对候选文档进行相关性评分和重新排序，并返回前 `top_n` 个结果。

整个过程可以理解为：

```text
20 个候选文档
       ↓
Cohere Rerank
       ↓
计算相关性
       ↓
重新排序
       ↓
返回 Top 5
```

注意：`compress_documents()` 返回的是经过排序筛选的 Document 列表。不同集成对分数的保留方式可能不同，不要假设所有 Rerank 组件都会把原始分数写入 Document metadata。

### 5. 封装成完整检索函数

```python
def retrieve_with_rerank(query: str):

    # 第一阶段：召回
    candidates = vector_store.similarity_search(
        query,
        k=20,
    )

    # 第二阶段：重排序
    documents = reranker.compress_documents(
        candidates,
        query,
    )

    return documents
```

调用：

```python
results = retrieve_with_rerank(
    "Python 如何实现异步编程？"
)

for doc in results:
    print(doc.page_content)
```

到这里，一个简单的两阶段检索流程就完成了。

## 十、混合检索与 Rerank 如何组合？

前面分别介绍了 Hybrid Search 和 Rerank。

在实际 RAG 中，两者通常可以组合使用。

混合检索负责扩大召回范围。

Rerank 负责优化候选结果的排序。

完整流程：

```mermaid
flowchart TD
    A[用户查询] --> B[混合检索]

    B --> C[向量检索]
    B --> D[BM25 关键词检索]

    C --> E[RRF 融合]
    D --> E

    E --> F[候选文档 Top 50]

    A --> G[Rerank]
    F --> G

    G --> H[重新评分与排序]
    H --> I[最终 Top 5]

    I --> J[Prompt]
    J --> K[LLM]
    K --> L[生成回答]
```

各阶段职责：

| 阶段 | 主要职责 |
|---|---|
| Dense Retrieval | 语义召回 |
| Sparse Retrieval | 关键词召回 |
| RRF | 融合不同检索结果 |
| Rerank | 精细相关性排序 |
| Prompt | 组织最终上下文 |
| LLM | 根据上下文生成回答 |

这里需要区分两个指标：

- Recall：真正相关的文档，有多少被第一阶段召回。
- Precision：最终返回的文档中，有多少是真正相关的。

混合检索主要帮助提高召回能力。

Rerank 主要帮助改善最终排序和精度。

Rerank 无法找回第一阶段完全没有召回的文档。因此，候选集质量仍然非常重要。

## 十一、Rerank 的工程注意事项

Rerank 可以改善检索质量，但也会引入额外成本。

生产环境中需要关注以下问题。

### 1. 候选数量

候选数量越多，Rerank 需要处理的文档通常越多。

例如：

| 候选数量 | 最终保留数量 |
|---:|---:|
| 10 | 3 |
| 20 | 5 |
| 50 | 5 |
| 100 | 5 |

这不是固定配置。

需要根据召回率、延迟、模型成本和文档长度进行评估。

### 2. 文档长度

Rerank 模型通常有输入长度限制。

如果 Chunk 过长，可能出现截断，导致模型无法看到完整内容。

因此，Chunk Size 不仅影响 Embedding 检索，也会影响 Rerank 的效果。

### 3. 延迟与成本

每次 Rerank 都需要额外执行模型推理。

如果使用托管 API，还需要考虑：

- 网络请求延迟。
- API 调用费用。
- 并发限制。
- 超时与重试。
- 服务不可用时的降级策略。

### 4. 结果数量

Rerank 后并不是返回越多越好。

如果最终给 LLM 提供大量低相关文档，可能增加上下文噪声和 Token 消耗。

应该根据问题复杂度和上下文预算控制最终结果数量。

### 5. 评估检索效果

不能只凭主观感觉判断检索效果。

建议构建一组固定的查询与相关文档标注数据，比较不同检索方案。

常见指标：

| 指标 | 作用 |
|---|---|
| Recall@K | 前 K 个结果中是否召回相关文档 |
| Precision@K | 前 K 个结果中相关文档的比例 |
| MRR | 第一个相关结果的排名表现 |
| NDCG@K | 考虑相关性等级和排名位置的效果 |
| Latency | 检索整体耗时 |
| Cost | 单次检索成本 |

可以对比：

```text
方案 A：纯向量检索

方案 B：BM25 关键词检索

方案 C：混合检索 + RRF

方案 D：混合检索 + RRF + Rerank
```

通过统一数据集进行评估，才能判断优化是否真正有效。

## 十二、总结

本文介绍了 RAG 检索优化中的两个重要技术。

**混合检索（Hybrid Search）：**

1. Dense Retrieval 使用 Embedding 进行语义检索。
2. Sparse Retrieval 使用 BM25 等算法进行关键词检索。
3. 两种检索方式具有互补优势。
4. RRF 可以根据不同检索结果的排名进行融合。
5. LangChain 可以通过多个 Retriever 组合实现混合检索。

**Rerank（重排序）：**

1. Rerank 对第一阶段召回的候选文档重新评分。
2. Cross-Encoder 会联合处理 Query 和 Document。
3. Embedding 更适合大规模候选召回。
4. Rerank 更适合候选集的精细排序。
5. Rerank 无法弥补第一阶段完全没有召回的文档。
6. 实际系统需要权衡检索质量、延迟和成本。

最终可以形成一条更加完整的检索链路：

```text
用户查询
   ↓
Hybrid Search
   ↓
Dense + Sparse
   ↓
RRF 融合
   ↓
候选文档
   ↓
Rerank
   ↓
最终相关文档
   ↓
Prompt
   ↓
LLM
   ↓
回答
```

到这里，我们已经从基础向量检索，进一步学习了混合检索和重排序。

下一篇将进入 RAG 的完整执行链路：

**RAG Chain：如何将 Retriever、Prompt 和 LLM 组合成完整应用？**

届时会把前面学习的知识串联起来，实现一个完整的 RAG 问答流程。

## 参考资料

- [LangChain - Improve retrieval quality](https://docs.langchain.com/oss/python/langchain/retrieval-optimization)
- [LangChain - BM25 Retriever](https://python.langchain.com/docs/integrations/retrievers/bm25/)
- [LangChain - Cohere Rerank](https://python.langchain.com/docs/integrations/retrievers/cohere-reranker/)
- [Reciprocal Rank Fusion 原始论文](https://dl.acm.org/doi/10.1145/1571941.1572114)
- [Hugging Face - Cross-Encoder](https://www.sbert.net/examples/cross_encoder/applications/README.html)