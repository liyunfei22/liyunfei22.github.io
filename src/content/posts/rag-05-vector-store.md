---
title: "Vector Store：向量数据库、索引与数据管理"
pubDatetime: 2026-09-24T10:00:00+08:00
description: "RAG 系列第 5 篇：Vector Store 的工作流程、向量索引、Chroma 持久化、Metadata Filter 和向量数据库选型。"
tags: [RAG]
---
## 一、什么是 Vector Store？

在上一篇中，我们学习了如何使用 Embedding 模型将文本转换为向量，以及如何通过相似度计算找到相关内容。

但是，前面的示例使用的是内存中的向量存储。

如果知识库中有几十万甚至上百万个 Chunk，就需要考虑：

- 如何持久化保存向量？
- 如何快速检索相似向量？
- 如何管理文档和向量之间的关系？
- 如何更新已经存在的文档？
- 如何删除失效的知识？
- 如何根据 Metadata 限定检索范围？

这些问题就是 Vector Store 需要解决的。

**Vector Store（向量存储）是用于存储、管理和检索向量数据的组件。**

在 RAG 中，它通常负责保存以下信息：

1. 文档向量（Embedding）。
2. 原始文本内容。
3. 文档 ID。
4. Metadata 元数据。

可以简单理解为：

```text
Vector Store
    |
    +-- Document ID
    |
    +-- Embedding Vector
    |
    +-- Page Content
    |
    +-- Metadata
```

Vector Store 不只是一个保存向量的数据库，它还需要提供向量检索、数据管理和过滤等能力。

## 二、Vector Store 的核心工作流程

在 RAG 中，Vector Store 主要参与两个阶段：

- 知识入库阶段。
- 在线检索阶段。

### 1. 知识入库阶段

前面已经学习过：

```text
Document Loader
       |
       v
Document
       |
       v
Text Splitter
       |
       v
Chunk
       |
       v
Embedding
       |
       v
Vector Store
```

这里需要理解一个重要过程：

当调用 Vector Store 的 `add_documents()` 时，通常不需要我们提前手动计算所有向量。

因为 Vector Store 初始化时已经配置了 Embedding 模型。

它会自动完成：

1. 提取 Document 的文本内容。
2. 调用 Embedding 模型生成向量。
3. 将向量、文本和 Metadata 写入存储。
4. 返回对应的文档 ID。

例如：

```python
vector_store.add_documents(
    documents=documents
)
```

底层就会完成文本向量化和数据写入。

### 2. 在线检索阶段

当用户提出问题时：

```text
用户问题
   |
   v
Embedding
   |
   v
Query Vector
   |
   v
Vector Store
   |
   v
相似度搜索
   |
   v
Top-K Documents
```

Vector Store 根据查询向量，在已有索引中寻找相似向量，并返回对应的 Document。

因此，Vector Store 将向量计算和向量存储结合起来，提供了统一的检索能力。

## 三、Vector Store 与普通数据库有什么区别？

普通关系型数据库主要面向结构化数据查询。

例如：

```sql
SELECT *
FROM users
WHERE age > 18;
```

它擅长根据明确的字段、条件和索引查询数据。

而 Vector Store 主要解决向量相似度搜索问题。

例如：

```text
查询向量：
[0.12, 0.35, -0.21, ...]

在向量库中找到：
与查询向量最相似的 K 个向量
```

两者的核心区别：

| 对比维度 | 关系型数据库 | Vector Store |
|---|---|---|
| 主要数据 | 结构化数据 | 向量、文本、元数据 |
| 核心查询 | 条件查询 | 向量相似度查询 |
| 典型索引 | B-Tree、Hash | HNSW、IVF 等 |
| 查询条件 | 字段、范围、关系 | 向量距离、Metadata Filter |
| 典型用途 | 事务、业务数据 | 语义检索、相似内容搜索 |

需要注意：

这并不意味着 Vector Store 只能存储向量，也不意味着关系型数据库不能进行向量检索。

例如 PostgreSQL 通过 pgvector 扩展也可以存储向量，并执行相似度搜索。

实际系统中，关系型数据库和向量数据库也经常配合使用。

## 四、向量索引：为什么需要索引？

假设知识库中只有 100 个向量。

当用户发起查询时，可以直接计算查询向量与全部 100 个向量之间的距离，然后排序。

这种方式称为暴力检索（Brute-force Search）。

如果知识库有 100 万个向量呢？

每次查询都需要比较大量向量，计算开销会明显增加。

因此，需要使用专门的向量索引结构，提高检索效率。

### 1. 暴力检索

假设向量集合为：

\[
V = \{v_1,v_2,\ldots,v_n\}
\]

查询向量为 \(q\)。

暴力检索需要计算：

\[
d(q,v_i),\quad i=1,2,\ldots,n
\]

然后对所有结果进行排序，返回 Top-K。

优点：

- 逻辑简单。
- 结果准确。
- 不需要复杂索引结构。

缺点：

- 数据量越大，计算成本越高。
- 查询性能可能无法满足大规模场景。

### 2. ANN：近似最近邻搜索

ANN（Approximate Nearest Neighbor）是近似最近邻搜索。

它的核心思想是：

**不再要求每次都比较全部向量，而是通过索引结构快速找到一批可能最接近查询向量的候选结果。**

ANN 通常能够显著降低查询开销，但可能无法保证每次都找到数学意义上的精确最近邻。

这就涉及一个权衡：

- 检索速度。
- 检索准确性。
- 索引构建成本。
- 内存占用。

### 3. HNSW 索引

HNSW（Hierarchical Navigable Small World）是一种常见的近似最近邻索引算法。

它通过多层图结构组织向量。

可以简单理解为：

```text
          顶层
       A ------ B
        \      /
         \    /
          \  /
          中层
      A -- C -- B
       \   |   /
        \  |  /
         \ | /
          底层
   A -- C -- D -- E -- F
```

查询时，算法会从较高层开始寻找可能接近目标的位置，再逐步进入更细粒度的图结构。

它能够避免对所有向量进行完整遍历。

HNSW 常见的参数包括：

| 参数 | 含义 |
|---|---|
| M | 每个节点构建图连接时的最大邻居数量相关参数 |
| ef_construction | 构建索引时的候选搜索范围 |
| ef_search | 查询时的候选搜索范围 |

一般来说：

- 增大 `M`，可能提高索引连接质量，但会增加内存开销。
- 增大 `ef_construction`，通常有助于提升索引构建质量，但会增加构建成本。
- 增大 `ef_search`，通常有助于提高召回率，但会增加查询成本。

具体参数行为和默认值取决于向量数据库的实现。

### 4. IVF 索引

IVF（Inverted File Index）是一种基于聚类思想的向量索引。

它会先将向量划分为多个聚类区域。

查询时：

1. 找到与查询向量接近的聚类中心。
2. 选择部分聚类进行搜索。
3. 在选定区域内查找最近邻。
4. 返回 Top-K 结果。

示意：

```text
              向量空间

      +-----------------------+
      |       Cluster A       |
      |   o  o  o  o           |
      |                       |
      |               Cluster B
      |               o  o  o |
      |                       |
      |   Cluster C           |
      |   o  o  o  o          |
      +-----------------------+
```

IVF 可以通过限制搜索的聚类数量减少计算量。

常见参数：

- `nlist`：聚类中心的数量。
- `nprobe`：查询时探测的聚类数量。

`nprobe` 越大，通常搜索范围越广，召回率可能越高，但查询成本也会增加。

### 5. HNSW 与 IVF 的区别

| 对比 | HNSW | IVF |
|---|---|---|
| 核心思想 | 多层图搜索 | 聚类分区搜索 |
| 检索方式 | 图遍历 | 选择聚类后搜索 |
| 索引构建 | 构建图连接 | 聚类与倒排列表 |
| 参数关注 | M、ef_construction、ef_search | nlist、nprobe |
| 典型特点 | 高效的近似邻居搜索 | 可控制搜索的聚类范围 |

并不是所有向量数据库都支持所有索引算法。

实际选型需要结合数据规模、查询延迟、召回率和资源消耗。

## 五、LangChain 的 VectorStore 抽象

LangChain 并不要求开发者直接使用某一种向量数据库。

它通过 `VectorStore` 抽象接口，将不同向量存储实现统一起来。

核心接口位于：

```python
from langchain_core.vectorstores import VectorStore
```

常用方法：

| 方法 | 作用 |
|---|---|
| `add_documents()` | 添加 Document |
| `add_texts()` | 添加文本 |
| `delete()` | 删除数据 |
| `get_by_ids()` | 根据 ID 获取文档 |
| `similarity_search()` | 相似度检索 |
| `similarity_search_with_score()` | 检索并返回分数 |
| `similarity_search_by_vector()` | 根据向量检索 |
| `as_retriever()` | 转换成 Retriever |
| `aadd_documents()` | 异步添加文档 |
| `asimilarity_search()` | 异步检索 |

这里需要理解：

LangChain 的 VectorStore 是一层统一抽象，不是一个具体的数据库。

例如：

```text
             Application
                   |
                   v
          LangChain VectorStore
                   |
       +-----------+-----------+
       |           |           |
       v           v           v
     Chroma      Qdrant     PGVector
```

应用层使用统一接口，底层可以根据需要切换不同的向量存储实现。

不过，不同实现支持的过滤语法、索引参数、异步操作和数据管理能力并不完全相同。

## 六、使用 Chroma 实现持久化向量存储

前面我们使用了 InMemoryVectorStore。

它的数据只存在内存中，不适合需要长期保存的知识库。

这里使用 Chroma 实现一个本地持久化向量存储。

### 1. 安装依赖

```bash
pip install -U langchain-chroma langchain-openai
```

### 2. 初始化 Embedding

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)
```

### 3. 创建 Chroma Vector Store

```python
from langchain_chroma import Chroma

vector_store = Chroma(
    collection_name="technical_documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
```

参数说明：

- `collection_name`：集合名称。
- `embedding_function`：负责文本向量化的 Embedding 模型。
- `persist_directory`：本地持久化存储目录。

Chroma 会在指定目录保存相关数据。

### 4. 添加 Document

```python
from langchain_core.documents import Document

documents = [
    Document(
        id="doc-001",
        page_content="Python 是一种高级编程语言。",
        metadata={
            "source": "python.md",
            "category": "language",
        },
    ),
    Document(
        id="doc-002",
        page_content="Python 支持面向对象编程。",
        metadata={
            "source": "python.md",
            "category": "language",
        },
    ),
    Document(
        id="doc-003",
        page_content="JavaScript 是一种动态类型语言。",
        metadata={
            "source": "javascript.md",
            "category": "language",
        },
    ),
]

ids = vector_store.add_documents(
    documents=documents,
)

print(ids)
```

这里通过 `Document.id` 指定了文档 ID。

也可以在调用 `add_documents()` 时通过 `ids` 参数指定 ID。

对于需要更新和删除的知识库，建议在入库阶段就建立稳定的 ID 管理机制。

### 5. 执行相似度检索

```python
results = vector_store.similarity_search(
    query="什么是 Python？",
    k=2,
)

for document in results:
    print(document.page_content)
    print(document.metadata)
```

Chroma 会通过 Embedding 模型生成查询向量，再执行相似度搜索。

### 6. 获取检索分数

```python
results = vector_store.similarity_search_with_score(
    query="什么是 Python？",
    k=2,
)

for document, score in results:
    print(document.page_content)
    print("score:", score)
```

这里需要注意，Chroma 的具体分数含义与距离度量配置有关。

不要直接将距离值当作余弦相似度百分比。

## 七、Vector Store 的数据管理

一个真正可用的知识库，不仅要能够添加和查询数据，还需要支持更新和删除。

### 1. 添加数据

```python
vector_store.add_documents(
    documents=[
        Document(
            id="doc-004",
            page_content="JavaScript 支持异步编程。",
            metadata={
                "source": "javascript.md",
                "category": "language",
            },
        )
    ]
)
```

添加数据时，通常会执行：

```text
Document
   ↓
Embedding
   ↓
向量生成
   ↓
写入 Vector Store
```

### 2. 根据 ID 删除数据

```python
vector_store.delete(
    ids=["doc-004"]
)
```

通过 ID 可以删除指定文档及其对应的向量数据。

### 3. 更新数据

当原始文档内容发生变化时，需要同步更新向量库。

Chroma 集成提供了 `update_documents()`：

```python
updated_document = Document(
    page_content="JavaScript 支持 Promise 和 async/await。",
    metadata={
        "source": "javascript.md",
        "category": "language",
    },
)

vector_store.update_documents(
    ids=["doc-003"],
    documents=[updated_document],
)
```

更新过程中需要重新计算新内容的 Embedding，并更新存储的数据。

需要注意：

不同 Vector Store 的更新语义和实现方式可能不同。使用之前应确认对应集成的 API 支持情况。

### 4. 为什么需要稳定的 Document ID？

假设一个文档被切分为多个 Chunk：

```text
python.md
   |
   +-- Chunk 1
   +-- Chunk 2
   +-- Chunk 3
```

如果没有稳定的 ID，当原始文档发生变化时，就很难准确定位需要更新或删除的数据。

因此，工程上通常会建立稳定的 ID 规则。

例如：

```text
文档 ID：
python.md

Chunk ID：
python.md:chunk:0001
python.md:chunk:0002
python.md:chunk:0003
```

实际系统中也可以使用 UUID，或者通过文档标识、版本和 Chunk 序号生成 ID。

重要的是：

**同一个知识单元需要具有可追踪、可管理的唯一标识。**

## 八、Metadata Filter：元数据过滤

在上一篇中，我们已经介绍了 Metadata 的作用。

Vector Store 不仅可以根据向量相似度搜索，还可以结合 Metadata 限定检索范围。

例如：

```python
results = vector_store.similarity_search(
    query="什么是 Python？",
    k=5,
    filter={
        "category": "language"
    },
)
```

这里的 `filter` 表示只在符合指定元数据条件的数据中进行检索。

还可以组合条件：

```python
results = vector_store.similarity_search(
    query="什么是 Python？",
    k=5,
    filter={
        "$and": [
            {"category": "language"},
            {"source": "python.md"},
        ]
    },
)
```

上面的过滤表达式是 Chroma 风格的示例，不同向量数据库的过滤语法可能不同。

### Metadata Filter 有什么价值？

它可以解决很多检索范围控制问题：

1. 根据文档来源进行过滤。
2. 根据文档分类进行过滤。
3. 根据版本号过滤。
4. 根据时间范围过滤。
5. 根据数据所属范围进行隔离。

例如：

```text
用户查询
   |
   v
Metadata Filter
   |
   v
限定候选文档
   |
   v
向量相似度检索
   |
   v
返回 Top-K
```

需要注意，Metadata Filter 不等同于权限控制。

如果系统涉及数据隔离或访问控制，必须在服务端可信地确定过滤条件，不能直接信任客户端传入的过滤参数。

## 九、向量数据库常见选型

LangChain 支持大量 Vector Store 集成。

不同数据库的设计目标、部署方式和能力存在差异。

### 1. Chroma

Chroma 是一个比较容易上手的向量数据库。

特点：

- 使用简单。
- 支持本地持久化。
- 适合本地开发和实验。
- 提供 LangChain 集成。

适合学习 RAG 和构建轻量级知识库原型。

### 2. FAISS

FAISS 是一个高效的向量相似度搜索库。

特点：

- 专注于向量检索。
- 支持多种索引算法。
- 适合本地向量搜索。
- 可以根据需要自行组织数据持久化和管理逻辑。

需要注意，FAISS 本身更接近向量检索库，并不是提供完整数据库服务能力的传统数据库。

### 3. Qdrant

Qdrant 是专门面向向量搜索的数据库。

特点：

- 支持向量索引。
- 支持 Metadata 过滤。
- 支持多种向量检索方式。
- 提供服务端部署方案。
- 支持 LangChain 集成。

适合需要独立部署向量检索服务的场景。

### 4. Milvus

Milvus 是面向大规模向量检索的数据库系统。

特点：

- 面向大规模向量数据。
- 支持多种索引类型。
- 支持分布式部署。
- 提供丰富的向量检索能力。

适合需要处理大规模向量数据的系统。

### 5. pgvector

pgvector 是 PostgreSQL 的向量扩展。

特点：

- 可以在 PostgreSQL 中存储向量。
- 支持向量相似度查询。
- 可以结合 PostgreSQL 原有的数据管理能力。
- 适合已有 PostgreSQL 技术体系的应用。

如果系统本身已经使用 PostgreSQL，pgvector 可以减少额外引入一套数据库的复杂度。

### 6. 常见方案对比

| 方案 | 类型 | 典型使用场景 |
|---|---|---|
| InMemoryVectorStore | 内存向量存储 | 学习、简单测试 |
| Chroma | 向量数据库 | 本地开发、轻量应用 |
| FAISS | 向量检索库 | 本地检索、算法实验 |
| Qdrant | 向量数据库 | 独立向量服务 |
| Milvus | 向量数据库 | 大规模向量检索 |
| pgvector | PostgreSQL 扩展 | 现有 PostgreSQL 系统 |

选型时不要只看向量检索速度，还要考虑：

- 数据规模。
- 查询并发。
- 持久化能力。
- Metadata 过滤能力。
- 索引类型。
- 部署与运维成本。
- 备份和恢复能力。
- 数据更新与删除能力。

## 十、向量数据库在 RAG 中的工程职责

当 RAG 从简单 Demo 进入实际系统时，Vector Store 不应该只被看作一个简单的查询组件。

还需要考虑完整的数据管理过程。

例如：

```mermaid
flowchart TD
    A[原始文档] --> B[文档解析]
    B --> C[文本切分]
    C --> D[生成 Chunk ID]
    D --> E[Embedding]
    E --> F[(Vector Store)]

    G[文档更新] --> H[定位旧版本 Chunk]
    H --> I[删除或更新旧数据]
    I --> C

    J[用户查询] --> K[Query Embedding]
    K --> L[Metadata Filter]
    F --> L
    L --> M[ANN 检索]
    M --> N[Top-K Documents]
```

一个完整的知识库需要具备：

**1. 数据写入**

支持批量写入、增量写入和数据去重。

**2. 数据更新**

原始文档更新后，能够找到对应 Chunk 并重新生成向量。

**3. 数据删除**

原始文档失效后，能够删除对应的 Chunk 和向量。

**4. 数据追踪**

能够根据文档 ID、Chunk ID 和 Metadata 找到数据来源。

**5. 检索优化**

根据数据规模和查询特点选择合适的索引算法。

**6. 数据隔离**

根据可信的业务范围、文档属性和访问权限控制检索范围。

这些能力共同决定了向量知识库能否稳定运行。

## 十一、总结

本文介绍了 Vector Store 的核心职责、向量索引和数据管理机制。

需要掌握以下知识：

1. Vector Store 负责向量、文本、Metadata 的存储和检索。
2. `add_documents()` 可以完成 Document 向量化和存储。
3. 暴力检索需要比较所有向量，适合数据规模较小的场景。
4. ANN 通过近似最近邻算法提高大规模向量检索效率。
5. HNSW 和 IVF 是常见的向量索引算法。
6. LangChain 通过 VectorStore 抽象统一不同存储实现。
7. 向量数据库需要支持数据添加、更新、删除和查询。
8. Metadata Filter 可以限制检索范围。
9. Document ID 和 Chunk ID 对知识库数据管理非常重要。
10. 向量数据库选型需要综合考虑检索能力、数据规模和运维成本。

至此，我们已经了解了 RAG 中向量存储的核心机制。

接下来需要解决另一个问题：

**Vector Store 负责存储和搜索，那么 Retriever 又是什么？**

下一篇将进入 Retriever，理解它与 Vector Store 的区别，以及如何使用相似度检索、MMR 和相似度阈值构建检索器。

## 参考资料

- [LangChain - Vector Store Integrations](https://docs.langchain.com/oss/python/integrations/vectorstores)
- [LangChain - VectorStore API Reference](https://reference.langchain.com/python/langchain-core/vectorstores/)
- [Chroma 官方文档](https://docs.trychroma.com/)
- [Qdrant 官方文档](https://qdrant.tech/documentation/)
- [Milvus 官方文档](https://milvus.io/docs)
- [FAISS 官方项目](https://github.com/facebookresearch/faiss)
- [pgvector 官方项目](https://github.com/pgvector/pgvector)