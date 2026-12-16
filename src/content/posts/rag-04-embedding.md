---
title: "Embedding 与向量检索：文本如何转换成向量？"
pubDatetime: 2026-09-23T15:00:00+08:00
description: "RAG 系列第 4 篇：Embedding 如何把文本变成向量，向量空间与相似度计算，并用 LangChain 完成向量存储与检索。"
tags: [RAG]
---
## 一、为什么 RAG 需要 Embedding？

在前面的文章中，我们已经完成了文档加载和文本切分。

此时，知识库中已经有了很多 Chunk：

```text
Chunk 1：Python 是一种高级编程语言。
Chunk 2：Python 支持面向对象编程。
Chunk 3：JavaScript 是一种动态类型语言。
Chunk 4：JavaScript 可以运行在浏览器中。
```

现在有一个问题：

用户输入：

```text
什么是 Python？
```

系统应该如何从这些 Chunk 中找到最相关的内容？

最简单的方式是关键词匹配。

例如，直接搜索包含 `Python` 的文本。

但关键词匹配存在一个明显的问题：**它无法很好地理解不同表达之间的语义关系。**

例如：

```text
用户问题：
如何定义一个函数？

知识库内容：
Python 使用 def 关键字声明函数。
```

两段文本没有完全相同的关键词，但它们在语义上是相关的。

如果只依赖关键词匹配，就可能无法准确找到相关内容。

Embedding 就是为了解决这类问题而引入的技术。

它可以将文本转换成固定维度的数值向量，让计算机能够通过数学计算比较不同文本之间的语义相似程度。

## 二、什么是 Embedding？

Embedding 是一种将数据映射到向量空间的技术。

在 RAG 中，我们主要使用文本 Embedding，也就是将文本转换成一个由浮点数组成的向量。

例如：

```text
原始文本：

Python 是一种高级编程语言。

        ↓

Embedding 模型

        ↓

向量：

[0.12, 0.35, -0.21, 0.48, 0.16, ...]
```

这个向量就是文本的 Embedding 表示。

可以把它理解为：

**Embedding 模型将文本中的语义信息编码成计算机可以进行数学运算的数值表示。**

例如，两个不同的句子：

```text
文本 A：
Python 是一种编程语言。

文本 B：
Python 是一种高级程序设计语言。
```

它们表达的意思非常接近。

Embedding 模型通常会将它们映射到向量空间中相对接近的位置。

而下面这段文本：

```text
文本 C：
今天的天气非常不错。
```

与前两段文本的语义差异较大，通常会在向量空间中表现出更大的距离。

需要注意：

Embedding 并不是简单地为每个词分配一个数字，也不是通过关键词数量来计算相似度。

它依赖模型从大量数据中学习文本与语义之间的表示关系。具体如何表示、哪些内容被认为相似，取决于模型本身。

## 三、向量空间是什么？

理解 Embedding，需要先理解向量空间。

向量可以看作由多个数值组成的数组。

例如：

```python
vector_a = [0.1, 0.2]
vector_b = [0.3, 0.4]
```

这里的向量只有两个维度，可以简单地将它们表示在二维坐标系中。

<figure>
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/3a/2D_vector.svg" alt="二维向量示意图" />
</figure>

实际 Embedding 模型生成的向量通常具有更高的维度，例如数百维或数千维。

假设某个模型生成 1536 维向量：

```text
[
  0.123,
  -0.245,
  0.531,
  ...
  0.087
]
```

那么：

- 每个数字代表向量中的一个维度。
- 所有维度共同构成文本的向量表示。
- 向量维度由 Embedding 模型决定。

我们不需要人为规定每个维度代表什么具体词语或语义。

模型通过训练学习这些维度如何共同表达文本特征。

### 1. 为什么相似文本的向量会接近？

Embedding 模型通过训练学习文本的语义表示。

当不同文本表达相近的含义时，模型通常会将它们映射到向量空间中相对接近的位置。

例如：

```text
文本 A：如何学习 Python？
文本 B：Python 应该怎么入门？
文本 C：如何配置 MySQL？
```

通常情况下：

- A 与 B 的语义比较接近。
- A 与 C 的语义差异比较大。

因此，A 与 B 的向量通常会比 A 与 C 的向量更相似。

这就是语义向量检索的基础。

不过，向量接近不代表文本一定可以互换。Embedding 表达的是模型学到的相似性，并不等于对文本含义进行严格的逻辑判断。

## 四、Embedding 模型是如何工作的？

从应用开发的角度，不需要深入模型内部的神经网络计算，也可以先理解它的基本工作流程。

```mermaid
flowchart TD
    A[输入文本] --> B[文本预处理与 Tokenization]
    B --> C[模型编码]
    C --> D[语义特征表示]
    D --> E[向量输出]
```

主要包括以下几个步骤。

### 1. 输入文本

例如：

```text
Python 是一种高级编程语言。
```

### 2. Tokenization

模型首先会将文本转换为 Token 序列。

Token 不一定等于一个汉字、一个英文单词或一个字符。

具体如何切分，取决于模型使用的 Tokenizer。

### 3. 模型编码

模型对 Token 序列进行编码，提取文本中的语义特征。

具体模型可能使用 Transformer 等神经网络架构。

### 4. 向量输出

模型将编码结果转换成固定维度的向量。

例如：

```python
[
    0.123,
    -0.245,
    0.531,
    0.087,
    ...
]
```

不同 Embedding 模型的网络结构、训练目标和向量维度可能不同。

对于应用开发者来说，通常不需要自己实现这一套模型，而是通过 Embedding API 调用已经训练好的模型。

## 五、LangChain 中的 Embeddings 接口

LangChain 对不同提供商的 Embedding 模型进行了统一抽象。

核心接口是：

```python
from langchain_core.embeddings import Embeddings
```

它主要提供四个方法：

| 方法 | 作用 |
|---|---|
| `embed_documents()` | 将多个文档转换为向量 |
| `embed_query()` | 将单条查询转换为向量 |
| `aembed_documents()` | 异步转换多个文档 |
| `aembed_query()` | 异步转换单条查询 |

其中，最重要的是前两个方法。

### 1. embed_documents()

将多个文本转换为向量。

```python
texts = [
    "Python 是一种高级编程语言。",
    "JavaScript 是一种动态类型语言。",
]

vectors = embeddings.embed_documents(texts)
```

返回结果是一个二维数组：

```python
[
    [0.12, 0.35, -0.21, ...],
    [0.18, 0.27, -0.15, ...],
]
```

每一条文本对应一个向量。

### 2. embed_query()

将单条查询转换成向量。

```python
query = "什么是 Python？"

query_vector = embeddings.embed_query(query)
```

返回一个一维向量：

```python
[0.15, 0.31, -0.18, ...]
```

### 3. 为什么要区分文档和查询？

因为 RAG 存在两个不同的处理阶段：

**知识入库阶段：**

```text
Chunk 1
Chunk 2
Chunk 3
   ↓
embed_documents()
   ↓
多个文档向量
```

**用户查询阶段：**

```text
用户问题
   ↓
embed_query()
   ↓
查询向量
```

之后，系统通过查询向量与知识库中的文档向量进行相似度比较。

通常，查询和文档需要使用兼容的向量空间。

部分 Embedding 模型会为查询和文档提供不同的编码方式，因此 LangChain 将两个方法分别抽象出来。

## 六、使用 OpenAI Embeddings 生成向量

下面使用 LangChain 的 OpenAI Embeddings 集成进行实践。

### 1. 安装依赖

```bash
pip install -U langchain-openai
```

### 2. 配置 API Key

在环境变量中配置：

```bash
export OPENAI_API_KEY="your-api-key"
```

### 3. 初始化 Embedding 模型

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
)
```

这里使用的是 OpenAI 的 `text-embedding-3-small` 模型。

### 4. 将文本转换为向量

```python
texts = [
    "Python 是一种高级编程语言。",
    "Python 支持面向对象编程。",
    "JavaScript 是一种动态类型语言。",
]

vectors = embeddings.embed_documents(texts)

print(len(vectors))
print(len(vectors[0]))
print(vectors[0])
```

可以观察：

- `len(vectors)` 表示生成了多少个向量。
- `len(vectors[0])` 表示每个向量的维度。
- `vectors[0]` 是第一段文本对应的向量。

对于该模型，默认输出维度为 1536。

### 5. 生成查询向量

```python
query = "什么是 Python？"

query_vector = embeddings.embed_query(query)

print(len(query_vector))
```

至此，我们已经完成了从文本到向量的转换。

但是，得到向量之后还需要解决一个问题：

如何比较两个向量之间的相似程度？

## 七、向量相似度计算

向量检索的核心是计算查询向量与文档向量之间的相似程度。

常见的计算方式有：

1. Cosine Similarity（余弦相似度）。
2. Euclidean Distance（欧氏距离）。
3. Dot Product（点积）。

### 1. 余弦相似度

余弦相似度通过计算两个向量夹角的余弦值，衡量它们方向上的相似程度。

公式：

\[
\operatorname{cosine}(A,B)
=
\frac{A \cdot B}
{\|A\|\|B\|}
\]

其中：

- \(A \cdot B\)：两个向量的点积。
- \(\|A\|\)：向量 A 的模长。
- \(\|B\|\)：向量 B 的模长。

通常情况下，余弦相似度越接近 1，表示两个向量的方向越接近。

在常见的非零向量场景中：

| 相似度 | 含义 |
|---|---|
| 接近 1 | 方向相近 |
| 接近 0 | 方向近似正交 |
| 接近 -1 | 方向相反 |

这里的数值只是几何上的相似程度，不应该直接理解成文本语义相似的百分比。

使用 Python 可以自行实现：

```python
import numpy as np

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)

    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )
```

例如：

```python
vector_a = [1, 0]
vector_b = [0.9, 0.1]
vector_c = [0, 1]

print(cosine_similarity(vector_a, vector_b))
print(cosine_similarity(vector_a, vector_c))
```

可以看到，A 和 B 的方向更接近，因此余弦相似度更高。

### 2. 欧氏距离

欧氏距离用于计算两个向量在空间中的直线距离。

公式：

\[
d(A,B)=\sqrt{\sum_{i=1}^{n}(A_i-B_i)^2}
\]

距离越小，表示两个向量在空间中的位置越接近。

Python 实现：

```python
import numpy as np

def euclidean_distance(a, b):
    return np.linalg.norm(
        np.array(a) - np.array(b)
    )
```

### 3. 点积

点积是两个向量对应维度相乘后求和：

\[
A \cdot B = \sum_{i=1}^{n} A_iB_i
\]

Python 实现：

```python
import numpy as np

def dot_product(a, b):
    return np.dot(a, b)
```

点积不仅受到向量方向影响，也受到向量长度影响。

如果向量已经经过归一化，那么点积与余弦相似度相等。

### 4. 三种计算方式如何选择？

| 计算方式 | 计算结果 | 排序方向 |
|---|---|---|
| 余弦相似度 | 相似度 | 越大越相似 |
| 欧氏距离 | 距离 | 越小越相似 |
| 点积 | 相似度分数 | 通常越大越相似 |

实际使用哪种方式，需要结合 Embedding 模型的训练方式、向量是否归一化，以及向量数据库的索引配置决定。

不能简单地认为余弦相似度永远优于其他指标。

## 八、什么是向量检索？

有了 Embedding 和相似度计算，就可以理解向量检索了。

向量检索的核心过程：

1. 将知识库中的 Chunk 转换为向量。
2. 将这些向量保存到向量存储中。
3. 将用户问题转换为查询向量。
4. 计算查询向量与文档向量之间的相似程度。
5. 按照相似度排序，返回最相关的文档。

例如：

```text
用户问题：
什么是 Python？

       ↓ Embedding

Query Vector

       ↓ 相似度计算

知识库：

Chunk A -> 0.92
Chunk B -> 0.85
Chunk C -> 0.31
Chunk D -> 0.18

       ↓ 排序

返回：

Chunk A
Chunk B
```

这里的分数仅用于说明检索过程，不代表真实模型的固定输出。

### 1. Top-K 检索

向量检索通常会返回排名靠前的 K 条结果。

例如：

```python
k = 3
```

表示返回最相关的三个结果。

为什么需要 Top-K？

因为用户问题可能涉及多个知识点，只返回一个 Chunk 不一定能提供完整上下文。

但 K 也不是越大越好。

K 太小可能遗漏必要信息，K 太大可能引入大量无关内容。

因此需要根据检索效果和上下文长度进行调整。

### 2. 相似度阈值

除了 Top-K，还可以设置相似度阈值。

例如：

```text
只保留相似度达到指定标准的检索结果。
```

这样可以减少相关性较低的文本进入 Prompt。

需要注意，不同向量数据库可能返回距离或相似度分数，分数的方向和范围也可能不同。

因此，不能在没有确认评分定义的情况下，直接使用同一个阈值。

## 九、Vector Store：向量存储

如果每次用户提问时，都重新计算所有文档的 Embedding 和相似度，效率会非常低。

因此，需要将文档向量提前存储起来。

这就是 Vector Store 的作用。

Vector Store 不只是一个保存浮点数组的地方。

它通常还负责：

- 文档与向量的存储。
- 向量索引。
- 相似度搜索。
- Metadata 过滤。
- 文档新增、更新和删除。

整体关系：

```mermaid
flowchart TD
    A[原始 Chunk] --> B[Embedding 模型]
    B --> C[Document Vector]
    C --> D[(Vector Store)]

    E[用户问题] --> F[Embedding 模型]
    F --> G[Query Vector]
    G --> H[向量检索]
    D --> H
    H --> I[Top-K 结果]
```

### 常见向量存储方案

| 名称 | 类型 | 特点 |
|---|---|---|
| FAISS | 向量检索库 | 高效相似度搜索，适合本地使用 |
| Chroma | 向量数据库 | 上手简单，适合开发和实验 |
| Milvus | 向量数据库 | 面向大规模向量检索 |
| Qdrant | 向量数据库 | 支持向量检索和条件过滤 |
| Pinecone | 托管向量数据库 | 提供托管式向量检索服务 |
| pgvector | PostgreSQL 扩展 | 在 PostgreSQL 中存储和检索向量 |

它们的部署方式、索引能力、扩展能力和运维方式有所不同。

LangChain 通过 VectorStore 抽象接口，将不同存储实现统一起来。

应用层可以使用相近的操作方式，而不必直接依赖某个数据库的底层 API。

## 十、使用 LangChain 完成向量存储与检索

下面将前面学到的 Embedding 和 Vector Store 串联起来。

为了让示例尽可能简单，这里使用 LangChain 提供的 `InMemoryVectorStore`。

它适合学习和本地实验，数据存储在内存中，进程结束后不会自动持久化，不适合直接作为生产知识库。

### 1. 安装依赖

```bash
pip install -U langchain-core langchain-openai
```

### 2. 准备 Document

```python
from langchain_core.documents import Document

documents = [
    Document(
        page_content="Python 是一种高级编程语言。",
        metadata={"source": "python.md"},
    ),
    Document(
        page_content="Python 支持面向对象编程。",
        metadata={"source": "python.md"},
    ),
    Document(
        page_content="JavaScript 是一种动态类型语言。",
        metadata={"source": "javascript.md"},
    ),
    Document(
        page_content="JavaScript 可以运行在浏览器中。",
        metadata={"source": "javascript.md"},
    ),
]
```

### 3. 初始化 Embedding

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)
```

### 4. 创建 Vector Store

```python
from langchain_core.vectorstores import InMemoryVectorStore

vector_store = InMemoryVectorStore(
    embedding=embeddings
)
```

### 5. 添加文档

```python
vector_store.add_documents(
    documents=documents
)
```

这里发生了什么？

```text
Document 列表
     ↓
提取 page_content
     ↓
Embedding 模型
     ↓
生成文档向量
     ↓
保存向量、文本和 Metadata
     ↓
Vector Store
```

调用 `add_documents()` 时，Vector Store 会使用配置的 Embedding 模型生成向量并保存文档。

### 6. 执行相似度检索

```python
results = vector_store.similarity_search(
    query="什么是 Python？",
    k=2,
)

for document in results:
    print(document.page_content)
    print(document.metadata)
```

这里的 `similarity_search()` 会完成查询向量生成和相似度搜索，并返回排名靠前的 Document。

### 7. 获取相似度分数

如果希望查看检索分数，可以使用：

```python
results = vector_store.similarity_search_with_score(
    query="什么是 Python？",
    k=2,
)

for document, score in results:
    print("内容：", document.page_content)
    print("分数：", score)
```

需要注意：

不同 Vector Store 的分数语义可能不同。

例如，有些实现返回距离，有些实现返回相似度分数。使用之前需要确认具体实现的评分定义。

### 8. 使用 Metadata 过滤

Vector Store 还可以结合 Metadata 进行检索。

例如：

```python
results = vector_store.similarity_search(
    query="什么是 Python？",
    k=2,
    filter={"source": "python.md"},
)
```

这里先通过 Metadata 限定文档范围，再执行向量检索。

具体过滤表达式和支持能力取决于 Vector Store 的实现。

## 十一、Embedding 与 Vector Store 的几个重要问题

### 1. 文档和查询必须使用兼容的 Embedding 模型

假设知识库入库时使用模型 A：

```text
Chunk -> Embedding Model A -> Vector A
```

用户查询时却使用模型 B：

```text
Query -> Embedding Model B -> Vector B
```

即使两个模型生成的向量维度相同，也不代表它们处于相同的向量空间。

因此，不能仅凭维度一致就认为两个模型的向量可以直接比较。

一般应保持文档和查询使用同一套兼容的 Embedding 模型及配置。

### 2. 更换 Embedding 模型需要重新向量化

假设知识库最初使用模型 A：

```text
文档
  ↓
Embedding Model A
  ↓
向量库
```

后来希望切换到模型 B。

不能直接拿模型 B 生成的查询向量，去搜索模型 A 生成的文档向量。

正确做法通常是：

```text
原始文档
   ↓
重新 Embedding
   ↓
新向量
   ↓
重新构建向量索引
```

因此，在设计知识库时，需要考虑 Embedding 模型的版本管理。

### 3. 向量维度必须匹配

假设向量数据库中的索引定义为：

```text
1536 维
```

而新模型输出：

```text
768 维
```

那么就无法直接写入原有的固定维度向量索引。

因此，Embedding 模型和向量数据库的维度配置需要保持一致。

### 4. 向量检索不等于语义理解

Embedding 可以提高语义相关内容的召回能力，但不能保证检索结果一定正确。

例如：

```text
用户问题：
如何关闭一个进程？

知识库：
Linux 进程管理
Windows 进程管理
Python 线程管理
```

向量检索可能找到语义相近的内容，但仍然需要进一步判断它们是否真正满足问题。

对于关键词、数字、版本号、精确标识符等查询，单纯使用向量检索也可能不够理想。

后续可以通过关键词检索、混合检索和 Rerank 等方式进一步优化。

## 十二、总结

本文介绍了 RAG 中 Embedding 与向量检索的基本原理和 LangChain 实现。

需要掌握以下知识：

1. Embedding 是将文本映射到固定维度向量空间的技术。
2. Embedding 模型通过训练学习文本的语义表示。
3. LangChain 使用 `Embeddings` 统一抽象不同提供商的向量模型。
4. `embed_documents()` 用于文档向量化，`embed_query()` 用于查询向量化。
5. 余弦相似度、欧氏距离和点积是常见的向量比较方式。
6. Vector Store 负责向量存储、索引和相似度检索。
7. Top-K 用于控制返回结果数量。
8. 文档向量和查询向量必须处于兼容的向量空间。
9. 更换 Embedding 模型通常需要重新构建向量索引。

到这里，我们已经掌握了 RAG 中从文本到向量，再到相似度检索的基本过程。

下一篇将继续深入：

**Vector Store：向量数据库与检索机制**

重点学习向量存储的内部职责、索引、文档更新与删除、Metadata Filter，以及不同向量数据库的选型思路。

## 参考资料

- [LangChain - Embedding Model Integrations](https://docs.langchain.com/oss/python/integrations/embeddings)
- [LangChain - Embeddings API Reference](https://reference.langchain.com/python/langchain-core/embeddings/embeddings/Embeddings)
- [LangChain - Vector Store API Reference](https://reference.langchain.com/python/langchain-core/vectorstores/)
- [LangChain - InMemoryVectorStore](https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore/)