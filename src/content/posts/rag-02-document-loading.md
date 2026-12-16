---
title: "RAG 文档加载与解析：Document、Document Loader 与 Metadata"
pubDatetime: 2026-09-22T15:00:00+08:00
description: "RAG 系列第 2 篇：Document、Document Loader 和 Metadata，load 与 lazy_load 的区别，以及文档加载模块的组织方式。"
tags: [RAG]
---
## 一、为什么 RAG 需要文档加载？

在 RAG 系统中，知识通常来自各种外部数据源，例如：

- PDF 文档
- Markdown 文件
- TXT 文件
- Word 文档
- HTML 网页
- 数据库中的文本
- 其他外部数据接口

这些数据的存储格式和读取方式并不相同。

例如，PDF 需要专门的解析工具，HTML 需要提取网页正文，Markdown 则需要读取文件并保留文本内容。

如果希望后续的文本切分、Embedding 和向量检索能够使用统一的数据结构，就需要一个文档加载层。

LangChain 通过 **Document 和 Document Loader** 解决这个问题。

整体流程：

```mermaid
flowchart TD
    A[不同来源的数据] --> B[Document Loader]
    B --> C[内容解析与提取]
    C --> D[Document]
    D --> E[Text Splitter]
    E --> F[Embedding]
    F --> G[Vector Store]
```

Document Loader 负责读取和解析数据，Document 负责统一描述解析后的文档内容。

## 二、Document：LangChain 的文档对象

Document 是 LangChain 中用于表示文档内容的数据结构。

它主要包含两个字段：

- `page_content`：文档的文本内容。
- `metadata`：文档的元数据信息。

例如：

```python
from langchain_core.documents import Document

document = Document(
    page_content="Python 是一种高级编程语言。",
    metadata={
        "source": "python.md",
        "category": "programming",
        "version": "1.0",
    },
)

print(document.page_content)
print(document.metadata)
```

输出：

```text
Python 是一种高级编程语言。

{
    'source': 'python.md',
    'category': 'programming',
    'version': '1.0'
}
```

可以将 Document 理解为一个统一的文档载体。

无论原始数据来自 PDF、Markdown 还是其他数据源，经过解析之后，都可以转换成 Document 对象。

### 1. page_content

`page_content` 保存实际的文本内容。

例如：

```python
document = Document(
    page_content="""
    JavaScript 是一种高级编程语言。
    它广泛应用于 Web 前端开发。
    """
)
```

后续文本切分器主要处理的就是 `page_content`。

### 2. metadata

`metadata` 保存与文档相关的附加信息。

例如：

```python
metadata = {
    "source": "javascript.md",
    "page": 1,
    "author": "developer",
    "category": "frontend",
}
```

这些信息本身通常不直接作为主要文本内容参与语义检索，但可以在检索时用于过滤、排序、追踪来源等操作。

例如：

- 根据 `source` 找到文档来源。
- 根据 `category` 限定检索范围。
- 根据 `page` 定位原始 PDF 页码。
- 根据版本字段区分不同文档版本。

需要注意，Metadata 的具体字段由数据源和应用设计决定，并不是 LangChain 强制要求的固定结构。

## 三、Document Loader：文档加载器

Document Loader 是 LangChain 用来加载不同数据源的组件。

不同的数据源通常对应不同的 Loader。

例如：

| 数据来源 | 常见 Loader |
|---|---|
| TXT | TextLoader |
| Markdown | TextLoader 或自定义解析器 |
| PDF | PyPDFLoader |
| 网页 | WebBaseLoader |
| CSV | CSVLoader |
| JSON | JSONLoader |

不同 Loader 的具体实现不同，但核心目标一致：

**将外部数据读取并转换为 Document 对象。**

LangChain 的加载器通常提供两个重要方法：

- `load()`：加载文档并返回 Document 列表。
- `lazy_load()`：以迭代器方式逐步加载文档。

部分 Loader 还提供异步加载能力，例如 `aload()` 和 `alazy_load()`，具体取决于实现。

### 1. 加载 TXT 文件

先安装基础依赖：

```bash
pip install -U langchain langchain-community
```

创建文件：

```text
documents/
  python.txt
```

文件内容：

```text
Python 是一种高级编程语言。

Python 具有简洁的语法，
广泛应用于数据分析、人工智能和 Web 开发。
```

使用 TextLoader 加载：

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader(
    "documents/python.txt",
    encoding="utf-8",
)

documents = loader.load()

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

这里需要注意：

TextLoader 通常将整个文本文件加载为一个 Document，而不是自动按照段落拆分。

文档切分属于后续 Text Splitter 的职责。

### 2. 加载 Markdown 文件

Markdown 本质上也是文本文件。

因此，可以直接使用 TextLoader：

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader(
    "documents/guide.md",
    encoding="utf-8",
)

documents = loader.load()

print(documents[0].page_content)
```

如果后续需要按照 Markdown 标题进行结构化切分，可以使用 Markdown 对应的文本切分策略。

文档加载和文本切分是两个不同的处理阶段。

### 3. 加载 PDF 文件

PDF 的内容通常需要借助专门的 PDF 解析库提取。

安装依赖：

```bash
pip install -U pypdf
```

使用 PyPDFLoader：

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("documents/guide.pdf")

documents = loader.load()

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

与 TextLoader 不同，PyPDFLoader 通常按照 PDF 页面生成 Document。

例如：

```text
PDF 文件
  ↓
第 1 页 -> Document
第 2 页 -> Document
第 3 页 -> Document
```

这样就可以保留页面信息，后续检索时也更容易定位原始内容。

需要注意：PDF 解析效果取决于 PDF 的内部结构。对于扫描版 PDF，通常还需要 OCR 才能提取文本。

### 4. 加载网页内容

网页也是常见的知识来源。

安装依赖：

```bash
pip install -U beautifulsoup4
```

使用 WebBaseLoader：

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader(
    web_paths=("https://example.com/",)
)

documents = loader.load()

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

WebBaseLoader 可以获取网页并提取其中的文本内容。

不过，普通网页解析并不等同于完整浏览器渲染。

如果网页依赖 JavaScript 动态加载内容，就可能需要浏览器自动化或专门的数据采集方案。

## 四、load 与 lazy_load 有什么区别？

前面的例子都使用了 `load()`。

它会加载文档并返回一个列表：

```python
documents = loader.load()
```

例如：

```python
[
    Document(...),
    Document(...),
    Document(...),
]
```

当文档数量比较多时，一次性将所有内容加载到内存中，可能带来较大的内存开销。

这时可以考虑 `lazy_load()`：

```python
for document in loader.lazy_load():
    print(document.page_content)
```

两者主要区别：

| 对比 | load | lazy_load |
|---|---|---|
| 返回结果 | Document 列表 | Document 迭代器 |
| 加载方式 | 一次性获取结果 | 按需逐步获取 |
| 内存使用 | 可能较高 | 通常更适合大批量数据 |
| 使用方式 | 直接遍历列表 | 迭代消费 |

需要注意，`lazy_load()` 是否真正实现底层流式读取，取决于具体 Loader 的实现。它不代表所有加载器都能做到完全不占用额外内存。

## 五、Metadata 为什么重要？

Metadata 看起来只是一些附加字段，但它在 RAG 中非常重要。

如果只保存文本内容，后续即使检索到了相关 Chunk，也可能不知道它来自哪个文件、哪一页，或者属于哪个分类。

例如：

```python
from langchain_core.documents import Document

documents = [
    Document(
        page_content="Python 支持面向对象编程。",
        metadata={
            "source": "python.md",
            "category": "language",
            "version": "1.0",
        },
    ),
    Document(
        page_content="JavaScript 支持函数式编程。",
        metadata={
            "source": "javascript.md",
            "category": "language",
            "version": "2.0",
        },
    ),
]
```

后续可以根据 Metadata 进行过滤：

```python
results = vector_store.similarity_search(
    "编程语言",
    k=5,
    filter={"category": "language"},
)
```

这里的 `filter` 是示意性写法，具体支持哪些过滤条件取决于使用的 Vector Store。

### Metadata 的继承与扩展

在 RAG 流程中，原始文档通常会经过文本切分。

切分后的 Chunk 需要保留文档来源等元数据。

例如：

```text
原始 Document
  page_content: 一段较长的文本
  metadata:
    source: python.md
    category: language

        ↓ Text Splitter

Chunk 1
  metadata:
    source: python.md
    category: language

Chunk 2
  metadata:
    source: python.md
    category: language
```

通常，文本切分器会将原始 Document 的 Metadata 复制到对应的 Chunk 中。

这样即使后续检索到的是一个很小的文本片段，也能追溯它所属的原始文档。

如果还需要记录 Chunk 序号、章节标题等信息，可以在切分之后进一步扩展 Metadata。

## 六、如何自定义 Document？

并不是所有数据源都必须使用 LangChain 内置的 Loader。

如果数据已经通过其他方式获取，也可以直接创建 Document。

例如：

```python
from langchain_core.documents import Document

raw_data = [
    {
        "title": "Python 基础",
        "content": "Python 是一种高级编程语言。",
    },
    {
        "title": "JavaScript 基础",
        "content": "JavaScript 是一种动态类型语言。",
    },
]

documents = [
    Document(
        page_content=item["content"],
        metadata={
            "title": item["title"],
            "source": "custom",
        },
    )
    for item in raw_data
]
```

这样就可以将外部接口、数据库查询结果或其他程序处理后的文本转换为统一的 Document 对象。

这也是 Document 的一个重要价值：

**它将数据来源与后续 RAG 处理流程解耦。**

后续的 Text Splitter、Embedding 和 Vector Store 不需要关心原始数据究竟来自哪里，只需要处理统一的 Document 数据结构即可。

## 七、文档加载模块应该如何组织？

在实际项目中，不建议把所有文档加载逻辑都写在一个文件中。

可以按照数据来源进行组织：

```text
rag/
├── loaders/
│   ├── base.py
│   ├── text_loader.py
│   ├── pdf_loader.py
│   ├── markdown_loader.py
│   └── web_loader.py
│
├── splitters/
├── embeddings/
├── vectorstores/
└── retrievers/
```

其中：

- loaders：负责不同数据源的加载和解析。
- splitters：负责文本切分。
- embeddings：负责文本向量化。
- vectorstores：负责向量存储。
- retrievers：负责检索逻辑。

这只是一个示意性的模块划分，实际项目可以根据规模进行调整。

## 八、总结

本文介绍了 LangChain RAG 中的文档加载与解析机制。

需要掌握以下知识：

1. Document 是 LangChain 统一的文档数据结构。
2. `page_content` 保存文档文本内容。
3. `metadata` 保存文档来源、页码、分类等附加信息。
4. Document Loader 负责读取不同数据源并转换为 Document。
5. `load()` 一次性返回文档列表，`lazy_load()` 提供迭代式加载。
6. 文档加载与文本切分是两个不同的处理阶段。
7. Metadata 对后续检索过滤、来源追踪和答案溯源非常重要。

至此，我们已经完成了 RAG 的第一个技术环节：将不同来源的数据转换成统一的 Document 对象。

下一篇将进入 RAG 的第二个重要环节：**文本切分（Text Splitter）**。

## 参考资料

- [LangChain - Document Loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)
- [LangChain - Documents](https://reference.langchain.com/python/langchain-core/documents/)
- [LangChain Community - Document Loaders](https://reference.langchain.com/python/langchain-community/document_loaders/)
- [LangChain - Text Splitters](https://docs.langchain.com/oss/python/integrations/splitters)