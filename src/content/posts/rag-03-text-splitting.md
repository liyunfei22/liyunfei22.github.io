---
title: "RAG 文本切分：Chunk、RecursiveCharacterTextSplitter 与切分策略"
pubDatetime: 2026-09-23T10:00:00+08:00
description: "RAG 系列第 3 篇：Chunk、Chunk Size 和 Overlap，RecursiveCharacterTextSplitter 的用法，以及如何选择切分策略。"
tags: [RAG]
---
## 一、为什么需要文本切分？

在上一篇中，我们已经学习了如何使用 Document Loader 将不同来源的数据转换为统一的 Document 对象。

但是，加载后的文档通常比较长。

例如：

```text
Document
  page_content:
    一篇完整的 Python 技术文档
  metadata:
    source: python.md
```

如果直接将整篇文档转换成向量并存储，会遇到一些问题：

1. 文档内容过长，包含大量与当前问题无关的信息。
2. 检索时粒度太大，很难精准定位用户真正需要的内容。
3. 将整篇文档放入 Prompt，容易占用大量上下文窗口。
4. 不同主题混合在一起，可能影响向量检索效果。

因此，在 RAG 系统中，通常需要先将长文档拆分成多个较小的文本片段。

这个过程就是 **Text Splitting（文本切分）**。

例如：

```text
原始文档
    |
    v
+----------------------+
| 一篇完整的技术文档    |
+----------------------+
    |
    v
+----------------------+
| Chunk 1              |
+----------------------+
    |
    v
+----------------------+
| Chunk 2              |
+----------------------+
    |
    v
+----------------------+
| Chunk 3              |
+----------------------+
```

每一个 Chunk 都可以独立进行 Embedding，并参与后续的向量检索。

## 二、什么是 Chunk？

Chunk 就是从原始文档中切分出来的文本片段。

例如，原始文档：

```text
Python 是一种高级编程语言。

Python 具有简洁的语法，
支持面向对象、函数式等编程范式。

Python 广泛应用于数据分析、
人工智能和 Web 开发。
```

经过切分之后：

```text
Chunk 1:
Python 是一种高级编程语言。

Chunk 2:
Python 具有简洁的语法，
支持面向对象、函数式等编程范式。

Chunk 3:
Python 广泛应用于数据分析、
人工智能和 Web 开发。
```

每个 Chunk 都是一个独立的文本单元。

在 LangChain 中，文本切分器通常接收 Document 列表，输出切分后的 Document 列表。

例如：

```python
from langchain_core.documents import Document

document = Document(
    page_content="Python 是一种高级编程语言。",
    metadata={
        "source": "python.md",
        "category": "programming",
    },
)
```

切分后仍然是 Document 对象，而不是简单的字符串列表。

这样可以保留原始文档的 Metadata，方便后续检索和溯源。

## 三、Chunk Size：文本块大小

Chunk Size 表示每个文本块的目标大小。

例如：

```text
Chunk Size = 500

意味着希望每个 Chunk 的长度
大致控制在 500 个字符左右。
```

这里需要注意：

**Chunk Size 并不一定表示 Token 数量。**

不同的 Text Splitter 对长度的计算方式可能不同。

例如，RecursiveCharacterTextSplitter 默认使用字符长度函数，因此 `chunk_size=500` 通常表示目标字符数，而不是 500 个 Token。

Chunk Size 会直接影响 RAG 的检索粒度。

### 1. Chunk 太大

假设将一篇很长的文档切成两个大块：

```text
Chunk 1:
包含 Python 语法、变量、函数、类、模块等内容。

Chunk 2:
包含 JavaScript、TypeScript、React 等内容。
```

当用户只询问 Python 函数时，检索可能返回一个包含大量其他知识的 Chunk。

问题：

- 无关信息较多。
- 检索粒度不够精细。
- 占用更多上下文窗口。
- 可能干扰模型对相关内容的理解。

### 2. Chunk 太小

如果将文档切得非常细：

```text
Chunk 1:
Python 是一种高级

Chunk 2:
编程语言，具有

Chunk 3:
简洁的语法。
```

可能会出现：

- 语义不完整。
- 上下文丢失。
- 单个 Chunk 无法独立表达完整意思。
- 检索结果缺少必要信息。

因此，Chunk Size 并不是越大越好，也不是越小越好。

它需要根据文档类型、内容结构、Embedding 模型和检索任务进行调整。

## 四、Chunk Overlap：文本重叠

Chunk Overlap 是文本切分时，相邻 Chunk 之间保留的重叠内容。

为什么需要重叠？

因为如果完全按照固定长度切分，可能会将一个完整的语义单元拆开。

例如：

```text
原始文本：

JavaScript 中的闭包是指函数能够访问其词法作用域中的变量，
即使函数在其词法作用域之外执行，也可以继续访问这些变量。
```

假设切分位置刚好落在句子中间：

```text
Chunk 1:
JavaScript 中的闭包是指函数能够访问其词法作用域中的变量，

Chunk 2:
即使函数在其词法作用域之外执行，也可以继续访问这些变量。
```

如果后续只检索到 Chunk 2，可能无法获得完整的概念定义。

通过设置 Chunk Overlap，可以让相邻文本块保留一部分相同内容。

```text
Chunk 1:
JavaScript 中的闭包是指函数能够访问其词法作用域中的变量，

Chunk 2:
能够访问其词法作用域中的变量，
即使函数在其词法作用域之外执行，也可以继续访问这些变量。
```

这样可以降低切分边界造成的信息损失。

### Chunk Size 与 Chunk Overlap 的关系

假设：

```python
chunk_size = 500
chunk_overlap = 100
```

可以将其理解为：

- 每个 Chunk 的目标长度为 500。
- 相邻 Chunk 尽可能保留 100 个字符的重叠内容。
- 后续 Chunk 会从前一个 Chunk 的末尾附近继续切分。

示意：

```text
Chunk 1:
[-------------------- 500 --------------------]

Chunk 2:
                         [-------------------- 500 --------------------]
                         [------ 100 ------]
```

实际切分结果还受到分隔符、文本长度和切分算法的影响，不一定严格按照固定长度生成。

### Overlap 过大会有什么问题？

Overlap 也不是越大越好。

如果重叠比例过高：

- 会产生大量重复文本。
- 增加 Embedding 计算量。
- 增加向量存储空间。
- 检索结果可能出现大量重复 Chunk。
- 有效知识覆盖率可能下降。

因此，Overlap 应该适度设置。

## 五、RecursiveCharacterTextSplitter：递归字符切分器

LangChain 提供了多种文本切分器。

其中，最常用的基础切分器之一是：

`RecursiveCharacterTextSplitter`

它的核心思想是：

**按照预设的分隔符优先级，递归地将过长的文本拆分成更小的文本块。**

与直接按照固定字符长度切分不同，它会优先尝试在更自然的文本边界进行切分。

例如：

```text
完整文档
   |
   v
优先按照段落切分
   |
   v
段落仍然过长？
   |
   +---- 是 ----> 按换行符切分
   |
   +---- 否 ----> 保留当前文本块
   |
   v
继续尝试其他分隔符
```

默认分隔符优先级通常是：

```python
["\n\n", "\n", " ", ""]
```

含义：

| 分隔符 | 作用 |
|---|---|
| `\n\n` | 优先按照段落切分 |
| `\n` | 其次按照换行符切分 |
| ` ` | 再按照空格切分 |
| `""` | 最后按照字符边界切分 |

为什么叫递归？

假设一段文本按照段落切分之后，某个段落仍然超过 Chunk Size。

切分器会继续尝试使用下一级分隔符，将这段文本拆得更小。

如果仍然过长，就继续向下处理。

这样可以尽可能保留文本原本的结构。

## 六、使用 LangChain 实现文本切分

### 1. 安装依赖

LangChain 的文本切分器由独立的 `langchain-text-splitters` 包提供。

安装：

```bash
pip install -U langchain-text-splitters
```

### 2. 创建 Document

```python
from langchain_core.documents import Document

documents = [
    Document(
        page_content="""
        Python 是一种高级编程语言。

        Python 具有简洁的语法，
        支持面向对象编程。

        Python 广泛应用于数据分析、
        人工智能和 Web 开发。
        """,
        metadata={
            "source": "python.md",
            "category": "programming",
        },
    )
]
```

### 3. 创建 RecursiveCharacterTextSplitter

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
)
```

参数说明：

- `chunk_size`：Chunk 的目标最大长度。
- `chunk_overlap`：相邻 Chunk 之间的目标重叠长度。

### 4. 执行文本切分

```python
chunks = text_splitter.split_documents(documents)

for index, chunk in enumerate(chunks):
    print(f"Chunk {index + 1}")
    print(chunk.page_content)
    print(chunk.metadata)
```

切分后会得到多个 Document 对象。

每个 Chunk 都包含：

```python
Document(
    page_content="切分后的文本内容",
    metadata={
        "source": "python.md",
        "category": "programming",
    },
)
```

可以看到，原始 Document 的 Metadata 被保留了下来。

这对于后续的检索结果追踪非常重要。

### 5. 只切分字符串

如果手中只有字符串，而不是 Document，也可以直接使用 `split_text()`：

```python
text = """
Python 是一种高级编程语言。

Python 具有简洁的语法，
支持面向对象编程。
"""

chunks = text_splitter.split_text(text)

for chunk in chunks:
    print(chunk)
```

两种方法的区别：

| 方法 | 输入 | 输出 |
|---|---|---|
| `split_text()` | 字符串 | 字符串列表 |
| `split_documents()` | Document 列表 | Document 列表 |

如果后续需要保留文档来源等 Metadata，通常优先使用 `split_documents()`。

## 七、其他常见文本切分策略

RecursiveCharacterTextSplitter 是一种通用切分方案，但并不是所有文档都适合按照相同规则切分。

不同内容可以采用不同策略。

### 1. 按固定长度切分

`CharacterTextSplitter` 可以根据指定分隔符切分文本。

例如：

```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_documents(documents)
```

它主要按照指定分隔符进行切分。

需要注意，如果某个文本片段本身超过 Chunk Size，CharacterTextSplitter 不会像 RecursiveCharacterTextSplitter 那样自动递归尝试多个备用分隔符。

因此，使用时需要根据文本结构选择合适的分隔符。

### 2. 按 Markdown 标题切分

Markdown 文档通常具有明确的标题结构：

```markdown
# Python

## 基础语法

Python 具有简洁的语法。

## 面向对象

Python 支持类和对象。

## 异常处理

Python 使用异常机制处理错误。
```

如果直接按照固定字符长度切分，可能破坏标题与正文之间的关系。

可以使用 MarkdownHeaderTextSplitter：

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
)

markdown_text = """
# Python

## 基础语法

Python 具有简洁的语法。

## 面向对象

Python 支持类和对象。
"""

documents = splitter.split_text(markdown_text)

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

切分结果会保留对应的标题层级信息。

例如：

```text
Document 1:
page_content: Python 具有简洁的语法。
metadata:
  h1: Python
  h2: 基础语法

Document 2:
page_content: Python 支持类和对象。
metadata:
  h1: Python
  h2: 面向对象
```

这样可以让 Chunk 保留更多结构信息。

实际使用时，如果单个标题下的内容仍然很长，可以继续使用 RecursiveCharacterTextSplitter 进行二次切分。

### 3. 按代码结构切分

对于源代码，普通字符切分可能将函数、类或代码块拆开。

LangChain 提供了 RecursiveCharacterTextSplitter 的语言相关配置：

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=500,
    chunk_overlap=50,
)
```

它会根据语言定义一组分隔符，优先在类、函数等代码结构边界附近进行切分。

这并不意味着它能够完整解析所有语法结构，但相比完全按照字符切分，更适合处理具有明确结构的代码文本。

## 八、Chunk 切分之后还需要做什么？

完成文本切分之后，就得到了可以参与后续向量化的文本片段。

整体流程变成：

```mermaid id="qf0zva"
flowchart TD
    A[Document Loader] --> B[Document]
    B --> C[Text Splitter]
    C --> D[Chunk 1]
    C --> E[Chunk 2]
    C --> F[Chunk 3]
    D --> G[Embedding]
    E --> G
    F --> G
    G --> H[Vector Store]
```

接下来，每个 Chunk 都会被转换成向量，并与对应的文本和 Metadata 一起存储。

后续用户提问时，系统就可以根据问题向量检索出相关 Chunk。

因此，文本切分是连接文档处理与向量检索的重要环节。

## 九、如何选择 Chunk Size 和 Chunk Overlap？

没有一个适用于所有 RAG 系统的固定参数。

可以从以下思路开始：

| 文档类型 | 切分思路 |
|---|---|
| 普通文本 | RecursiveCharacterTextSplitter |
| Markdown | 先按标题切分，再按长度二次切分 |
| 源代码 | 使用对应语言的结构化分隔符 |
| PDF | 先保留页面信息，再根据内容结构切分 |
| 短文本 | 可以不切分，直接作为检索单元 |

在实际开发中，可以先设置一组基础参数：

```python
chunk_size = 500
chunk_overlap = 50
```

这只是实验起点，不是通用最佳值。

后续应该结合实际检索效果进行调整。

例如：

- 如果检索结果经常缺少完整上下文，可以尝试增大 Chunk Size。
- 如果检索结果包含大量无关内容，可以尝试减小 Chunk Size。
- 如果重要语义经常被切分边界打断，可以适当增加 Overlap。
- 如果检索结果重复严重，可以减少 Overlap。

最终需要通过检索评估来确定合适的参数，而不是仅凭经验判断。

## 十、总结

本文介绍了 RAG 中的文本切分机制。

需要掌握以下知识：

1. Chunk 是从原始文档中切分出来的文本片段。
2. Chunk Size 控制文本块的目标大小。
3. Chunk Overlap 用于保留相邻文本块之间的上下文。
4. RecursiveCharacterTextSplitter 通过分隔符优先级递归切分文本。
5. `split_text()` 用于切分字符串，`split_documents()` 用于切分 Document。
6. Markdown 和代码等结构化内容，可以采用更符合其内容结构的切分策略。
7. Chunk Size 和 Overlap 没有固定的最佳值，需要结合检索效果进行评估。

文本切分看起来只是简单的字符串处理，但它会影响后续 Embedding、向量检索以及最终答案的质量。

下一篇将进入 RAG 的第三个重要环节：

**Embedding 与向量检索：文本如何转换成向量？**

## 参考资料

- [LangChain - Text Splitters](https://docs.langchain.com/oss/python/integrations/splitters)
- [LangChain Text Splitters API Reference](https://reference.langchain.com/python/langchain-text-splitters/)
- [RecursiveCharacterTextSplitter API](https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter/)
- [MarkdownHeaderTextSplitter API](https://reference.langchain.com/python/langchain-text-splitters/markdown/MarkdownHeaderTextSplitter/)