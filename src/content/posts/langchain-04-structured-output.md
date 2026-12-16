---
title: "LangChain 从入门到掌握（04）：结构化输出——Pydantic、JSON Schema 与 response_format"
pubDatetime: 2026-12-16T10:30:00+08:00
description: "LangChain 系列第 4 篇：用 Pydantic、JSON Schema 和 response_format 让模型稳定输出结构化数据，对比两种实现策略。"
tags: [LangChain]
---
## 一、为什么需要结构化输出？

大语言模型默认生成的是自然语言。

例如，我们希望模型从一段文本中提取姓名、年龄和职业，可能得到这样的回答：

```text
这个人的姓名是张三，年龄为 28 岁，目前从事软件开发工作。
```

对于人来说，这段回答很容易理解。但对于程序来说，还需要进一步处理：

- 如何准确提取姓名？
- 年龄是否一定是数字？
- 如果模型漏掉某个字段怎么办？
- 如果模型返回的内容不是合法 JSON 怎么办？
- 如果模型返回了额外的字段，程序应该如何处理？

一种直观的方式是要求模型返回 JSON：

```json
{
  "name": "张三",
  "age": 28,
  "occupation": "软件开发"
}
```

但仅仅在 Prompt 中要求模型返回 JSON，并不能保证结果始终符合预期。

例如，模型可能返回：

```json
{
  "name": "张三",
  "age": "二十八",
  "occupation": "软件开发"
}
```

虽然它是合法 JSON，但 `age` 的类型不符合程序预期。

因此，我们需要的不只是 JSON，而是**符合指定数据结构、经过解析和校验的结构化结果**。

这就是 Structured Output（结构化输出）要解决的问题。

## 二、什么是结构化输出？

结构化输出是指：通过预先定义的数据结构约束模型的输出，并将模型生成的内容解析成程序可以直接使用的数据对象。

它主要解决三个问题：

1. **格式约束**：明确模型应该返回哪些字段。
2. **类型约束**：明确每个字段应该是什么类型。
3. **数据校验**：对模型返回的结果进行解析和验证。

整体流程：

```mermaid
flowchart TD
    A[定义数据结构 Schema] --> B[将 Schema 提供给模型]
    B --> C[模型生成结构化结果]
    C --> D[解析模型输出]
    D --> E{数据校验}
    E -->|通过| F[返回结构化对象]
    E -->|失败| G[异常处理或重新生成]
```

需要注意：

结构化输出并不意味着模型一定能够理解输入内容，也不意味着模型提取的信息一定真实。

它主要解决的是输出格式和数据结构问题，而不是事实正确性问题。

## 三、Pydantic：使用 Python 定义数据结构

在 Python 项目中，Pydantic 是定义数据结构和进行数据校验的常用工具。

LangChain 可以直接使用 Pydantic Model 作为结构化输出的 Schema。

### 3.1 定义一个 Pydantic Model

先定义一个简单的数据结构：

```python
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    occupation: str = Field(description="职业")
```

这里有几个重要概念：

| 概念 | 作用 |
|---|---|
| BaseModel | 定义 Pydantic 数据模型 |
| name / age | 定义数据字段 |
| str / int | 定义字段类型 |
| Field | 定义字段约束和描述 |
| description | 向模型说明字段含义 |

例如：

```python
age: int = Field(description="年龄")
```

不仅告诉 Pydantic 这个字段应该是整数，也向模型提供了字段的语义说明。

### 3.2 添加字段约束

Pydantic 不仅可以定义字段类型，还可以增加校验规则。

```python
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str = Field(
        min_length=1,
        description="姓名"
    )

    age: int = Field(
        ge=0,
        le=150,
        description="年龄，范围为 0 到 150"
    )

    occupation: str = Field(
        description="职业"
    )
```

这里：

- `min_length`：限制字符串最小长度。
- `ge`：大于等于。
- `le`：小于等于。

例如，下面的数据不符合 Schema：

```python
Person(
    name="",
    age=200,
    occupation="开发工程师"
)
```

Pydantic 会抛出验证异常。

这意味着我们可以把模型输出的结构约束定义在代码中，而不是全部依赖 Prompt 描述。

## 四、JSON Schema：描述数据结构的标准

Pydantic 是 Python 中定义数据模型的一种方式。

但在模型 API、不同语言之间的数据交换，以及模型提供商的结构化输出接口中，我们经常会遇到另一个概念：JSON Schema。

JSON Schema 是一种用于描述和校验 JSON 数据结构的规范。

例如，前面的 Person 可以用 JSON Schema 表示：

```json
{
  "title": "Person",
  "description": "个人信息",
  "type": "object",
  "properties": {
    "name": {
      "type": "string",
      "description": "姓名"
    },
    "age": {
      "type": "integer",
      "description": "年龄"
    },
    "occupation": {
      "type": "string",
      "description": "职业"
    }
  },
  "required": [
    "name",
    "age",
    "occupation"
  ],
  "additionalProperties": false
}
```

几个核心字段：

| 字段 | 含义 |
|---|---|
| type | 数据类型 |
| properties | 对象包含的字段 |
| required | 必须存在的字段 |
| description | 字段或对象描述 |
| additionalProperties | 是否允许未定义字段 |

### 4.1 Pydantic 与 JSON Schema 的关系

Pydantic 可以根据模型定义自动生成 JSON Schema：

```python
schema = Person.model_json_schema()

print(schema)
```

因此，两者并不是相互竞争的技术。

可以这样理解：

- Pydantic：使用 Python 代码定义数据模型，并提供数据校验能力。
- JSON Schema：使用标准化的 JSON 结构描述数据约束。
- LangChain：负责将 Schema 与模型调用过程连接起来。

在 Python 项目中，通常可以优先使用 Pydantic 定义结构，再由 LangChain 处理模型输出。

## 五、LangChain 的 with_structured_output

理解了 Schema 之后，就可以使用 LangChain 提供的结构化输出接口。

对于 Chat Model，LangChain 提供了：

```python
model.with_structured_output(schema)
```

它会返回一个具有结构化输出能力的 Runnable。

与普通模型调用不同，普通模型通常返回 AIMessage，而结构化输出接口会将模型结果解析为指定的数据结构。

### 5.1 安装依赖

```bash
pip install -U langchain langchain-openai pydantic
```

配置环境变量：

```bash
export OPENAI_API_KEY="your-api-key"
```

### 5.2 创建模型

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4o",
    temperature=0
)
```

这里的模型名称仅作为示例，实际使用时需要选择支持相应结构化输出能力的模型。

### 5.3 使用 Pydantic Schema

完整示例：

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


class Person(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    occupation: str = Field(description="职业")


model = ChatOpenAI(
    model="gpt-4o",
    temperature=0
)

structured_model = model.with_structured_output(Person)

result = structured_model.invoke(
    "张三今年28岁，是一名软件开发工程师。"
)

print(result)
print(type(result))
```

可能得到：

```python
Person(
    name="张三",
    age=28,
    occupation="软件开发工程师"
)
```

返回结果是一个 Pydantic 对象，而不是普通字符串。

可以直接访问字段：

```python
print(result.name)
print(result.age)
print(result.occupation)
```

也可以转换成字典：

```python
data = result.model_dump()

print(data)
```

输出：

```python
{
    "name": "张三",
    "age": 28,
    "occupation": "软件开发工程师"
}
```

这就是 `with_structured_output` 最核心的价值：

**开发者只需要定义 Schema，LangChain 就可以帮助完成模型结构化输出、结果解析和数据校验。**

### 5.4 获取原始模型响应

有时我们不仅需要结构化结果，还需要查看模型原始响应。

可以使用 `include_raw=True`：

```python
structured_model = model.with_structured_output(
    Person,
    include_raw=True
)

result = structured_model.invoke(
    "张三今年28岁，是一名软件开发工程师。"
)

print(result["raw"])
print(result["parsed"])
print(result["parsing_error"])
```

返回结果包含三个部分：

| 字段 | 含义 |
|---|---|
| raw | 原始 AIMessage |
| parsed | 解析后的结构化对象 |
| parsing_error | 解析过程中的异常，没有异常时为 None |

这个能力在调试模型输出、分析解析失败原因时比较有用。

## 六、结构化输出的两种实现策略

这是理解 LangChain 结构化输出时非常重要的一部分。

虽然我们调用的都是：

```python
model.with_structured_output(Person)
```

但底层实现方式可能并不相同。

主要有两种策略：

1. Provider Strategy：模型提供商原生结构化输出。
2. Tool Strategy：通过工具调用实现结构化输出。

### 6.1 Provider Strategy：模型原生结构化输出

部分模型提供商在 API 层面支持 JSON Schema 约束。

这种情况下，LangChain 可以把 Schema 转换为模型提供商支持的结构化输出参数，并交给模型 API 处理。

整体流程：

```mermaid
flowchart TD
    A[定义 Pydantic Schema] --> B[LangChain 转换 Schema]
    B --> C[调用模型提供商结构化输出接口]
    C --> D[模型按照 Schema 生成结果]
    D --> E[LangChain 解析结果]
    E --> F[返回结构化对象]
```

它的特点：

- 使用模型提供商原生能力。
- 模型输出受到 Schema 约束。
- 不需要额外模拟一次工具调用。
- 具体支持哪些 Schema 特性，取决于模型提供商及其 API。

当模型支持原生结构化输出时，通常优先考虑这种方式。

### 6.2 Tool Strategy：通过工具调用实现结构化输出

并不是所有模型都支持原生 JSON Schema 输出。

但是，很多模型支持 Tool Calling。

LangChain 可以利用这个能力实现结构化输出。

它的基本思路是：

**将目标数据结构包装成一个特殊工具，让模型通过调用这个工具提交结构化数据。**

例如，我们定义了：

```python
class Person(BaseModel):
    name: str
    age: int
    occupation: str
```

LangChain 可以将它转换成类似下面的工具定义：

```python
{
    "name": "Person",
    "description": "返回个人信息",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "occupation": {"type": "string"}
        },
        "required": [
            "name",
            "age",
            "occupation"
        ]
    }
}
```

模型不再只是生成普通文本，而是通过工具调用的参数返回结果。

流程如下：

```mermaid
flowchart TD
    A[定义 Pydantic Schema] --> B[转换为工具定义]
    B --> C[将工具定义传给模型]
    C --> D[模型生成 Tool Call]
    D --> E[提取工具调用参数]
    E --> F[Pydantic 数据校验]
    F --> G[返回结构化对象]
```

注意：这里的工具调用主要是用来承载结构化数据，并不意味着一定要执行一个真正的外部业务操作。

### 6.3 两种策略的区别

| 对比维度 | Provider Strategy | Tool Strategy |
|---|---|---|
| 实现方式 | 模型提供商原生能力 | 借助 Tool Calling |
| 是否依赖原生 JSON Schema | 是 | 否 |
| 是否产生工具调用 | 通常不产生 | 会产生结构化输出工具调用 |
| 模型兼容性 | 取决于提供商和模型 | 取决于模型是否支持工具调用 |
| 结果校验 | LangChain 仍可进行解析和校验 | LangChain 解析工具参数并校验 |
| 适用场景 | 支持原生结构化输出的模型 | 不支持原生结构化输出但支持工具调用的模型 |

需要强调：

Tool Strategy 与普通工具调用不是一回事。

普通工具调用的目的是让模型请求执行某项能力；Tool Strategy 则是借助工具调用的形式，让模型按照指定 Schema 提交数据。

## 七、LangChain Agent 中的 response_format

前面讲的是直接对 Chat Model 使用：

```python
model.with_structured_output(Person)
```

但在 LangChain 1.x 中，Agent 还有专门的结构化输出配置入口：

```python
create_agent(
    model=...,
    tools=...,
    response_format=...
)
```

它与 `with_structured_output` 的使用场景不同：

- `with_structured_output`：让一个模型调用返回指定结构的数据。
- `response_format`：让一个 Agent 在执行过程中，最终返回指定结构的数据。

### 7.1 定义 Agent 的输出 Schema

```python
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    occupation: str = Field(description="职业")
```

### 7.2 创建 Agent

```python
from langchain.agents import create_agent


agent = create_agent(
    model="openai:gpt-4o",
    tools=[],
    response_format=Person
)
```

这里的 `response_format` 可以直接接收 Pydantic Model。

LangChain 会根据模型能力自动选择合适的结构化输出策略：

- 支持原生结构化输出：使用 ProviderStrategy。
- 不支持原生结构化输出：使用 ToolStrategy（前提是模型支持工具调用）。

如果希望明确指定策略，也可以显式配置。

### 7.3 ProviderStrategy

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy


agent = create_agent(
    model="openai:gpt-4o",
    tools=[],
    response_format=ProviderStrategy(
        schema=Person
    )
)
```

这里明确要求使用模型提供商的原生结构化输出能力。

### 7.4 ToolStrategy

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


agent = create_agent(
    model="openai:gpt-4o",
    tools=[],
    response_format=ToolStrategy(
        schema=Person
    )
)
```

这里明确要求通过工具调用实现结构化输出。

### 7.5 获取结构化结果

调用 Agent：

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "张三今年28岁，是一名软件开发工程师。"
        }
    ]
})
```

获取结构化结果：

```python
person = result["structured_response"]

print(person.name)
print(person.age)
print(person.occupation)
```

这里需要注意：

Agent 的结构化结果存放在：

```python
result["structured_response"]
```

而不是普通模型调用中的 `result` 本身，也不应该把它和 `messages` 混为一谈。

## 八、response_format 的错误处理

结构化输出并不是每次都能成功。

可能出现以下问题：

- 模型没有正确返回指定字段。
- 字段类型不符合要求。
- 返回的数据无法通过 Pydantic 校验。
- 模型返回了多个结构化输出工具调用。
- 模型拒绝生成请求内容。

LangChain 的 ToolStrategy 提供了 `handle_errors` 参数，用于控制结构化输出错误的处理方式。

例如：

```python
from langchain.agents.structured_output import ToolStrategy


agent = create_agent(
    model="openai:gpt-4o",
    tools=[],
    response_format=ToolStrategy(
        schema=Person,
        handle_errors=True
    )
)
```

默认情况下，ToolStrategy 会尝试将校验错误反馈给模型，让模型有机会修正输出。

也可以自定义错误反馈：

```python
agent = create_agent(
    model="openai:gpt-4o",
    tools=[],
    response_format=ToolStrategy(
        schema=Person,
        handle_errors="请严格按照定义的数据结构重新生成结果。"
    )
)
```

如果不希望自动处理错误，可以关闭：

```python
ToolStrategy(
    schema=Person,
    handle_errors=False
)
```

这样，相关异常会向上抛出，由应用程序自行处理。

需要注意：错误重试并不意味着无限重试，也不意味着一定能够修复错误。实际应用中仍然需要设置合理的执行边界，并对最终结果进行处理。

## 九、with_structured_output 与 response_format 如何选择？

这两个接口看起来很相似，但职责不同。

| 维度 | with_structured_output | response_format |
|---|---|---|
| 所属对象 | Chat Model | Agent |
| 主要用途 | 约束单次模型调用的输出 | 约束 Agent 的最终结构化结果 |
| 是否涉及 Agent 执行循环 | 不负责 Agent 循环 | 可以处于 Agent 执行流程中 |
| 返回结果 | Pydantic 对象或字典等 | Agent State 中的 structured_response |
| 典型场景 | 数据提取、分类、信息识别 | Agent 执行后返回固定格式结果 |

可以简单记忆：

- 只需要模型返回一个结构化对象：使用 `with_structured_output`。
- 使用 `create_agent` 构建 Agent，并希望 Agent 最终返回结构化结果：使用 `response_format`。

两者并不是互相替代的关系，而是面向不同调用层级的接口。

## 十、生产开发中的几个注意事项

### 10.1 Schema 不要设计得过于复杂

Schema 越复杂，模型需要满足的约束就越多。

尤其是多层嵌套、复杂联合类型、大量必填字段，可能增加模型输出失败的概率。

建议：

- 只定义真正需要的字段。
- 合理使用可选字段。
- 字段描述尽量明确。
- 避免无意义的深层嵌套。

### 10.2 不要把结构合法等同于内容正确

例如：

```json
{
  "name": "张三",
  "age": 28,
  "occupation": "软件开发工程师"
}
```

这个结果可能完全符合 Schema，但不代表模型提取的信息一定真实。

因此，结构化输出之后，还需要根据具体需求进行业务规则校验。

### 10.3 关注模型提供商的能力差异

不同模型对原生结构化输出的支持程度不同。

即使都支持 Tool Calling，也不代表都支持相同的 JSON Schema 特性。

在切换模型时，需要重新验证：

- 是否支持原生结构化输出。
- 是否支持当前使用的 Schema 特性。
- 是否支持结构化输出与普通工具调用同时使用。
- 校验失败时的具体行为。

不要只因为接口调用成功，就认为模型一定使用了原生结构化输出。

### 10.4 结构化输出不等于业务数据校验

建议将校验分成三个层次：

```mermaid
flowchart TD
    A[模型输出] --> B[格式与结构校验]
    B --> C[字段类型与约束校验]
    C --> D[业务规则校验]
    D --> E[应用程序消费数据]
```

例如：

- 第一层：结果是否符合 JSON Schema。
- 第二层：年龄是否为整数，姓名是否为空。
- 第三层：年龄是否符合当前应用的业务规则。

Pydantic 可以承担前两层中的重要工作，但业务规则仍然需要由应用程序负责。

## 十一、本篇总结

本篇主要学习了 LangChain 结构化输出的核心机制。

需要掌握的知识点：

1. Structured Output：让模型按照指定数据结构返回结果。
2. Pydantic：使用 Python 定义数据模型和字段校验规则。
3. JSON Schema：标准化描述 JSON 数据结构。
4. `with_structured_output`：为 Chat Model 增加结构化输出能力。
5. ProviderStrategy：使用模型提供商原生结构化输出能力。
6. ToolStrategy：通过工具调用实现结构化输出。
7. `response_format`：为 LangChain Agent 定义最终结构化输出格式。
8. `structured_response`：获取 Agent 返回的结构化结果。

从整个 LangChain 的能力体系来看：

- Model 负责理解和生成。
- Prompt 负责组织输入。
- Tool 负责扩展模型可使用的能力。
- Structured Output 负责约束输出结构。
- Agent 负责组织模型与工具的执行过程。

这些能力共同构成了 LLM 应用开发的基础。

## 参考资料

- [LangChain 官方文档：Structured Output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain 官方文档：Models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain 官方文档：Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [Pydantic 官方文档](https://docs.pydantic.dev/latest/)
- [JSON Schema 官方文档](https://json-schema.org/)

---

**下一篇：LangChain Agent：从模型调用到 Agent 执行**

下一篇将正式进入 Agent，重点讲解 `create_agent`、Agent 执行循环、工具调用与模型之间的协作，以及 Agent 为什么不仅仅是一次模型调用。