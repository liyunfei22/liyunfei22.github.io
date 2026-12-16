---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 08：启动流程与源码阅读路线"
description: "把 NestJS 源码精读拆成可验证的步骤，从 NestFactory.create 到依赖注入容器。"
tags: [nestjs, source-code, dependency-injection]
draft: false
---

应用通常从下面这段代码开始：

```ts
const app = await NestFactory.create(AppModule);
await app.listen(3000);
```

阅读源码时可以沿着四条线索推进：

1. `NestFactory.create` 如何创建应用上下文。
2. Scanner 如何扫描 Module、Controller 和 Provider 的元数据。
3. Container 如何建立模块树并保存 Provider。
4. Injector 如何解析构造函数参数并实例化对象。

建议每次只追踪一个问题，例如“一个 Controller 是在哪里被实例化的”。配合断点和最小示例，比从入口一路阅读所有文件更容易形成准确的模型。

这套阅读顺序也能解释前面文章中的现象：装饰器只是声明，真正把声明变成运行时行为的是扫描器、容器和注入器的协作。
