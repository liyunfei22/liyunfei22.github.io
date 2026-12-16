---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 07：IOC、DI 与设计思想"
description: "从控制反转和依赖注入出发，理解 NestJS 容器如何管理对象及其依赖。"
tags: [nestjs, ioc, dependency-injection]
draft: false
---

传统代码由业务对象主动创建依赖，调用方同时承担了组装和使用的责任。控制反转把对象的创建交给容器，依赖注入则是容器向对象提供依赖的具体方式。

```ts
@Injectable()
class MailService {}

@Injectable()
class UsersService {
  constructor(private readonly mailService: MailService) {}
}
```

NestJS 会根据构造函数类型和 Provider 注册信息解析依赖。需要替换实现时，可以使用 token：

```ts
{ provide: 'MAILER', useClass: MailService }
```

IOC/DI 带来的核心收益是降低耦合、便于测试和替换实现。它不是为了隐藏所有对象创建过程，而是为了把组装责任集中到清晰的组合根中。
