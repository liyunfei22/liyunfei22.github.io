---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 03：Controllers 与 Providers"
description: "理解控制器如何接收请求，以及 Providers 如何承载可复用的业务逻辑。"
tags: [nestjs, controllers, providers]
draft: false
---

## Controller

```ts
import { Controller, Get, Param } from '@nestjs/common';

@Controller('users')
export class UsersController {
  @Get(':id')
  findOne(@Param('id') id: string) {
    return { id };
  }
}
```

`@Controller` 定义路由前缀，`@Get` 等方法装饰器定义 HTTP 方法和路径。参数装饰器负责从请求中取出参数。

## Provider

```ts
import { Injectable } from '@nestjs/common';

@Injectable()
export class UsersService {
  findOne(id: string) {
    return { id, name: 'Ada' };
  }
}
```

通过构造函数注入服务，可以让 Controller 只关心协议适配，而把业务逻辑放在独立的 Provider 中。

```ts
constructor(private readonly usersService: UsersService) {}
```

这种写法也是 NestJS IOC/DI 体验的基础。
