---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 04：Modules 与依赖组织"
description: "用模块树组织 NestJS 应用，理解 imports、providers、controllers 和 exports。"
tags: [nestjs, modules, architecture]
draft: false
---

```ts
import { Module } from '@nestjs/common';

@Module({
  controllers: [UsersController],
  providers: [UsersService],
  exports: [UsersService],
})
export class UsersModule {}
```

Module 是 NestJS 组织依赖的边界。`controllers` 注册控制器，`providers` 注册可注入对象，`imports` 引入其他模块，`exports` 将本模块的 Provider 暴露给导入者。

```ts
@Module({ imports: [UsersModule] })
export class AppModule {}
```

建议按业务能力拆分模块，而不是按文件类型建立一个巨大的目录。模块边界越清晰，测试、替换实现和后续拆分服务就越容易。
