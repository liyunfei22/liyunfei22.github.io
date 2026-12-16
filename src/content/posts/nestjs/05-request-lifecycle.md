---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 05：Middleware、Pipes、Guards 与 Interceptors"
description: "从请求生命周期理解 NestJS 的中间件、管道、守卫、拦截器和过滤器。"
tags: [nestjs, middleware, pipes, guards]
draft: false
---

一次请求通常会经过中间件、守卫、拦截器、管道和控制器。异常发生时，Exception Filter 负责把错误转换为统一响应。

## 各组件的职责

- Middleware 适合日志、请求上下文和基础预处理。
- Guard 决定请求是否允许进入路由，例如登录和权限检查。
- Pipe 转换和验证输入，例如把字符串参数转成数字。
- Interceptor 可以在处理器前后执行逻辑，例如计时、缓存和响应包装。
- Filter 集中处理异常和错误响应格式。

不要把所有逻辑都塞进 Guard 或 Interceptor。让每个组件只承担一种横切职责，调试时会清晰很多。

```ts
@UsePipes(new ValidationPipe({ transform: true }))
@UseGuards(AuthGuard)
@Get(':id')
findOne(@Param('id', ParseIntPipe) id: number) {
  return this.usersService.findOne(id);
}
```
