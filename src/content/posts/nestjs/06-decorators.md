---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 06：装饰器与元数据"
description: "理解 NestJS 装饰器如何描述路由、依赖和元数据，并编写一个简单的自定义装饰器。"
tags: [nestjs, decorators, typescript]
draft: false
---

NestJS 大量使用 TypeScript 装饰器。`@Controller`、`@Get`、`@Injectable` 和 `@Module` 都是在类、方法或参数上声明元数据，框架启动时再读取这些信息完成注册。

## 自定义参数装饰器

```ts
import { createParamDecorator, ExecutionContext } from '@nestjs/common';

export const CurrentUser = createParamDecorator(
  (_data: unknown, ctx: ExecutionContext) => {
    const request = ctx.switchToHttp().getRequest();
    return request.user;
  },
);
```

控制器中可以直接使用 `@CurrentUser()`，避免重复访问底层请求对象。自定义装饰器应保持小而明确，复杂业务仍然应该放在服务中。
