---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 02：创建项目与理解 Nest CLI"
description: "使用 Nest CLI 创建第一个项目，并理解目录结构、启动流程与 MVC 分层。"
tags: [nestjs, typescript, cli]
draft: false
---

## 创建项目

```bash
npm i -g @nestjs/cli
nest new nest-demo
cd nest-demo
npm run start:dev
```

应用默认监听 `http://localhost:3000`。CLI 负责生成 TypeScript 配置、测试配置和基础模块，让项目从第一天就具备一致的目录结构。

## 常用命令

```bash
nest generate module users
nest generate controller users
nest generate service users
nest generate resource users
```

`nest generate` 可以简写为 `nest g`。生成器的价值在于减少重复样板代码，同时让文件命名和测试文件保持统一。

## MVC 在 NestJS 中的对应关系

- Controller 接收请求，负责路由和输入输出。
- Service 或其他 Provider 承担业务逻辑。
- Module 组织相关的 Controller、Provider 和导入导出关系。

NestJS 不强制你完整照搬传统 MVC，但这套分层是一个很好的默认起点。
