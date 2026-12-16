---
author: liyunfei22
pubDatetime: 2026-12-16
title: "NestJS 教程 01：为什么选择 NestJS"
description: "从 Node.js 服务端开发的三个层次出发，认识 NestJS 的定位、优势与学习路径。"
tags: [nestjs, nodejs, backend]
draft: false
---

NestJS 是一个用于构建高效、可扩展 Node.js 服务端应用的框架。它基于 TypeScript，借鉴 Angular 的模块化思想和 Spring 的依赖注入体验，为大型项目提供清晰的结构约束。

## Node.js 服务端开发的三个层次

1. 直接使用 `http` 或 `https` 模块的 `createServer`。它适合简单服务，控制力强，但需要自行处理路由、参数解析和错误处理。
2. 使用 Express、Koa 等 Web 库。它们解决了请求和响应的基础问题，却不会约束项目结构，项目变大后容易出现职责混乱。
3. 使用 NestJS、Egg 或 Midway 等企业级框架。框架提供模块、控制器、服务、管道和守卫等约定，让团队可以用一致的方式协作。

## 为什么学习 NestJS

- 熟悉现代 Node.js 服务端开发方式。
- 理解模块化、控制反转和依赖注入等设计思想。
- 用 TypeScript 类型系统提升大型项目的可维护性。
- 获得开箱即用的测试、验证、文档和多种传输协议支持。

后续文章会从 CLI 和项目结构开始，逐步介绍控制器、Providers、Modules，再进入请求生命周期、IOC/DI 与源码分析。
