# 论文写作助手 AI Agent

基于 LangGraph + Tavily + ArXiv 实现的智能论文调研助手。输入一个研究主题，Agent 自动完成规划、搜索、反思、生成报告的全流程。

## 技术栈

- **LangGraph**：Agent 工作流编排
- **Tavily**：互联网信息检索
- **ArXiv**：学术论文检索
- **Ollama + Qwen2.5:3b**：本地大模型

## 功能特点

- 🤖 自动规划搜索关键词
- 📚 同时检索 ArXiv 学术论文和互联网信息
- 🔄 智能反思：结果不足时自动重试
- 📄 自动生成 Markdown 格式研究报告

## 快速启动

### 1. 克隆项目

```bash
git clone https://github.com/Zac-cloud6/paper-assistant-agent.git
cd paper-assistant-agent