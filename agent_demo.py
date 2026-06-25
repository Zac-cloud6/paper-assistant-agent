# agent_demo.py (优化版)
# 论文写作助手 - AI Agent 增强版（支持 ArXiv + Markdown 导出）

import os
from langchain_community.llms import Ollama
from langgraph.graph import StateGraph, END
from tavily import TavilyClient
import json
import arxiv
from typing import TypedDict, List
from datetime import datetime

# ============ 配置 ============
TAVILY_API_KEY = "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"
LLM_MODEL = "qwen2.5:3b"

# 初始化客户端
tavily = TavilyClient(api_key=TAVILY_API_KEY)
llm = Ollama(model=LLM_MODEL)

# ============ 定义 Agent 状态 ============
class AgentState(TypedDict):
    topic: str
    search_results: List[dict]
    arxiv_results: List[dict]
    current_step: str
    output: str
    iteration: int

# ============ 节点 1：规划 ============
def planning_node(state: AgentState):
    topic = state["topic"]
    print(f"📋 [规划] 主题：{topic}")
    
    prompt = f"""你是一位学术研究助手。用户想研究以下主题：{topic}
请生成 3 个用于搜索论文的关键词（用英文，逗号分隔）。
只返回关键词，不要其他内容。"""
    
    response = llm.invoke(prompt)
    keywords = [k.strip() for k in response.split(",")[:3]]
    print(f"  搜索关键词：{keywords}")
    
    return {
        "topic": topic,
        "current_step": "search",
        "iteration": state.get("iteration", 0) + 1
    }

# ============ 节点 2：搜索（增强版：Tavily + ArXiv） ============
def search_node(state: AgentState):
    topic = state["topic"]
    print(f"🔍 [搜索] 正在搜索：{topic}")
    
    all_results = []
    
    # 1. 使用 ArXiv 搜索学术论文（更权威）
    try:
        print("  📚 正在检索 ArXiv 学术论文...")
        arxiv_search = arxiv.Search(
            query=topic,
            max_results=3,
            sort_by=arxiv.SortCriterion.Relevance
        )
        arxiv_client = arxiv.Client()
        for paper in arxiv_client.results(arxiv_search):
            all_results.append({
                "title": paper.title,
                "source": "ArXiv",
                "url": paper.entry_id,
                "content": paper.summary[:500]  # 提取摘要前500字
            })
            print(f"    ✅ 找到论文：{paper.title[:50]}...")
    except Exception as e:
        print(f"    ⚠️ ArXiv 搜索出错：{e}")
    
    # 2. 使用 Tavily 搜索补充（互联网信息）
    try:
        print("  🌐 正在检索互联网信息（Tavily）...")
        response = tavily.search(
            query=topic,
            search_depth="basic",
            max_results=2
        )
        for item in response.get("results", []):
            all_results.append({
                "title": item.get("title", ""),
                "source": "Web",
                "url": item.get("url", ""),
                "content": item.get("content", "")[:500]
            })
            print(f"    ✅ 找到网页：{item.get('title', '')[:50]}...")
    except Exception as e:
        print(f"    ⚠️ Tavily 搜索出错：{e}")
    
    # 去重（根据标题去重）
    seen_titles = set()
    unique_results = []
    for r in all_results:
        if r["title"] not in seen_titles:
            seen_titles.add(r["title"])
            unique_results.append(r)
    
    print(f"  📊 共获取 {len(unique_results)} 条有效结果")
    return {
        "search_results": unique_results,
        "current_step": "reflect"
    }

# ============ 节点 3：反思 ============
def reflect_node(state: AgentState):
    results = state.get("search_results", [])
    print(f"🤔 [反思] 找到 {len(results)} 条相关资料")
    
    if len(results) >= 2:
        print("  资料充足 ✅")
        return {"current_step": "generate", "output": "质量合格"}
    else:
        print("  资料不足，准备重试 🔄")
        return {"current_step": "search", "iteration": state.get("iteration", 0) + 1}

# ============ 节点 4：生成报告 ============
def generate_node(state: AgentState):
    topic = state["topic"]
    results = state.get("search_results", [])
    
    print(f"📝 [生成] 正在生成报告...")
    
    context = ""
    for i, r in enumerate(results):
        context += f"\n【资料{i+1}】标题：{r['title']}\n来源：{r.get('source', '未知')}\n摘要：{r['content'][:300]}...\n"
    
    prompt = f"""你是一位专业的学术写作助手。请根据以下资料，为用户的研究主题生成一份结构清晰的综述报告。

用户主题：{topic}

参考资料：
{context}

请生成一份 300 字左右的报告，结构如下：
1. **研究背景**：该主题为什么重要
2. **核心内容**：基于资料总结关键观点
3. **总结与展望**：简短的总结

注意：必须基于提供的资料，如果资料不足，请说明资料局限性。

报告："""

    response = llm.invoke(prompt)
    
    print("✅ [生成] 完成！")
    print("-" * 50)
    print(response)
    print("-" * 50)
    
    return {
        "current_step": "done",
        "output": response
    }

# ============ 构建 Agent 工作流 ============
def build_agent():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("plan", planning_node)
    workflow.add_node("search", search_node)
    workflow.add_node("reflect", reflect_node)
    workflow.add_node("generate", generate_node)
    
    workflow.set_entry_point("plan")
    workflow.add_edge("plan", "search")
    workflow.add_edge("search", "reflect")
    
    def decide_next(state):
        if state["current_step"] == "generate":
            return "generate"
        elif state.get("iteration", 0) >= 3:
            print("⚠️ 达到最大迭代次数，强制生成")
            return "generate"
        else:
            return "search"
    
    workflow.add_conditional_edges("reflect", decide_next)
    workflow.add_edge("generate", END)
    return workflow.compile()

# ============ 主程序 ============
if __name__ == "__main__":
    print("🤖 论文写作助手 Agent 启动 (增强版)")
    print("=" * 50)
    
    # 检查 Ollama
    try:
        llm.invoke("测试")
    except:
        print("❌ 请先启动 Ollama 服务（任务栏羊驼图标）")
        exit()
    
    agent = build_agent()
    topic = input("📌 请输入你想研究的主题：")
    print("\n" + "=" * 50)
    
    result = agent.invoke({
        "topic": topic,
        "search_results": [],
        "arxiv_results": [],
        "current_step": "start",
        "output": "",
        "iteration": 0
    })
    
    # 打印最终报告
    print("\n" + "=" * 50)
    print("📄 最终报告：")
    final_output = result.get("output", "生成失败")
    print(final_output)
    
    # ============ 优化1：保存为 Markdown 文件 ============
    # 生成安全的文件名
    safe_topic = "".join(c for c in topic if c.isalnum() or c in (' ', '-', '_')).replace(' ', '_')
    filename = f"report_{safe_topic}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"# 关于《{topic}》的研究报告\n\n")
        f.write(f"**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 报告内容\n\n")
        f.write(final_output)
        f.write("\n\n---\n*本报告由 AI Agent 自动生成*")
    
    print(f"\n✅ 报告已保存至文件：{filename}")