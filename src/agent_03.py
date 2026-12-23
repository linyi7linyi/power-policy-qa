"""
功能：基于LangGraph构建Plan-and-Execute Agent
包含：规划器(Planner)、执行器(Executor)、多工具(Tools)
输入：用户问题 → 输出：带溯源的答案
"""
"""
功能：基于LangGraph构建Plan-and-Execute Agent
包含：规划器(Planner)、执行器(Executor)、多工具(Tools)
输入：用户问题 → 输出：带溯源的答案
"""

import os
import chromadb
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, List, Annotated
import operator

# ============ 配置 ============
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(PROJECT_ROOT, "outputs", "chroma_db")

# ============ 初始化本地 LLM (Ollama) ============
llm = ChatOllama(
    model="qwen3:4b",  # 可选: "qwen2:7b", "qwen3:4b"
    base_url="http://localhost:11434",
    temperature=0.1,
)

# ============ 辅助函数：安全提取用户问题 ============
def extract_query(messages):
    """从 messages 中安全提取用户问题字符串"""
    if not messages:
        return ""
    last = messages[-1]
    if isinstance(last, str):
        return last
    elif hasattr(last, 'content'):
        return last.content
    else:
        return str(last)


# ============ 工具定义 ============

@tool
def policy_search(query: str, province: str = "河北", top_k: int = 5) -> str:
    """
    检索政策条款工具。
    根据用户的问题，从政策知识库中检索最相关的条款。
    """
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_collection("policy_knowledge")

        where_filter = {"province": province} if province else None

        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter
        )

        if not results['documents'] or len(results['documents'][0]) == 0:
            return "未找到相关条款"

        output = []
        for i, doc in enumerate(results['documents'][0]):
            meta = results['metadatas'][0][i]
            output.append(f"【来源】{meta.get('source', '未知')} {meta.get('title', '')}\n【内容】{doc[:300]}...")

        return "\n\n".join(output)
    except Exception as e:
        return f"检索出错: {e}"


@tool
def citation_tool(content: str, source: str) -> str:
    """
    溯源工具：为答案添加政策来源引用。
    """
    return f"📌 参考来源：{source}"


# ============ Agent 状态定义 ============

class AgentState(TypedDict):
    messages: Annotated[List[str], operator.add]  # 改为字符串列表
    plan: str
    current_step: int
    search_results: str
    final_answer: str


# ============ 节点函数 ============

def planner(state: AgentState) -> AgentState:
    """规划节点：分析问题，制定检索计划"""
    query = extract_query(state.get("messages", []))

    prompt = f"""
你是一位电力交易政策专家Agent的规划器。你的任务是分析用户问题，制定检索计划。

用户问题：{query}

请按以下格式输出计划：
1. 识别问题类型（定义查询/流程查询/对比查询/数值查询）
2. 确定需要检索的关键词
3. 确定是否需要跨省份对比

计划：
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    state["plan"] = response.content if hasattr(response, 'content') else str(response)
    state["current_step"] = 0
    return state


def executor(state: AgentState) -> AgentState:
    """执行节点：调用工具执行检索"""
    query = extract_query(state.get("messages", []))

    # 调用检索工具
    result = policy_search.invoke({"query": query})
    state["search_results"] = result
    state["current_step"] = 1
    return state


def generator(state: AgentState) -> AgentState:
    """生成节点：基于检索结果生成答案"""
    query = extract_query(state.get("messages", []))
    search_results = state.get("search_results", "")
    plan = state.get("plan", "")

    prompt = f"""
你是电力交易政策专家。基于以下检索结果回答用户问题。

【用户问题】
{query}

【检索结果】
{search_results}

【规划分析】
{plan}

要求：
1. 只基于检索结果回答，不要编造
2. 如果检索结果不充分，明确告知
3. 答案要条理清晰，分点列出
4. 最后标注参考来源

回答：
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    state["final_answer"] = response.content if hasattr(response, 'content') else str(response)
    return state


def should_continue(state: AgentState) -> str:
    """判断是否继续执行"""
    if state.get("current_step", 0) < 1:
        return "execute"
    return "end"


# ============ 构建 Graph ============

def build_agent():
    """构建LangGraph Agent"""
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("planner", planner)
    workflow.add_node("executor", executor)
    workflow.add_node("generator", generator)

    # 添加边
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "generator")
    workflow.add_edge("generator", END)

    # 编译
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


# ============ 交互接口 ============

class PolicyAgent:
    """政策问答Agent封装类"""

    def __init__(self):
        self.app = build_agent()
        self.config = {"configurable": {"thread_id": "default"}}
        self.history = []

    def ask(self, question: str) -> str:
        """提问接口"""
        self.history.append(question)

        initial_state = {
            "messages": [question],  # 字符串列表
            "plan": "",
            "current_step": 0,
            "search_results": "",
            "final_answer": ""
        }

        result = self.app.invoke(initial_state, self.config)
        answer = result.get("final_answer", "未能生成答案")

        # 显示规划过程（调试用）
        print(f"\n📋 规划: {result.get('plan', '')[:200]}...")
        print(f"📖 检索: {result.get('search_results', '')[:200]}...")

        return answer


# ============ 测试 ============

if __name__ == "__main__":
    # 检查 Ollama 是否可用
    try:
        test_response = llm.invoke([HumanMessage(content="你好")])
        print("✅ Ollama 连接成功！")
    except Exception as e:
        print(f"❌ Ollama 连接失败: {e}")
        print("请确保:")
        print("  1. Ollama 已安装并运行（系统托盘有羊驼图标）")
        print("  2. 已下载模型: ollama pull qwen3:4b")
        exit(1)

    agent = PolicyAgent()

    print("\n" + "=" * 60)
    print("电力政策问答 Agent (LangGraph Plan-and-Execute)")
    print("使用本地模型: qwen3:4b (Ollama)")
    print("输入 'exit' 退出")
    print("=" * 60)

    while True:
        question = input("\n请提问: ")
        if question.lower() == "exit":
            break

        try:
            answer = agent.ask(question)
            print(f"\n🤖 回答:\n{answer}")
        except Exception as e:
            print(f"\n❌ 错误: {e}")