"""
功能：Multi-Agent 协作系统
架构：Supervisor + 4个专业Agent (Planner, Retriever, Critic, Writer)
技术栈：LangGraph + Multi-Agent 协作 + 短期/长期记忆 + 工具隔离
LLM：DeepSeek API
"""

import os
import json
import hashlib
import requests
from datetime import datetime
from typing import TypedDict, List, Literal
import re

import chromadb
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ============ 1. 配置 ============
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(PROJECT_ROOT, "outputs", "chroma_db")
MEMORY_PATH = os.path.join(PROJECT_ROOT, "outputs", "long_term_memory.json")
OLLAMA_URL = "http://localhost:11434"
os.makedirs(os.path.dirname(MEMORY_PATH), exist_ok=True)

# ============ 2. DeepSeek API 配置 ============
# 从 https://platform.deepseek.com/ 获取 API Key
def _load_dotenv():
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()

# ============ 3. 初始化 LLM（DeepSeek） ============
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url=DEEPSEEK_BASE_URL,
    api_key=DEEPSEEK_API_KEY,
    temperature=0.1,
)
print("✅ DeepSeek LLM 初始化完成")

# ============ 4. 初始化 ChromaDB ============
collection = None
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_collection("policy_knowledge")
    print(f"✅ ChromaDB 加载成功，共 {collection.count()} 条记录")
except Exception as e:
    print(f"⚠️ ChromaDB 加载失败: {e}")
    print("   请先运行 build_vector_db_02.py 构建向量库")

# ============ 5. 长期记忆 ============
class LongTermMemory:
    def __init__(self):
        self.storage_path = MEMORY_PATH
        self.memory = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.storage_path):
            with open(self.storage_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"user_history": [], "preferences": {}}

    def _save(self):
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(self.memory, f, ensure_ascii=False, indent=2)

    def add_query(self, question: str, answer: str):
        self.memory["user_history"].append({
            "question": question,
            "answer": answer[:200],
            "timestamp": datetime.now().isoformat()
        })
        if len(self.memory["user_history"]) > 100:
            self.memory["user_history"] = self.memory["user_history"][-100:]
        self._save()

    def get_similar_queries(self, question: str, top_k: int = 3) -> List[str]:
        keywords = set(question)
        scored = []
        for record in self.memory["user_history"]:
            q = record.get("question", "")
            if not keywords:
                continue
            score = len(set(q) & keywords) / len(keywords)
            if score > 0.1:
                scored.append((score, q))
        scored.sort(reverse=True)
        return [q for _, q in scored[:top_k]]

long_term_memory = LongTermMemory()
print("✅ 长期记忆加载完成")

# ============ 6. 检索函数 ============
def search_policy(query: str, province: str = "河北", top_k: int = 5) -> str:
    """检索政策条款"""
    if collection is None:
        return "向量库未加载，请先运行 build_vector_db_02.py 构建向量库"

    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k
        )

        if not results['documents'] or not results['documents'][0]:
            return "未找到相关条款"

        output = []
        for i, doc in enumerate(results['documents'][0]):
            meta = results['metadatas'][0][i] if results.get('metadatas') and results['metadatas'][0] else {}
            source = meta.get('source', '未知来源')
            title = meta.get('title', '')
            output.append(f"【结果 {i + 1}】来源：{source} {title}\n{doc[:500]}...")
        return "\n\n".join(output)

    except Exception as e:
        return f"检索出错: {e}"

# ============ 7. Agent 状态定义 ============
class AgentState(TypedDict):
    question: str
    supervisor_decision: str
    planner_output: str
    retriever_output: str
    critic_output: str
    writer_output: str
    next_agent: Literal["planner", "retriever", "critic", "writer", "end"]
    retry_count: int
    conversation_history: List[dict]
    iteration_count: int

# ============ 8. Supervisor Agent ============
def supervisor_agent(state: AgentState) -> AgentState:
    question = state.get("question", "")
    similar_queries = long_term_memory.get_similar_queries(question)

    prompt = f"""
你是 Supervisor Agent，负责调度专业 Agent 协作完成任务。

【用户问题】{question}
【相似历史问题】{', '.join(similar_queries) if similar_queries else '无'}

【可调度的专业 Agent】
1. Planner - 负责将复杂问题拆解为子任务
2. Retriever - 负责检索政策条款
3. Critic - 负责评估检索结果质量
4. Writer - 负责生成最终答案

【当前状态】
- 迭代次数: {state.get('iteration_count', 0)}
- 已有 Planner 输出: {'有' if state.get('planner_output') else '无'}
- 已有 Retriever 输出: {'有' if state.get('retriever_output') else '无'}
- 已有 Critic 输出: {'有' if state.get('critic_output') else '无'}

【决策规则】
- 首次执行 → planner
- 已有 planner → retriever
- 已有 retriever 且无 critic → critic
- critic 认为检索不足 → retriever（重试，最多2次）
- critic 认为检索充分 → writer
- writer 完成后 → end

【请决策】只输出下一个 Agent 的名称: planner / retriever / critic / writer / end
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    decision = response.content.strip().lower() if hasattr(response, 'content') else str(response).strip().lower()

    if "planner" in decision:
        state["next_agent"] = "planner"
    elif "retriever" in decision:
        state["next_agent"] = "retriever"
    elif "critic" in decision:
        state["next_agent"] = "critic"
    elif "writer" in decision:
        state["next_agent"] = "writer"
    else:
        state["next_agent"] = "end"

    state["supervisor_decision"] = decision
    state["iteration_count"] = state.get("iteration_count", 0) + 1

    print(f"  🎯 Supervisor 决策: {state['next_agent']}")
    return state

# ============ 9. Planner Agent ============
def planner_agent(state: AgentState) -> AgentState:
    question = state.get("question", "")
    similar_queries = long_term_memory.get_similar_queries(question)

    prompt = f"""
你是 Planner Agent，负责将用户问题拆解为可执行的子任务。

【用户问题】{question}
【相似历史问题参考】{', '.join(similar_queries) if similar_queries else '无'}

请输出：
1. 任务类型（定义查询/流程查询/对比查询/数值查询）
2. 子任务列表（1, 2, 3...）
3. 关键检索词

输出格式：
任务类型: xxx
子任务: 
  1. xxx
  2. xxx
关键检索词: xxx, xxx
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    state["planner_output"] = response.content if hasattr(response, 'content') else str(response)
    print(f"  📋 Planner 完成")
    return state

# ============ 10. Retriever Agent ============
def retriever_agent(state: AgentState) -> AgentState:
    question = state.get("question", "")
    planner_output = state.get("planner_output", "")

    keywords_match = re.search(r'关键检索词[：:]\s*(.+?)(?:\n|$)', planner_output)
    if keywords_match:
        search_query = keywords_match.group(1).strip()
    else:
        search_query = question

    print(f"  🔍 Retriever 检索: {search_query[:50]}...")

    result = search_policy(search_query, top_k=5)
    state["retriever_output"] = result

    result_count = len(result.split('【结果')) - 1 if '【结果' in result else 0
    print(f"  📖 Retriever 完成，找到 {result_count} 条结果")
    return state

# ============ 11. Critic Agent ============
def critic_agent(state: AgentState) -> AgentState:
    question = state.get("question", "")
    retriever_output = state.get("retriever_output", "")

    result_count = len(retriever_output.split('【结果')) - 1 if '【结果' in retriever_output else 0

    if result_count == 0:
        state["critic_output"] = "检索结果为空，需要重新检索"
        state["next_agent"] = "retriever"
        print(f"  🤔 Critic: 检索结果为空，需要重试")
        return state

    prompt = f"""
你是 Critic Agent，负责评审检索结果质量。

【用户问题】{question}
【检索结果数量】{result_count} 条
【检索结果】{retriever_output[:500]}...

请评估：
1. 这些检索结果是否能充分回答用户问题？（只回答"是"或"否"）
2. 如果否，简要说明需要补充什么。

输出格式：
充分性: 是/否
补充建议: xxx（如果需要）
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    critic_content = response.content if hasattr(response, 'content') else str(response)
    state["critic_output"] = critic_content

    retry_count = state.get("retry_count", 0)
    if "否" in critic_content[:50] and retry_count < 2:
        state["next_agent"] = "retriever"
        state["retry_count"] = retry_count + 1
        print(f"  🤔 Critic: 需要补充检索 (第 {state['retry_count']} 次)")
    else:
        state["next_agent"] = "writer"
        print(f"  ✅ Critic: 检索充分，准备生成")

    return state

# ============ 12. Writer Agent ============
def writer_agent(state: AgentState) -> AgentState:
    question = state.get("question", "")
    planner_output = state.get("planner_output", "")
    retriever_output = state.get("retriever_output", "")
    critic_output = state.get("critic_output", "")
    history = state.get("conversation_history", [])

    history_text = ""
    for turn in history[-3:]:
        history_text += f"用户：{turn.get('question', '')}\n助手：{turn.get('answer', '')}\n"

    prompt = f"""
你是 Writer Agent，负责生成最终答案。

【用户问题】{question}
【任务拆解】{planner_output}
【检索结果】{retriever_output}
【质量评估】{critic_output}
【历史对话】{history_text if history_text else '无'}

要求：
1. 只基于检索结果回答，不要编造
2. 答案条理清晰，分点列出
3. 结合历史对话保持上下文连贯
4. 如果检索结果不足，明确告知用户

回答：
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    answer = response.content if hasattr(response, 'content') else str(response)
    state["writer_output"] = answer

    long_term_memory.add_query(question, answer)
    state["next_agent"] = "end"

    print(f"  ✍️ Writer 完成")
    return state

# ============ 13. 路由函数 ============
def route_after_supervisor(state: AgentState) -> Literal["planner", "retriever", "critic", "writer", "end"]:
    return state.get("next_agent", "end")

def route_after_critic(state: AgentState) -> Literal["retriever", "supervisor"]:
    if state.get("next_agent") == "retriever" and state.get("retry_count", 0) < 2:
        return "retriever"
    return "supervisor"

# ============ 14. 构建 Multi-Agent Graph ============
def build_multi_agent():
    workflow = StateGraph(AgentState)

    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("planner", planner_agent)
    workflow.add_node("retriever", retriever_agent)
    workflow.add_node("critic", critic_agent)
    workflow.add_node("writer", writer_agent)

    workflow.set_entry_point("supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"planner": "planner", "retriever": "retriever", "critic": "critic", "writer": "writer", "end": END}
    )

    workflow.add_edge("planner", "supervisor")
    workflow.add_edge("retriever", "supervisor")
    workflow.add_edge("writer", END)

    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {"retriever": "retriever", "supervisor": "supervisor"}
    )

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

# ============ 15. Agent 类 ============
class MultiPolicyAgent:
    def __init__(self):
        self.app = build_multi_agent()
        self.config = {"configurable": {"thread_id": "default"}}
        self.history = []

    def ask(self, question: str) -> str:
        result = self.app.invoke({
            "question": question,
            "supervisor_decision": "",
            "planner_output": "",
            "retriever_output": "",
            "critic_output": "",
            "writer_output": "",
            "next_agent": "planner",
            "retry_count": 0,
            "conversation_history": self.history,
            "iteration_count": 0
        }, self.config)

        answer = result.get("writer_output", "未能生成答案")

        self.history.append({"question": question, "answer": answer})
        if len(self.history) > 10:
            self.history = self.history[-10:]

        print("\n" + "=" * 50)
        print("📋 协作过程:")
        if result.get("planner_output"):
            print(f"  Planner: {result['planner_output'][:80]}...")
        if result.get("retriever_output"):
            result_count = len(result['retriever_output'].split('【结果')) - 1
            print(f"  Retriever: {result_count} 条结果")
        if result.get("critic_output"):
            print(f"  Critic: {result['critic_output'][:80]}...")
        print("=" * 50)

        return answer

# ============ 16. 运行 ============
if __name__ == "__main__":
    # 检查 API Key
    if not DEEPSEEK_API_KEY:
        print("❌ 请先设置 DeepSeek API Key！")
        print("   获取方式: https://platform.deepseek.com/")
        print("   在项目根目录创建 .env，并填写 DEEPSEEK_API_KEY")
        exit(1)

    # 检查 API 连通性
    try:
        llm.invoke([HumanMessage(content="你好")])
        print("✅ DeepSeek API 连接成功！")
    except Exception as e:
        print(f"❌ DeepSeek API 连接失败: {e}")
        print("请检查 API Key 是否正确，以及账户余额是否充足")
        exit(1)

    agent = MultiPolicyAgent()

    print("\n" + "=" * 60)
    print("⚡ Multi-Agent 电力政策问答系统 (DeepSeek)")
    print("   - 架构: Supervisor + 4个专业Agent")
    print("   - Agent: Planner → Retriever → Critic → Writer")
    print("   - LLM: DeepSeek API（速度快）")
    print("   - 记忆: 短期(10轮) + 长期(JSON)")
    print("输入 'exit' 退出")
    print("=" * 60)

    while True:
        question = input("\n请提问: ")
        if question.lower() == "exit":
            break

        print("\n🔄 启动 Multi-Agent 协作...")
        try:
            answer = agent.ask(question)
            print(f"\n🤖 最终回答:\n{answer}")
        except Exception as e:
            print(f"\n❌ 错误: {e}")