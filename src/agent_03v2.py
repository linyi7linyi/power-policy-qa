"""
功能：工业级电力政策问答 Agent
技术栈：LangGraph + Plan-Execute-Reflect + 短期/长期记忆 + HyDE
使用 DeepSeek API
"""

import os
import json
import hashlib
import requests
from datetime import datetime
from typing import TypedDict, List

import chromadb
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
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

# ============ 3. LLM 初始化 ============
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url=DEEPSEEK_BASE_URL,
    api_key=DEEPSEEK_API_KEY,
    temperature=0.1,
)
print("✅ DeepSeek LLM 初始化完成")

# ============ 4. 初始化 ChromaDB（修复版） ============
collection = None
try:
    # 新版本 ChromaDB：PersistentClient 不接收 embedding_function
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

# ============ 6. HyDE ============
def generate_hypothetical_doc(question: str) -> str:
    """生成假设性文档改善检索召回"""
    prompt = f"请为以下问题生成一段假设性的政策文档内容（约50-100字）：\n问题：{question}\n假设性文档："
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content if hasattr(response, 'content') else str(response)

# ============ 7. 检索函数（非工具版本，直接在代码中调用） ============
def search_policy(query: str, province: str = "河北", top_k: int = 5) -> str:
    """
    检索政策条款
    """
    if collection is None:
        return "向量库未加载，请先运行 build_vector_db_02.py"

    try:
        # HyDE（设为 False 可提速）
        use_hyde = True
        if use_hyde:
            hyde_doc = generate_hypothetical_doc(query)
            search_queries = [query, hyde_doc]
        else:
            search_queries = [query]

        all_results = []
        for q in search_queries:
            results = collection.query(
                query_texts=[q],
                n_results=top_k * 2,
                where={"province": province} if province else None
            )
            if results['documents'] and results['documents'][0]:
                all_results.extend(results['documents'][0])

        # 去重
        seen = set()
        unique_results = []
        for doc in all_results:
            h = hashlib.md5(doc.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique_results.append(doc)

        results = unique_results[:top_k]
        if not results:
            return "未找到相关条款"

        output = []
        for i, doc in enumerate(results):
            output.append(f"【结果 {i+1}】\n{doc[:500]}...")
        return "\n\n".join(output)

    except Exception as e:
        return f"检索出错: {e}"

# ============ 8. Agent 状态 ============
class AgentState(TypedDict):
    question: str
    plan: str
    search_results: str
    retrieved_chunks: List[str]
    reflection: str
    need_retry: bool
    retry_count: int
    conversation_history: List[dict]
    similar_historical_queries: List[str]
    final_answer: str

# ============ 9. 节点 ============
def planner(state: AgentState) -> AgentState:
    question = state.get("question", "")
    similar_queries = long_term_memory.get_similar_queries(question)
    state["similar_historical_queries"] = similar_queries

    prompt = f"""
你是电力政策专家Agent的规划器。

【问题】{question}
【相似历史问题】{', '.join(similar_queries) if similar_queries else '无'}

输出计划（任务类型、检索关键词）：
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    state["plan"] = response.content if hasattr(response, 'content') else str(response)
    return state

def executor(state: AgentState) -> AgentState:
    question = state.get("question", "")
    result = search_policy(question)
    state["search_results"] = result

    chunks = []
    if "【结果" in result:
        for part in result.split("【结果")[1:]:
            if part.strip():
                chunks.append(part.strip())
    state["retrieved_chunks"] = chunks
    return state

def reflector(state: AgentState) -> AgentState:
    chunks = state.get("retrieved_chunks", [])
    retry_count = state.get("retry_count", 0)

    if not chunks or retry_count >= 2:
        state["need_retry"] = False
        state["reflection"] = "检索结果有限，直接生成"
        return state

    question = state.get("question", "")
    prompt = f"""
评估检索结果是否充分。问题：{question}
结果数：{len(chunks)}
足够回答问题吗？只回答"是"或"否"：
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    reflection = response.content if hasattr(response, 'content') else str(response)
    state["reflection"] = reflection
    state["need_retry"] = "否" in reflection[:5]
    if state["need_retry"]:
        state["retry_count"] = retry_count + 1
    return state

def generator(state: AgentState) -> AgentState:
    question = state.get("question", "")
    search_results = state.get("search_results", "")
    plan = state.get("plan", "")
    reflection = state.get("reflection", "")
    conversation_history = state.get("conversation_history", [])

    history_text = ""
    for turn in conversation_history[-3:]:
        history_text += f"用户：{turn.get('question', '')}\n助手：{turn.get('answer', '')}\n"

    prompt = f"""
你是电力政策专家。基于检索结果回答。

【问题】{question}
【计划】{plan}
【检索结果】{search_results}
【反思】{reflection}
【历史】{history_text if history_text else '无'}

要求：基于检索结果，条理清晰，标注来源。
回答：
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    answer = response.content if hasattr(response, 'content') else str(response)
    state["final_answer"] = answer
    long_term_memory.add_query(question, answer)
    return state

def should_continue(state: AgentState) -> str:
    if state.get("need_retry", False) and state.get("retry_count", 0) < 2:
        return "retry"
    return "end"

# ============ 10. 构建 Graph ============
def build_agent():
    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner)
    workflow.add_node("executor", executor)
    workflow.add_node("reflector", reflector)
    workflow.add_node("generator", generator)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "reflector")
    workflow.add_conditional_edges("reflector", should_continue, {"retry": "executor", "end": "generator"})
    workflow.add_edge("generator", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

# ============ 11. Agent 类 ============
class PolicyAgent:
    def __init__(self):
        self.app = build_agent()
        self.config = {"configurable": {"thread_id": "default"}}
        self.history = []

    def ask(self, question: str) -> str:
        result = self.app.invoke({
            "question": question,
            "plan": "",
            "search_results": "",
            "retrieved_chunks": [],
            "reflection": "",
            "need_retry": False,
            "retry_count": 0,
            "conversation_history": self.history,
            "similar_historical_queries": [],
            "final_answer": ""
        }, self.config)

        answer = result.get("final_answer", "未能生成答案")
        self.history.append({"question": question, "answer": answer})
        if len(self.history) > 10:
            self.history = self.history[-10:]

        print(f"\n📋 规划: {result.get('plan', '')[:150]}...")
        print(f"📖 检索: {result.get('search_results', '')[:150]}...")
        if result.get('reflection'):
            print(f"🤔 反思: {result.get('reflection', '')[:100]}...")
        return answer

# ============ 12. 运行 ============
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
        exit(1)

    agent = PolicyAgent()
    print("\n" + "=" * 60)
    print("⚡ 电力政策问答 Agent (Plan-Execute-Reflect)")
    print("   - LLM: DeepSeek API")
    print("   - 记忆: 短期(10轮) + 长期(JSON)")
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