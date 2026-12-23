"""
功能：Streamlit Web界面，展示Agent的问答与推理过程
启动：streamlit run src/streamlit_app_04.py
"""

import streamlit as st
import sys
import os
import io
from contextlib import redirect_stdout

# ============ 将项目根目录添加到 Python 路径 ============
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ============ 导入 Agent ============
# 从 agent_03.py 导入 PolicyAgent（DeepSeek 版本）
from src.agent_03v2 import PolicyAgent

# ============ Streamlit 页面配置 ============
st.set_page_config(
    page_title="电力政策智能问答 Agent",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ 电力市场政策智能问答 Agent")
st.caption("基于 LangGraph Plan-Execute-Reflect 架构 | DeepSeek API | 支持政策检索、溯源与反思")

# ============ 侧边栏 ============
with st.sidebar:
    st.header("🔧 配置信息")
    st.markdown("""
    - **架构**: Plan-Execute-Reflect (LangGraph)
    - **向量库**: ChromaDB + BGE
    - **LLM**: DeepSeek API
    - **记忆**: 短期(10轮) + 长期(JSON)
    - **增强**: HyDE + 反思机制
    """)

    st.divider()
    st.header("📋 示例问题")
    examples = [
        "电力用户怎么注册？",
        "售电公司有哪些权利和义务？",
        "市场退出有哪些情形？",
        "履约担保的要求是什么？",
        "发电企业有哪些权利？"
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state.query = ex

    st.divider()
    st.header("📊 状态")
    if "agent" in st.session_state:
        st.success("Agent 已就绪")
    else:
        st.warning("Agent 初始化中...")

# ============ 初始化 Agent ============
if "agent" not in st.session_state:
    with st.spinner("正在初始化 Agent（首次加载可能需要几秒）..."):
        try:
            st.session_state.agent = PolicyAgent()
            st.success("✅ Agent 初始化完成！")
        except Exception as e:
            st.error(f"❌ 初始化失败: {e}")
            st.stop()

# ============ 聊天界面 ============
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ============ 输入框 ============
query = st.chat_input("请输入您的政策问题...")

if query:
    # 用户消息
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # 生成回答
    with st.chat_message("assistant"):
        with st.spinner("🧠 Agent 正在思考（Plan → Execute → Reflect → Generate）..."):
            try:
                # 捕获 print 输出（规划、检索、反思过程）
                f = io.StringIO()
                with redirect_stdout(f):
                    answer = st.session_state.agent.ask(query)
                log_output = f.getvalue()

                # 显示推理过程（折叠）
                with st.expander("🧠 查看 Agent 推理过程"):
                    st.code(log_output, language="text")

                st.markdown(answer)

                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                st.error(f"❌ 出错: {e}")