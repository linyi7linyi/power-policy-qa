"""
功能：基于 Ollama 的简易 RAG 评估（替代 ragas）
评估指标：忠实度、上下文相关性、答案相关性
"""

import os
import json
import re
from langchain_ollama import ChatOllama

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# 初始化 LLM
llm = ChatOllama(
    model="qwen3:4b",
    base_url="http://localhost:11434",
    temperature=0.0
)

def ask_llm(prompt: str) -> str:
    """向 Ollama 提问并返回回答"""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, 'content') else str(response)

def evaluate_faithfulness(context: str, answer: str) -> float:
    """
    评估忠实度：答案是否基于上下文
    返回 0-1 之间的分数
    """
    prompt = f"""
请判断以下回答是否完全基于给定的上下文。如果回答中的每个事实都能在上下文中找到支撑，则得 1.0 分；否则根据忠实程度打分（0-1之间）。

上下文：
{context}

回答：
{answer}

请只输出一个 0 到 1 之间的数字分数（如 0.95），不要输出其他文字。
"""
    try:
        response = ask_llm(prompt)
        score_match = re.search(r'0\.\d+|\b1\.0\b', response)
        if score_match:
            score = float(score_match.group())
            return min(max(score, 0.0), 1.0)
        return 0.5
    except:
        return 0.5

def evaluate_context_relevancy(question: str, context: str) -> float:
    """
    评估上下文相关性：检索到的上下文是否与问题相关
    返回 0-1 之间的分数
    """
    prompt = f"""
请判断以下检索到的上下文是否与用户问题相关。如果上下文提供了回答问题所需的关键信息，则得 1.0 分；否则根据相关程度打分（0-1之间）。

用户问题：
{question}

检索到的上下文：
{context}

请只输出一个 0 到 1 之间的数字分数（如 0.85），不要输出其他文字。
"""
    try:
        response = ask_llm(prompt)
        score_match = re.search(r'0\.\d+|\b1\.0\b', response)
        if score_match:
            score = float(score_match.group())
            return min(max(score, 0.0), 1.0)
        return 0.5
    except:
        return 0.5

def evaluate_answer_relevancy(question: str, answer: str) -> float:
    """
    评估答案相关性：回答是否直接回应了问题
    返回 0-1 之间的分数
    """
    prompt = f"""
请判断以下回答是否直接回应了用户问题。如果回答完全切题并提供了有价值的信息，则得 1.0 分；否则根据相关程度打分（0-1之间）。

用户问题：
{question}

回答：
{answer}

请只输出一个 0 到 1 之间的数字分数（如 0.90），不要输出其他文字。
"""
    try:
        response = ask_llm(prompt)
        score_match = re.search(r'0\.\d+|\b1\.0\b', response)
        if score_match:
            score = float(score_match.group())
            return min(max(score, 0.0), 1.0)
        return 0.5
    except:
        return 0.5

def run_evaluation():
    """运行完整评估"""
    print("=" * 60)
    print("📊 基于 Ollama 的 RAG 评估")
    print("=" * 60)

    # ====== 测试数据集 ======
    test_cases = [
        {
            "question": "电力用户怎么注册？",
            "context": "第4.3条 电力用户注册：工商业电力用户在电力交易平台申请注册，提供营业执照、法人身份等资料。审核通过后生效。",
            "answer": "电力用户注册流程：1. 在电力交易平台申请注册 2. 提供营业执照、法人身份等资料 3. 审核通过后生效"
        },
        {
            "question": "售电公司有哪些权利？",
            "context": "第2.4条 售电公司的权利与义务：提供售电服务、获取增值服务费用、掌握用户用电信息、缴纳履约担保。",
            "answer": "售电公司权利包括：提供售电服务、获取增值服务费用、掌握用户用电信息"
        },
        {
            "question": "市场退出的情形有哪些？",
            "context": "第7.1条 市场退出包括主动申请退出和强制退出两种。强制退出包括破产、违规、信用问题等。",
            "answer": "市场退出包括主动申请退出和强制退出。强制退出包括破产、严重违规、信用评价不合格等"
        },
        {
            "question": "履约担保的要求是什么？",
            "context": "第9.1条 售电公司应及时足额提交履约保函、保险，对其真实性、有效性负责。",
            "answer": "售电公司应及时足额提交履约保函、保险，并对其真实性、有效性负责"
        }
    ]

    print(f"📝 测试样本数: {len(test_cases)}")
    print("\n🔄 正在评估...\n")

    results = []
    for i, case in enumerate(test_cases):
        print(f"  [{i+1}/{len(test_cases)}] 评估: {case['question'][:20]}...")

        faithfulness = evaluate_faithfulness(case["context"], case["answer"])
        context_rel = evaluate_context_relevancy(case["question"], case["context"])
        answer_rel = evaluate_answer_relevancy(case["question"], case["answer"])

        results.append({
            "question": case["question"],
            "faithfulness": faithfulness,
            "context_relevancy": context_rel,
            "answer_relevancy": answer_rel
        })

        print(f"    Faithfulness: {faithfulness:.2f}, Context: {context_rel:.2f}, Answer: {answer_rel:.2f}")

    # ====== 计算平均分 ======
    avg_faithfulness = sum(r["faithfulness"] for r in results) / len(results)
    avg_context = sum(r["context_relevancy"] for r in results) / len(results)
    avg_answer = sum(r["answer_relevancy"] for r in results) / len(results)

    # ====== 输出结果 ======
    print("\n" + "=" * 60)
    print("📈 评估结果汇总")
    print("=" * 60)
    print(f"  Faithfulness (忠实度):     {avg_faithfulness:.4f}")
    print(f"  Context Relevancy (上下文相关性): {avg_context:.4f}")
    print(f"  Answer Relevancy (答案相关性):  {avg_answer:.4f}")
    print(f"  综合得分:                   {(avg_faithfulness + avg_context + avg_answer) / 3:.4f}")
    print("=" * 60)

    # ====== 保存结果 ======
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")

    final_result = {
        "summary": {
            "faithfulness": avg_faithfulness,
            "context_relevancy": avg_context,
            "answer_relevancy": avg_answer,
            "overall": (avg_faithfulness + avg_context + avg_answer) / 3
        },
        "details": results
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 结果已保存到: {output_path}")

    return final_result


if __name__ == "__main__":
    # 检查 Ollama
    try:
        test_llm = ChatOllama(model="qwen3:4b", base_url="http://localhost:11434")
        test_llm.invoke("hi")
        print("✅ Ollama 连接正常\n")
    except Exception as e:
        print(f"❌ Ollama 连接失败: {e}")
        print("请确保:")
        print("  1. Ollama 已启动（系统托盘有羊驼图标）")
        print("  2. 模型已下载: ollama pull qwen3:4b")
        exit(1)

    run_evaluation()