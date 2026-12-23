# 电力市场政策智能问答 Agent

基于政策 PDF 的检索增强问答系统。流程包括文档解析、向量库构建、LangGraph Agent 问答、Streamlit 界面和简易评估。

## 目录结构

```text
data/                 政策 PDF 原文
src/                  主流程代码
legacy/               早期实验脚本
outputs/              运行产物（向量库、记忆、评估结果等，默认不入库）
requirements.txt      Python 依赖
.env.example          API Key 配置示例
```

## 主流程

1. `src/parse_pdf_01.py` 或 `src/v2_01.py`：解析 PDF，按条款切分
2. `src/build_vector_db_02.py`：构建 ChromaDB 向量库
3. `src/agent_03.py` / `src/agent_03v2.py` / `src/agent_multi_03.py`：问答 Agent
4. `src/streamlit_app_04.py` 或 `src/v2_04.py`：Web 界面
5. `src/evaluate_05.py`：简易 RAG 评估

## 环境准备

```bash
pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`，填入自己的 DeepSeek API Key：

```bash
copy .env.example .env
```

本地模型相关脚本需要先启动 Ollama，并准备 `qwen3:4b`：

```bash
ollama pull qwen3:4b
```

EasyOCR 首次运行会自动下载模型，无需把权重文件放进仓库。

## 运行示例

```bash
python src/v2_01.py
python src/build_vector_db_02.py
python src/agent_03v2.py
streamlit run src/v2_04.py
```

## 说明

- API Key 只从环境变量或本地 `.env` 读取，不要写进代码。
- `outputs/chroma_db/`、`outputs/long_term_memory.json`、EasyOCR 权重属于本地运行产物，默认不上传。
