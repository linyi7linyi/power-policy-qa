# Power Market Policy Q&A Agent

A retrieval-augmented question answering system for electricity market policy documents. The pipeline covers PDF parsing, vector database construction, LangGraph agents, a Streamlit interface, and a simple evaluation script.

## Project layout

```text
data/                 Source policy PDFs
src/                  Main pipeline code
legacy/               Early experimental scripts
outputs/              Runtime artifacts such as the vector store, memory, and evaluation results
requirements.txt      Python dependencies
.env.example          API key configuration template
```

## Pipeline

1. `src/parse_pdf_01.py` or `src/v2_01.py`: parse PDFs and split them into policy clauses
2. `src/build_vector_db_02.py`: build the ChromaDB vector store
3. `src/agent_03.py` / `src/agent_03v2.py` / `src/agent_multi_03.py`: Q&A agents
4. `src/streamlit_app_04.py` or `src/v2_04.py`: web interface
5. `src/evaluate_05.py`: simple RAG evaluation

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your own DeepSeek API key:

```bash
copy .env.example .env
```

Scripts that use a local model need Ollama running with `qwen3:4b`:

```bash
ollama pull qwen3:4b
```

EasyOCR downloads its models on first run, so the weight files do not need to be stored in this repository.

## Example commands

```bash
python src/v2_01.py
python src/build_vector_db_02.py
python src/agent_03v2.py
streamlit run src/v2_04.py
```

## Notes

- The API key is loaded only from environment variables or a local `.env` file.
- `outputs/chroma_db/`, `outputs/long_term_memory.json`, and EasyOCR weights are local runtime artifacts and are not included in the repository.
