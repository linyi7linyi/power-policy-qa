"""
功能：使用 Ollama Embedding 构建向量数据库（不依赖 sentence-transformers）
输入：outputs/policy_chunks.json
输出：outputs/chroma_db/
"""

import os
import json
import uuid
import requests
import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "policy_chunks.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "chroma_db")
OLLAMA_URL = "http://localhost:11434/api/embeddings"


class OllamaEmbeddingFunction(EmbeddingFunction):
    """使用 Ollama API 生成 Embedding"""

    def __init__(self, model: str = "qwen3:4b"):
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            response = requests.post(
                OLLAMA_URL,
                json={"model": self.model, "prompt": text},
                timeout=60
            )
            if response.status_code != 200:
                raise Exception(f"Ollama API 错误: {response.text}")
            embedding = response.json().get("embedding", [])
            embeddings.append(embedding)
        return embeddings


def build_vector_db():
    """构建向量数据库"""
    # 1. 加载条款
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"加载了 {len(chunks)} 个条款")

    # 2. 检查 Ollama
    try:
        test_response = requests.post(
            OLLAMA_URL,
            json={"model": "qwen3:4b", "prompt": "test"},
            timeout=10
        )
        if test_response.status_code != 200:
            print("❌ Ollama 服务异常，请确保 Ollama 正在运行")
            return
        print("✅ Ollama Embedding 服务正常")
    except Exception as e:
        print(f"❌ 无法连接 Ollama: {e}")
        return

    # 3. 初始化 ChromaDB
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=OUTPUT_PATH)

    # 删除已有 collection
    try:
        client.delete_collection("policy_knowledge")
    except:
        pass

    # 创建新的 collection（使用 Ollama Embedding）
    embedding_fn = OllamaEmbeddingFunction(model="qwen3:4b")
    collection = client.create_collection(
        name="policy_knowledge",
        embedding_function=embedding_fn
    )

    # 4. 批量存入
    print("正在向量化并存入数据库（使用 Ollama Embedding）...")

    batch_size = 10  # Ollama 批量处理不宜太大
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        documents = []
        metadatas = []
        ids = []

        for j, chunk in enumerate(batch):
            full_text = f"{chunk.get('title', '')}\n{chunk.get('content', '')}"
            documents.append(full_text)
            metadatas.append({
                "source": chunk.get("source", "未知"),
                "title": chunk.get("title", ""),
                "page": chunk.get("page", 0),
                "province": "河北"
            })
            ids.append(f"chunk_{i+j}_{uuid.uuid4().hex[:8]}")

        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"  已存入 {min(i+batch_size, len(chunks))}/{len(chunks)} 条")

    print(f"\n✅ 向量数据库构建完成！共存入 {collection.count()} 条记录")

    # 5. 测试检索
    print("\n🔍 测试检索...")
    results = collection.query(
        query_texts=["电力用户怎么注册"],
        n_results=3
    )

    if results['documents'] and results['documents'][0]:
        for i, doc in enumerate(results['documents'][0]):
            meta = results['metadatas'][0][i]
            print(f"{i+1}. 【{meta['source']}】{doc[:80]}...")
    else:
        print("⚠️ 检索无结果，请检查数据")


if __name__ == "__main__":
    build_vector_db()