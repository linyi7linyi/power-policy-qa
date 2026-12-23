"""
功能：读取解析后的条款，用BGE向量化，存入ChromaDB
输入：outputs/policy_chunks.json
输出：outputs/chroma_db/（向量数据库目录）
"""

import os
import json
import uuid

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "policy_chunks.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "chroma_db")


def build_vector_db():
    """构建向量数据库"""
    # 1. 加载条款
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"加载了 {len(chunks)} 个条款")

    # 2. 初始化ChromaDB
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=OUTPUT_PATH)

    # 先删除已有collection（如果存在）
    try:
        client.delete_collection("policy_knowledge")
    except:
        pass

    collection = client.create_collection(
        name="policy_knowledge",
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="BAAI/bge-large-zh-v1.5"
        )
    )

    # 3. 批量存入
    print("正在向量化并存入数据库（首次运行会下载模型，约1.3GB）...")

    batch_size = 50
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

    # 4. 测试检索
    print("\n🔍 测试检索...")
    results = collection.query(
        query_texts=["电力用户怎么注册"],
        n_results=3
    )

    for i, doc in enumerate(results['documents'][0]):
        meta = results['metadatas'][0][i]
        print(f"{i+1}. 【{meta['source']}】{doc[:80]}...")


if __name__ == "__main__":
    build_vector_db()