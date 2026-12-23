import pdfplumber
import os
import re
import json


def parse_pdf(pdf_path):
    """解析PDF，按'第X条'切分成片段"""
    chunks = []
    current_chunk = {"title": "", "content": "", "page": 0}

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if not text:
                continue

            # 按行拆分
            lines = text.split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # 检测是否是条款标题（匹配"第X条"）
                # match = re.match(r'^(第[零一二三四五六七八九十百]+条|第\d+条)', line)
                # match = re.match(r'^(第[\d.]+条|第[零一二三四五六七八九十百]+条)', line)
                # 更宽松的版本（允许前面有空格、换行符等）
                match = re.search(r'^(第[\d.]+条|第[零一二三四五六七八九十百]+条)', line.strip())
                if match:
                    # 保存上一条内容
                    if current_chunk["content"]:
                        chunks.append({
                            "title": current_chunk["title"],
                            "content": current_chunk["content"].strip(),
                            "page": current_chunk["page"],
                            "source": os.path.basename(pdf_path)
                        })
                    # 开始新条款
                    current_chunk = {
                        "title": match.group(1),
                        "content": line,
                        "page": page_num
                    }
                else:
                    # 追加到当前条款
                    current_chunk["content"] += "\n" + line

    # 保存最后一条
    if current_chunk["content"]:
        chunks.append({
            "title": current_chunk["title"],
            "content": current_chunk["content"].strip(),
            "page": current_chunk["page"],
            "source": os.path.basename(pdf_path)
        })

    return chunks


# 处理所有PDF
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
all_chunks = []
for file in os.listdir(DATA_DIR):
    if file.endswith(".pdf"):
        print(f"正在处理: {file}")
        chunks = parse_pdf(os.path.join(DATA_DIR, file))
        all_chunks.extend(chunks)
        print(f"  提取了 {len(chunks)} 个条款")

# 保存为JSON备用
with open(os.path.join(PROJECT_ROOT, "policy_chunks.json"), "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

print(f"\n总共提取: {len(all_chunks)} 个条款")
print("示例片段:", all_chunks[0] if all_chunks else "无")













