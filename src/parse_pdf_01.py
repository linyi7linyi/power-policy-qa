"""
功能：解析PDF文档，使用EasyOCR提取文字，按"第X.X条"切分成条款
输入：data/目录下的PDF文件
输出：outputs/policy_chunks.json
"""

import os
import re
import json
import easyocr
import pymupdf  # 注意：新版本用pymupdf，不再是fitz

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def clean_text(text):
    """清洗OCR识别的乱码文本"""
    if not text:
        return text

    # 1. 去掉所有时间戳
    text = re.sub(r'\d{4}年\d{1,2}月\d{1,2}日\s*\d{1,2}:\d{2}:\d{1,2}', '', text)
    text = re.sub(r'\d{1,2}:\d{2}:\d{1,2}', '', text)

    # 2. 去掉各种乱码符号，保留中文、英文、数字、常用标点
    text = re.sub(r'[#\$%\^\&\*@\'\"`~\\|<>]', '', text)

    # 3. 按行清洗
    lines = text.split('\n')
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        if not line or len(line) < 2:
            continue

        # 如果行中超过60%是垃圾字符，跳过
        garbage_chars = set('台平易交场市力电日月年1234567890:')
        garbage_count = sum(1 for c in line if c in garbage_chars)
        if len(line) > 0 and garbage_count / len(line) > 0.6:
            continue

        # 如果行全是数字、冒号、空格，跳过
        if re.match(r'^[\d\s:]+$', line):
            continue

        # 去掉行尾的数字（页眉页码）
        line = re.sub(r'\s+\d+$', '', line)

        # 如果行包含乱码模式如 "#岑；^4-冬类#》#"，且不包含"第X条"，跳过
        if re.search(r'[#\^《》]', line):
            if not re.search(r'第[\d.]+条', line):
                continue

        cleaned_lines.append(line)

    # 合并多行
    merged_lines = []
    for line in cleaned_lines:
        if re.match(r'^第[\d.]+条', line):
            merged_lines.append(line)
        else:
            if merged_lines:
                merged_lines[-1] += ' ' + line
            else:
                merged_lines.append(line)

    return '\n'.join(merged_lines)


def ocr_pdf(pdf_path):
    """用 EasyOCR 识别 PDF，返回每页文本"""
    print("正在初始化 EasyOCR（首次运行会下载模型，请耐心等待）...")
    reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)

    doc = pymupdf.open(pdf_path)
    all_text = []

    for page_num in range(len(doc)):
        print(f"  识别第 {page_num + 1} 页...")
        page = doc[page_num]
        zoom = 2.0
        mat = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = pix.tobytes("png")

        result = reader.readtext(img)
        page_text = [item[1] for item in result if item and len(item) > 1]
        raw_text = "\n".join(page_text)
        cleaned_text = clean_text(raw_text)

        all_text.append({
            "page": page_num + 1,
            "text": cleaned_text
        })

    doc.close()
    return all_text


def parse_policy_chunks(pdf_path):
    """从OCR结果中提取条款"""
    print(f"正在处理: {os.path.basename(pdf_path)}")
    pages = ocr_pdf(pdf_path)

    chunks = []
    current_title = ""
    current_content = []
    current_page = 0

    for page_data in pages:
        lines = page_data["text"].split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue

            match = re.search(r'(第[\d.]+条)', line)
            if match:
                if current_content:
                    chunks.append({
                        "title": current_title,
                        "content": "\n".join(current_content).strip(),
                        "page": current_page,
                        "source": os.path.basename(pdf_path)
                    })
                current_title = match.group(1)
                current_content = [line]
                current_page = page_data["page"]
            else:
                if current_content:
                    current_content.append(line)

    if current_content:
        chunks.append({
            "title": current_title,
            "content": "\n".join(current_content).strip(),
            "page": current_page,
            "source": os.path.basename(pdf_path)
        })

    return chunks


def main():
    """主函数：处理所有PDF"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_chunks = []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(DATA_DIR, file)
            chunks = parse_policy_chunks(pdf_path)
            all_chunks.extend(chunks)
            print(f"  提取了 {len(chunks)} 个条款")

    # 保存
    output_path = os.path.join(OUTPUT_DIR, "policy_chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 总共提取 {len(all_chunks)} 个条款")
    print(f"✅ 已保存到: {output_path}")

    # 预览前3条
    for i, chunk in enumerate(all_chunks[:3]):
        print(f"\n--- 第{i+1}条: {chunk['title']} ---")
        print(chunk['content'][:100] + "...")


if __name__ == "__main__":
    main()