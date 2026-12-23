import os
import re
import json
import easyocr
import fitz


def clean_text(text):
    """清洗OCR识别的乱码文本"""
    if not text:
        return text

    # 1. 去掉时间戳（如 "2024年9月5日 10:24:3"）
    text = re.sub(r'\d{4}年\d{1,2}月\d{1,2}日\s*\d{1,2}:\d{2}:\d{1,2}', '', text)
    text = re.sub(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}', '', text)
    text = re.sub(r'\d{1,2}:\d{2}:\d{1,2}', '', text)

    # 2. 去掉重复的"台""平""易""交""场""市""力""电""日""月""年""数字"
    # 这些是扫描页眉页脚的垃圾字符
    garbage_chars = ['台', '平', '易', '交', '场', '市', '力', '电', '日', '月', '年']
    for char in garbage_chars:
        # 如果一行中某个字符重复超过3次，整行删掉
        pass  # 用下面的行级过滤代替

    # 3. 按行清洗，删除全是垃圾字符的行
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 如果行长度小于2，跳过
        if len(line) < 2:
            continue

        # 如果行中全是"台平易交场市力电日月年数字"这些字符，跳过
        garbage_pattern = r'^[台平易交场市力电日月年\d\s:]+$'
        if re.match(garbage_pattern, line):
            continue

        # 如果行包含"===="，跳过（分割线）
        if '====' in line:
            continue

        # 替换常见OCR错误字符
        line = line.replace('。', '。')  # 中文句号
        line = line.replace('，', '，')  # 中文逗号
        line = line.replace('；', '；')  # 中文分号
        line = line.replace('：', '：')  # 中文冒号
        line = line.replace('“', '“')
        line = line.replace('”', '”')
        line = line.replace('‘', '‘')
        line = line.replace('’', '’')
        # 英文标点转中文
        line = line.replace(',', '，')
        line = line.replace(';', '；')
        line = line.replace(':', '：')
        # 注意：不要替换句号 . 因为会误伤小数点和版本号

        # 去掉行首行尾多余空格
        line = line.strip()
        if line:
            cleaned_lines.append(line)

    # 合并多行（如果一行以"第X条"开头，保留换行；否则合并到上一行）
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


def ocr_pdf_easyocr(pdf_path):
    """用 EasyOCR 识别 PDF"""
    print("正在初始化 EasyOCR（首次运行会下载模型，请耐心等待）...")
    reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)

    doc = fitz.open(pdf_path)
    all_text = []

    for page_num in range(len(doc)):
        print(f"  识别第 {page_num + 1} 页...")
        page = doc[page_num]
        zoom = 2.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = pix.tobytes("png")

        result = reader.readtext(img)
        page_text = [item[1] for item in result]
        # 清洗每一页的文本
        raw_text = "\n".join(page_text)
        cleaned_text = clean_text(raw_text)
        all_text.append({
            "page": page_num + 1,
            "text": cleaned_text
        })

    return all_text


def parse_policy_chunks(pdf_path):
    """从OCR结果中提取条款"""
    print(f"正在处理: {pdf_path}")
    pages = ocr_pdf_easyocr(pdf_path)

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


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(project_root, "data", "2河北南网电力市场成员管理实施细则.pdf")
    chunks = parse_policy_chunks(pdf_path)

    print(f"\n✅ 提取了 {len(chunks)} 个条款")

    cleaned_path = os.path.join(project_root, "policy_chunks_cleaned.json")
    raw_path = os.path.join(project_root, "policy_chunks_raw.json")

    # 保存清洗后的版本
    with open(cleaned_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    # 同时保存原始版本（备份）
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("✅ 已保存: policy_chunks_cleaned.json（清洗后）")
    print("✅ 已保存: policy_chunks_raw.json（原始备份）")

    # 预览清洗后的前3条
    print("\n📖 清洗后预览:")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- 第{i + 1}条: {chunk['title']} ---")
        # 显示前100个字符，替换换行符为空格便于阅读
        preview = chunk['content'][:100].replace('\n', ' ')
        print(preview + "...")