"""
功能：解析PDF文档，使用EasyOCR提取文字，按条款编号切分
支持格式：
  - 第1.1条、第2.3条（带"条"字，数字格式）
  - 第一条、第二条（带"条"字，中文数字格式）
  - 4.3.1、4.3.1.1（纯数字编号，不带"第"和"条"）
  - 7.1、7.1.1（纯数字编号，多级）
优化：分批处理，强制内存释放，避免崩溃
"""

import os
import re
import json
import easyocr
import pymupdf
import gc
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def clean_text(text):
    """清洗OCR识别的乱码文本"""
    if not text:
        return text

    text = re.sub(r'\d{4}年\d{1,2}月\d{1,2}日\s*\d{1,2}:\d{2}:\d{1,2}', '', text)
    text = re.sub(r'\d{1,2}:\d{2}:\d{1,2}', '', text)
    text = re.sub(r'[#\$%\^\&\*@\'\"`~\\|<>]', '', text)

    lines = text.split('\n')
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        if not line or len(line) < 2:
            continue

        garbage_chars = set('台平易交场市力电日月年1234567890:')
        garbage_count = sum(1 for c in line if c in garbage_chars)
        if len(line) > 0 and garbage_count / len(line) > 0.6:
            continue

        if re.match(r'^[\d\s:]+$', line):
            continue

        line = re.sub(r'\s+\d+$', '', line)

        if re.search(r'[#\^《》]', line):
            if not re.search(r'第[\d.]+条|第[零一二三四五六七八九十百]+条|^[\d.]+', line):
                continue

        cleaned_lines.append(line)

    merged_lines = []
    for line in cleaned_lines:
        is_title = (
            re.match(r'^第[\d.]+条', line) or
            re.match(r'^第[零一二三四五六七八九十百]+条', line) or
            re.match(r'^[\d.]+', line)
        )
        if is_title:
            merged_lines.append(line)
        else:
            if merged_lines:
                merged_lines[-1] += ' ' + line
            else:
                merged_lines.append(line)

    return '\n'.join(merged_lines)


def is_title_line(line):
    """判断一行是否为条款标题行"""
    line = line.strip()
    if not line:
        return False

    if re.match(r'^第[\d.]+条', line):
        return True
    if re.match(r'^第[零一二三四五六七八九十百]+条', line):
        return True

    match = re.match(r'^([\d.]+)\s*', line)
    if match:
        number_part = match.group(1)
        if '.' in number_part and len(number_part) >= 3:
            remaining = line[len(number_part):].strip()
            if remaining and len(remaining) > 0:
                return True

    return False


def extract_title(line):
    """从标题行中提取标题"""
    line = line.strip()

    match = re.search(r'(第[\d.]+条)', line)
    if match:
        return match.group(1)

    match = re.search(r'(第[零一二三四五六七八九十百]+条)', line)
    if match:
        return match.group(1)

    match = re.match(r'^([\d.]+)\s*', line)
    if match and '.' in match.group(1):
        return match.group(1)

    return line[:15] + ('...' if len(line) > 15 else '')


def ocr_pdf_safe(pdf_path, start_page=0, end_page=None):
    """
    安全版 OCR：逐页处理，每页后强制释放内存
    支持分批处理，避免内存溢出
    """
    print("正在初始化 EasyOCR...")
    reader = easyocr.Reader(
        ['ch_sim', 'en'],
        gpu=False,
        verbose=False  # 减少日志
    )

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)

    if end_page is None or end_page > total_pages:
        end_page = total_pages

    all_text = []

    for page_num in range(start_page, end_page):
        print(f"  识别第 {page_num + 1}/{total_pages} 页...")

        try:
            page = doc[page_num]
            # 降低分辨率
            zoom = 1.2
            mat = pymupdf.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img = pix.tobytes("png")

            # OCR 识别
            result = reader.readtext(img, paragraph=False)

            page_text = []
            if result:
                for item in result:
                    if item and len(item) > 1:
                        text = item[1]
                        if text:
                            page_text.append(text)

            raw_text = "\n".join(page_text)
            cleaned_text = clean_text(raw_text)

            all_text.append({
                "page": page_num + 1,
                "text": cleaned_text
            })

            # 强制释放内存
            del pix
            del img
            del result
            del page

        except Exception as e:
            print(f"    第 {page_num+1} 页识别失败: {e}")
            all_text.append({
                "page": page_num + 1,
                "text": ""
            })

        # 每页都强制垃圾回收
        gc.collect()

        # 每5页休息一下，让系统恢复
        if (page_num + 1) % 5 == 0:
            print(f"    已完成 {page_num + 1} 页，短暂休息...")
            time.sleep(0.5)

    doc.close()
    return all_text


def parse_policy_chunks(pdf_path, batch_size=10):
    """
    分批解析PDF：每批处理 batch_size 页
    如果某批崩溃，可以跳过继续
    """
    print(f"\n正在处理: {os.path.basename(pdf_path)}")

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    doc.close()

    all_pages_text = []
    current_page = 0

    while current_page < total_pages:
        end_page = min(current_page + batch_size, total_pages)
        print(f"\n  处理批次: 第 {current_page + 1} - {end_page} 页")

        try:
            batch_text = ocr_pdf_safe(pdf_path, current_page, end_page)
            all_pages_text.extend(batch_text)
            current_page = end_page
        except Exception as e:
            print(f"  ❌ 批次处理失败: {e}")
            print(f"  跳过第 {current_page + 1} - {end_page} 页，继续下一批...")
            # 填充空页
            for i in range(current_page, end_page):
                all_pages_text.append({
                    "page": i + 1,
                    "text": ""
                })
            current_page = end_page
            continue

    # 提取条款
    chunks = []
    current_title = ""
    current_content = []
    current_page = 0

    for page_data in all_pages_text:
        if not page_data["text"]:
            continue
        lines = page_data["text"].split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue

            if is_title_line(line):
                if current_content:
                    chunks.append({
                        "title": current_title,
                        "content": "\n".join(current_content).strip(),
                        "page": current_page,
                        "source": os.path.basename(pdf_path)
                    })
                current_title = extract_title(line)
                remaining = re.sub(r'^第[\d.]+条|^第[零一二三四五六七八九十百]+条', '', line).strip()
                if remaining == line or not remaining:
                    remaining = re.sub(r'^[\d.]+\s*', '', line).strip()
                current_content = [remaining] if remaining else []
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_chunks = []
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]

    print(f"发现 {len(pdf_files)} 个PDF文件")

    for idx, file in enumerate(pdf_files):
        pdf_path = os.path.join(DATA_DIR, file)
        print(f"\n{'='*60}")
        print(f"处理 [{idx+1}/{len(pdf_files)}]: {file}")
        print('='*60)

        try:
            chunks = parse_policy_chunks(pdf_path, batch_size=8)
            all_chunks.extend(chunks)
            print(f"  ✅ 提取了 {len(chunks)} 个条款")
        except Exception as e:
            print(f"  ❌ 处理失败: {e}")
            print(f"  跳过该文件，继续下一个...")
            continue

        # 每处理完一个文件，保存一次进度
        temp_path = os.path.join(OUTPUT_DIR, "policy_chunks_temp.json")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        print(f"  💾 已保存进度: {len(all_chunks)} 个条款")

    # 最终保存
    output_path = os.path.join(OUTPUT_DIR, "policy_chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ 总共提取 {len(all_chunks)} 个条款")
    print(f"✅ 已保存到: {output_path}")
    print('='*60)

    if all_chunks:
        print("\n--- 预览前5条 ---")
        for i, chunk in enumerate(all_chunks[:5]):
            print(f"\n第{i+1}条: {chunk['title']}")
            print(f"  内容预览: {chunk['content'][:80]}...")


if __name__ == "__main__":
    main()