import os
import pdfplumber

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf_path = os.path.join(PROJECT_ROOT, "data", "2河北南网电力市场成员管理实施细则.pdf")

with pdfplumber.open(pdf_path) as pdf:
    # 只打印前3页的内容，看看文本长什么样
    for page_num in range(min(10, len(pdf.pages))):
        page = pdf.pages[page_num]
        text = page.extract_text()
        print(f"\n===== Page {page_num + 1} =====\n")
        print(repr(text[:1000]))  # 用repr可以看见换行符和空格