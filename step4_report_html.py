# -*- coding: utf-8 -*-
"""
第四阶段：把结果转成单文件 HTML
读取 results_step1 / results_step2 / results_step3，
输出 results_html/report.html（UTF-8，含表格与报告全文）
"""

import os
import html
import pandas as pd

try:
    import markdown
    HAS_MD = True
except ImportError:
    HAS_MD = False

STEP1 = "results_step1"
STEP2 = "results_step2"
STEP3 = "results_step3"
OUT_DIR = "results_html"
os.makedirs(OUT_DIR, exist_ok=True)

CSV_ENC = "utf-8-sig"
TXT_ENC = "utf-8"
MAX_ROWS = 30          # 每个表格最多显示行数，控制 HTML 体积
OUT_NAME = "report.html"


def read_csv_safe(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path, encoding=CSV_ENC)
        except Exception as e:
            print(f"[警告] 读取失败 {path}: {e}")
    else:
        print(f"[提示] 缺少文件，跳过：{path}")
    return None


def df_to_table(df, max_rows=MAX_ROWS):
    if df is None or len(df) == 0:
        return "<p class='empty'>（无数据）</p>"
    d = df.head(max_rows).copy()
    return d.to_html(
        index=False,
        escape=True,
        classes="data-table",
        border=0,
    )


def read_text(path):
    with open(path, "r", encoding=TXT_ENC) as f:
        return f.read()


def md_to_html(md_text):
    if HAS_MD:
        return markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    # 没有 markdown 库时退化为 <pre>
    return "<pre>" + html.escape(md_text) + "</pre>"


CSS = """
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0;
  font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  background: #f5f6f8; color: #222; line-height: 1.7;
}
.container { max-width: 1100px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 26px; margin: 0 0 6px; }
h2 { font-size: 20px; margin: 32px 0 12px; border-left: 4px solid #3b6ea5; padding-left: 10px; }
h3 { font-size: 16px; margin: 20px 0 8px; color: #333; }
.meta { color: #777; font-size: 13px; margin-bottom: 24px; }
hr { border: none; border-top: 1px solid #ddd; margin: 32px 0; }
.table-wrap { overflow-x: auto; margin: 10px 0 24px; }
table.data-table {
  border-collapse: collapse; width: 100%; font-size: 13px; background: #fff;
  box-shadow: 0 1px 2px rgba(0,0,0,.06);
}
table.data-table th, table.data-table td {
  border: 1px solid #e3e6ea; padding: 6px 10px; text-align: left; vertical-align: top;
}
table.data-table th { background: #eef2f7; font-weight: 600; white-space: nowrap; }
table.data-table tr:nth-child(even) td { background: #fafbfc; }
pre {
  background: #fff; border: 1px solid #e3e6ea; padding: 12px; overflow-x: auto;
  font-size: 12.5px; line-height: 1.5;
}
code { background: #eef2f7; padding: 1px 5px; border-radius: 3px; font-size: 12.5px; }
.empty { color: #999; font-style: italic; }
blockquote { border-left: 3px solid #c9d6e3; margin: 8px 0; padding: 4px 12px; color: #555; background: #f0f4f8; }
"""


def build_report_html():
    parts = []

    # 报告正文：report.md
    report_md_path = os.path.join(STEP3, "report.md")
    if os.path.exists(report_md_path):
        report_html = md_to_html(read_text(report_md_path))
        parts.append("<h2>报告正文</h2>")
        parts.append(report_html)
    else:
        parts.append("<p class='empty'>未找到 results_step3/report.md，请先运行第三阶段。</p>")

    # 关键数据表
    tables = [
        ("语料与预处理概况", os.path.join(STEP1, "00_file_manifest.csv")),
        ("高频词对比（前若干词）", os.path.join(STEP2, "10_word_freq_compare.csv")),
        ("最具判别力的词（log-odds）", os.path.join(STEP2, "11_distinctive_words_logodds.csv")),
        ("目标词显著搭配词", os.path.join(STEP2, "12_collocations.csv")),
        ("LDA 主题关键词", os.path.join(STEP2, "13_lda_topics.csv")),
        ("作者在各主题上的平均比例", os.path.join(STEP2, "14_lda_topic_author_mean.csv")),
        ("分类混淆矩阵", os.path.join(STEP2, "17_confusion_matrix.csv")),
        ("偏张爱玲的判别特征 top", os.path.join(STEP2, "19_top_features_张爱玲.csv")),
        ("偏沈从文的判别特征 top", os.path.join(STEP2, "19_top_features_沈从文.csv")),
        ("主题比例与句长特征系数", os.path.join(STEP2, "20_topic_style_coefficients.csv")),
        ("关键发现一页汇总", os.path.join(STEP3, "21_key_findings_summary.csv")),
    ]

    parts.append("<hr>")
    parts.append("<h2>附：关键数据表</h2>")
    for title, path in tables:
        df = read_csv_safe(path)
        if df is None:
            continue
        parts.append(f"<h3>{html.escape(title)}</h3>")
        parts.append("<div class='table-wrap'>")
        parts.append(df_to_table(df))
        parts.append("</div>")

    body = "\n".join(parts)

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>张爱玲与沈从文小说的词汇风格比较：结果报告</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
  <h1>张爱玲与沈从文小说的词汇风格比较</h1>
  <p class="meta">以搭配词与主题模型探讨「都市」与「乡土」书写 · 结果报告（自动生成）</p>
  {body}
</div>
</body>
</html>
"""
    return doc


if __name__ == "__main__":
    doc = build_report_html()
    out_path = os.path.join(OUT_DIR, OUT_NAME)
    with open(out_path, "w", encoding=TXT_ENC, newline="") as f:
        f.write(doc)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"已生成：{out_path}（{size_kb:.1f} KB）")
    print("直接用浏览器打开该文件即可。")
