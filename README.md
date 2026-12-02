# 張愛玲與沈從文小說詞彙風格比較

以搭配词（collocations）与主题模型（LDA）探讨两位作家「都市」与「乡土」书写的词汇风格差异。

## 研究问题

- 张爱玲与沈从文的高频词、最具判别力的词（log-odds）有何差异？
- 围绕目标词（如「城市」「月亮」「衣服」等）的显著搭配词是否体现「都市 vs 乡土」书写？
- LDA 主题分布能否区分两位作者？
- 主题比例 + 简单文体特征（句长等）做逻辑回归，分类效果如何？

## 语料

作者：张爱玲、沈从文
- 来源：https://github.com/mcjkurz/qhchina-data
- 对比作品：张爱玲（倾城之恋、金锁记、茉莉香片）；沈从文（边城、八骏图、长河）

## 目录结构

```
raw_texts/          下载的原始纯文本语料
data/               语料纯文本（备用）
step1_preprocess.py 第一阶段：下载、清理、jieba 分词、分段
step2_analysis.py   第二阶段：词频 / 搭配 / LDA / 逻辑回归
step3_*.py          第三阶段：统计汇总与报告生成（report.md）
step4_report_html.py 第四阶段：把结果转成单文件 HTML
results_step1/      预处理结果（CSV/TXT）
results_step2/      分析结果（CSV/TXT）
results_step3/      报告文本与关键发现汇总
results_html/       report.html（单文件，浏览器直接打开）
output/             （预留）CSV 与 HTML 结果
scripts/            （预留）Python 脚本
```

## 处理流程

1. **预处理（step1）**
   - 从 qhchina-data 下载六篇小说纯文本
   - opencc 繁转简（可选）
   - jieba 分词（自定义词表保护关键实词）
   - 停用词过滤、按段落切分（每段 40–500 字、≥5 词）
   - 输出 `results_step1/00–04_*.csv/txt`

2. **分析（step2）**
   - 词频对比（前 100 词）
   - qhchina `find_collocates` 显著搭配词（可选，或自行实现窗口共现，窗口 ±5、共现 ≥3）
   - LDA 主题模型（K=4，每主题 15 个关键词）
   - 逻辑回归分类（TF-IDF 1–2 gram，按作品分组 3 折交叉验证）

3. **报告（step3–4）**
   - 汇总关键发现，生成 `report.md` 与 `21_key_findings_summary.csv`
   - 转成单文件 `results_html/report.html`（UTF-8，含表格与报告全文）

## 运行

```bash
pip install requests jieba pandas numpy scipy scikit-learn markdown
python step1_preprocess.py     # 下载 + 分词
python step2_analysis.py       # 词频 / 搭配 / LDA / 分类
python step3_report.py         # 生成报告文本（如已有可跳过）
python step4_report_html.py    # 生成 results_html/report.html
```

所有 CSV 均为 `utf-8-sig` 编码，Excel 可直接打开；HTML 报告用浏览器打开即可。
