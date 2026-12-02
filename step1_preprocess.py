# -*- coding: utf-8 -*-
"""
第一阶段：下载文本、清理、停用词、jieba 分词、分段
输出均为小体积 CSV/TXT，utf-8-sig，Excel 可直接打开。
"""

import os
import re
import requests
import jieba
import pandas as pd
from collections import Counter
from urllib.parse import urlsplit, urlunsplit, quote

# =========================
# 0. 参数
# =========================
OUT_DIR = "results_step1"
RAW_DIR = "raw_texts"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

PARA_MAX_LEN = 500        # 单段最大字符数，超过则切分
PARA_MIN_LEN = 40         # 单段最小字符数，太短丢弃
MIN_TOKENS_PER_PARA = 5   # 单段最少词数
SAVE_FULL_PARAGRAPHS = True   # 是否保存全部段落原文；若嫌大改为 False
PREVIEW_N = 5             # 每篇输出前几段分词预览

# =========================
# 1. 语料 URL（已修正金锁记、茉莉香片）
# =========================
URLS = [
    ("张爱玲", "倾城之恋",
     "https://raw.githubusercontent.com/mcjkurz/qhchina-data/refs/heads/main/corpora/authors/张爱玲/张爱玲_倾城之恋.txt"),
    ("张爱玲", "金锁记",
     "https://raw.githubusercontent.com/mcjkurz/qhchina-data/refs/heads/main/corpora/authors/张爱玲/张爱玲_金锁记.txt"),
    ("张爱玲", "茉莉香片",
     "https://raw.githubusercontent.com/mcjkurz/qhchina-data/refs/heads/main/corpora/authors/张爱玲/张爱玲_茉莉香片.txt"),
    ("沈从文", "边城",
     "https://raw.githubusercontent.com/mcjkurz/qhchina-data/refs/heads/main/corpora/authors/沈从文/沈从文_边城.txt"),
    ("沈从文", "八骏图",
     "https://raw.githubusercontent.com/mcjkurz/qhchina-data/refs/heads/main/corpora/authors/沈从文/沈从文_八骏图.txt"),
    ("沈从文", "长河",
     "https://raw.githubusercontent.com/mcjkurz/qhchina-data/refs/heads/main/corpora/authors/沈从文/沈从文_长河.txt"),
]

# =========================
# 2. 下载
# =========================
def download_text(url: str, out_path: str) -> None:
    """下载文本；若中文路径失败，自动 URL 编码后重试。"""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"已存在，跳过下载：{out_path}")
        return

    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=90)

    if r.status_code != 200:
        parts = urlsplit(url)
        encoded_path = quote(parts.path, safe="/:%")
        url2 = urlunsplit(
            (parts.scheme, parts.netloc, encoded_path, parts.query, parts.fragment)
        )
        print("首次下载失败，尝试编码 URL：", url2)
        r = requests.get(url2, headers=headers, timeout=90)

    r.raise_for_status()
    r.encoding = "utf-8"

    text = r.text.replace("\ufeff", "")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"下载完成：{out_path}（{len(text)} 字符）")


# =========================
# 3. 清理
# =========================
def clean_text(text: str) -> str:
    text = text.replace("\ufeff", "")
    text = re.sub(r"<[^>]+>", "", text)           # 去 HTML 标签
    text = re.sub(r"[ \t\u3000]+", " ", text)    # 压缩空白
    text = re.sub(r"\n{3,}", "\n\n", text)        # 压缩空行
    return text.strip()


# =========================
# 4. 停用词
# =========================
# 注意：不要去掉“山、村、河、家、钱、城、月”等实词
STOPWORDS = set("""
的 了 在 是 我 你 他 她 它 我们 你们 他们 这 那 也 就 都 而 及 与 着 或
一个 没有 不是 还是 因为 所以 如果 但 但是 又 很 到 说 要 去 来 上 下 中 里 外
个 们 之 其 为 以 于 把 被 让 给 对 从 向 和 等 地 得 过 却 便 只 才 再 更 最
不 一 二 三 四 五 六 七 八 九 十 什么 怎么 这样 那样 自己 起来 出来 时候
现在 已经 可以 知道 看见 觉得 道 呢 吗 吧 啊 呀 哦 嗯 哪 谁 何 若 则 因
有 没 无 非 未 曾 将 已 正 刚 常 总 老 太 挺 蛮 颇 较 稍 略 几乎 大概
""".split())


# =========================
# 5. 分词
# =========================
def tokenize(text: str):
    """
    jieba 分词 + 去停用词 + 去纯标点/纯英文数字。
    保留中文单字（如“山”“河”“钱”“家”）。
    """
    words = []
    for w in jieba.lcut(text):
        w = w.strip()
        if not w:
            continue
        if w in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", w):          # 纯标点
            continue
        if re.fullmatch(r"[A-Za-z0-9_]+", w):   # 纯英文/数字
            continue
        if len(w) == 1 and not re.fullmatch(r"[\u4e00-\u9fff]", w):
            continue
        words.append(w)
    return words


# =========================
# 6. 分段
# =========================
def split_paragraphs(text: str):
    """
    先按换行切段；段内去空白；过长按 PARA_MAX_LEN 切；
    过短丢弃，并返回丢弃数量。
    """
    text = clean_text(text)
    raw = [p.strip() for p in re.split(r"\n+", text) if p.strip()]

    paras = []
    dropped = 0

    for p in raw:
        p = re.sub(r"[ \t\u3000]+", "", p)

        if len(p) > PARA_MAX_LEN:
            chunks = [
                p[i:i + PARA_MAX_LEN].strip()
                for i in range(0, len(p), PARA_MAX_LEN)
            ]
        else:
            chunks = [p]

        for q in chunks:
            if len(q) < PARA_MIN_LEN:
                dropped += 1
                continue
            paras.append(q)

    return paras, dropped


# =========================
# 7. 主流程
# =========================
paragraph_rows = []   # 不含 tokens，控制体积
preview_rows = []     # 含 tokens，仅预览
manifest_rows = []
freq_by_author = {a: Counter() for a, _, _ in URLS}

for author, title, url in URLS:
    filename = f"{author}_{title}.txt"
    path = os.path.join(RAW_DIR, filename)

    download_text(url, path)

    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    raw_chars = len(clean_text(raw_text))
    paras, dropped = split_paragraphs(raw_text)

    kept_paras = []
    total_tokens = 0
    unique_tokens = set()

    for i, p in enumerate(paras):
        toks = tokenize(p)

        if len(toks) < MIN_TOKENS_PER_PARA:
            dropped += 1
            continue

        kept_paras.append({
            "author": author,
            "title": title,
            "para_id": i,
            "char_len": len(p),
            "token_len": len(toks),
            "text": p,
        })

        freq_by_author[author].update(toks)
        total_tokens += len(toks)
        unique_tokens.update(toks)

        if len(preview_rows) < PREVIEW_N * len(URLS) and i < PREVIEW_N:
            preview_rows.append({
                "author": author,
                "title": title,
                "para_id": i,
                "text": p[:200] + ("..." if len(p) > 200 else ""),
                "tokens": " ".join(toks[:60]),
            })

    paragraph_rows.extend(kept_paras)

    manifest_rows.append({
        "author": author,
        "title": title,
        "url": url,
        "raw_file": path,
        "raw_chars": raw_chars,
        "raw_paragraphs_after_split": len(paras) + dropped,
        "kept_paragraphs": len(kept_paras),
        "dropped_paragraphs": dropped,
        "total_tokens": total_tokens,
        "unique_tokens": len(unique_tokens),
    })

    print(
        f"{author}《{title}》：原始 {raw_chars} 字符，"
        f"保留段落 {len(kept_paras)}，丢弃 {dropped}，"
        f"词数 {total_tokens}，词种 {len(unique_tokens)}"
    )

# =========================
# 8. 输出
# =========================
manifest_df = pd.DataFrame(manifest_rows)
manifest_df.to_csv(
    os.path.join(OUT_DIR, "00_file_manifest.csv"),
    index=False,
    encoding="utf-8-sig"
)

if SAVE_FULL_PARAGRAPHS:
    para_df = pd.DataFrame(paragraph_rows)
    para_df.to_csv(
        os.path.join(OUT_DIR, "01_paragraphs_full.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    print("已输出：01_paragraphs_full.csv")

preview_df = pd.DataFrame(preview_rows)
preview_df.to_csv(
    os.path.join(OUT_DIR, "02_paragraphs_preview.csv"),
    index=False,
    encoding="utf-8-sig"
)

# 每位作者前 100 词频
freq_rows = []
for a, c in freq_by_author.items():
    for w, n in c.most_common(100):
        freq_rows.append({"author": a, "word": w, "count": n})

pd.DataFrame(freq_rows).to_csv(
    os.path.join(OUT_DIR, "03_vocab_top100_by_author.csv"),
    index=False,
    encoding="utf-8-sig"
)

# 可读分词预览
with open(os.path.join(OUT_DIR, "04_tokenization_preview.txt"), "w", encoding="utf-8") as f:
    f.write("分词预览（前若干段）\n")
    f.write("=" * 60 + "\n\n")
    for row in preview_rows:
        f.write(f"【{row['author']}《{row['title']}》 段 {row['para_id']}】\n")
        f.write("原文：\n" + row["text"] + "\n")
        f.write("分词：\n" + row["tokens"] + "\n\n")
        f.write("-" * 60 + "\n\n")

print("\n完成。输出目录：", OUT_DIR)
print("生成文件：")
for fn in sorted(os.listdir(OUT_DIR)):
    fp = os.path.join(OUT_DIR, fn)
    size_kb = os.path.getsize(fp) / 1024
    print(f"  {fn}  ({size_kb:.1f} KB)")
