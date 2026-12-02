# -*- coding: utf-8 -*-
"""
第二阶段：词频对比 → 显著搭配词 → LDA 主题模型 → 文体计量 + 逻辑回归分类
输入：results_step1/01_paragraphs_full.csv（第一阶段产出）
输出：results_step2/ 下的小体积 CSV/TXT
"""

import os
import re
import math
import numpy as np
import pandas as pd
import jieba
from collections import Counter

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 0. 参数（想更小就调这里）
# =========================
IN_CSV = os.path.join("results_step1", "01_paragraphs_full.csv")
OUT_DIR = "results_step2"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42

TOP_WORDS = 100              # 词频对比输出前 100
TOP_COLLOC_PER_TARGET = 8    # 每个目标词每位作者输出前 8 个搭配词
COLLOC_WINDOW = 5
COLLOC_MIN_CO = 3

TOPIC_K = 4                  # LDA 主题数
TOPIC_TOP_WORDS = 15
LDA_MAX_FEATURES = 1200

CLF_MAX_FEATURES = 2000      # 分类 TF-IDF 上限
CLF_NGRAM = (1, 2)
CV_SPLITS = 3                # 每类 3 篇作品，按作品分组 3 折

AUTHORS = ["张爱玲", "沈从文"]

# =========================
# 1. 停用词与分词（与第一阶段一致）
# =========================
STOPWORDS = set("""
的 了 在 是 我 你 他 她 它 我们 你们 他们 这 那 也 就 都 而 及 与 着 或
一个 没有 不是 还是 因为 所以 如果 但 但是 又 很 到 说 要 去 来 上 下 中 里 外
个 们 之 其 为 以 于 把 被 让 给 对 从 向 和 等 地 得 过 却 便 只 才 再 更 最
不 一 二 三 四 五 六 七 八 九 十 什么 怎么 这样 那样 自己 起来 出来 时候
现在 已经 可以 知道 看见 觉得 道 呢 吗 吧 啊 呀 哦 嗯 哪 谁 何 若 则 因
有 没 无 非 未 曾 将 已 正 刚 常 总 老 太 挺 蛮 颇 较 稍 略 几乎 大概
""".split())

# 保证关键实词不被切碎
for w in ["城市", "上海", "月亮", "衣服", "金钱", "情感", "婚姻",
          "乡村", "土地", "自然", "边城", "长河", "八骏图", "倾城之恋",
          "金锁记", "茉莉香片"]:
    jieba.add_word(w)


def tokenize(text: str):
    words = []
    for w in jieba.lcut(text):
        w = w.strip()
        if not w or w in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", w):
            continue
        if re.fullmatch(r"[A-Za-z0-9_]+", w):
            continue
        if len(w) == 1 and not re.fullmatch(r"[\u4e00-\u9fff]", w):
            continue
        words.append(w)
    return words


# =========================
# 2. 读入第一阶段段落
# =========================
if not os.path.exists(IN_CSV):
    raise FileNotFoundError(f"找不到 {IN_CSV}，请先运行第一阶段脚本。")

df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
df = df.dropna(subset=["text", "author", "title"]).reset_index(drop=True)

print("读入段落数：", len(df))
print(df.groupby(["author", "title"]).size())

# 重新分词，生成 tokens 列
df["tokens_list"] = df["text"].apply(tokenize)
df = df[df["tokens_list"].apply(len) >= 5].reset_index(drop=True)
df["tokens"] = df["tokens_list"].apply(lambda x: " ".join(x))

print("分词后有效段落数：", len(df))
for a in AUTHORS:
    n = (df["author"] == a).sum()
    print(f"  {a}: {n} 段")

if len(df) < 12:
    raise RuntimeError("有效段落太少，请回到第一阶段调小 PARA_MIN_LEN。")

# =========================
# 3. 词频对比（频率 + log-odds）
# =========================
freq = {a: Counter() for a in AUTHORS}
total_tokens = {}
vocab = set()
for _, row in df.iterrows():
    toks = row["tokens_list"]
    freq[row["author"]].update(toks)
    vocab.update(toks)
for a in AUTHORS:
    total_tokens[a] = sum(freq[a].values())

V = len(vocab) + 1
alpha = 1.0  # Laplace 平滑

rows = []
for w in vocab:
    fa = freq["张爱玲"][w]
    fb = freq["沈从文"][w]
    pa = (fa + alpha) / (total_tokens["张爱玲"] + alpha * V)
    pb = (fb + alpha) / (total_tokens["沈从文"] + alpha * V)
    log_odds = math.log(pa / pb)   # >0 偏张爱玲，<0 偏沈从文
    rows.append({
        "word": w,
        "freq_张爱玲": fa,
        "freq_沈从文": fb,
        "freq_total": fa + fb,
        "log_odds": round(log_odds, 4),
    })

freq_df = pd.DataFrame(rows)
freq_df["abs_log_odds"] = freq_df["log_odds"].abs()
freq_df = freq_df.sort_values("freq_total", ascending=False)

# 高频词表
freq_df.head(TOP_WORDS).to_csv(
    os.path.join(OUT_DIR, "10_word_freq_compare.csv"),
    index=False, encoding="utf-8-sig"
)

# 最具判别力的词（出现次数达到阈值才纳入）
min_count = max(10, int(len(df) * 0.5))
distinctive = freq_df[freq_df["freq_total"] >= min_count].copy()
distinctive = distinctive.sort_values("abs_log_odds", ascending=False)

distinctive.head(TOP_WORDS).to_csv(
    os.path.join(OUT_DIR, "11_distinctive_words_logodds.csv"),
    index=False, encoding="utf-8-sig"
)

print("已输出：10_word_freq_compare.csv / 11_distinctive_words_logodds.csv")

# =========================
# 4. 显著搭配词（窗口共现 + PMI）
# =========================
TARGET_WORDS = [
    "城市", "上海", "月亮", "衣服", "钱", "金钱", "身体", "情感", "婚姻",
    "山", "村", "河", "家", "土地", "自然", "乡村",
]


def collocations(tokens, targets, window=5, min_co=3, top_n=8):
    counts = Counter(tokens)
    N = len(tokens)
    target_set = set(targets)
    co = Counter()

    for i, w in enumerate(tokens):
        if w not in target_set:
            continue
        lo = max(0, i - window)
        hi = min(N, i + window + 1)
        for j in range(lo, hi):
            if j == i:
                continue
            v = tokens[j]
            if v in target_set or v in STOPWORDS:
                continue
            co[(w, v)] += 1

    out = []
    for (t, v), n in co.items():
        if n < min_co:
            continue
        pmi = math.log2((n * N) / (counts[t] * counts[v] + 1e-9))
        out.append({
            "target": t,
            "collocate": v,
            "co_count": n,
            "pmi": round(pmi, 3),
        })

    if not out:
        return pd.DataFrame(columns=["target", "collocate", "co_count", "pmi"])

    d = pd.DataFrame(out)
    d = d.sort_values(["target", "co_count", "pmi"], ascending=[True, False, False])
    return d.groupby("target").head(top_n)


colloc_parts = []
for a in AUTHORS:
    toks = []
    for t in df.loc[df["author"] == a, "tokens_list"]:
        toks.extend(t)
    d = collocations(toks, TARGET_WORDS, COLLOC_WINDOW, COLLOC_MIN_CO, TOP_COLLOC_PER_TARGET)
    if len(d):
        d.insert(0, "author", a)
        colloc_parts.append(d)

colloc_df = pd.concat(colloc_parts, ignore_index=True) if colloc_parts else pd.DataFrame(
    columns=["author", "target", "collocate", "co_count", "pmi"]
)
colloc_df.to_csv(
    os.path.join(OUT_DIR, "12_collocations.csv"),
    index=False, encoding="utf-8-sig"
)
print("已输出：12_collocations.csv")

# =========================
# 5. LDA 主题模型
# =========================
texts = df["tokens"].tolist()

cv_lda = CountVectorizer(
    tokenizer=str.split, token_pattern=None, lowercase=False,
    max_features=LDA_MAX_FEATURES, min_df=2, max_df=0.9,
)
try:
    X_lda = cv_lda.fit_transform(texts)
except ValueError:
    cv_lda = CountVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        max_features=LDA_MAX_FEATURES, min_df=1, max_df=1.0,
    )
    X_lda = cv_lda.fit_transform(texts)

lda = LatentDirichletAllocation(
    n_components=TOPIC_K, random_state=RANDOM_STATE,
    learning_method="batch", max_iter=15,
)
doc_topic = lda.fit_transform(X_lda)

feat_lda = cv_lda.get_feature_names_out()
topic_rows = []
for k, comp in enumerate(lda.components_):
    idx = comp.argsort()[-TOPIC_TOP_WORDS:][::-1]
    topic_rows.append({
        "topic": f"topic_{k}",
        "top_words": " ".join(feat_lda[i] for i in idx),
    })
pd.DataFrame(topic_rows).to_csv(
    os.path.join(OUT_DIR, "13_lda_topics.csv"),
    index=False, encoding="utf-8-sig"
)

topic_cols = [f"topic_{i}" for i in range(TOPIC_K)]
dt = pd.DataFrame(doc_topic, columns=topic_cols)
dt["author"] = df["author"].values
dt["title"] = df["title"].values

dt.groupby("author")[topic_cols].mean().to_csv(
    os.path.join(OUT_DIR, "14_lda_topic_author_mean.csv"),
    encoding="utf-8-sig"
)

dt.head(100).to_csv(
    os.path.join(OUT_DIR, "15_lda_doc_topic_sample100.csv"),
    index=False, encoding="utf-8-sig"
)
print("已输出：13_lda_topics.csv / 14_lda_topic_author_mean.csv / 15_lda_doc_topic_sample100.csv")

# =========================
# 6. 文体计量特征（句长等）
# =========================
def style_features(text):
    sents = [s for s in re.split(r"[。！？；…]+", text) if s.strip()]
    n_sent = max(1, len(sents))
    sent_lens = [len(s) for s in sents]
    chars = len(text)
    toks = len(tokenize(text))
    commas = text.count("，") + text.count(",")
    quotes = text.count("“") + text.count("”")
    return [
        chars,                          # 段长
        toks,                           # 词数
        chars / n_sent,                 # 平均句长
        max(sent_lens),                 # 最长句
        np.mean(sent_lens),             # 平均句长（按字）
        commas / max(1, chars) * 100,   # 逗号密度
        quotes / max(1, n_sent),        # 引号密度
        toks / max(1, n_sent),          # 每句词数
    ]

style_mat = np.array([style_features(t) for t in df["text"].tolist()], dtype=float)
style_cols = [
    "seg_chars", "seg_tokens", "avg_sent_chars", "max_sent_chars",
    "mean_sent_chars", "comma_per_100", "quotes_per_sent", "tokens_per_sent",
]
style_df = pd.DataFrame(style_mat, columns=style_cols)

# =========================
# 7. 逻辑回归分类
# =========================
y = df["author"].values
groups = df["title"].values

tfidf = TfidfVectorizer(
    tokenizer=str.split, token_pattern=None, lowercase=False,
    max_features=CLF_MAX_FEATURES, ngram_range=CLF_NGRAM, min_df=2,
)
try:
    X_tfidf = tfidf.fit_transform(texts)
except ValueError:
    tfidf = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        max_features=CLF_MAX_FEATURES, ngram_range=(1, 1), min_df=1,
    )
    X_tfidf = tfidf.fit_transform(texts)

# 合并 TF-IDF + 主题比例 + 句长特征
X = hstack([
    X_tfidf,
    csr_matrix(doc_topic),
    csr_matrix(style_mat),
]).tocsr()

clf = LogisticRegression(
    max_iter=2000, class_weight="balanced",
    solver="liblinear", random_state=RANDOM_STATE,
)

# 按作品分组交叉验证，避免同一作品段落泄漏
cv = StratifiedGroupKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
pred = cross_val_predict(clf, X, y, cv=cv, groups=groups, method="predict")

acc = accuracy_score(y, pred)
report = classification_report(y, pred, zero_division=0)
cm = confusion_matrix(y, pred, labels=AUTHORS)

with open(os.path.join(OUT_DIR, "16_classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"交叉验证：StratifiedGroupKFold(n_splits={CV_SPLITS}, groups=title)\n")
    f.write(f"Accuracy: {acc:.4f}\n\n")
    f.write("Classification report:\n")
    f.write(report)
    f.write("\nConfusion matrix (rows=true, cols=pred):\n")
    f.write(str(cm) + "\n")
    f.write("Labels: " + " | ".join(AUTHORS) + "\n")

pd.DataFrame(
    cm,
    index=[f"true_{a}" for a in AUTHORS],
    columns=[f"pred_{a}" for a in AUTHORS],
).to_csv(os.path.join(OUT_DIR, "17_confusion_matrix.csv"), encoding="utf-8-sig")

print("已输出：16_classification_report.txt / 17_confusion_matrix.csv")
print(f"交叉验证准确率：{acc:.4f}")

# =========================
# 8. 最具判别力特征
# =========================
clf.fit(X, y)
coef = clf.coef_[0]
classes = list(clf.classes_)

tfidf_feat = tfidf.get_feature_names_out()
topic_feat = np.array(topic_cols)
style_feat = np.array(style_cols)
all_feat = np.concatenate([tfidf_feat, topic_feat, style_feat])

assert len(all_feat) == X.shape[1], f"特征数不匹配: {len(all_feat)} vs {X.shape[1]}"

coef_df = pd.DataFrame({"feature": all_feat, "coef": coef})
coef_df["feature_type"] = (
    ["tfidf"] * len(tfidf_feat)
    + ["topic"] * len(topic_feat)
    + ["style"] * len(style_feat)
)
coef_df.to_csv(
    os.path.join(OUT_DIR, "18_classifier_coefficients_all.csv"),
    index=False, encoding="utf-8-sig"
)

for cls, sign in [(classes[1], 1), (classes[0], -1)]:
    score = coef * sign
    idx = np.argsort(score)[-30:][::-1]
    pd.DataFrame({
        "feature": all_feat[idx],
        "feature_type": coef_df["feature_type"].values[idx],
        "score": np.round(score[idx], 4),
    }).to_csv(
        os.path.join(OUT_DIR, f"19_top_features_{cls}.csv"),
        index=False, encoding="utf-8-sig"
    )

# 仅看主题与句长特征的系数
coef_df[coef_df["feature_type"].isin(["topic", "style"])].to_csv(
    os.path.join(OUT_DIR, "20_topic_style_coefficients.csv"),
    index=False, encoding="utf-8-sig"
)

print("已输出：18/19/20 判别力特征文件")
print("\n完成。结果目录：", OUT_DIR)
for fn in sorted(os.listdir(OUT_DIR)):
    fp = os.path.join(OUT_DIR, fn)
    print(f"  {fn}  ({os.path.getsize(fp)/1024:.1f} KB)")
