from flask import Flask, render_template, request
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import jieba

app = Flask(__name__)
CHAPTER_FOLDER = "chapters"

print("正在加载红楼梦章节数据...")

def load_all_chapters():
    docs = []
    filenames = []
    for fname in os.listdir(CHAPTER_FOLDER):
        if fname.endswith(".txt"):
            path = os.path.join(CHAPTER_FOLDER, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            docs.append(text)
            filenames.append(fname)
    return filenames, docs

def jieba_tokenizer(text):
    return jieba.lcut(text)

# 启动一次性加载
filenames, raw_docs = load_all_chapters()
tfidf = TfidfVectorizer(tokenizer=jieba_tokenizer, token_pattern=None)
tfidf_matrix = tfidf.fit_transform(raw_docs)
word2idx = tfidf.vocabulary_
print(f"✅一共读取到 {len(filenames)} 个章节txt，TF‑IDF模型预训练完成！")


@app.route("/", methods=["GET", "POST"])
def index():
    search_word = ""
    result_list = []
    if request.method == "POST":
        search_word = request.form["keyword"].strip()
        if not search_word:
            return render_template("index.html", search=search_word, results=result_list)

        if search_word in word2idx:
            wid = word2idx[search_word]
            scores = tfidf_matrix[:, wid].toarray().flatten()
            res = []
            for i, fname in enumerate(filenames):
                s = float(scores[i])
                if s > 0:
                    res.append({"filename": fname, "total_score": round(s,4)})
            res.sort(key=lambda x:x["total_score"], reverse=True)
            result_list = res
        else:
            # 字符串兜底匹配
            res = []
            for i, fname in enumerate(filenames):
                cnt = raw_docs[i].count(search_word)
                if cnt > 0:
                    score = (cnt / len(raw_docs[i])) * 5000
                    res.append({"filename": fname, "total_score": round(score,4)})
            res.sort(key=lambda x:x["total_score"], reverse=True)
            result_list = res

    return render_template("index.html", search=search_word, results=result_list)


if __name__ == "__main__":
    # 关键：开启多线程，解决浏览器post卡死pending问题，debug关闭
    app.run(debug=False, threaded=True)