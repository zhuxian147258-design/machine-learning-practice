import os
import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN

base_dir = os.path.dirname(os.path.abspath(__file__))

chapters_dir = os.path.join(base_dir, "红楼梦", "chapters")
filePaths = []
fileContents = []

for root, dirs, files in os.walk(chapters_dir):
    for name in files:
        if name.endswith(".txt"):
            filePath = os.path.join(root, name)
            filePaths.append(filePath)
            try:
                with open(filePath, 'r', encoding='utf-8') as f:
                    lines = f.read().splitlines()
                    content = "".join(lines[1:])
            except UnicodeDecodeError:
                with open(filePath, 'r', encoding='gbk') as f:
                    lines = f.read().splitlines()
                    content = "".join(lines[1:])
            fileContents.append(content)

corpos = pd.DataFrame({
    'filePath': filePaths,
    'fileContent': fileContents
})

print(f"一共读取到章节数量：{corpos.shape[0]}")

jieba.load_userdict(os.path.join(base_dir, "红楼梦", "红楼梦词库.txt"))
stopword_path = os.path.join(base_dir, "红楼梦", "StopwordsCN.txt")
stopwords = pd.read_csv(stopword_path, encoding='utf8', engine='python', index_col=False)

out_path = os.path.join(base_dir, "红楼梦", "分词后汇总.txt")
file_to_jieba = open(out_path, 'w', encoding='utf-8')

for index, row in corpos.iterrows():
    juan_ci = ''
    fileContent = row['fileContent']
    segs = jieba.cut(fileContent)
    for seg in segs:
        if seg not in stopwords.stopword.values and len(seg.strip()) > 0:
            juan_ci += seg + ' '
    file_to_jieba.write(juan_ci + '\n')

file_to_jieba.close()
print("✅分词完成，已写入分词后汇总.txt")

docs = []
with open(out_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            docs.append(line)

tfidf = TfidfVectorizer(max_features=2000)
X = tfidf.fit_transform(docs)

# DBSCAN 调参，文本余弦距离
dbscan = DBSCAN(eps=0.8, min_samples=3, metric='cosine')
labels = dbscan.fit_predict(X)

print("\n==== DBSCAN聚类结果 ====")
print(f"聚类类别数量（不含噪声）：{len(set(labels)) - (1 if -1 in labels else 0)}")
print(f"被标记为噪声(-1)的章节数：{sum(labels == -1)}")

# 输出：章节文件名 + 聚类标签
result_out = os.path.join(base_dir, "红楼梦", "聚类结果对照表.txt")
with open(result_out, "w", encoding="utf-8") as fw:
    for idx, file_name in enumerate(corpos['filePath']):
        short_name = os.path.basename(file_name)
        lab = labels[idx]
        line_text = f"{short_name}\t聚类标签:{lab}\n"
        print(line_text.strip())
        fw.write(line_text)

print(f"\n✅对照表已保存到：{result_out}")