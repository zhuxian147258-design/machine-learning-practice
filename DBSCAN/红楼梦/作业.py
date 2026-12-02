import jieba
import os
import re
from collections import Counter


# 小说文件夹

folder = r"C:\Users\27096\PycharmProjects\PythonProject\机器学习\DBSCAN\1"


# 保存小说内容
text = ""


# 读取所有txt文件

for file in os.listdir(folder):

    if file.endswith(".txt"):

        print(file)

        filepath = os.path.join(folder, file)

        with open(filepath, "r", encoding="utf-8") as f:
            text += f.read()



# 读取停用词

with open("StopwordsCN.txt",
          "r",
          encoding="utf-8") as f:

    stopwords = set(
        line.strip()
        for line in f
    )


# 去除标点数字

text = re.sub(
    r"[^\u4e00-\u9fa5]",
    "",
    text
)


# 分词

words = jieba.lcut(text)


# 去停用词

result = []

for word in words:

    if (
        word not in stopwords
        and len(word) > 1
    ):
        result.append(word)



# 词频统计

counter = Counter(result)



# 输出前50

for word, count in counter.most_common(50):

    print(word, count)