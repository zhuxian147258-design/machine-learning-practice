import pandas as pd
import jieba
# =========================
# 1. 读取数据
# =========================
cp_content = pd.read_table(r".\差评.txt",encoding='gbk')
yzpj_content = pd.read_table(
    r".\优质评价.txt",
    encoding='gbk'
)
# =========================
# 2. jieba分词
# =========================
# 差评分词
cp_segments = []
contents = cp_content.content.values.tolist()
for content in contents:
    results = jieba.lcut(content)
    # 删除只有一个字的词
    if len(results) > 1:
        cp_segments.append(results)
cp_fc_results = pd.DataFrame({
    'content': cp_segments
})
cp_fc_results.to_excel(
    'cp_fc_results.xlsx',
    index=False
)
# 优质评价分词
yzpj_segments = []
contents = yzpj_content.content.values.tolist()
for content in contents:
    results = jieba.lcut(content)
    if len(results) > 1:
        yzpj_segments.append(results)
yzpj_fc_results = pd.DataFrame({
    'content': yzpj_segments
})
yzpj_fc_results.to_excel(
    'yzpj_fc_results.xlsx',
    index=False
)
# =========================
# 3. 删除停用词
# =========================
stopwords = pd.read_csv(
    r"C:\Users\27096\PycharmProjects\PythonProject\机器学习\DBSCAN\红楼梦\StopwordsCN.txt",
    encoding='utf8',
    engine='python',
    index_col=False
)
# 转换成一维列表
stopwords = stopwords.values.tolist()
stopwords = [i[0] for i in stopwords]
def drop_stopwords(contents, stopwords):
    segments_clean = []
    for content in contents:
        line_clean = []
        for word in content:
            if word in stopwords:
                continue
            line_clean.append(word)
        segments_clean.append(line_clean)
    return segments_clean
# 差评去停用词
contents = cp_fc_results.content.values.tolist()
cp_fc_contents_clean_s = drop_stopwords(
    contents,
    stopwords
)
# 好评去停用词
contents = yzpj_fc_results.content.values.tolist()
yzpj_fc_contents_clean_s = drop_stopwords(
    contents,
    stopwords
)
# =========================
# 4. 添加标签
# =========================
# 差评 = 1
cp_train = pd.DataFrame({
    'segments_clean': cp_fc_contents_clean_s,
    'label':1
})
# 好评 = 0
yzpj_train = pd.DataFrame({
    'segments_clean': yzpj_fc_contents_clean_s,
    'label':0
})
# 合并
pj_train = pd.concat(
    [
        cp_train,
        yzpj_train
    ],
    ignore_index=True
)
pj_train.to_excel(
    'pj_train.xlsx',
    index=False
)
# =========================
# 5. 划分训练集和测试集
# =========================
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(
    pj_train['segments_clean'].values,
    pj_train['label'].values,
    random_state=0
)
# =========================
# 6. 文本转换字符串
# =========================
train_words=[]
for line_index in range(len(x_train)):
    train_words.append(
        ' '.join(x_train[line_index])
    )
test_words=[]
for line_index in range(len(x_test)):
    test_words.append(
        ' '.join(x_test[line_index])
    )
print("训练文本:")
print(train_words[:5])
# =========================
# 7. CountVectorizer文本向量化
# =========================
from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer(
    max_features=4000,
    lowercase=False,
    ngram_range=(1,3)
)
# 建立词典
vec.fit(train_words)
# 训练集向量
x_train_vec = vec.transform(train_words)
# 测试集向量
x_test_vec = vec.transform(test_words)
print("训练集向量:")
print(x_train_vec)
# =========================
# 8. 朴素贝叶斯分类
# =========================
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
# 训练模型
model.fit(
    x_train_vec,
    y_train
)
# 测试预测
y_pred = model.predict(
    x_test_vec
)
# =========================
# 9. 模型评价
# =========================
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(
    y_test,
    y_pred
)
print("模型准确率:", accuracy)