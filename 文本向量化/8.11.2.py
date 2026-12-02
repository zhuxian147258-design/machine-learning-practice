import pandas as pd
#读取数据
cp_content = pd.read_table(r".\差评.txt", encoding='gbk')
yzpj_content = pd.read_table(r".\优质评价.txt", encoding='gbk')

import jieba
#差评分词
cp_segments = []
contents = cp_content.content.values.tolist()
#循环进行分词
for content in contents:
    results = jieba.lcut(content)
    #删除只有一个字的词
    if len(results) > 1:
        cp_segments.append(results)
#转换成 DataFrame
cp_fc_results = pd.DataFrame({'content': cp_segments})
#保存 Excel
cp_fc_results.to_excel('cp_fc_results.xlsx', index=False)
"""优质评价同样操作"""
yzpj_segments = []
contents = yzpj_content.content.values.tolist()
for content in contents:
    results = jieba.lcut(content)
    if len(results) > 1:
        yzpj_segments.append(results)
yzpj_fc_results = pd.DataFrame({'content':yzpj_segments})
yzpj_fc_results.to_excel('yzpj_fc_results.xlsx',index=False)
"""删除停用词"""
stopwords = pd.read_csv(r"C:\Users\27096\PycharmProjects\PythonProject\机器学习\DBSCAN\红楼梦\StopwordsCN.txt",encoding='utf8',engine='python',index_col=False)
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
#差评
contents = cp_fc_results.content.values.tolist()
stopwords = stopwords.values.tolist()
cp_fc_contents_clean_s = drop_stopwords(contents, stopwords)
#好评
contents = yzpj_fc_results.content.values.tolist()
yzpj_fc_contents_clean_s = drop_stopwords(contents, stopwords)
"""添加数字标签"""
cp_train=pd.DataFrame({'segments_clean':cp_fc_contents_clean_s,'label':1})
yzpj_train=pd.DataFrame({'segments_clean':yzpj_fc_contents_clean_s, 'label':0})
pj_train = pd.concat([cp_train,yzpj_train])
pj_train.to_excel('pj_train.xlsx', index=False)

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = \
    train_test_split (pj_train['segments_clean'].values, pj_train['label'].values, random_state=0)

words = []
for line_indx in range(len(x_train)):
    words.append(' '.join(x_train[line_indx]))
print(words)
from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer(
    max_features=4000,
    lowercase=False,
    ngram_range=(1,3)
)
vec.fit(words)
x_train_vec = vec.transform(words)
print(x_train_vec)

from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer(max_features=4000, lowercase = False, ngram_range=(1, 3))
vec.fit(words)
x_train_vec = vec.transform(words)
'''导入朴素贝叶斯分类器'''
from sklearn.naive_bayes import MultinomialNB
classifier = MultinomialNB(alpha=0.1)
classifier.fit(x_train_vec, y_train)

train_pr = classifier.predict(x_train_vec)

from sklearn import metrics
print(metrics.classification_report(y_train, train_pr))

test_word = []
for line_index in range(len(x_test)):
    test_word.append(' '.join(x_test[line_index]))

test_pr = classifier.predict(vec.transform(test_word))
print(metrics.classification_report(y_test, test_pr))



import pickle
# 保存分类器
with open("model.pkl","wb") as f:
    pickle.dump(classifier,f)
# 保存词向量器
with open("vectorizer.pkl","wb") as f:
    pickle.dump(vec,f)







