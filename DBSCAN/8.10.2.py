from sklearn.feature_extraction.text import TfidfVectorizer#补内容: 机器学习, TF-IDF式计算 A29 xo
import pandas as pd#表格数据库，pandas是基于numpy矩阵数据的基础之上开发的。

inFile=open(r".\task2_1.txt",'r')#读取文件的函数
corpus = inFile.readlines()

vectorizer = TfidfVectorizer()#类，转为TF-IDF的向量转换对象
tfidf = vectorizer.fit_transform(corpus)#传入数据，返回包含TF-IDF的向量值
print(tfidf)
wordlist = vectorizer.get_feature_names_out()#获取特征名称，整个语料库的所有的词
print(wordlist)
df = pd.DataFrame(tfidf.T.todense(), index=wordlist)#tfidf.T.todense(复为矩阵
print(df)
for j in range(len(corpus)):
#通过索引号获取第2列的内容并转换为列表
    featurelist = df.iloc[:,j].to_list()
    resdict = {}    #排序以及看输出结果对不对
    for i in range(0, len(wordlist)): #range(0,14);i =0~13
        resdict[wordlist[i]] = featurelist[i]
    resdict = sorted(resdict.items(),key=lambda x:x[1], reverse=True)
    print(resdict)