from sklearn.feature_extraction.text import CountVectorizer     #导入词向量转换模块
texts=[                         #准备文本数据
"dog cat fish",
"dog cat cat",
"fish bird",
"bird"
]
cont = []
cv = CountVectorizer(ngram_range=(1,1))             #创建词向量模型
cv_fit=cv.fit_transform(texts)                       #训练模型并转换文本
print(cv_fit)                                           #查看生成结果
print(cv.get_feature_names_out())                       #查看词库
print(cv_fit.toarray())                                #查看完整词向量