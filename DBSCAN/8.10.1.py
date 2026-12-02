import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn import metrics
beer = pd.read_csv(r'C:\Users\27096\PycharmProjects\PythonProject\机器学习\SVM\data.txt',sep='\s+',encoding='utf-8',engine='python')
X = beer[["calories","sodium","alcohol","cost"]]
X = StandardScaler().fit_transform(X)#标准化
db = DBSCAN(eps=2,min_samples=2).fit(X)
labels = db.labels_
#添加结果至原数据框
beer['cluster_db'] = labels
beer.sort_values('cluster_db')
print(beer.sort_values('cluster_db'))




