import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn import metrics
beer = pd.read_csv(r'C:\Users\27096\PycharmProjects\PythonProject\机器学习\SVM\data.txt',sep='\s+')
X = beer[["calories","sodium","alcohol","cost"]]
X_scaled = StandardScaler().fit_transform(X)
# 参数范围
eps_list = [0.5,0.8,1.0,1.3,1.5,2.0]
min_samples_list = [2,3,4,5]
best_score=-1
best_params={}
# 参数搜索
for eps in eps_list:
    for min_samples in min_samples_list:
        db = DBSCAN(eps=eps,min_samples=min_samples)
        labels=db.fit_predict(X_scaled)
        n_clusters=len(set(labels))-(1 if -1 in labels else 0)
        if n_clusters>1:
            score=metrics.silhouette_score(X_scaled,labels)
            print(f"参数：{{'eps': {eps}, "f"'min_samples': {min_samples}}}"f" -> 轮廓系数:{score:.4f},簇数:{n_clusters}")
            if score>best_score:
                best_score=score
                best_params={"eps":eps,"min_samples":min_samples}
print(f"最佳参数组合：{best_params},"f"最高轮廓系数:{best_score:.4f}")
# 使用最佳参数
db=DBSCAN(eps=best_params['eps'],min_samples=best_params['min_samples']).fit(X_scaled)
labels=db.labels_
beer['cluster_db']=labels
print(metrics.silhouette_score(X_scaled,labels))