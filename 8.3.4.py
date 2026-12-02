import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
# ===============================
# 绘制混淆矩阵函数
# ===============================
def cm_plot(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar()
    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.annotate(cm[i, j],xy=(j, i),horizontalalignment='center',verticalalignment='center')
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    return plt
# ===============================
# chapters.读取数据
# ===============================
df = pd.read_csv("spambase.csv")
# 特征
X = df.iloc[:, :-1]
# 标签
y = df.iloc[:, -1]
# ===============================
# 2.划分训练集和测试集
# ===============================
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=100)
# ===============================
# 3.SMOTE处理样本不平衡
# ===============================
smote = SMOTE(random_state=0)
X_train_smote, y_train_smote = smote.fit_resample(X_train,y_train)
# ===============================
# 4.建立随机森林模型
# ===============================
rf = RandomForestClassifier(n_estimators=100,max_features=0.8,random_state=0)
# 训练
rf.fit(X_train_smote,y_train_smote)
# ===============================
# 5.训练集预测
# ===============================
train_pred = rf.predict(X_train)
print("训练集结果：")
print(classification_report(y_train,train_pred,digits=4))
# 混淆矩阵
cm_plot(y_train,train_pred).show()
# ===============================
# 6.测试集预测
# ===============================
test_pred = rf.predict(X_test)
print("测试集结果：")
print(classification_report(y_test,test_pred,digits=4))
# 测试集混淆矩阵
cm_plot(y_test,test_pred).show()
# ===============================
# 7.特征重要性分析
# ===============================
# 获取特征重要性
importances = rf.feature_importances_
importance_df = pd.DataFrame({"feature": X.columns,"importance": importances})
# 排名前10
importance_df = importance_df.sort_values(by="importance",ascending=False).head(10)
# 绘制柱状图
plt.figure(figsize=(8,5))
plt.barh(importance_df["feature"],importance_df["importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Feature Importance")
plt.gca().invert_yaxis()
plt.show()