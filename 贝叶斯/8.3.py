import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# =====================
# chapters.读取数据
# =====================
data = pd.read_csv("iris(1).csv")
print(data.head())
# =====================
# 2.划分特征和标签
# =====================
x = data.iloc[:, :-1]   # 前面所有列作为特征
y = data.iloc[:, -1]    # 最后一列作为标签
# =====================
# 3.数据标准化
# =====================
scaler = StandardScaler()
x = scaler.fit_transform(x)
# =====================
# 4.划分训练集和测试集
# =====================
xtrain, xtest, ytrain, ytest = train_test_split(x,y,test_size=0.2,random_state=100)
# =====================
# 5.创建朴素贝叶斯模型
# =====================
classifier = GaussianNB()
# =====================
# 6.训练模型
# =====================
classifier.fit(xtrain,ytrain)
# =====================
# 7.预测
# =====================
ypred = classifier.predict(xtest)
# =====================
# 8.模型评价
# =====================
#准确率
accuracy = accuracy_score(ytest,ypred)
print("准确率：", accuracy)
#分类报告
print("\n分类报告：")
print(classification_report(ytest,ypred))
#混淆矩阵
print("\n混淆矩阵：")
print(confusion_matrix(ytest,ypred))