import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
# 加载数据
data = pd.read_csv("iris.csv")
# 特征
x = data.iloc[:,:-1]
# 标签
y = data.iloc[:,-1]
# 划分训练集和测试集
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=0)
# 创建SVM模型
model = SVC(kernel='rbf',C=1,gamma='scale')
# 训练
model.fit(x_train,y_train)
# 预测
y_pred = model.predict(x_test)
# 评价
print("准确率：",accuracy_score(y_test,y_pred))
print(classification_report( y_test,y_pred))