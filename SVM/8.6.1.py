import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt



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
#加载数据
data = pd.read_excel(r"C:\Users\27096\PycharmProjects\PythonProject\机器学习\鸢尾花测试数据.xlsx")
# 特征
x = data.iloc[:,:-1]
# 标签
y = data.iloc[:,-1]
# 划分训练集和测试集
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=0)
#创建SVM模型
model = SVC(kernel='rbf',C=1,gamma='scale')
#训练
model.fit(x_train,y_train)
# 预测
y_pred = model.predict(x_test)
#评价
print("准确率：",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))
print(classification_report(y_test,y_pred,digits=4))