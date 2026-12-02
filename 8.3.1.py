import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix


def cm_plot(y, yp):
    cm = confusion_matrix(y, yp)
    plt.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar()
    for x in range(len(cm)):
        for y in range(len(cm)):
            plt.annotate(cm[x,y], xy=(y,x), horizontalalignment='center', verticalalignment='center')
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    return plt

datas = pd.read_excel("电信客户流失数据2.xlsx")
#将变量与结界划分开
data = datas.iloc[:,:-1]
target = datas.iloc[:,-1]

#划分数据集

from sklearn.model_selection import train_test_split

data_train, data_test, target_train, target_test = \
    train_test_split(data, target, test_size = 0.2,
                     random_state = 0)

from sklearn import tree
dtr = tree.DecisionTreeClassifier (criterion='gini', max_depth = 5,min_samples_leaf=5,random_state = 0)
dtr.fit(data_train, target_train)
# 川练集混淆矩阵
#训练集预测值
train_predicted = dtr.predict(data_train)
from sklearn import metrics
#绘制混淆矩队
print(metrics.classification_report(target_train, train_predicted))
#可视化混淆矩阵
cm_plot(target_train, train_predicted).show()
# 测试集混淆矩阵
#测试集预测值
test_predicted = dtr.predict(data_test)

from sklearn import metrics
print(metrics.classification_report(target_test, test_predicted))
#可视化海
# 淆矩阵
cm_plot(target_test, test_predicted).show()
dtr.score(data_test, target_test)




import matplotlib.pyplot as plt
from sklearn.tree import plot_tree#决策树的绘图
fig, ax = plt.subplots(figsize=(32, 32))
# 设置图片大小
plot_tree(dtr,filled = True, ax=ax)
plt.show()


