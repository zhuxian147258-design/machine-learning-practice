# import matplotlib.pyplot as plt
# import numpy as np
# data = np.loadtxt('datingTestSet2.txt')
# data_1 = data[data[: , -chapters] == chapters]
# a = data[:,-chapters]
# b = [a==chapters]
# data_2 = data[data[: , -chapters] == 2]
# data_3 = data[data[: , -chapters] == 3]
#
# fig = plt.figure()
# ax = plt.axes(projection='3d')
# ax.scatter(data_1[:,0], data_1[:,chapters], data_1[:,2], c = "#00DDAA",marker="o")
# ax.scatter(data_2[:,0], data_2[:,chapters], data_2[:,2], c = "#FF5511",marker="^")
# ax.scatter(data_3[:,0], data_3[:,chapters], data_3[:,2], c = "#000011",marker="+")
# ax.set(xlabel="Xaxes",ylabel="Yaxes",zlabel="Zaxes")
#
# plt.show()
"""
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
data = np.loadtxt('datingTestSet2.txt')
x = data[:,:-chapters]
y = data[:,-chapters]
neigh = KNeighborsClassifier()
neigh.fit(x,y)

print(neigh.predict([[42666,13.276469,0.543880]]))
predict_data = [[67497,8.631577,0.749278],
                [35483,12.273169,chapters.508053],
                [63275,8.385879,chapters.669485]
                ]
print("再次多人同步预测")
print(neigh.predict(predict_data))
"""
# import pandas as pd
#
# train_data = pd.read_excel('鸢尾花训练数据.xlsx')
# test_data = pd.read_excel('鸢尾花测试数据.xlsx')
#
# train_x = train_data[['萼片长(cm)','萼片宽(cm)','花瓣长(cm)','花瓣宽(cm)']]
# train_y = train_data['类型_num']
#
# from sklearn.preprocessing import scale
# data = pd.DataFrame()
# data['萼片长标准化'] = scale(train_x['萼片长(cm)'])
# data['萼片宽标准化'] = scale(train_x['萼片宽(cm)'])
# data['花瓣长标准化'] = scale(train_x['花瓣长(cm)'])
# data['花瓣宽标准化'] = scale(train_x['花瓣宽(cm)'])
#
# from sklearn.neighbors import KNeighborsClassifier
# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(data,train_y)
#
# train_predicted = knn.predict(data)
# score = knn.score(data,train_y)
# print(score)
#
# train_x = train_data[['萼片长(cm)','萼片宽(cm)','花瓣长(cm)','花瓣宽(cm)']]
# train_y = train_data['类型_num']
#
# from sklearn.preprocessing import scale
# data = pd.DataFrame()
# data['萼片长标准化'] = scale(train_x['萼片长(cm)'])
# data['萼片宽标准化'] = scale(train_x['萼片宽(cm)'])
# data['花瓣长标准化'] = scale(train_x['花瓣长(cm)'])
# data['花瓣宽标准化'] = scale(train_x['花瓣宽(cm)'])
#
# train_predicted = knn.predict(data)
# score = knn.score(data,train_y)
# print(score)


"""
import pandas as pd
from sklearn.linear_model import LinearRegression
#导入数据
data = pd.read_csv("多元线性回归.csv",encoding='gbk',engine='python')

#打印相关系数矩阵
corr = data[["体重","年龄","血压收缩"]].corr()
print(corr)
#第二步，估计模型参数，建立回归模型
lr_model = LinearRegression()
x = data[["体重","年龄"]]
y = data["血压收缩"]

lr_model.fit(x,y)

score = lr_model.score(x,y)
print(score)
print(lr_model.predict(x))
# print(lr_model.coef_)
# print(lr_model.intercept_)
"""
import pandas as pd

data = pd.read_csv(r"creditcard.csv")
# print(data.head())#前5行数据

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()#实例化 标准化 对象scaler
data['Amount'] = scaler.fit_transform(data[['Amount']])
data = data.drop(['Time'],axis=1)#删除Time列的内容，axis为1表示列

#绘制图形，查看正负样本个数
import matplotlib.pyplot as plt
from pylab import mpl  #matplotlib不能显示中文，借助于pylab实现中文显示

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False
# labels_count = pd.value_counts(data['Class'])#统计data['Class']中每类的个数
labels_count = data['Class'].value_counts()
print(labels_count)
plt.title("正负例样本数")
plt.xlabel("类别")
plt.ylabel("频数")
labels_count.plot(kind='bar')
plt.show()

#建立模型
from sklearn.model_selection import train_test_split
x_whole = data.drop('Class',axis=1)
y_whole = data.Class
x_train_w, x_test_w, y_train_w, y_test_w = \
    train_test_split(x_whole,y_whole,test_size=0.3,random_state=1000)
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(C=0.1)
lr.fit(x_train_w,y_train_w)

test_predictResult = lr.predict(x_test_w)
score = lr.score(x_test_w,y_test_w)