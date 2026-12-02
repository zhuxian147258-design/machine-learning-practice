"""
# chapters、读取datingTestSet2.text
import matplotlib.pyplot as plt
import numpy as np
data = np.loadtxt('datingTestSet2.txt')
data_1 = data[data[: , -chapters] == chapters]
a = data[:,-chapters]
b = [a==chapters]
data_2 = data[data[: , -chapters] == 2]
data_3 = data[data[: , -chapters] == 3]

fig = plt.figure()
ax = plt.axes(projection='3d')
ax.scatter(data_1[:,0], data_1[:,chapters], data_1[:,2], c = "#00DDAA",marker="o")
ax.scatter(data_2[:,0], data_2[:,chapters], data_2[:,2], c = "#FF5511",marker="^")
ax.scatter(data_3[:,0], data_3[:,chapters], data_3[:,2], c = "#000011",marker="+")
ax.set(xlabel="Xaxes",ylabel="Yaxes",zlabel="Zaxes")

plt.show()
"""
from sklearn.model_selection import train_test_split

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
"""
import pandas as pd
#读取数据
#numpy：数组形式来读取数据，pandas:表格形式读取数据
train_data = pd.read_excel("鸢尾花训练数据.xlsx")
test_data = pd.read_excel("鸢尾花测试数据.xlsx")


#处理数据集
#数据重排；变量与标签分离

train_x = train_data[['萼片长(cm)','萼片宽(cm)','花瓣长(cm)','花瓣宽(cm)']]
train_Y = train_data[['类型_num']]#加入中括号返回的是二维

#标准化语法：
#chapters、归一化：0~chapters:对每一列进行归一化
#2、Z-Score标准化          -5~5


from sklearn.preprocessing import scale#对输入的数据进行诚去均值并除以标准差的操作
data = pd.DataFrame()        #  空的表格数据对象
data['萼片长标准化'] = scale(train_x['萼片长(cm)'])
data['萼片宽标准化'] = scale(train_x['萼片宽(cm)'])
data['花瓣长标准化'] = scale(train_x['花瓣长(cm)'])
data['花瓣宽标准化'] = scale(train_x['花瓣宽(cm)'])
#使用sklearn中的KNN模块
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=2)
knn.fit(data, train_Y)

train_predicted = knn.predict(data)
score = knn.score(data, train_Y)

test_x = test_data[['萼片长(cm)','萼片宽(cm)','花瓣长(cm)','花瓣宽(cm)']]
test_Y = test_data[['类型_num']]


from sklearn.preprocessing import scale
data_test = pd.DataFrame()
data_test['萼片长标准化'] = scale(test_x['萼片长(cm)'])
data_test['萼片宽标准化'] = scale(test_x['萼片宽(cm)'])
data_test['花瓣长标准化'] = scale(test_x['花瓣长(cm)'])
data_test['花瓣宽标准化'] = scale(test_x['花瓣宽(cm)'])

test_predicted = knn.predict(test_x)
score= knn.score(test_x, test_Y)
print(score)"""
#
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
# knn = KNeighborsClassifier(n_neighbors=2)
# knn.fit(data,train_y)
#
# train_predicted = knn.predict(data)
# score = knn.score(data,train_y)
# print(score)
#
# test_x = test_data[['萼片长(cm)','萼片宽(cm)','花瓣长(cm)','花瓣宽(cm)']]
# test_y = test_data['类型_num']
#
# from sklearn.preprocessing import scale
# data_test = pd.DataFrame()
# data_test['萼片长标准化'] = scale(test_x['萼片长(cm)'])
# data_test['萼片宽标准化'] = scale(test_x['萼片宽(cm)'])
# data_test['花瓣长标准化'] = scale(test_x['花瓣长(cm)'])
# data_test['花瓣宽标准化'] = scale(test_x['花瓣宽(cm)'])
#
# test_predicted = knn.predict(data_test)
# score = knn.score(data_test,test_y)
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
print(lr_model.predict(x))
# print(lr_model.coef_)
# print(lr_model.intercept_)
"""
"""
import pandas as pd

data = pd.read_csv(r"creditcard.csv")
# print(data.head())#前5行数据

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()#实例化 标准化 对象scaler
data['Amount'] = scaler.fit_transform(data[['Amount']])
data = data.drop(['Time'],axis=chapters)#删除Time列的内容，axis为1表示列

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
x_whole = data.drop('Class',axis=chapters)
y_whole = data.Class
x_train_w, x_test_w, y_train_w, y_test_w = \
    train_test_split(x_whole,y_whole,test_size=0.3,random_state=1000)
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(C=0.chapters)
lr.fit(x_train_w,y_train_w)

test_predictResult = lr.predict(x_test_w)
score = lr.score(x_test_w,y_test_w)
"""
# import pandas as pd
# import matplotlib.pyplot as plt
# from pylab import mpl
# import numpy as np
#
# #绘制可视化混淆矩阵
# def cm_plot(y,yp):
#     from sklearn.metrics import confusion_matrix
#     import matplotlib.pyplot as plt
#
#     cm = confusion_matrix(y,yp)
#     plt.matshow(cm,cmap=plt.cm.Blues)
#     plt.colorbar()
#     for x in range(len(cm)):
#         for y in range(len(cm)):
#             plt.annotate(cm[x,y],xy=(y,x),horizontalalignment='center',
#                          verticalalignment='center')
#             plt.ylabel('True label')
#             plt.xlabel('Predicted label')
#     return plt
#
# #数据预处理
# data = pd.read_csv(r"creditcard.csv")
#
# #数据标准化：Z标准化
# from sklearn.preprocessing import StandardScaler
#
# scaler = StandardScaler()
# a = data[['Amount']]
# data['Amount'] = scaler.fit_transform(data[['Amount']])
#
# data = data.drop(['Time'],axis=chapters)
#
# #训练集使用下采集样数据，测试集使用原始数据进行预测
# from sklearn.model_selection import train_test_split#对数据集进行切分，训练数据集+测试数据集
#
# # 对下采样数据划分
# x = data.drop('Class',axis=chapters)
# y = data.Class
# x_train, x_test, y_train, y_test =train_test_split(x,y,test_size = 0.3,random_state=0)
#
# #执行交叉验证操作
# from sklearn.linear_model import LogisticRegression
# from sklearn.model_selection import cross_val_score
#
# scores = []
# c_param_range = [0.01,0.chapters,chapters,10,100]
# for i in c_param_range:
#     lr = LogisticRegression(C=i, l1_ratio=0, solver='lbfgs',max_iter=1000)
#     score = cross_val_score(lr,x_train,y_train,cv=8,scoring='recall')
#     scores_mean = sum(score)/len(score)
#     scores.append(scores_mean)
#     print(scores_mean)
# best_c = c_param_range[np.argmax(scores)]
# print(".....最优惩罚因子为:{}.......".format(best_c))
#
# lr = LogisticRegression(C=best_c,l1_ratio=0,max_iter=1000)
# lr.fit(x_train,y_train)
#
# from sklearn import metrics
# train_predict = lr.predict(x_train)
# print(metrics.classification_report(y_train,train_predict))
# cm_plot(y_train,train_predict).show()
#
# test_predict = lr.predict(x_test)
# print(metrics.classification_report(y_test,test_predict))
# cm_plot(y_test,test_predict).show()

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report


# 绘制可视化混淆矩阵
def cm_plot(y, yp):
    cm = confusion_matrix(y, yp)
    plt.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar()
    for x in range(len(cm)):
        for y in range(len(cm)):
            plt.annotate(cm[x, y], xy=(y, x), horizontalalignment='center',
                         verticalalignment='center')

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return plt


# ========== chapters. 数据读取与预处理 ==========
data = pd.read_csv("creditcard.csv")

# Z标准化Amount字段
scaler = StandardScaler()
data['Amount'] = scaler.fit_transform(data[['Amount']])
# 删除无用Time列
data = data.drop(['Time'], axis=1)

# ========== 2. 全集划分训练集、测试集（测试集保持原始分布！） ==========
X_whole = data.drop('Class', axis=1)
y_whole = data['Class']
# 先切分，test集全程不参与采样
x_train_w, x_test_w, y_train_w, y_test_w = train_test_split(
    X_whole, y_whole, test_size=0.2, random_state=0
)

# 修复：copy避免SettingWithCopyWarning
data_train = x_train_w.copy()
data_train['Class'] = y_train_w

# ========== 3. 训练集下采样，解决样本不均衡 ==========
# 划分正负样本
positive_eg = data_train[data_train['Class'] == 0]  # 正常交易
negative_eg = data_train[data_train['Class'] == 1]  # 欺诈交易

# 下采样：多数类随机采样至少数类数量
# 假设0类样本更多，抽取和1类一样多
positive_eg = positive_eg.sample(n=len(negative_eg), random_state=0)
# 合并均衡后的训练集
data_c = pd.concat([positive_eg, negative_eg])

# 拆分均衡后的训练特征与标签
x_train = data_c.drop('Class', axis=1)
y_train = data_c['Class']

# ========== 4. 交叉验证寻找最优惩罚系数C ==========
c_param_range = [0.01, 0.1, 1, 10, 100]
scores = []
for c in c_param_range:
    lr = LogisticRegression(C=c, l1_ratio=0, solver='lbfgs', max_iter=1000)
    # 使用召回率recall作为评价指标（欺诈场景重点抓漏检）
    score = cross_val_score(lr, x_train, y_train, cv=5, scoring='recall')
    score_mean = score.mean()
    scores.append(score_mean)
    print(f"C={c}, 交叉验证平均召回率：{score_mean:.4f}")

best_c = c_param_range[np.argmax(scores)]
print(f"最优惩罚因子为: {best_c}")

from imblearn.over_sampling import SMOTE
oversampler = SMOTE(random_state=0)
os_x_train, os_y_train = oversampler.fit_resample(x_train_w, y_train_w)



# ========== 5. 训练最终模型 ==========
lr = LogisticRegression(C=best_c, l1_ratio=0, max_iter=1000)
lr.fit(os_x_train, os_y_train)

# 训练集评估
train_predicted = lr.predict(os_x_train)
print("=====训练集评估报告=====")
print(classification_report(os_y_train, train_predicted, digits=6))
cm_plot(os_y_train, train_predicted).show()

# 测试集评估（使用原始未均衡的测试集！真实场景分布）
test_predicted = lr.predict(x_test_w)
print("=====测试集评估报告=====")
print(classification_report(y_test_w, test_predicted, digits=6))
cm_plot(y_test_w, test_predicted).show()

