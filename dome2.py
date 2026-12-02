import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

def cm_plot(y, yp):
    cm = confusion_matrix(y, yp)
    plt.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar()
    for x in range(len(cm)):
        for y in range(len(cm)):
            plt.annotate(cm[x,y], xy=(y,x), horizontalalignment='center', verticalalignment='center')
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.show()

# ========== chapters. 数据读取与预处理 ==========
# 读取数据
data = pd.read_csv("datingTestSet2.txt", sep='\s+', header=None, dtype=float)


# ========== 2. 全集划分训练集、测试集（测试集保持原始分布！） ==========
# 标准化前三列特征
scaler = StandardScaler()
data.iloc[:,0:3] = scaler.fit_transform(data.iloc[:,0:3])


# ========== 3. 训练集下采样，解决样本不均衡 ==========
# 划分特征和标签
x = data.iloc[:,0:3]
y = data.iloc[:,3]

# 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0, stratify=y
)

# SMOTE过采样
oversampler = SMOTE(random_state=0)
os_x_train, os_y_train = oversampler.fit_resample(x_train, y_train)

# 交叉验证寻找最佳C
c_param_range = [0.01,0.1,1,10,100]
scores = []


# ========== 4. 交叉验证寻找最优惩罚系数C ==========
for c in c_param_range:
    lr = LogisticRegression(C=c, solver='lbfgs', max_iter=1000)
    score = cross_val_score(lr, os_x_train, os_y_train, cv=5, scoring='accuracy')
    score_mean = score.mean()
    scores.append(score_mean)
    print(f"C={c},平均准确率:{score_mean:.4f}")

best_c = c_param_range[np.argmax(scores)]
print("最佳C:", best_c)

# 建立最终模型
lr = LogisticRegression(C=best_c, solver='lbfgs', max_iter=1000)
lr.fit(os_x_train, os_y_train)


# ========== 5. 训练最终模型 ==========
# 训练集评价
train_predicted = lr.predict(os_x_train)

print("=====训练集评估=====")
print(classification_report(os_y_train, train_predicted, digits=6))
cm_plot(os_y_train, train_predicted)

# 测试集评价
test_predicted = lr.predict(x_test)

print("=====测试集评估=====")
print(classification_report(y_test, test_predicted, digits=6))
cm_plot(y_test, test_predicted)

# 测试集准确率
print("测试集准确率:", lr.score(x_test, y_test))