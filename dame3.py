import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import math


# 创建数据
data = pd.DataFrame({
    "天气":["晴","晴","阴","雨","雨","雨",
            "阴","晴","晴","雨","晴","阴","阴","雨"],

    "温度":["热","热","热","温","凉","凉",
            "凉","温","凉","温","温","温","热","温"],

    "湿度":["高","高","高","高","正常","正常",
            "正常","高","正常","正常","正常","高","正常","高"],

    "有风":["否","是","否","否","否","是",
            "是","否","否","否","是","是","否","是"],

    "是否打球":["否","否","是","是","是","否",
              "是","否","是","是","是","是","是","否"]
})


# 保存中文名称
feature_names = data.columns[:-1].tolist()
class_names = ["否","是"]


# 标签编码
encoder = LabelEncoder()

for col in data.columns:
    data[col] = encoder.fit_transform(data[col])


# 特征和标签
X = data.drop("是否打球",axis=1)

y = data["是否打球"]


# 建立决策树
model = DecisionTreeClassifier(
    criterion="entropy",
    random_state=0
)

model.fit(X,y)


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 绘制树
plt.figure(figsize=(12,10))


plot_tree(
    model,
    feature_names=feature_names,
    class_names=class_names,
    filled=True
)


plt.show()