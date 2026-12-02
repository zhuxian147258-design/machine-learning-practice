import pandas as pd
from sklearn.tree import DecisionTreeRegressor
# 读取数据
data = pd.read_csv("多元回归.csv", encoding="gbk", engine="python")
# 查看数据
# print(data)
# 设置输入和输出
x = data.iloc[:, 0:2]   # 前两列：面积、年龄
y = data.iloc[:, 2]     # 第三列：房价
# 创建决策树回归模型
reg = DecisionTreeRegressor(max_depth=3)
# 训练模型
reg.fit(x, y)
# 预测
y_pr = reg.predict(x)
# 模型评分
score = reg.score(x, y)
print(y_pr)
print(score)