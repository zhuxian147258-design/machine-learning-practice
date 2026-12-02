# 导入库
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt


# =========================
# chapters. 创建数据
# =========================

data = pd.DataFrame({
    "天气": [
        "晴朗","晴朗","阴天","雨天","雨天",
        "雨天","阴天","晴朗","晴朗","雨天"
    ],

    "温度": [
        "高","高","高","中","低",
        "低","低","中","低","中"
    ],

    "湿度": [
        "高","高","高","高","正常",
        "正常","正常","高","正常","正常"
    ],

    "打球": [
        "否","否","是","是","是",
        "否","是","否","是","是"
    ]
})


print("原始数据：")
print(data)


# =========================
# 2. 标签编码
# =========================

encoder = LabelEncoder()

# 保存每个列的编码器
encoders = {}

for col in data.columns:
    encoders[col] = LabelEncoder()
    data[col] = encoders[col].fit_transform(data[col])


print("\n编码后的数据：")
print(data)



# =========================
# 3. 划分特征和标签
# =========================

X = data.drop("打球", axis=1)

y = data["打球"]



# =========================
# 4. 创建决策树
# =========================

tree = DecisionTreeClassifier(
    criterion="entropy",   # 使用信息熵
    max_depth=3,           # 限制树深度，防止过拟合
    random_state=10
)



# =========================
# 5. 训练模型
# =========================

tree.fit(X, y)



# =========================
# 6. 模型预测
# =========================

# 新数据：
# 天气=晴朗
# 温度=低
# 湿度=正常

test = pd.DataFrame([[ encoders["天气"].transform(["晴朗"])[0],encoders["温度"].transform(["低"])[0],encoders["湿度"].transform(["正常"])[0]]],columns=["天气","温度","湿度"])
result = tree.predict(test)


print("\n预测结果编码：")
print(result)



# 转换回中文

print("预测结果：")
print(encoders["打球"].inverse_transform(result))






# =========================
# 8. 设置中文字体
# =========================

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False



# =========================
# 9. 绘制决策树
# =========================

plt.figure(figsize=(15,5))
plot_tree(tree, feature_names=["天气","温度","湿度"], class_names=["不打球", "打球"],filled=True)
plt.show()