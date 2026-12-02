import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE


# =========================
# 混淆矩阵可视化
# =========================
def cm_plot(y, yp):
    cm = confusion_matrix(y, yp)

    plt.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar()

    for x in range(len(cm)):
        for y in range(len(cm)):
            plt.annotate(
                cm[x, y],
                xy=(y, x),
                horizontalalignment='center',
                verticalalignment='center'
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")

    return plt


# =========================
# 读取数据
# =========================
df = pd.read_csv("creditcard.csv")


# =========================
# 特征和标签
# =========================
x = df.iloc[:, :-1]
y = df.iloc[:, -1]


# =========================
# 数据标准化
# =========================
scaler = StandardScaler()
x = scaler.fit_transform(x)


# =========================
# 划分训练集和测试集
# =========================
xtrain, xtest, ytrain, ytest = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=0,
    stratify=y
)


# =========================
# SMOTE过采样
# 只处理训练集
# =========================
smote = SMOTE(random_state=0)

os_x_train, os_y_train = smote.fit_resample(
    xtrain,
    ytrain
)


print("SMOTE前:")
print(ytrain.value_counts())

print("\nSMOTE后:")
print(pd.Series(os_y_train).value_counts())


# =========================
# LogisticRegression
# 交叉验证寻找最佳C
# =========================

c_param_range = [
    0.01,
    0.1,
    1,
    10,
    100
]

scores = []


for c in c_param_range:

    lr = LogisticRegression(
        C=c,
        solver="lbfgs",
        max_iter=1000
    )

    score = cross_val_score(
        lr,
        os_x_train,
        os_y_train,
        cv=5,
        scoring="accuracy"
    )

    score_mean = score.mean()

    scores.append(score_mean)

    print(
        f"C={c},平均准确率:{score_mean:.4f}"
    )


best_c = c_param_range[np.argmax(scores)]

print("\n最佳C:", best_c)



# =========================
# 最终逻辑回归模型
# =========================

lr = LogisticRegression(
    C=best_c,
    solver="lbfgs",
    max_iter=1000
)

lr.fit(
    os_x_train,
    os_y_train
)



# =========================
# 随机森林
# =========================

rf = RandomForestClassifier(
    n_estimators=100,
    max_features=0.8,
    class_weight="balanced",
    random_state=0
)


# 使用SMOTE后的训练集
rf.fit(
    os_x_train,
    os_y_train
)



# =========================
# 训练集结果
# =========================

train_predicted = rf.predict(xtrain)


print("\n随机森林训练集结果:")
print(
    classification_report(
        ytrain,
        train_predicted,
        digits=4
    )
)


cm_plot(
    ytrain,
    train_predicted
).show()



# =========================
# 测试集结果
# =========================

test_predicted = rf.predict(xtest)


print("\n随机森林测试集结果:")

print(
    classification_report(
        ytest,
        test_predicted,
        digits=4
    )
)


cm_plot(
    ytest,
    test_predicted
).show()



# =========================
# 特征重要性
# =========================

importances = rf.feature_importances_


importance_df = pd.DataFrame(
    {
        "feature": df.columns[:-1],
        "importance": importances
    }
)


importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)


top10 = importance_df.head(10)


print("\n重要性最高的10个特征:")
print(top10)



# =========================
# 绘制特征重要性
# =========================

plt.figure(figsize=(8,5))


plt.barh(
    top10["feature"],
    top10["importance"]
)


plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")


plt.gca().invert_yaxis()


plt.show()