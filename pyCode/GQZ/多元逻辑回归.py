import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from sklearn.preprocessing import StandardScaler

# 加载数据（假设数据已保存为 CSV 文件）
df = pd.read_excel("Gestational Diabetic Dat Set.xlsx", sheet_name="GDM-Final2022")

# 处理缺失值：删除包含空值的行（或填充）
df = df.dropna()

# 定义目标变量和特征变量
X = df.drop("Class Label(GDM /Non GDM)", axis=1)
y = df["Class Label(GDM /Non GDM)"]

# 标准化连续变量（如年龄、BMI 等）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 初始化并训练模型
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 预测概率和类别
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # 预测为 GDM 的概率

# 输出分类报告
print("分类报告：\n", classification_report(y_test, y_pred))

# 计算 ROC 曲线
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.show()

plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# 提取特征系数
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

# 绘制条形图
plt.figure(figsize=(10, 6))
sns.barplot(x='Coefficient', y='Feature', data=coefficients)
plt.title('Feature Importance (Logistic Regression Coefficients)')
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.show()