import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from sklearn.preprocessing import StandardScaler


# 设置全局中文字体配置
def set_chinese_font():
    plt.rcParams['font.family'] = 'sans-serif'
    # 根据不同系统选择可用字体（示例为Windows配置）
    plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统黑体
    # plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # MacOS系统
    # plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']  # Linux系统
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def load_and_process_data(file_path, sheet_name):
    """加载数据并进行预处理"""
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df = df.dropna()
    return df


def prepare_features(df, target_column):
    """准备特征和目标变量"""
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    return X, y


def split_and_scale_data(X, y, test_size=0.3, random_state=42):
    """数据划分和标准化"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_logistic_regression(X_train, y_train, max_iter=1000):
    """训练逻辑回归模型"""
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """模型评估和可视化"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 分类报告
    print("\n分类报告：")
    print(classification_report(y_test, y_pred))

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["非GDM", "GDM"],
                yticklabels=["非GDM", "GDM"])
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    plt.title("混淆矩阵")
    plt.show()

    # ROC曲线
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2,
             label=f"ROC曲线 (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("假正率")
    plt.ylabel("真正率")
    plt.title("ROC曲线")
    plt.legend(loc="lower right")
    plt.show()


def plot_feature_importance(model, feature_names):
    """绘制特征重要性"""
    coefficients = pd.DataFrame({
        "特征": feature_names,
        "系数": model.coef_[0]
    }).sort_values("系数", ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x="系数", y="特征", data=coefficients)
    plt.title("特征重要性（逻辑回归系数）")
    plt.xlabel("系数值")
    plt.ylabel("特征")
    plt.show()


def main():
    # 设置中文字体
    set_chinese_font()

    try:
        # 数据加载和预处理
        df = load_and_process_data("Gestational Diabetic Dat Set.xlsx", "GDM-Final2022")

        # 准备特征和目标变量
        X, y = prepare_features(df, "Class Label(GDM /Non GDM)")

        # 数据划分和标准化
        X_train, X_test, y_train, y_test, scaler = split_and_scale_data(X, y)

        # 模型训练
        model = train_logistic_regression(X_train, y_train)

        # 模型评估
        evaluate_model(model, X_test, y_test)

        # 特征重要性
        plot_feature_importance(model, X.columns)

    except Exception as e:
        print(f"程序运行出错: {str(e)}")


if __name__ == "__main__":
    main()