import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer


# 加载数据集（增加缺失值检查）
def load_dataset(filepath):
    df = pd.read_csv(filepath)
    print("原始数据缺失情况：")
    print(df.isnull().sum())
    return df


# 改进后的数据预处理
def preprocess_data(original_df, target_col):
    """处理所有数值特征的缺失值"""
    df = original_df.copy()

    # 1. 检查目标列完整性
    if df[target_col].isnull().any():
        raise ValueError("目标列包含缺失值，请先处理")

    # 2. 分离数值特征
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    numeric_cols.remove(target_col)  # 移除目标列

    # 3. 构建预处理管道
    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),  # 默认k值
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols)
        ])

    # 4. 应用预处理
    processed_data = preprocessor.fit_transform(df)

    # 重构DataFrame
    df_processed = pd.DataFrame(
        processed_data,
        columns=numeric_cols,
        index=df.index
    )
    df_processed[target_col] = df[target_col]

    print("\n预处理后缺失情况：")
    print(df_processed.isnull().sum().sum(), "个缺失值")
    return df_processed


# 评估函数（增加数据校验）
def evaluate_knn_imputation_k(df, target_col, k_values, cv=5):
    auc_scores = []

    for k in k_values:
        # 动态修改预处理参数
        processor = ColumnTransformer(
            transformers=[
                ('num', Pipeline([
                    ('imputer', KNNImputer(n_neighbors=k)),
                    ('scaler', StandardScaler())
                ]), df.drop(columns=[target_col]).columns)
            ])

        # 构建完整管道
        pipeline = Pipeline([
            ('preprocessor', processor),
            ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced'))
        ])

        # 交叉验证
        X = df.drop(columns=[target_col])
        y = df[target_col]

        try:
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc')
            auc_scores.append(np.mean(scores))
        except ValueError as e:
            raise RuntimeError(f"k={k}时出现缺失值，请检查预处理流程") from e

    return auc_scores


def plot_auc_vs_k(auc_scores, k_values):
    plt.figure(figsize=(12, 6))
    plt.plot(k_values, auc_scores, marker='o', linestyle='-', color='#2ca25f')
    plt.title('Cross-Validated AUC vs. KNN Neighbors (k)', fontsize=14, pad=20)
    plt.xlabel('Number of Neighbors (k)', fontsize=12)
    plt.ylabel('Mean AUC Score (5-fold CV)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)

    # 标注最佳k值
    best_k = k_values[np.argmax(auc_scores)]
    best_auc = np.max(auc_scores)
    plt.annotate(f'Best k={best_k}\nAUC={best_auc:.3f}',
                 xy=(best_k, best_auc),
                 xytext=(best_k + 3, best_auc - 0.05),
                 arrowprops=dict(facecolor='red', shrink=0.05))

    plt.tight_layout()
    plt.show()


# 可视化函数保持不变
# [原plot_auc_vs_k函数]

# 主流程升级
def main():
    filepath = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'
    target_col = 'Class Label(GDM /Non GDM)'

    # 数据加载与预处理
    raw_df = load_dataset(filepath)
    processed_df = preprocess_data(raw_df, target_col)

    # 设置评估参数
    k_values = range(1, 21)

    # 执行评估
    auc_scores = evaluate_knn_imputation_k(processed_df, target_col, k_values)

    # 结果可视化
    plot_auc_vs_k(auc_scores, k_values)


if __name__ == '__main__':
    main()