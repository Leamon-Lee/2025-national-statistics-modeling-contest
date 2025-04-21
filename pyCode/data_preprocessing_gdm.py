from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, GradientBoostingClassifier

def load_dataset(filepath):
    """
    导入原始妊娠糖尿病数据集
    参数:
        filepath: str - 数据集的路径（CSV格式）
    返回:
        df: pd.DataFrame - 读取后的数据框
    """
    df = pd.read_csv(filepath)
    return df

def clean_dataset(df):
    """
    删除冗余或完全缺失的变量（如 Sys BP）
    参数:
        df: pd.DataFrame - 原始数据框
    返回:
        pd.DataFrame - 清洗后的数据框
    """
    # 删除缺失率极高的列 Sys BP
    if 'Sys BP' in df.columns:
        df = df.drop(columns=['Sys BP'])
    return df

def knn_impute_missing_values(df, n_neighbors=5):
    """
    使用KNN方法填补缺失值（适用于BMI、HDL、OGTT）
    参数:
        df: pd.DataFrame - 清洗后数据框
        n_neighbors: int - 最近邻个数
    返回:
        pd.DataFrame - 缺失值填补后的数据框
    """
    impute_cols = ['BMI', 'HDL', 'OGTT']
    imputer = KNNImputer(n_neighbors=n_neighbors)

    # 标准化相关特征以进行KNN插补
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[impute_cols] = scaler.fit_transform(df_scaled[impute_cols])

    # 插补
    df_scaled[impute_cols] = imputer.fit_transform(df_scaled[impute_cols])

    # 将插补结果反标准化为原始尺度（可选）
    df[impute_cols] = scaler.inverse_transform(df_scaled[impute_cols])

    return df

def cluster_stratified_split(df, features_for_clustering, target_col, k=6, test_size=0.2, dev_size=0.25,
                             random_state=42):
    """
    使用KMeans聚类 + 簇内分层抽样进行训练/验证/测试集划分
    """
    df = df.copy()
    df['_index'] = df.index  # 用于合并后还原原数据

    # 标准化选定聚类特征
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(df[features_for_clustering])

    # 执行聚类
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X_cluster)
    df['cluster'] = cluster_labels

    # 准备分割后结果
    train_indices, dev_indices, test_indices = [], [], []

    for cluster_id in range(k):
        cluster_df = df[df['cluster'] == cluster_id]
        X = cluster_df['_index']
        y = cluster_df[target_col]

        # 第一步：划分测试集
        X_temp, X_test = train_test_split(
            X, test_size=test_size, stratify=y, random_state=random_state
        )
        y_temp = y.loc[X_temp]

        # 第二步：划分开发集
        dev_ratio = dev_size / (1 - test_size)
        X_train, X_dev = train_test_split(
            X_temp, test_size=dev_ratio, stratify=y_temp, random_state=random_state
        )

        # 累积索引
        train_indices.extend(X_train)
        dev_indices.extend(X_dev)
        test_indices.extend(X_test)

    # 构造子集
    df = df.drop(columns=['_index', 'cluster'])  # 清理辅助列
    df_train = df.loc[train_indices]
    df_dev = df.loc[dev_indices]
    df_test = df.loc[test_indices]

    # 保存结果
    df_train.to_csv('train.csv', index=False)
    df_dev.to_csv('dev.csv', index=False)
    df_test.to_csv('test.csv', index=False)
    print("训练集、开发集、测试集划分完毕，已保存为 train.csv, dev.csv, test.csv")

    return df_train, df_dev, df_test

def train_predict_gdm_model(train_path='train.csv', dev_path='dev.csv', target_col='Class Label(GDM /Non GDM)'):
    """
    构建并训练多元逻辑回归模型，用于妊娠糖尿病预测，并融合集成模型提升性能
    参数:
        train_path: str - 训练集CSV路径
        dev_path: str - 开发集CSV路径
        target_col: str - 目标变量列名（默认为GDM标签）
    """
    # 加载训练和验证集数据
    df_train = pd.read_csv(train_path)
    df_dev = pd.read_csv(dev_path)

    # 提取特征和标签
    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]
    X_dev = df_dev.drop(columns=[target_col])
    y_dev = df_dev[target_col]

    # 变量标准化处理
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_dev_scaled = scaler.transform(X_dev)

    # 训练带有L1正则化的逻辑回归模型（Lasso）
    base_lr = LogisticRegressionCV(cv=5, penalty='l1', solver='saga', max_iter=1000, scoring='roc_auc', random_state=42)

    # 构建集成模型（逻辑回归 + GBDT + 随机森林）
    stacking_model = StackingClassifier(
        estimators=[
            ('lr', base_lr),
            ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('gbdt', GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=42))
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5
    )

    # 拟合模型
    stacking_model.fit(X_train_scaled, y_train)

    # 验证集预测
    y_pred = stacking_model.predict(X_dev_scaled)
    y_prob = stacking_model.predict_proba(X_dev_scaled)[:, 1]

    # 输出评估结果
    print("【验证集分类报告】")
    print(classification_report(y_dev, y_pred))
    print("【混淆矩阵】")
    print(confusion_matrix(y_dev, y_pred))
    print(f"【AUC 分数】: {roc_auc_score(y_dev, y_prob):.4f}")

    return stacking_model, scaler

def main():
    filepath = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'  # 替换为实际文件路径
    df = load_dataset(filepath)
    df_clean = clean_dataset(df)
    df_imputed = knn_impute_missing_values(df_clean)
    
    # 保存预处理结果（可选）
    df_imputed.to_csv('preprocessed_data.csv', index=False)
    print("数据预处理完成，已保存为 preprocessed_data.csv")

    features_for_clustering = ['BMI', 'HDL', 'OGTT', 'Hemoglobin']
    target_col = 'Class Label(GDM /Non GDM)'
    cluster_stratified_split(df_imputed, features_for_clustering, target_col)

if __name__ == '__main__':
    main()
