# 导入必要的库
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve, auc
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号


def load_dataset(filepath):
    df = pd.read_csv(filepath)
    return df

def clean_dataset(df):
    if 'Sys BP' in df.columns:
        df = df.drop(columns=['Sys BP'])
    return df

def knn_impute_missing_values(df, n_neighbors=5):
    impute_cols = ['BMI', 'HDL', 'OGTT']
    imputer = KNNImputer(n_neighbors=n_neighbors)
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[impute_cols] = scaler.fit_transform(df_scaled[impute_cols])
    df_scaled[impute_cols] = imputer.fit_transform(df_scaled[impute_cols])
    df[impute_cols] = scaler.inverse_transform(df_scaled[impute_cols])
    return df

def cluster_stratified_split(df, features_for_clustering, target_col, k=6, test_size=0.2, dev_size=0.25, random_state=42):
    df = df.copy()
    df['_index'] = df.index
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(df[features_for_clustering])
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X_cluster)
    df['cluster'] = cluster_labels
    train_indices, dev_indices, test_indices = [], [], []

    for cluster_id in range(k):
        cluster_df = df[df['cluster'] == cluster_id]
        X = cluster_df['_index']
        y = cluster_df[target_col]
        X_temp, X_test = train_test_split(X, test_size=test_size, stratify=y, random_state=random_state)
        y_temp = y.loc[X_temp]
        dev_ratio = dev_size / (1 - test_size)
        X_train, X_dev = train_test_split(X_temp, test_size=dev_ratio, stratify=y_temp, random_state=random_state)
        train_indices.extend(X_train)
        dev_indices.extend(X_dev)
        test_indices.extend(X_test)

    df = df.drop(columns=['_index', 'cluster'])
    df_train, df_dev, df_test = df.loc[train_indices], df.loc[dev_indices], df.loc[test_indices]
    df_train.to_csv('train.csv', index=False)
    df_dev.to_csv('dev.csv', index=False)
    df_test.to_csv('test.csv', index=False)
    print("训练集、开发集、测试集划分完毕，已保存为 train.csv, dev.csv, test.csv")
    return df_train, df_dev, df_test

def train_predict_gdm_model(train_path='train.csv', dev_path='dev.csv', target_col='Class Label(GDM /Non GDM)',
                            model_out='gdm_stacking_model.pkl', scaler_out='scaler.pkl'):
    df_train = pd.read_csv(train_path)
    df_dev = pd.read_csv(dev_path)

    for df in [df_train, df_dev]:
        if 'BMI' in df.columns and 'HDL' in df.columns:
            df['BMI_HDL'] = df['BMI'] * df['HDL']

    results = {}
    for group_name, group_df_train in df_train.groupby('Family History'):
        group_df_dev = df_dev[df_dev['Family History'] == group_name]
        if group_df_dev.empty:
            continue

        X_train = group_df_train.drop(columns=[target_col])
        y_train = group_df_train[target_col]
        X_dev = group_df_dev.drop(columns=[target_col])
        y_dev = group_df_dev[target_col]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_dev_scaled = scaler.transform(X_dev)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
        X_dev_scaled = pd.DataFrame(X_dev_scaled, columns=X_dev.columns)

        base_lr = LogisticRegressionCV(cv=5, penalty='l1', solver='saga', max_iter=5000, scoring='roc_auc', random_state=42)
        stacking_model = StackingClassifier(
            estimators=[
                ('lr', base_lr),
                ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
                ('gbdt', GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=42))
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5
        )

        stacking_model.fit(X_train_scaled, y_train)
        y_pred = stacking_model.predict(X_dev_scaled)
        y_prob = stacking_model.predict_proba(X_dev_scaled)[:, 1]

        print(f"\n【家族史 = {group_name}】子集模型评估")
        print(classification_report(y_dev, y_pred))
        print(confusion_matrix(y_dev, y_pred))
        print(f"AUC: {roc_auc_score(y_dev, y_prob):.4f}")

        results[group_name] = {
            'model': stacking_model,
            'scaler': scaler,
            'coef': getattr(base_lr, 'coef_', None),
            'features': X_train.columns.tolist()
        }

        joblib.dump(stacking_model, f"{model_out}_fh{group_name}.pkl")
        joblib.dump(scaler, f"{scaler_out}_fh{group_name}.pkl")

    return results

def plot_confusion_matrix(y_true, y_pred, title_prefix, group):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['预测非GDM', '预测GDM'],
                yticklabels=['实际非GDM', '实际GDM'])
    plt.title(f'{title_prefix} 混淆矩阵（家族史={group}）')
    plt.ylabel('实际值')
    plt.xlabel('预测值')
    filename = f'{title_prefix}_混淆矩阵_家族史{group}.svg'
    plt.savefig(filename, format='svg')
    plt.show()

def plot_roc_curve(y_true, y_prob, title_prefix, group):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.title(f'{title_prefix} ROC曲线（家族史={group}）')
    plt.xlabel('假阳性率 (FPR)')
    plt.ylabel('真正率 (TPR)')
    plt.legend(loc='lower right')
    plt.grid(True)
    filename = f'{title_prefix}_ROC曲线_家族史{group}.svg'
    plt.savefig(filename, format='svg')
    plt.show()

def plot_feature_importance(model, feature_names, title_prefix, group):
    coefficients = model.named_estimators_['lr'].coef_[0]
    plt.figure(figsize=(10, 6))
    plt.barh(feature_names, coefficients, color='orange')
    plt.title(f'{title_prefix} 系数条形图（家族史={group}）')
    plt.xlabel('回归系数')
    plt.ylabel('特征名称')
    plt.grid(True)
    filename = f'{title_prefix}_系数条形图_家族史{group}.svg'
    plt.savefig(filename, format='svg')
    plt.show()

def report(model, X, y, feature_names, group, title_prefix):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    print(f"\n【{title_prefix} 分类报告 - 家族史={group}】")
    print(classification_report(y, y_pred))

    plot_confusion_matrix(y, y_pred, title_prefix, group)
    plot_roc_curve(y, y_prob, title_prefix, group)
    plot_feature_importance(model, feature_names, title_prefix, group)

def main():
    filepath = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'
    df = load_dataset(filepath)
    df_clean = clean_dataset(df)
    df_imputed = knn_impute_missing_values(df_clean)
    df_imputed.to_csv('preprocessed_data.csv', index=False)
    print("✅ 数据预处理完成，已保存为 preprocessed_data.csv")

    features_for_clustering = ['BMI', 'HDL', 'OGTT', 'Hemoglobin']
    target_col = 'Class Label(GDM /Non GDM)'
    df_train, df_dev, df_test = cluster_stratified_split(df_imputed, features_for_clustering, target_col)

    results = train_predict_gdm_model()
    if 'BMI' in df_dev.columns and 'HDL' in df_dev.columns:
        df_dev['BMI_HDL'] = df_dev['BMI'] * df_dev['HDL']
    if 'BMI' in df_test.columns and 'HDL' in df_test.columns:
        df_test['BMI_HDL'] = df_test['BMI'] * df_test['HDL']

    for group_name, res in results.items():
        model = res['model']
        scaler = res['scaler']
        feature_names = res['features']

        group_df_dev = df_dev[df_dev['Family History'] == group_name]
        if not group_df_dev.empty:
            X_dev = group_df_dev[feature_names]
            y_dev = group_df_dev[target_col]
            X_dev_scaled = scaler.transform(X_dev)
            X_dev_scaled = pd.DataFrame(X_dev_scaled, columns=feature_names)
            report(model, X_dev_scaled, y_dev, feature_names, group_name, "验证集")

        group_df_test = df_test[df_test['Family History'] == group_name]
        if not group_df_test.empty:
            X_test = group_df_test[feature_names]
            y_test = group_df_test[target_col]
            X_test_scaled = scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)
            report(model, X_test_scaled, y_test, feature_names, group_name, "测试集")

if __name__ == '__main__':
    main()