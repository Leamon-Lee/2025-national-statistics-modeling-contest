import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer  # 替换 fancyimpute
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# 读取数据
df = pd.read_csv(r"D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabetes.csv")

# 查看缺失情况
print("原始缺失值统计：\n", df.isnull().sum())

# ========== 预处理分类变量 ==========
# 编码 Heredity（假设是分类变量）
le = LabelEncoder()
df['Heredity'] = le.fit_transform(df['Heredity'].astype(str))  # 处理 NaN 需先转为字符串

# ========== 特殊处理 BMI ==========
def calculate_bmi(row):
    if pd.isnull(row['BMI']) and pd.notnull(row['Weight']) and pd.notnull(row['Height']):
        h = row['Height'] / 100  # cm → m
        return row['Weight'] / (h * h)
    return row['BMI']

df['BMI'] = df.apply(calculate_bmi, axis=1)

# ========== 统一填补数值变量 ==========
numeric_features = ['Age', 'Pregnancy No', 'Weight', 'Height', 'BMI']
categorical_features = ['Heredity']

# 使用 MICE 填补所有数值变量（一步到位）
mice_imputer = IterativeImputer(max_iter=10, random_state=42)
df[numeric_features] = mice_imputer.fit_transform(df[numeric_features])

# ========== 分类变量填补 ==========
# 众数填补（已编码为数值）
if df['Heredity'].isnull().sum() > 0:
    mode = df['Heredity'].mode()[0]
    df['Heredity'].fillna(mode, inplace=True)

# ========== 目标变量处理 ==========
df.dropna(subset=['Prediction'], inplace=True)

# ========== 验证结果 ==========
print("填补后缺失值统计：\n", df.isnull().sum())
df.to_csv("cleaned_dataset.csv", index=False)