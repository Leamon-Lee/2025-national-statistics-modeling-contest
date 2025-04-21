import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer

# 文件路径（请替换为你自己的文件名）
file1 = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabetes.csv'     # 数据集1
file2 = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'              # 数据集2

# 读取数据集
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# ==============================
# Step 1: 字段统一与处理
# ==============================

# 重命名 df1 字段与 df2 对齐
df1.rename(columns={
    'Pregnancy No': 'Pregnancies',
    'Heredity': 'Family_History'
}, inplace=True)

# df2 字段对齐
df2.rename(columns={
    'No of Pregnancy': 'Pregnancies',
    'Family History': 'Family_History',
    'Sys BP': 'Sys_BP',
    'Dia BP': 'Dia_BP',
    'Class Label(GDM /Non GDM)': 'Class_Label'
}, inplace=True)

# 增加 df1 缺失字段以便合并和建模（填充为 NaN）
needed_cols = ['Weight', 'Height', 'BMI', 'Age', 'Pregnancies', 'Family_History']
for col in needed_cols:
    if col not in df1.columns:
        df1[col] = pd.NA

# ==============================
# Step 2: BMI 回归模型训练
# ==============================

# 确保 df1 中 BMI 非空，且输入特征非空
df1_bmi_train = df1.dropna(subset=['Weight', 'Height', 'Age', 'Pregnancies', 'Family_History', 'BMI'])
X_bmi = df1_bmi_train[['Age', 'Weight', 'Height', 'Pregnancies', 'Family_History']]
y_bmi = df1_bmi_train['BMI']

# 训练模型
bmi_model = LinearRegression()
bmi_model.fit(X_bmi, y_bmi)

# 预测 df2 中 BMI 缺失值
# 这里我们需要 Weight 和 Height，若缺失可使用均值填充或删除
bmi_features = ['Age', 'Weight', 'Height', 'Pregnancies', 'Family_History']
df2_bmi_missing = df2[df2['BMI'].isnull() & df2[bmi_features].notnull().all(axis=1)]
bmi_predictions = bmi_model.predict(df2_bmi_missing[bmi_features])

df2.loc[df2_bmi_missing.index, 'BMI'] = bmi_predictions

# ==============================
# Step 3: OGTT 回归模型训练
# ==============================

# 选择 OGTT 可用数据（df2）
ogtt_features = ['Age', 'BMI', 'HDL', 'Sys_BP', 'Dia_BP', 'Hemoglobin']
df2_ogtt_train = df2.dropna(subset=ogtt_features + ['OGTT'])
X_ogtt = df2_ogtt_train[ogtt_features]
y_ogtt = df2_ogtt_train['OGTT']

# 训练模型
ogtt_model = LinearRegression()
ogtt_model.fit(X_ogtt, y_ogtt)

# 填补缺失 OGTT
df2_ogtt_missing = df2[df2['OGTT'].isnull() & df2[ogtt_features].notnull().all(axis=1)]
ogtt_predictions = ogtt_model.predict(df2_ogtt_missing[ogtt_features])
df2.loc[df2_ogtt_missing.index, 'OGTT'] = ogtt_predictions

# ==============================
# Step 4: 保存结果
# ==============================

df2.to_csv('gdm_dataset_filled.csv', index=False)
print("✅ 缺失值已补全，结果保存为 'gdm_dataset_filled.csv'")
