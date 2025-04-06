import pandas as pd

# 读取原始数据
df = pd.read_csv(r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv')

# 保存初始数据统计信息
initial_info = df.describe(include='all').T
initial_info['missing_values'] = df.isnull().sum()
initial_info['data_types'] = df.dtypes

# 1. 处理缺失值
missing_before = df.isnull().sum()
df['BMI'] = df['BMI'].fillna(df['BMI'].mean())
df['Gestation in previous Pregnancy'] = df['Gestation in previous Pregnancy'].fillna(df['Gestation in previous Pregnancy'].mode()[0])
missing_after = df.isnull().sum()

# 2. 处理异常值（如 BMI 超出合理范围）
df = df[(df['BMI'] >= 10) & (df['BMI'] <= 60)]

# 3. 确保数据类型正确
df['Age'] = df['Age'].astype(int)
df['BMI'] = df['BMI'].astype(float)

# 4. 去重
duplicates_before = df.duplicated().sum()
df.drop_duplicates(inplace=True)
duplicates_after = df.duplicated().sum()

# 5. 重命名列
columns_before = df.columns
df.rename(columns={
    'Class Label(GDM /Non GDM)': 'Class_Label',
    'No of Pregnancy': 'Number_of_Pregnancies',
    'Gestation in previous Pregnancy': 'Previous_Gestation',
    'Sedentary Lifestyle': 'Sedentary_Lifestyle'
}, inplace=True)
columns_after = df.columns

# 保存清洗后的数据
df.to_csv('GestationalDiabeticDatSet_cleaned.csv', index=False)

# 生成清洗报告
report = """
数据清洗报告：

1. 初始数据概况：
{}

2. 缺失值处理：
缺失值处理前：
{}

缺失值处理后：
{}

3. 异常值处理：
我们已将 BMI 列的值限制在 10 到 60 之间。

4. 去除重复数据：
去除重复行前：{}
去除重复行后：{}

5. 数据类型转换：
- 'Age' 列数据类型由 {} 转换为 'int'
- 'BMI' 列数据类型由 {} 转换为 'float'

6. 列名修改：
修改前：{}
修改后：{}
"""

# 将报告写入文件
with open('data_cleaning_report.txt', 'w', encoding='utf-8') as f:
    f.write(report.format(
        initial_info.to_string(),
        missing_before.to_string(),
        missing_after.to_string(),
        duplicates_before,
        duplicates_after,
        df['Age'].dtype, df['BMI'].dtype,
        columns_before.to_list(),
        columns_after.to_list()
    ))

print("数据清洗报告已生成！")
