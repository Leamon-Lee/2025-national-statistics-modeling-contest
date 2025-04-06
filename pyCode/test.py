import pandas as pd
import matplotlib.pyplot as plt

# 设置中文字体和负号正常显示
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

# 读取清洗后的数据
df = pd.read_csv('GestationalDiabeticDatSet_cleaned.csv')

# 选取数值型列（排除 Case Number）
numeric_df = df.select_dtypes(include=['int64', 'float64']).drop(columns=['Case Number'])

# 计算相关性
correlations = numeric_df.corr()['Class_Label'].drop('Class_Label').sort_values()

# 绘制相关性柱状图
plt.figure(figsize=(10, 6))
correlations.plot(kind='barh', color='skyblue', edgecolor='black')
plt.title('每个特征与 GDM 的相关性 (皮尔森系数)', fontsize=14)
plt.xlabel('相关性系数', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
