import pandas as pd

# 读取 Excel 文件（默认读取第一个 sheet）
xlsx_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.xlsx'
df = pd.read_excel(xlsx_path)

# 保存为 CSV 文件
csv_path = 'datasets/GestationalDiabeticDatSet.csv'
df.to_csv(csv_path, index=False)

print(f"已将 {xlsx_path} 转换为 {csv_path}")
