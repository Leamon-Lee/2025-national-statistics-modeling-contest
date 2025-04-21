import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path


def load_data(csv_path):
    """Load CSV file into a DataFrame"""
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"File not found: {csv_path}")
    return pd.read_csv(csv_path)


def check_null(df):
    """Check missing values in DataFrame"""
    null_counts = df.isna().sum()
    total = df.shape[0]
    return pd.DataFrame({
        'Missing Count': null_counts,
        'Missing Percent (%)': (null_counts / total * 100).round(2)
    })


def generate_correlation_heatmap(df, output_path):
    """生成下三角相关系数热力图（排除指定列）"""
    # 排除不需要的列（例如case number）
    exclude_columns = ['Case Number']  # 在此添加需要排除的列名
    numeric_df = df.select_dtypes(include=['number']).drop(columns=exclude_columns, errors='ignore')

    # 计算相关系数矩阵
    corr_matrix = numeric_df.corr()

    # 创建掩码矩阵（显示下三角）
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    # 可视化设置
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=.5,
        cbar_kws={"shrink": .8},
        square=True  # 保证单元格为正方形
    )
    plt.title("Feature Correlation Heatmap (Lower Triangle)")
    plt.xticks(rotation=45, ha='right')  # 调整X轴标签角度
    plt.yticks(rotation=0)
    plt.savefig(output_path, format="svg", bbox_inches="tight")
    plt.close()


def main():
    # 配置路径
    input_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'
    # report_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\report.txt'
    heatmap_path = r"figures/figure3.svg"  # 请修改实际路径

    # 数据加载和分析
    df = load_data(input_path)
    # ull_report = check_null(df)

    # 保存结果
    # null_report.to_csv(report_path)
    generate_correlation_heatmap(df, heatmap_path)


if __name__ == "__main__":
    main()