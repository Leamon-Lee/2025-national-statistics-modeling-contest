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
    """Generate correlation heatmap and save as SVG"""
    # 仅保留数值型数据
    numeric_df = df.select_dtypes(include=['number'])

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=.5
    )
    plt.title("Feature Correlation Heatmap")
    plt.savefig(output_path, format="svg", bbox_inches="tight")
    plt.close()


def main():
    # 配置路径
    input_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'
    report_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\report.txt'
    heatmap_path = r"figures/figure3.svg"  # 请修改实际路径

    # 数据加载和分析
    df = load_data(input_path)
    null_report = check_null(df)

    # 保存结果
    null_report.to_csv(report_path)
    generate_correlation_heatmap(df, heatmap_path)


if __name__ == "__main__":
    main()