'''
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
import os

def load_data(csv_path):
    """Load CSV file into a DataFrame."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")
    return pd.read_csv(csv_path)

def plot_distributions(df, num_cols, cat_cols):
    total_cols = len(num_cols) + len(cat_cols)
    nrows = (total_cols + 2) // 3
    plt.figure(figsize=(18, 5 * nrows))

    for idx, col in enumerate(num_cols + cat_cols):
        plt.subplot(nrows, 3, idx + 1)
        if col in num_cols:
            sns.histplot(df[col].dropna(), kde=True, bins=30, color='skyblue')
            plt.title(f'Distribution of {col}')
        else:
            sns.countplot(x=col, data=df, palette='pastel')
            plt.title(f'Count of {col}')
            plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

def main():
    input_path = r"D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv"

    num_cols = ['Age', 'BMI', 'OGTT', 'Hemoglobin', 'Sys BP', 'Dia BP']
    cat_cols = ['Family History', 'Sedentary Lifestyle', 'Prediabetes']

    df = load_data(input_path)
    plot_distributions(df, num_cols, cat_cols)

if __name__ == "__main__":
    main()
'''

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
import os

def load_data(csv_path):
    """Load CSV file into a DataFrame."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")
    return pd.read_csv(csv_path)

def plot_distributions_by_gdm(df, num_cols, cat_cols, label_col='GDM', save_path='output.svg'):
    total_cols = len(num_cols) + len(cat_cols)
    nrows = (total_cols + 2) // 3
    plt.figure(figsize=(18, 5 * nrows))

    for idx, col in enumerate(num_cols + cat_cols):
        plt.subplot(nrows, 3, idx + 1)
        if col in num_cols:
            sns.histplot(data=df, x=col, hue=label_col, kde=True, bins=30, element='step')
            plt.title(f'Distribution of {col} by {label_col}')
        else:
            sns.countplot(x=col, data=df, hue=label_col)
            plt.title(f'{col} by {label_col}')
            plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(save_path, format='svg')  # <-- 保存为SVG格式
    print(f"图像已保存为 {save_path}")
    plt.close()  # 避免弹窗显示（可选）

def main():
    input_path = r"D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\preprocessed_data.csv"

    num_cols = ['Age', 'BMI', 'OGTT', 'Hemoglobin', 'Dia BP']
    cat_cols = ['Family History', 'Sedentary Lifestyle', 'Prediabetes']
    label_col = 'Prediabetes'  # 确保这个字段在你的CSV中存在

    df = load_data(input_path)

    # 检查是否含有GDM列
    if label_col not in df.columns:
        raise ValueError(f"'{label_col}' column not found in the dataset.")

    plot_distributions_by_gdm(df, num_cols, cat_cols, label_col, save_path='2distribution_by_prediabetes.svg')

if __name__ == "__main__":
    main()
