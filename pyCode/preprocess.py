import pandas as pd
from sklearn.impute import SimpleImputer
import os

def load_data(csv_path):
    """Load CSV file into a DataFrame."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")
    return pd.read_csv(csv_path)

def clean_data(df, num_cols, cat_cols):
    """Clean the DataFrame by imputing missing values and generate a report."""
    report = []

    # Impute numeric columns
    imputer_num = SimpleImputer(strategy='mean')
    missing_before_num = df[num_cols].isnull().sum()
    df[num_cols] = imputer_num.fit_transform(df[num_cols])
    num_fill_values = imputer_num.statistics_

    for col, before, fill_val in zip(num_cols, missing_before_num, num_fill_values):
        if before > 0:
            report.append(f"Filled {before} missing values in '{col}' with mean value {fill_val:.2f}.")

    # Impute categorical columns
    imputer_cat = SimpleImputer(strategy='most_frequent')
    missing_before_cat = df[cat_cols].isnull().sum()
    df[cat_cols] = imputer_cat.fit_transform(df[cat_cols])
    cat_fill_values = imputer_cat.statistics_

    for col, before, fill_val in zip(cat_cols, missing_before_cat, cat_fill_values):
        if before > 0:
            report.append(f"Filled {before} missing values in '{col}' with most frequent value '{fill_val}'.")

    return df, report

def save_report(report, path):
    """Save the report to a text file."""
    with open(path, 'w') as f:
        f.write("--- Imputation Report ---\n")
        for line in report:
            f.write(line + "\n")

def main():
    # Hardcoded paths (modify these as needed)
    input_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\GestationalDiabeticDatSet.csv'
    output_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\datasets\cleaned_GestationalDiabeticDatSet.csv'
    report_path = r'D:\Desktop\2025NationalCollegeStudentsStatisticalModelingCompetition\pyCode\report.txt'

    # Define columns
    num_cols = ['Age', 'BMI', 'OGTT', 'Hemoglobin', 'Sys BP', 'Dia BP']
    cat_cols = ['Family History', 'Sedentary Lifestyle', 'Prediabetes']

    # Load and process
    df = load_data(input_path)
    df_cleaned, report = clean_data(df, num_cols, cat_cols)

    # Print report
    print("\n--- Imputation Report ---")
    for line in report:
        print(line)

    # Save cleaned data and report
    df_cleaned.to_csv(output_path, index=False)
    save_report(report, report_path)

    print(f"\nCleaned data saved to: {output_path}")
    print(f"Report saved to: {report_path}")

if __name__ == "__main__":
    main()
