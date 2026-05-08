import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def print_basic_info(df: pd.DataFrame) -> None:
    print("First 5 Rows:")
    print(df.head())
    print("\nDataset Shape:")
    print(df.shape)
    print("\nColumn Information:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nStatistical Summary:")
    print(df.describe())


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    encoded_df = pd.get_dummies(df, drop_first=True)
    corr = encoded_df.corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()
    return corr


def plot_price_correlations(corr: pd.DataFrame) -> None:
    if "price" not in corr.columns:
        print("No 'price' column found in correlation matrix.")
        return
    price_corr = corr["price"].sort_values(ascending=False)
    print("\nFeatures Most Related to Price:")
    print(price_corr)
    plt.figure(figsize=(10, 6))
    price_corr.drop("price").plot(kind="bar", color="skyblue")
    plt.title("Feature Importance Based on Correlation with Price")
    plt.ylabel("Correlation with Price")
    plt.tight_layout()
    plt.show()


def plot_numerical_distributions(df: pd.DataFrame) -> None:
    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    if not numerical_columns:
        print("No numeric columns available for distribution plots.")
        return
    df[numerical_columns].hist(figsize=(14, 10), bins=15, edgecolor="black")
    plt.suptitle("Numeric Feature Distributions")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()


def plot_boxplots(df: pd.DataFrame) -> None:
    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    if not numerical_columns:
        print("No numeric columns available for boxplots.")
        return
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=df[numerical_columns], orient="h")
    plt.title("Boxplot for Outlier Detection")
    plt.tight_layout()
    plt.show()


def plot_price_relationships(df: pd.DataFrame) -> None:
    variables = [col for col in df.columns if col != "price" and pd.api.types.is_numeric_dtype(df[col])]
    if not variables:
        print("No numeric predictors available for scatter plots.")
        return
    for feature in variables:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=df[feature], y=df["price"])
        plt.title(f"Price vs {feature}")
        plt.xlabel(feature)
        plt.ylabel("Price")
        plt.tight_layout()
        plt.show()


def main() -> None:
    sns.set_style("whitegrid")
    csv_path = "housing_data.csv"
    try:
        df = load_data(csv_path)
        print_basic_info(df)
        corr = plot_correlation_heatmap(df)
        plot_price_correlations(corr)
        plot_boxplots(df)
        plot_numerical_distributions(df)
        plot_price_relationships(df)
        print("\nEDA Completed Successfully!")
    except Exception as exc:
        print(f"Error during EDA: {exc}")


if __name__ == "__main__":
    main()
