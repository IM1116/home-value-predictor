from pathlib import Path
from sklearn.datasets import fetch_california_housing

def get_data_from_sklearn():
    print("Fetching California Housing Dataset from scikit-learn...")

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    local_data_dir = Path("src/data/raw")
    local_data_dir.mkdir(parents=True, exist_ok=True)

    output_file = local_data_dir / "housing.csv"
    df.to_csv(output_file, index=False)

    print(f"\nData successfully saved to: {output_file}")
    print(f"Shape: {df.shape}")
    print(f"File size: {output_file.stat().st_size:,} bytes")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())

if __name__ == "__main__":
    get_data_from_sklearn()
