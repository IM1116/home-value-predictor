import pandas as pd
from pathlib import Path

def load(filename: str, data_path: str) -> pd.DataFrame:
    path = Path(data_path) / filename

    if not path.exists():
        raise FileNotFoundError(f"File {path} does not exist")

    df = pd.read_csv(path)

    return df

if __name__ == "__main__":
    df = load("housing.csv", "data/raw")
    print(df.columns)
