import pandas as pd

def normalize(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    normalized_train = train_df.copy()
    normalized_test = test_df.copy()

    numeric_features = [f for f in features if f in train_df.select_dtypes(include=['float64', 'int64']).columns]

    for feature in numeric_features:
        mean = train_df[feature].mean()
        std = train_df[feature].std()

        if std == 0:
            continue

        normalized_train[feature] = (train_df[feature] - mean) / std
        normalized_test[feature] = (test_df[feature] - mean) / std

    return normalized_train, normalized_test

