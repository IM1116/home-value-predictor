from omegaconf import DictConfig
from ..data.data_handler import load, split, normalize
import pandas as pd

class DataPipeline:
    def __init__(self, config: DictConfig):
        self.config = config

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = load(
            filename=self.config.file_name,
            data_path=self.config.path
        )

        train_df, test_df = split(
            df=df,
            test_ratio=self.config.test_ratio
        )

        normalized_train, normalized_test = normalize(
            train_df=train_df,
            test_df=test_df,
            features=self.config.features
        )

        return normalized_train, normalized_test

if __name__ == "__main__":
    pass