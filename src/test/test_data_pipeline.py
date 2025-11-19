import hydra
from omegaconf import OmegaConf, DictConfig
from ..pipelines.data_pipeline import DataPipeline

@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(config: DictConfig) -> None:
    print("config:")
    print(OmegaConf.to_yaml(config))

    pipeline = DataPipeline(config.data)
    train_df, test_df = pipeline.run()

    print(f"\ntrain shape: {train_df.shape}")
    print(f"test shape: {test_df.shape}")

    print(f"\ntrain first 5:")
    print(train_df.head())

    print(f"\nnormalized x:")
    print(train_df.select_dtypes(include=['float64']).describe())

if __name__ == "__main__":
    main()