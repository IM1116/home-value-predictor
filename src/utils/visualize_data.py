from .get_dataset import get_data_from_sklearn
from matplotlib import pyplot as plt

def visualize_data():
    dataset=get_data_from_sklearn()
    dataset.hist(bins=50, figsize=(12,8))
    plt.show()

if __name__ == '__main__':
    visualize_data()