import numpy as np
from torch.utils.data import ConcatDataset

from utils.seed import set_random_seed
from Data.create_dataset_04_2021 import DatasetCreator as DatasetCreator_04_2021
from Data.create_dataset_05_2021 import DatasetCreator as DatasetCreator_05_2021
from Data.create_dataset_06_2021 import DatasetCreator as DatasetCreator_06_2021
from Data.create_dataset_02_2022 import DatasetCreator as DatasetCreator_02_2022
from Data.create_dataset_03_2022 import DatasetCreator as DatasetCreator_03_2022
from Data.create_dataset_04_2022 import DatasetCreator as DatasetCreator_04_2022
from Data.create_dataset_09_2022 import DatasetCreator as DatasetCreator_09_2022



MONTH_CREATORS = {
    "02_22": DatasetCreator_02_2022,
    "03_22": DatasetCreator_03_2022,
    "04_22": DatasetCreator_04_2022,
    "09_22": DatasetCreator_09_2022,
    "04_21": DatasetCreator_04_2021,
    "05_21": DatasetCreator_05_2021,
    "06_21": DatasetCreator_06_2021,
}


class DatasetPool:
    def __init__(self, months, test=False, train_size=0.8):
        if not 0.0 < train_size < 1.0:
            raise ValueError(f"train_size must be between 0 and 1, got {train_size}")

        self.months = list(months)
        self.test = bool(test)
        self.train_size = float(train_size)
        self.datasets = {}
        for month in self.months:
            if month not in MONTH_CREATORS: raise ValueError(f"Unknown month: {month}")
            train_loader, _, test_loader, _, _ = MONTH_CREATORS[month]().process_batch(
                T=4,
                H=1,
                stride=1,
                test_size=round(1.0 - self.train_size, 12),
                val_size=0.0,
                batch_size=64,
            )
            self.datasets[month] = test_loader.dataset if self.test else train_loader.dataset

    def sample_episode_start(self, episode_length, rng):
        valid_months = [m for m in self.months if len(self.datasets[m]) >= 2]
        if not valid_months:
            raise ValueError("No selected dataset contains at least two samples")
        month = valid_months[int(rng.integers(len(valid_months)))]
        latest_start = max(0, len(self.datasets[month]) - episode_length - 1)
        start_idx = int(rng.integers(0, latest_start + 1))
        return month, start_idx, self.datasets[month][start_idx]

    def get(self, month, idx):
        return self.datasets[month][idx]

    def month_len(self, month):
        return len(self.datasets[month])
