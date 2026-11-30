import pandas as pd
from .config import FOLDS, TEST_START, TEST_END_EXCLUSIVE


def get_walk_forward_splits(frame: pd.DataFrame):
    """Return expanding train / one-year validation masks with purged target dates."""
    date = pd.to_datetime(frame.date)
    target_date = pd.to_datetime(frame.target_date)
    for name, train_start, val_start, val_end in FOLDS:
        start = pd.Timestamp(val_start)
        end = pd.Timestamp(val_end)
        train = (date >= pd.Timestamp(train_start)) & (date < start) & (target_date < start)
        valid = (date >= start) & (date < end) & (target_date < end)
        yield name, train, valid


def get_final_test_masks(frame: pd.DataFrame):
    date, target_date = pd.to_datetime(frame.date), pd.to_datetime(frame.target_date)
    start, end = pd.Timestamp(TEST_START), pd.Timestamp(TEST_END_EXCLUSIVE)
    train = (date < start) & (target_date < start)
    test = (date >= start) & (date < end) & (target_date < end)
    return train, test

