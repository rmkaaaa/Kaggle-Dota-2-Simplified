import pandas as pd
import numpy as np

COLUMNS = ['ID', 'radiant_win']


def validate(frame, ids):
    if list(frame) != COLUMNS or frame.isna().any().any():
        raise ValueError('Missing values or incorrect columns')
    keys = frame['ID']
    if not keys.is_unique or keys.tolist() != ids.tolist():
        raise ValueError('Incorrect IDs or row order')
    values = frame['radiant_win']
    values = pd.to_numeric(values, errors='raise')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite predictions')
    if not values.between(0, 1).all():
        raise ValueError('Unexpected prediction')


if __name__ == '__main__':
    expected = pd.read_csv('data/test_data.csv', usecols=['ID'], dtype=str)
    result = pd.read_csv('output/submission.csv', dtype=str)
    validate(result, expected['ID'])
    print(len(result), 'rows verified')
