import os
import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = 'data/nigerian_admissions_dataset_2022_2025_final_realistic.csv'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)


def fit_and_save():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    genders = df.get('gender', pd.Series(['Unknown'])).fillna('Unknown').astype(str)
    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')

    ohe.fit(genders.values.reshape(-1, 1))
    path = os.path.join(MODEL_DIR, 'gender_ohe.joblib')
    joblib.dump(ohe, path)
    print('Saved shared gender OHE to', path)


if __name__ == '__main__':
    fit_and_save()
