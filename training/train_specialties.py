import os
import json
from typing import List

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
import joblib
import lightgbm as lgb

from rules.course_groups import COURSE_TO_GROUP
from rules.jamb_rules import grade_to_numeric, count_credits
from models.preprocessing import row_to_features


DATA_PATH = 'data/nigerian_admissions_dataset_2022_2025_final_realistic.csv'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)


SPECIALTY_GROUPS = list(set(COURSE_TO_GROUP.values()))
SPECIALTY_GROUPS = SPECIALTY_GROUPS + ['Others']


def prepare_features(df: pd.DataFrame):
    # Use shared preprocessing for exact parity with runtime
    X = df.apply(lambda r: pd.Series(row_to_features(r.to_dict())), axis=1)

    # one-hot encode gender as before
    genders = df.get('gender', 'Unknown').fillna('Unknown').astype(str)
    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    gender_ohe = ohe.fit_transform(genders.values.reshape(-1, 1))
    gender_cols = [f'gender_{c}' for c in ohe.categories_[0]]
    gender_df = pd.DataFrame(gender_ohe, columns=gender_cols, index=X.index)
    X = pd.concat([X.drop(columns=['gender'], errors='ignore'), gender_df], axis=1)

    return X, ohe


def train_group(df: pd.DataFrame, group: str):
    df_group = df.copy()
    df_group['target'] = (df_group.get('preferred_course', '').map(lambda x: COURSE_TO_GROUP.get(x, 'Others')) == group).astype(int)

    X, ohe = prepare_features(df_group)
    y = df_group['target'].values

    if X.shape[0] < 50:
        print(f'Skipping {group}: not enough samples ({X.shape[0]})')
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_valid = lgb.Dataset(X_test, label=y_test, reference=lgb_train)

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'seed': 42
    }

    print(f'Training model for group: {group}')
    callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)]
    booster = lgb.train(params, lgb_train, valid_sets=[lgb_valid], num_boost_round=1000, callbacks=callbacks)

    preds = booster.predict(X_test)
    auc = roc_auc_score(y_test, preds) if len(np.unique(y_test)) > 1 else None
    print(f'Group {group} AUC: {auc}')

    model_path = os.path.join(MODEL_DIR, f'{group.lower().replace(" ", "_")}_model.txt')
    booster.save_model(model_path)
    # gender encoder is centralized; do not save per-model gender encoders
    with open(os.path.join(MODEL_DIR, f'{group.lower().replace(" ", "_")}_feature_columns.json'), 'w') as fh:
        json.dump(X.columns.tolist(), fh)

    with open(os.path.join(MODEL_DIR, f'{group.lower().replace(" ", "_")}_eval.json'), 'w') as fh:
        json.dump({'auc': float(auc) if auc is not None else None, 'n_train': int(X_train.shape[0]), 'n_test': int(X_test.shape[0])}, fh)

    print(f'Saved {group} model to {model_path}')


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    groups = sorted(set(COURSE_TO_GROUP.values()))
    groups.append('Others')
    for g in groups:
        train_group(df, g)


if __name__ == '__main__':
    main()
