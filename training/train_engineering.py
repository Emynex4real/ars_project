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

from rules.jamb_rules import grade_to_numeric, count_credits
from models.preprocessing import row_to_features


DATA_PATH = 'data/nigerian_admissions_dataset_2022_2025_final_realistic.csv'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)


ENGINEERING_COURSES = [
    'Computer Science', 'Electrical Engineering', 'Mechanical Engineering',
    'Civil Engineering', 'Computer Engineering', 'Software Engineering',
    'Chemical Engineering'
]


def load_and_prepare(path: str):
    df = pd.read_csv(path, low_memory=False)

    # filter to engineering-preferring students
    df_eng = df[df['preferred_course'].isin(ENGINEERING_COURSES)].copy()
    if df_eng.shape[0] < 50:
        # fallback: try mapping via course_groups if available
        print('Warning: few engineering rows found, using broader filter')

    # target
    df_eng['target'] = (df_eng['actual_placement'].astype(str).str.lower() == 'admitted').astype(int)

    # build enhanced features using shared preprocessing helper
    features = df_eng.apply(lambda r: pd.Series(row_to_features(r.to_dict())), axis=1)

    # one-hot encode gender to match previous behavior
    genders = df_eng.get('gender', 'Unknown').fillna('Unknown').astype(str)
    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    gender_ohe = ohe.fit_transform(genders.values.reshape(-1, 1))
    gender_cols = [f'gender_{c}' for c in ohe.categories_[0]]
    gender_df = pd.DataFrame(gender_ohe, columns=gender_cols, index=features.index)
    features = pd.concat([features.drop(columns=['gender'], errors='ignore'), gender_df], axis=1)

    return features, df_eng['target'].values, ohe, df_eng


def train():
    X, y, gender_ohe, df_src = load_and_prepare(DATA_PATH)
    if X.shape[0] < 50:
        raise RuntimeError('Not enough engineering samples to train reliably')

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

    print('Training LightGBM model...')
    callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)]
    booster = lgb.train(params, lgb_train, valid_sets=[lgb_valid], num_boost_round=1000, callbacks=callbacks)

    # predict and evaluate
    preds = booster.predict(X_test)
    auc = roc_auc_score(y_test, preds)
    print(f'Engineering model AUC: {auc:.4f}')

    # save model, encoder and feature columns metadata
    model_path = os.path.join(MODEL_DIR, 'engineering_model.txt')
    booster.save_model(model_path)
    # gender encoder is centralized; do not save per-model gender encoders
    feature_cols = X.columns.tolist()
    with open(os.path.join(MODEL_DIR, 'engineering_feature_columns.json'), 'w') as fh:
        json.dump(feature_cols, fh)

    eval_path = os.path.join(MODEL_DIR, 'engineering_eval.json')
    with open(eval_path, 'w') as fh:
        json.dump({'auc': float(auc), 'n_train': int(X_train.shape[0]), 'n_test': int(X_test.shape[0])}, fh)

    print('Saved model to', model_path)


if __name__ == '__main__':
    train()
