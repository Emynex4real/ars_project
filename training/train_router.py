import os
import json

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, log_loss
import joblib
import lightgbm as lgb

from rules.course_groups import COURSE_TO_GROUP
from rules.jamb_rules import grade_to_numeric, count_credits
from models.preprocessing import row_to_features


DATA_PATH = 'data/nigerian_admissions_dataset_2022_2025_final_realistic.csv'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)


def load_and_prepare(path: str):
    df = pd.read_csv(path, low_memory=False)

    # Map preferred course to group using existing mapping; unknowns -> 'Others'
    df['group'] = df.get('preferred_course', '').map(lambda x: COURSE_TO_GROUP.get(x, 'Others'))

    # basic target
    y_raw = df['group'].fillna('Others').astype(str)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # features using shared preprocessing
    features = df.apply(lambda r: pd.Series(row_to_features(r.to_dict())), axis=1)

    # one-hot encode gender (keep same behavior as trainers)
    genders = df.get('gender', 'Unknown').fillna('Unknown').astype(str)
    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    gender_ohe = ohe.fit_transform(genders.values.reshape(-1, 1))
    gender_cols = [f'gender_{c}' for c in ohe.categories_[0]]
    gender_df = pd.DataFrame(gender_ohe, columns=gender_cols, index=features.index)
    features = pd.concat([features.drop(columns=['gender'], errors='ignore'), gender_df], axis=1)

    return features, y, le, ohe, df


def train():
    X, y, label_encoder, gender_ohe, df_src = load_and_prepare(DATA_PATH)
    n_classes = len(np.unique(y))
    if X.shape[0] < 100:
        raise RuntimeError('Not enough samples to train router reliably')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_valid = lgb.Dataset(X_test, label=y_test, reference=lgb_train)

    params = {
        'objective': 'multiclass',
        'num_class': n_classes,
        'metric': 'multi_logloss',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'seed': 42
    }

    print('Training LightGBM router (multiclass) model...')
    callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)]
    booster = lgb.train(params, lgb_train, valid_sets=[lgb_valid], num_boost_round=1000, callbacks=callbacks)

    # predictions
    preds_proba = booster.predict(X_test)
    preds = np.argmax(preds_proba, axis=1)
    acc = float(accuracy_score(y_test, preds))
    ll = float(log_loss(y_test, preds_proba))
    print(f'Router accuracy: {acc:.4f}, log_loss: {ll:.4f}')

    # save artifacts
    model_path = os.path.join(MODEL_DIR, 'router_model.txt')
    booster.save_model(model_path)
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, 'router_label_encoder.joblib'))
    # gender encoder is centralized; do not save per-model gender encoders
    feature_cols = X.columns.tolist()
    with open(os.path.join(MODEL_DIR, 'router_feature_columns.json'), 'w') as fh:
        json.dump(feature_cols, fh)

    eval_path = os.path.join(MODEL_DIR, 'router_eval.json')
    with open(eval_path, 'w') as fh:
        json.dump({'accuracy': acc, 'log_loss': ll, 'n_train': int(X_train.shape[0]), 'n_test': int(X_test.shape[0]), 'classes': label_encoder.classes_.tolist()}, fh)

    print('Saved router model to', model_path)


if __name__ == '__main__':
    train()
