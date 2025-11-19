import os
import json

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import lightgbm as lgb

from rules.course_groups import COURSE_TO_GROUP
from rules.jamb_rules import grade_to_numeric, count_credits


DATA_PATH = 'data/nigerian_admissions_dataset_2022_2025_final_realistic.csv'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)


def prepare_features(df):
    def series_or_default(df, col, default=0):
        if col in df.columns:
            return pd.to_numeric(df[col], errors='coerce').fillna(default)
        return pd.Series([default] * df.shape[0], index=df.index)

    X = pd.DataFrame()
    X['utme_score'] = series_or_default(df, 'utme_score', 0)
    X['aggregate_olevel_score'] = series_or_default(df, 'aggregate_olevel_score', 0)
    X['age'] = series_or_default(df, 'age', 18)

    if 'competition_index' in df.columns:
        X['competition_index'] = pd.to_numeric(df['competition_index'], errors='coerce').fillna(0.0)
    else:
        X['competition_index'] = 0.0

    grade_cols = [c for c in df.columns if c.endswith('_grade')]
    for c in grade_cols:
        X[c] = df[c].apply(lambda x: grade_to_numeric(x) if pd.notna(x) else None).fillna(9).astype(int)

    if grade_cols:
        X['olevel_credits'] = df.apply(lambda r: count_credits({c: r.get(c) for c in grade_cols}), axis=1)
    else:
        X['olevel_credits'] = 0

    subject_list = ['Physics', 'Mathematics', 'Chemistry', 'Biology', 'Economics', 'Government', 'Literature']
    for subj in subject_list:
        col = f'utme_has_{subj.replace(" ", "_")}'
        X[col] = 0

    def extract_utme_subjects(raw):
        if pd.isna(raw):
            return []
        s = str(raw)
        for sep in ['|', ',', ';']:
            if sep in s:
                return [p.strip().title() for p in s.split(sep) if p.strip()]
        return [s.strip().title()] if s.strip() else []

    for idx, row in df.iterrows():
        parts = extract_utme_subjects(row.get('utme_subjects', ''))
        for p in parts:
            key = f'utme_has_{p.replace(" ", "_")}'
            if key in X.columns:
                X.at[idx, key] = 1

    genders = df.get('gender', 'Unknown').fillna('Unknown').astype(str)
    # simple mapping for gender columns - we will not rely on exact encoder here
    gender_dummies = pd.get_dummies(genders, prefix='gender')
    X = pd.concat([X, gender_dummies], axis=1)

    return X


class BoosterWrapper:
    def __init__(self, booster, is_multiclass=False):
        self.booster = booster
        self.is_multiclass = is_multiclass

    def predict_proba(self, X):
        pred = self.booster.predict(X)
        pred = np.array(pred)
        if self.is_multiclass:
            return pred
        # binary: return shape (n_samples, 2)
        return np.vstack([1 - pred, pred]).T

    def fit(self, X, y):
        # required for CalibratedClassifierCV but we use prefit wrapper, so no-op
        return self


def calibrate():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    groups = sorted(set(COURSE_TO_GROUP.values()))
    groups.append('Others')

    for g in groups:
        model_file = os.path.join(MODEL_DIR, f"{g.lower().replace(' ', '_')}_model.txt")
        feat_file = os.path.join(MODEL_DIR, f"{g.lower().replace(' ', '_')}_feature_columns.json")
        calib_file = os.path.join(MODEL_DIR, f"{g.lower().replace(' ', '_')}_calibrator.joblib")

        if not os.path.exists(model_file) or not os.path.exists(feat_file):
            print(f'Skipping calibration for {g}: model or features missing')
            continue

        with open(feat_file, 'r') as fh:
            feature_cols = json.load(fh)

        # prepare labels: 1 if preferred_course maps to this group
        df_copy = df.copy()
        df_copy['target'] = df_copy.get('preferred_course', '').map(lambda x: COURSE_TO_GROUP.get(x, 'Others')) == g

        X = prepare_features(df_copy)
        # ensure same columns as feature_cols
        for c in feature_cols:
            if c not in X.columns:
                X[c] = 0
        X = X[feature_cols]

        y = df_copy['target'].astype(int).values

        # split for calibration set
        if len(y) < 50:
            print(f'Skipping {g}: too few samples ({len(y)})')
            continue

        X_train, X_calib, y_train, y_calib = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        booster = lgb.Booster(model_file=model_file)

        # get raw predicted probabilities on calibration set
        try:
            raw_probs = booster.predict(X_calib)
        except Exception as e:
            print(f'Could not predict for {g}: {e}')
            continue

        # if all y_calib are the same class, skip calibration
        if len(set(y_calib)) == 1:
            print(f'Skipping calibrator for {g}: calibration labels are constant')
            continue

        # fit a simple Platt scaling (logistic regression) on raw probs
        try:
            lr = LogisticRegression(solver='lbfgs')
            X_lr = np.array(raw_probs).reshape(-1, 1)
            lr.fit(X_lr, y_calib)
            joblib.dump(lr, calib_file)
            print(f'Saved calibrator (logistic) for {g} to {calib_file}')
        except Exception as e:
            print(f'Calibration failed for {g}: {e}')


if __name__ == '__main__':
    calibrate()
