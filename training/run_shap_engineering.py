import json
from pathlib import Path
import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models import preprocessing


def load_index(idx_path):
    with open(idx_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_feature_matrix(samples, feature_columns):
    rows = []
    for s in samples:
        student = s['student']
        feat = preprocessing.row_to_features(student)
        # ensure all columns present
        row = {c: feat.get(c, 0.0) for c in feature_columns}
        rows.append(row)
    return pd.DataFrame(rows, columns=feature_columns)


def main(group_name='Engineering', max_samples=100, raw_dir='training/raw_responses', out_png='training/shap_engineering_summary.png'):
    raw_path = Path(raw_dir)
    idx = load_index(raw_path / 'index.json')
    # filter for group
    entries = [e for e in idx if e.get('group') == group_name]
    if not entries:
        print('No samples found for group', group_name)
        return

    # limit samples
    entries = entries[:max_samples]
    samples = []
    for e in entries:
        with open(raw_path / e['file'], 'r', encoding='utf-8') as f:
            samples.append(json.load(f))

    # load model feature columns
    feat_file = Path('models/engineering_feature_columns.json')
    if not feat_file.exists():
        print('Missing engineering_feature_columns.json')
        return
    feature_columns = json.loads(feat_file.read_text(encoding='utf-8'))

    X = build_feature_matrix(samples, feature_columns)

    # load lightgbm model
    model_file = 'models/engineering_model.txt'
    if not Path(model_file).exists():
        print('Missing engineering model file:', model_file)
        return
    booster = lgb.Booster(model_file=model_file)

    # compute SHAP values
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X)

    # For binary classification shap_values is a list [neg, pos] or array; handle gracefully
    if isinstance(shap_values, list):
        # choose positive class (index 1) if present
        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        sv = shap_values

    # summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X, show=False)
    plt.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    print('Saved SHAP summary plot to', out.resolve())


if __name__ == '__main__':
    main(group_name='Engineering', max_samples=100)
