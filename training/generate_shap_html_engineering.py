import json
from pathlib import Path
import pandas as pd
import lightgbm as lgb
import shap

from models import preprocessing


def load_index(idx_path):
    with open(idx_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_feature_matrix(samples, feature_columns):
    rows = []
    for s in samples:
        student = s['student']
        feat = preprocessing.row_to_features(student)
        row = {c: feat.get(c, 0.0) for c in feature_columns}
        rows.append(row)
    return pd.DataFrame(rows, columns=feature_columns)


def main(group_name='Engineering', top_n=10, raw_dir='training/raw_responses', out_dir='training/shap_html'):
    raw_path = Path(raw_dir)
    idx = load_index(raw_path / 'index.json')
    entries = [e for e in idx if e.get('group') == group_name]
    if not entries:
        print('No samples for group', group_name)
        return

    # load all sample JSONs and pick top by predicted_probability
    samples = []
    for e in entries:
        with open(raw_path / e['file'], 'r', encoding='utf-8') as f:
            samples.append(json.load(f))

    # attach predicted probability and sort
    for s in samples:
        resp = s.get('response', {})
        try:
            s['_pred'] = float(resp.get('predicted_probability') or 0.0)
        except Exception:
            s['_pred'] = 0.0

    samples = sorted(samples, key=lambda x: x['_pred'], reverse=True)[:top_n]

    feat_file = Path('models/engineering_feature_columns.json')
    if not feat_file.exists():
        print('Missing engineering_feature_columns.json')
        return
    feature_columns = json.loads(feat_file.read_text(encoding='utf-8'))

    X = build_feature_matrix(samples, feature_columns)

    model_file = 'models/engineering_model.txt'
    if not Path(model_file).exists():
        print('Missing engineering model file')
        return
    booster = lgb.Booster(model_file=model_file)

    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X)

    # select positive-class shap values
    if isinstance(shap_values, list):
        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        expected = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, tuple)) and len(explainer.expected_value) > 1 else explainer.expected_value
    else:
        sv = shap_values
        expected = explainer.expected_value

    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    for i, s in enumerate(samples):
        html_file = outp / f"engineering_sample_{i}_idx_{s.get('row_index')}.html"
        # force plot
        fp = shap.force_plot(expected, sv[i], X.iloc[i], matplotlib=False)
        shap.save_html(str(html_file), fp)
        print('Saved', html_file)


if __name__ == '__main__':
    main(group_name='Engineering', top_n=10)
