import json
from pathlib import Path
import argparse
import pandas as pd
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
        row = {c: feat.get(c, 0.0) for c in feature_columns}
        rows.append(row)
    return pd.DataFrame(rows, columns=feature_columns)


def group_to_filenames(group_name):
    # create a filesystem-friendly group key matching saved model filenames
    key = group_name.lower().replace(' ', '_')
    model_file = f"models/{key}_model.txt"
    feat_file = f"models/{key}_feature_columns.json"
    return model_file, feat_file, key


def main(group_name='Commercial & Others', max_samples=100, top_n=10, raw_dir='training/raw_responses', out_dir='training'):
    raw_path = Path(raw_dir)
    idx = load_index(raw_path / 'index.json')
    entries = [e for e in idx if e.get('group') == group_name]
    if not entries:
        print('No samples for group', group_name)
        return

    # load sample JSONs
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

    samples = sorted(samples, key=lambda x: x['_pred'], reverse=True)[:max_samples]

    model_file, feat_file, key = group_to_filenames(group_name)
    feat_path = Path(feat_file)
    if not feat_path.exists():
        print('Missing feature columns file:', feat_file)
        return
    feature_columns = json.loads(feat_path.read_text(encoding='utf-8'))

    X = build_feature_matrix(samples, feature_columns)

    if not Path(model_file).exists():
        print('Missing model file:', model_file)
        return
    booster = lgb.Booster(model_file=model_file)

    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X)

    # handle list output
    if isinstance(shap_values, list):
        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        expected = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, tuple)) and len(explainer.expected_value) > 1 else explainer.expected_value
    else:
        sv = shap_values
        expected = explainer.expected_value

    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    # summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X, show=False)
    plt.tight_layout()
    summary_png = outp / f'shap_{key}_summary.png'
    plt.savefig(summary_png)
    print('Saved SHAP summary to', summary_png)

    # per-sample HTML for top_n by predicted probability
    html_dir = outp / f'shap_html_{key}'
    html_dir.mkdir(parents=True, exist_ok=True)
    top_samples = samples[:top_n]
    for i, s in enumerate(top_samples):
        html_file = html_dir / f"{key}_sample_{i}_idx_{s.get('row_index')}.html"
        fp = shap.force_plot(expected, sv[i], X.iloc[i], matplotlib=False)
        shap.save_html(str(html_file), fp)
        print('Saved', html_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run SHAP for a group')
    parser.add_argument('--group', '-g', default='Commercial & Others')
    parser.add_argument('--max_samples', '-m', type=int, default=100)
    parser.add_argument('--top_n', '-t', type=int, default=10)
    args = parser.parse_args()
    main(group_name=args.group, max_samples=args.max_samples, top_n=args.top_n)
