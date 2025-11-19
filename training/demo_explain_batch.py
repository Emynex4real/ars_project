from fastapi.testclient import TestClient
from backend.fastapi.app import app
import pandas as pd
import json
from pathlib import Path


def summarize_feature_importances(f_imp_list, top_k=5):
    return [f"{i+1}. {item['feature']} (gain={item.get('gain'):.1f}, split={item.get('split')})" for i, item in enumerate(f_imp_list[:top_k])]


def main(sample_count=10, out_md='training/explain_report.md'):
    client = TestClient(app)
    df = pd.read_csv('data/nigerian_admissions_dataset_2022_2025_final_realistic.csv', low_memory=False)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    samples = df.dropna(subset=['preferred_course']).head(sample_count)

    report_lines = ["# Explainability Report", "", f"Samples: {len(samples)}", ""]
    agg_probs = []
    eligible_counts = {True: 0, False: 0}

    for idx, row in samples.iterrows():
        student = {}
        for k, v in row.items():
            if pd.isna(v):
                continue
            try:
                if hasattr(v, 'item'):
                    v = v.item()
            except Exception:
                pass
            student[k] = v

        course = row.get('preferred_course')
        resp = client.post('/predict/explain', json={'student': student, 'course_name': course})
        data = resp.json()

        report_lines.append(f"## Sample {idx}")
        report_lines.append(f"- Course: `{data.get('course')}`")
        report_lines.append(f"- Group: `{data.get('group')}`")
        report_lines.append(f"- Eligible by rules: `{data.get('eligible_by_rules')}`")
        rules = data.get('rules_reasons') or []
        if rules:
            for r in rules:
                report_lines.append(f"  - Rule: {r}")
        report_lines.append(f"- Raw model score: `{data.get('raw_model_score')}`")
        report_lines.append(f"- Predicted (calibrated) probability: `{data.get('predicted_probability')}`")
        agg_probs.append(float(data.get('predicted_probability') or 0.0))
        eligible_counts[bool(data.get('eligible_by_rules'))] += 1

        f_imps = data.get('feature_importances') or []
        if f_imps:
            report_lines.append("- Top feature importances:")
            for line in summarize_feature_importances(f_imps, top_k=5):
                report_lines.append(f"  - {line}")

        explanation = data.get('explanation') or []
        if explanation:
            report_lines.append("- Explanation notes:")
            for e in explanation:
                report_lines.append(f"  - {e}")

        report_lines.append("")

    report_lines.append("---")
    report_lines.append(f"Average predicted probability: {sum(agg_probs)/len(agg_probs):.4f}")
    report_lines.append(f"Eligible by rules counts: {eligible_counts}")

    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(report_lines), encoding='utf-8')
    print(f"Wrote report to {out_path.resolve()}")


if __name__ == '__main__':
    main(sample_count=10)
