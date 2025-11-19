from collections import defaultdict
from fastapi.testclient import TestClient
from backend.fastapi.app import app
import pandas as pd
from pathlib import Path


def make_student_dict(row):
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
    return student


def main(per_group=3, out_md='training/explain_grouped_report.md', max_rows=5000):
    client = TestClient(app)
    df = pd.read_csv('data/nigerian_admissions_dataset_2022_2025_final_realistic.csv', low_memory=False)
    df = df.dropna(subset=['preferred_course']).reset_index(drop=True)
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)

    group_to_indices = defaultdict(list)
    groups_seen = set()

    # iterate rows and call /predict to discover group routing
    for i, row in df.iterrows():
        if i >= max_rows:
            break
        student = make_student_dict(row)
        course = row.get('preferred_course')
        resp = client.post('/predict', json={'student': student, 'course_name': course})
        if resp.status_code != 200:
            continue
        data = resp.json()
        group = data.get('group') or 'Unknown'
        groups_seen.add(group)
        if len(group_to_indices[group]) < per_group:
            group_to_indices[group].append(i)

        # stop early if we have enough for several groups
        # continue until we've collected per_group for at least 5 groups or reached end
        if len([g for g in group_to_indices if len(group_to_indices[g]) >= per_group]) >= 6:
            break

    # now run explain for selected indices and write report grouped by group
    report_lines = ["# Grouped Explainability Report", ""]
    for group, indices in group_to_indices.items():
        report_lines.append(f"## Group: {group}")
        if not indices:
            report_lines.append("- No samples found")
            report_lines.append("")
            continue
        for idx in indices:
            row = df.loc[idx]
            student = make_student_dict(row)
            course = row.get('preferred_course')
            resp = client.post('/predict/explain', json={'student': student, 'course_name': course})
            if resp.status_code != 200:
                report_lines.append(f"- Sample {idx}: error response {resp.status_code}")
                continue
            data = resp.json()
            report_lines.append(f"- Sample {idx} | Course: `{data.get('course')}` | Eligible: `{data.get('eligible_by_rules')}` | Prob: `{data.get('predicted_probability')}`")
            rules = data.get('rules_reasons') or []
            for r in rules:
                report_lines.append(f"  - Rule: {r}")
            f_imps = data.get('feature_importances') or []
            if f_imps:
                top5 = f_imps[:5]
                report_lines.append("  - Top features:")
                for fi in top5:
                    report_lines.append(f"    - {fi.get('feature')} (gain={fi.get('gain'):.1f}, split={fi.get('split')})")
        report_lines.append("")

    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(report_lines), encoding='utf-8')
    print(f"Wrote grouped report to {out_path.resolve()}")


if __name__ == '__main__':
    main(per_group=3)
