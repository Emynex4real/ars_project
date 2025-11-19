from fastapi.testclient import TestClient
from backend.fastapi.app import app
import pandas as pd
from pathlib import Path
import json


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


def main(max_samples=200, out_dir='training/raw_responses'):
    client = TestClient(app)
    df = pd.read_csv('data/nigerian_admissions_dataset_2022_2025_final_realistic.csv', low_memory=False)
    df = df.dropna(subset=['preferred_course']).reset_index(drop=True)
    df = df.sample(frac=1, random_state=2).reset_index(drop=True)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    index = []
    saved = 0
    for i, row in df.iterrows():
        if saved >= max_samples:
            break
        student = make_student_dict(row)
        course = row.get('preferred_course')
        resp = client.post('/predict/explain', json={'student': student, 'course_name': course})
        if resp.status_code != 200:
            continue
        data = resp.json()
        fname = out_path / f"sample_{i}.json"
        with fname.open('w', encoding='utf-8') as f:
            json.dump({'row_index': int(i), 'student': student, 'response': data}, f, ensure_ascii=False, indent=2)
        index.append({'row_index': int(i), 'file': str(fname.name), 'group': data.get('group'), 'course': data.get('course')})
        saved += 1

    idx_file = out_path / 'index.json'
    with idx_file.open('w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print(f"Saved {saved} samples to {out_path.resolve()}")


if __name__ == '__main__':
    main(max_samples=200)
