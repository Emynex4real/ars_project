from fastapi.testclient import TestClient
import pandas as pd
from backend.fastapi.app import app

CLIENT = TestClient(app)


def sample_students_from_csv(path='data/nigerian_admissions_dataset_2022_2025_final_realistic.csv', n=3):
    df = pd.read_csv(path, low_memory=False)
    samples = df.head(n).to_dict(orient='records')
    # convert olevel grades into nested dict if present
    for s in samples:
        # many columns are named like 'english_language_grade' etc. collect them
        olevel = {}
        for k, v in list(s.items()):
            if k.endswith('_grade'):
                subj = k.replace('_grade', '')
                olevel[subj] = v
                del s[k]
        s['olevel_grades'] = olevel
    return samples


def run_demo():
    students = sample_students_from_csv()
    for i, stud in enumerate(students, 1):
        # sanitize values to plain Python types and replace NaN with None
        def sanitize(obj):
            import math
            if isinstance(obj, dict):
                return {k: sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [sanitize(x) for x in obj]
            try:
                if pd.isna(obj):
                    return None
            except Exception:
                pass
            # numpy types -> native
            try:
                import numpy as _np
                if isinstance(obj, _np.generic):
                    return obj.item()
            except Exception:
                pass
            return obj

        stud_clean = sanitize(stud)
        payload = {'student': stud_clean, 'course_name': stud_clean.get('preferred_course', 'Computer Science')}
        resp = CLIENT.post('/predict', json=payload)
        print(f'--- Student #{i} response ---')
        print(resp.json())


if __name__ == '__main__':
    run_demo()
