from fastapi.testclient import TestClient
from backend.fastapi.app import app
import pandas as pd


def main():
    client = TestClient(app)
    df = pd.read_csv('data/nigerian_admissions_dataset_2022_2025_final_realistic.csv', low_memory=False)
    row = df.dropna(subset=['preferred_course']).iloc[0]
    student = {}
    for k, v in row.items():
        if k in ['utme_score', 'aggregate_olevel_score', 'catchment_bonus', 'gender', 'age'] or k.endswith('_grade'):
            if pd.isna(v):
                continue
            # convert to native python types where necessary
            try:
                if hasattr(v, 'item'):
                    v = v.item()
            except Exception:
                pass
            student[k] = v

    course = row.get('preferred_course')
    resp = client.post('/predict/explain', json={'student': student, 'course_name': course})
    print('Status:', resp.status_code)
    print('Response:')
    print(resp.json())


if __name__ == '__main__':
    main()
