import json
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from backend.fastapi.app import app


def build_payload_from_csv_row():
    df = pd.read_csv('data/nigerian_admissions_dataset_2022_2025_final_realistic.csv', low_memory=False)
    row = df.dropna(subset=['preferred_course']).iloc[0]
    student = {}
    # include core features and any O-level grade columns
    for k, v in row.items():
        if k in ['utme_score', 'aggregate_olevel_score', 'catchment_bonus', 'gender', 'age'] or k.endswith('_grade'):
            if pd.isna(v):
                continue
            # convert numpy/pandas types to native python for JSON
            if isinstance(v, (np.integer,)):
                student[k] = int(v)
            elif isinstance(v, (np.floating,)):
                student[k] = float(v)
            else:
                student[k] = v
    course_name = row.get('preferred_course') or 'Accounting'
    return {'student': student, 'course_name': course_name}


def test_predict_returns_raw_and_calibrated():
    client = TestClient(app)
    payload = build_payload_from_csv_row()
    resp = client.post('/predict', json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    # keys
    assert 'predicted_probability' in data
    assert 'raw_model_score' in data
    assert 'explanation' in data

    prob = data['predicted_probability']
    raw = data['raw_model_score']
    # probabilities numeric and between 0 and 1
    assert isinstance(prob, float) or isinstance(prob, int)
    assert 0.0 <= float(prob) <= 1.0
    # raw may be small float; check type
    assert raw is None or isinstance(raw, float) or isinstance(raw, int)
