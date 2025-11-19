"""Remove per-model gender OHE files from `models/`.
This script is safe to run multiple times.
"""
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
MODEL_DIR = os.path.abspath(MODEL_DIR)

patterns = [
    'arts_&_humanities_gender_ohe.joblib',
    'commercial_&_others_gender_ohe.joblib',
    'engineering_gender_ohe.joblib',
    'law_gender_ohe.joblib',
    'medical_&_health_sciences_gender_ohe.joblib',
    'others_gender_ohe.joblib',
    'router_gender_ohe.joblib',
]

deleted = []
for p in patterns:
    path = os.path.join(MODEL_DIR, p)
    if os.path.exists(path):
        try:
            os.remove(path)
            deleted.append(path)
        except Exception as e:
            print('Failed to remove', path, e)

if deleted:
    print('Removed files:')
    for d in deleted:
        print(' -', d)
else:
    print('No per-model gender OHE files found.')
