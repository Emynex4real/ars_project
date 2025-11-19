import os
import pandas as pd

from models.model_loader import ModelLoader
from rules.course_groups import COURSE_TO_GROUP


DATA_PATH = 'data/nigerian_admissions_dataset_2022_2025_final_realistic.csv'


def test_model_files_exist():
    # router model should exist
    assert os.path.exists('models/router_model.txt')
    # at least one specialty model exists
    assert os.path.exists('models/engineering_model.txt') or any(p.endswith('_model.txt') for p in os.listdir('models'))


def test_model_loader_returns_probabilities():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    loader = ModelLoader()

    # take first 3 non-empty rows
    rows = df.head(10).dropna(subset=['preferred_course']).head(3)
    assert rows.shape[0] >= 1

    for _, r in rows.iterrows():
        pref = r.get('preferred_course', '')
        group = COURSE_TO_GROUP.get(pref, 'Others')
        features = {
            'utme_score': r.get('utme_score', 0),
            'aggregate_olevel_score': r.get('aggregate_olevel_score', 0),
            'catchment_bonus': r.get('catchment_bonus', 0),
            'gender': r.get('gender', 'Unknown')
        }
        prob = loader.predict_probability(group, features)
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0
