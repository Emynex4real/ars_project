import os
from models.model_loader import ModelLoader


def test_shared_gender_encoder_exists():
    loader = ModelLoader()
    assert loader.shared_ohe is not None, 'Shared gender_ohe.joblib should be present in models/'
