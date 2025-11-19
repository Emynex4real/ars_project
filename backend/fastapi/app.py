from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any, Dict, List

from rules.jamb_rules import validate_student_against_course
from rules.course_requirements import SAMPLE_COURSE_REQUIREMENTS
from rules.course_groups import COURSE_TO_GROUP
from models.model_loader import ModelLoader

app = FastAPI(title="ARS Recommender - Rule Engine MVP")

model_loader = ModelLoader()  # will use heuristic if no real models present


class StudentPayload(BaseModel):
    student: Dict[str, Any]
    course_name: str


@app.post('/rules/check')
def rules_check(payload: StudentPayload):
    student = payload.student
    course_name = payload.course_name
    req = SAMPLE_COURSE_REQUIREMENTS.get(course_name, {})
    result = validate_student_against_course(student, req)
    return result


@app.post('/predict')
def predict(payload: StudentPayload):
    """Runs rule checks, routes to a group, and returns a probability score + explanation."""
    student = payload.student
    course_name = payload.course_name

    # 1) Run deterministic rules
    req = SAMPLE_COURSE_REQUIREMENTS.get(course_name, {})
    rules_result = validate_student_against_course(student, req)

    # 2) Route to group (use mapping; fallback to 'Commercial & Others')
    group = COURSE_TO_GROUP.get(course_name, 'Commercial & Others')

    # 3) Predict using model_loader (provide both raw model score and calibrated probability)
    features = {
        'utme_score': student.get('utme_score'),
        'aggregate_olevel_score': student.get('aggregate_olevel_score'),
        'catchment_bonus': student.get('catchment_bonus', 0),
        'gender': student.get('gender'),
        # pass through other O-level grades if present for runtime preprocessing
        **{k: v for k, v in student.items() if k.endswith('_grade')}
    }
    pred_details = model_loader.predict_with_raw_probability(group, features)
    raw_score = pred_details.get('raw_score')
    prob = pred_details.get('calibrated')

    # 4) Compose explanation
    explanation: List[str] = []
    if not rules_result['eligible']:
        explanation.append('Failed hard eligibility checks: ' + '; '.join(rules_result['reasons']))
    else:
        explanation.append('Passed eligibility checks')
    explanation.append(f'Routed to group: {group}')
    explanation.append(f'Raw model score: {raw_score}')
    explanation.append(f'Calibrated admission probability: {prob*100:.1f}%')

    return {
        'course': course_name,
        'group': group,
        'eligible_by_rules': rules_result['eligible'],
        'rules_reasons': rules_result['reasons'],
        'predicted_probability': float(round(prob, 4)),
        'raw_model_score': raw_score,
        'explanation': explanation,
    }


@app.post('/predict/explain')
def predict_explain(payload: StudentPayload):
    """Return rules, routing, raw & calibrated scores, and top feature importances for the routed group."""
    student = payload.student
    course_name = payload.course_name

    req = SAMPLE_COURSE_REQUIREMENTS.get(course_name, {})
    rules_result = validate_student_against_course(student, req)
    group = COURSE_TO_GROUP.get(course_name, 'Commercial & Others')

    features = {
        'utme_score': student.get('utme_score'),
        'aggregate_olevel_score': student.get('aggregate_olevel_score'),
        'catchment_bonus': student.get('catchment_bonus', 0),
        'gender': student.get('gender'),
        **{k: v for k, v in student.items() if k.endswith('_grade')}
    }

    pred_details = model_loader.predict_with_raw_probability(group, features)
    importances = model_loader.get_feature_importances(group, top_k=15)

    return {
        'course': course_name,
        'group': group,
        'eligible_by_rules': rules_result['eligible'],
        'rules_reasons': rules_result['reasons'],
        'raw_model_score': pred_details.get('raw_score'),
        'predicted_probability': pred_details.get('calibrated'),
        'feature_importances': importances,
        'explanation': [
            'Passed eligibility checks' if rules_result['eligible'] else 'Failed eligibility checks',
            f'Routed to group: {group}'
        ]
    }
