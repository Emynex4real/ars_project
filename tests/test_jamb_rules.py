from rules.jamb_rules import validate_student_against_course
from rules.course_requirements import SAMPLE_COURSE_REQUIREMENTS


def test_engineering_pass():
    student = {
        'utme_subjects': 'Physics|Mathematics|Chemistry',
        'olevel_grades': {'english_language': 'C6', 'mathematics': 'B3', 'physics': 'B3', 'chemistry': 'C5', 'biology': 'C6'},
        'olevel_sittings': 1
    }
    req = SAMPLE_COURSE_REQUIREMENTS['Engineering']
    res = validate_student_against_course(student, req)
    assert res['eligible'] is True


def test_engineering_fail_subject():
    student = {
        'utme_subjects': 'Mathematics|Chemistry',
        'olevel_grades': {'english_language': 'C6', 'mathematics': 'B3'},
        'olevel_sittings': 1
    }
    req = SAMPLE_COURSE_REQUIREMENTS['Engineering']
    res = validate_student_against_course(student, req)
    assert res['eligible'] is False
