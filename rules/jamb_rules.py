from typing import Dict, List, Tuple, Optional


def parse_subjects(subjects_raw: Optional[str]) -> List[str]:
    if subjects_raw is None:
        return []
    if isinstance(subjects_raw, list):
        return [s.strip().title() for s in subjects_raw if s]
    s = str(subjects_raw)
    # accept pipe, comma or semicolon separated
    for sep in ['|', ',', ';']:
        if sep in s:
            parts = [p.strip().title() for p in s.split(sep) if p.strip()]
            return parts
    return [s.strip().title()] if s.strip() else []


def grade_to_numeric(g) -> Optional[int]:
    """
    Convert grade to numeric scale where lower is better (1 best). Accepts
    integers or strings like 'A1','B3' or numeric '1'..'9'. Returns int or None.
    """
    if g is None:
        return None
    if isinstance(g, (int, float)):
        try:
            return int(g)
        except Exception:
            return None
    s = str(g).strip().upper()
    # if like 'A1' -> map A1->1, B2->2... but safer: extract leading digit
    for ch in s:
        if ch.isdigit():
            try:
                return int(ch)
            except Exception:
                return None
    return None


def is_credit(grade) -> bool:
    """Return True if grade qualifies as O'level credit (A1-C6 => 1-6)."""
    n = grade_to_numeric(grade)
    if n is None:
        return False
    return 1 <= n <= 6


def count_credits(olevel_grades: Dict[str, any]) -> int:
    """Counts credit subjects in a dictionary of subject:grade."""
    if not isinstance(olevel_grades, dict):
        return 0
    return sum(1 for v in olevel_grades.values() if is_credit(v))


def validate_subject_combination(utme_subjects_raw: Optional[str], required_subjects: List[str]) -> Tuple[bool, List[str]]:
    present = parse_subjects(utme_subjects_raw)
    missing = [s for s in required_subjects if s.title() not in present]
    return (len(missing) == 0, missing)


def validate_min_english_math(olevel_grades: Dict[str, any], min_grade_numeric: int = 6) -> Tuple[bool, List[str]]:
    reasons = []
    eng = olevel_grades.get('english_language') or olevel_grades.get('english') or olevel_grades.get('English')
    mat = olevel_grades.get('mathematics') or olevel_grades.get('math') or olevel_grades.get('Mathematics')
    eng_ok = (grade_to_numeric(eng) is not None and grade_to_numeric(eng) <= min_grade_numeric)
    mat_ok = (grade_to_numeric(mat) is not None and grade_to_numeric(mat) <= min_grade_numeric)
    if not eng_ok:
        reasons.append('English credit requirement not met')
    if not mat_ok:
        reasons.append('Mathematics credit requirement not met')
    return (eng_ok and mat_ok, reasons)


def validate_max_sittings(sittings: Optional[int], max_allowed: int = 2) -> Tuple[bool, List[str]]:
    if sittings is None:
        return (True, [])
    try:
        s = int(sittings)
    except Exception:
        return (True, [])
    if s <= max_allowed:
        return (True, [])
    return (False, [f'Maximum {max_allowed} O\'Level sittings allowed'])


def validate_olevel_credits(olevel_grades: Dict[str, any], min_credits: int = 5) -> Tuple[bool, List[str]]:
    credits = count_credits(olevel_grades)
    if credits >= min_credits:
        return (True, [])
    return (False, [f'Only {credits} O\'Level credits found (minimum {min_credits})'])


def validate_student_against_course(student: Dict[str, any], course_requirements: Dict[str, any]) -> Dict[str, any]:
    """
    Runs hard-rule checks and returns a structured result.
    Expected `student` keys: 'utme_subjects', 'olevel_grades' (dict), 'olevel_sittings' (int), 'age', 'gender'
    Expected `course_requirements` keys: 'required_utme_subjects' (list), 'min_olevel_credits' (int), 'min_english_math' (int)
    """
    reasons: List[str] = []
    eligible = True

    utme_subjects = student.get('utme_subjects')
    olevel_grades = student.get('olevel_grades') or {}
    sittings = student.get('olevel_sittings')

    required_utme = course_requirements.get('required_utme_subjects', [])
    ok, missing = validate_subject_combination(utme_subjects, required_utme)
    if not ok:
        eligible = False
        reasons.append(f'Missing UTME subjects: {missing}')

    ok2, reasons2 = validate_min_english_math(olevel_grades, course_requirements.get('min_english_math', 6))
    if not ok2:
        eligible = False
        reasons.extend(reasons2)

    ok3, reasons3 = validate_max_sittings(sittings, course_requirements.get('max_olevel_sittings', 2))
    if not ok3:
        eligible = False
        reasons.extend(reasons3)

    ok4, reasons4 = validate_olevel_credits(olevel_grades, course_requirements.get('min_olevel_credits', 5))
    if not ok4:
        eligible = False
        reasons.extend(reasons4)

    return {
        'eligible': eligible,
        'reasons': reasons,
        'summary': {
            'utme_subjects_present': parse_subjects(utme_subjects),
            'olevel_credits_count': count_credits(olevel_grades),
            'olevel_sittings': sittings
        }
    }
