# ARS Requirements

## Core Features
1. **Eligibility Check** → JAMB score + O'Level + Subject Combo
2. **Alternative Recommendations** → Related courses if ineligible
3. **Ineligibility Explanation** → Clear reasons (e.g., "No Physics")
4. **No Preferred Course** → Suggest based on strengths

## Nigerian Context
- JAMB UTME (0–400)
- O'Level: A1=6, F9=0
- Catchment Area Bonus (+5–10 points)
- Post-UTME Support
- Course Competitiveness (e.g., Medicine > Nursing)

## ML Goals
- Rule-based → Learnable (XGBoost + Two-Tower)
- 85%+ accuracy on 2022–2025 data
- Continuous learning from new students