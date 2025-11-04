# ARS Architecture

## Data Flow
User → Streamlit → Rules (JAMB check) → ML (XGBoost) → Two-Tower (Recs) → Output

## Components
- **Rules Engine**: Hard JAMB logic (subjects, cutoffs)
- **XGBoost**: Predict admission probability
- **Two-Tower**: Recommend related courses (user ↔ course embeddings)
- **Streamlit**: UI + PDF reports
- **MLflow**: Track models
- **Airflow**: Weekly retrain (future)

## Scalability
- Local → Vercel (Streamlit) → AWS (API)
- Batch mode for schools