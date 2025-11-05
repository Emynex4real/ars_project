#!/usr/bin/env python3
"""
Nigerian University Admission System - Performance Report Generator
Generates comprehensive model performance screenshots and reports
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_curve, roc_curve, auc, precision_score, recall_score, f1_score
import xgboost as xgb
import sys
import warnings
warnings.filterwarnings('ignore')

# Add current directory for imports
sys.path.append('.')
from ultimate_admission_system import UltimateAdmissionSystem

def generate_performance_report():
    print("NIGERIAN UNIVERSITY ADMISSION SYSTEM")
    print("GENERATING MODEL PERFORMANCE REPORT")
    print("=" * 50)
    
    # Load data
    print("Loading dataset...")
    df = pd.read_csv('data/nigerian_admissions_dataset_2022_2025_final.csv')
    print(f"Dataset: {df.shape[0]:,} students, {df.shape[1]} features")
    
    # Initialize system
    admission_system = UltimateAdmissionSystem()
    
    # Feature engineering
    print("Engineering features...")
    
    def validate_jamb_combination(row):
        course = row['preferred_course']
        subjects = str(row['utme_subjects']).split(',')
        subjects = [s.strip() for s in subjects if s.strip()]
        try:
            valid, _ = admission_system.validate_jamb_subjects(course, subjects)
            return 1 if valid else 0
        except:
            return 0
    
    df['valid_subject_combo'] = df.apply(validate_jamb_combination, axis=1)
    
    # O'Level processing
    grade_map = {'A1':6,'B2':5,'B3':4,'C4':3,'C5':2,'C6':1,'D7':0,'E8':0,'F9':0}
    grade_cols = [c for c in df.columns if '_grade' in c]
    
    for c in grade_cols:
        df[c] = df[c].astype(str).str.strip().map(grade_map).fillna(0).astype(int)
    
    df['o_level_total'] = df[grade_cols].sum(axis=1)
    
    # Additional features
    def get_course_cutoff(course):
        course_lower = course.lower()
        if 'medicine' in course_lower: return 280
        elif 'law' in course_lower: return 260
        elif 'engineering' in course_lower: return 240
        elif 'computer' in course_lower: return 225
        elif 'accounting' in course_lower: return 210
        elif 'education' in course_lower: return 160
        else: return 180
    
    df['course_cutoff'] = df['preferred_course'].apply(get_course_cutoff)
    df['above_cutoff'] = (df['utme_score'] >= df['course_cutoff']).astype(int)
    df['catchment_bonus'] = np.where(df['state_of_origin'].isin(['Lagos', 'Ogun']), 5, 0)
    
    # Competition index
    counts = df['preferred_course'].value_counts()
    df['competition_index'] = df['preferred_course'].map(counts)
    df['competition_index'] = (df['competition_index'] - df['competition_index'].min()) / (
        df['competition_index'].max() - df['competition_index'].min() + 1e-6)
    
    print(f"JAMB validation rate: {df['valid_subject_combo'].mean():.1%}")
    
    # Prepare ML data
    features = [
        'utme_score', 'o_level_total', 'catchment_bonus', 'competition_index',
        'valid_subject_combo', 'above_cutoff', 'course_cutoff',
        'english_language_grade', 'mathematics_grade', 'physics_grade',
        'chemistry_grade', 'biology_grade', 'geography_grade'
    ]
    
    available_features = [f for f in features if f in df.columns]
    X = df[available_features].copy()
    y = (df['actual_placement'] == 'Admitted').astype(int)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    
    # Train XGBoost
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"ACCURACY: {accuracy:.1%}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': available_features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Create comprehensive visualization
    plt.style.use('default')
    fig = plt.figure(figsize=(20, 15))
    fig.suptitle('NIGERIAN UNIVERSITY ADMISSION SYSTEM - MODEL PERFORMANCE REPORT', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # 1. Confusion Matrix
    plt.subplot(3, 4, 1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Admitted', 'Admitted'],
                yticklabels=['Not Admitted', 'Admitted'])
    plt.title('Confusion Matrix', fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 2. ROC Curve
    plt.subplot(3, 4, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve', fontweight='bold')
    plt.legend(loc="lower right")
    
    # 3. Feature Importance
    plt.subplot(3, 4, 3)
    top_features = feature_importance.head(8)
    plt.barh(range(len(top_features)), top_features['importance'], color='skyblue')
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title('Top 8 Feature Importance', fontweight='bold')
    plt.gca().invert_yaxis()
    
    # 4. Performance Metrics
    plt.subplot(3, 4, 4)
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    }
    plt.bar(metrics.keys(), metrics.values(), color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
    plt.title('Performance Metrics', fontweight='bold')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    for i, (k, v) in enumerate(metrics.items()):
        plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 5. UTME Score Distribution
    plt.subplot(3, 4, 5)
    plt.hist(df[df['actual_placement'] == 'Admitted']['utme_score'], bins=30, alpha=0.7, label='Admitted', color='green')
    plt.hist(df[df['actual_placement'] == 'Not Admitted']['utme_score'], bins=30, alpha=0.7, label='Not Admitted', color='red')
    plt.xlabel('UTME Score')
    plt.ylabel('Frequency')
    plt.title('UTME Score Distribution', fontweight='bold')
    plt.legend()
    
    # 6. Course Success Rates
    plt.subplot(3, 4, 6)
    course_success = df.groupby('preferred_course')['actual_placement'].apply(
        lambda x: (x == 'Admitted').mean()
    ).sort_values(ascending=False).head(8)
    plt.barh(range(len(course_success)), course_success.values, color='lightcoral')
    plt.yticks(range(len(course_success)), [c[:15] + '...' if len(c) > 15 else c for c in course_success.index])
    plt.xlabel('Success Rate')
    plt.title('Top 8 Course Success Rates', fontweight='bold')
    plt.gca().invert_yaxis()
    
    # 7. Prediction Distribution
    plt.subplot(3, 4, 7)
    plt.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, label='Not Admitted', color='red')
    plt.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, label='Admitted', color='green')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Frequency')
    plt.title('Prediction Probability Distribution', fontweight='bold')
    plt.legend()
    
    # 8. Precision-Recall Curve
    plt.subplot(3, 4, 8)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall_curve, precision_curve)
    plt.plot(recall_curve, precision_curve, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve', fontweight='bold')
    plt.legend()
    
    # 9-12. Algorithm Information
    plt.subplot(3, 4, (9, 12))
    plt.axis('off')
    info_text = f"""
🤖 ALGORITHM: XGBoost (Extreme Gradient Boosting)
📊 MODEL TYPE: Ensemble Learning - Gradient Boosting
🎯 OBJECTIVE: Binary Classification (Admitted/Not Admitted)

📈 PERFORMANCE SUMMARY:
   • Overall Accuracy: {accuracy:.1%}
   • Precision: {precision:.3f}
   • Recall: {recall:.3f}
   • F1-Score: {f1:.3f}
   • ROC-AUC: {roc_auc:.3f}

🔧 HYPERPARAMETERS:
   • n_estimators: 300
   • max_depth: 6
   • learning_rate: 0.1
   • subsample: 0.8
   • colsample_bytree: 0.8

📊 DATASET:
   • Total Students: {len(df):,}
   • Training Set: {len(X_train):,}
   • Test Set: {len(X_test):,}
   • Features: {len(available_features)}
   • Admission Rate: {(df['actual_placement'] == 'Admitted').mean():.1%}

🏆 TOP 3 IMPORTANT FEATURES:
   1. {feature_importance.iloc[0]['feature']}: {feature_importance.iloc[0]['importance']:.3f}
   2. {feature_importance.iloc[1]['feature']}: {feature_importance.iloc[1]['importance']:.3f}
   3. {feature_importance.iloc[2]['feature']}: {feature_importance.iloc[2]['importance']:.3f}

✅ JAMB VALIDATION: Updated with Mass Communication fix
✅ DATA COLLECTION: Active for continuous learning
✅ SYSTEM STATUS: Production ready
"""
    
    plt.text(0.05, 0.95, info_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    
    # Save high-resolution image
    plt.savefig('model_performance_report.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    # Save text summary
    summary = f"""
NIGERIAN UNIVERSITY ADMISSION SYSTEM - PERFORMANCE REPORT
========================================================

ALGORITHM: XGBoost (Extreme Gradient Boosting)
MODEL TYPE: Ensemble Learning - Binary Classification
DATASET: {len(df):,} Nigerian university applicants (2022-2025)

PERFORMANCE METRICS:
- Overall Accuracy: {accuracy:.1%}
- Precision: {precision:.3f}
- Recall: {recall:.3f}
- F1-Score: {f1:.3f}
- ROC-AUC: {roc_auc:.3f}

TOP FEATURES (by importance):
1. {feature_importance.iloc[0]['feature']}: {feature_importance.iloc[0]['importance']:.3f}
2. {feature_importance.iloc[1]['feature']}: {feature_importance.iloc[1]['importance']:.3f}
3. {feature_importance.iloc[2]['feature']}: {feature_importance.iloc[2]['importance']:.3f}

SYSTEM FEATURES:
✅ 50+ courses across all fields
✅ 10 major Nigerian universities
✅ Updated JAMB validation (Mass Communication fixed)
✅ Real-time admission prediction
✅ PDF report generation
✅ Continuous learning from user data

Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open('performance_summary.txt', 'w') as f:
        f.write(summary)
    
    print("\nPERFORMANCE REPORT COMPLETED!")
    print("Files generated:")
    print("   - model_performance_report.png (High-res screenshot)")
    print("   - performance_summary.txt (Text summary)")
    print("\nYou can now send the PNG file to show model performance!")

if __name__ == "__main__":
    generate_performance_report()