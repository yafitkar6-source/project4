#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
סקריפט מקיף לזיהוי בעיות קיימות וקלאסיות בנתונים
Comprehensive script for detecting existing and classic data problems
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')
import os
from collections import Counter

# הגדרת עברית
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

print("="*80)
print("ניתוח מקיף - בעיות קיימות וקלאסיות בנתונים")
print("Comprehensive Analysis - Existing and Classic Data Problems")
print("="*80)

# טעינת נתונים
print("\nטוען נתונים...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
validation_df = pd.read_csv('validation.csv')

all_data = pd.concat([train_df, test_df, validation_df], ignore_index=True)
print(f"סה\"כ רשומות: {len(all_data):,}")

# יצירת תיקיית פלט
os.makedirs('comprehensive_problems_analysis', exist_ok=True)

# רשימת כל הבעיות והפתרונות
all_problems = []
all_solutions = []

# ============================================================================
# 1. בעיות קלאסיות - ערכים חסרים (Missing Values)
# ============================================================================
print("\n" + "="*80)
print("1. בדיקת ערכים חסרים - MISSING VALUES")
print("="*80)

missing_analysis = all_data.isnull().sum()
missing_pct = (missing_analysis / len(all_data)) * 100

missing_issues = []
for col in all_data.columns:
    missing_count = missing_analysis[col]
    missing_percent = missing_pct[col]
    if missing_count > 0:
        severity = 'High' if missing_percent > 10 else 'Medium' if missing_percent > 5 else 'Low'
        missing_issues.append({
            'column': col,
            'count': missing_count,
            'percentage': missing_percent,
            'severity': severity
        })
        all_problems.append({
            'category': 'Missing Values',
            'issue': f'ערכים חסרים ב-{col}',
            'count': missing_count,
            'percentage': missing_percent,
            'severity': severity,
            'description': f'{missing_count:,} ערכים חסרים ({missing_percent:.2f}%) בעמודה {col}'
        })
        print(f"  ⚠️  {col}: {missing_count:,} ({missing_percent:.2f}%) - {severity}")

if len(missing_issues) == 0:
    print("  ✓ אין ערכים חסרים")
else:
    all_solutions.append({
        'problem': 'ערכים חסרים',
        'solutions': [
            '1. השלמה (Imputation):',
            '   - מספריים: mean, median, mode',
            '   - קטגוריאליים: mode או "Unknown"',
            '   - רצפים: בדוק אם זה תקין ביולוגית',
            '',
            '2. הסרה:',
            '   - אם אחוז החסרים נמוך (<5%): df.dropna()',
            '   - אם אחוז גבוה: בדוק אם העמודה חשובה',
            '',
            '3. קוד לדוגמה:',
            '   from sklearn.impute import SimpleImputer',
            '   imputer = SimpleImputer(strategy="mean")  # או "median", "most_frequent"',
            '   df[col] = imputer.fit_transform(df[[col]])'
        ]
    })

# ============================================================================
# 2. בעיות קלאסיות - רשומות כפולות (Duplicates)
# ============================================================================
print("\n" + "="*80)
print("2. בדיקת רשומות כפולות - DUPLICATES")
print("="*80)

# כפילויות מדויקות
exact_duplicates = all_data.duplicated().sum()
print(f"  כפילויות מדויקות: {exact_duplicates:,}")

if exact_duplicates > 0:
    all_problems.append({
        'category': 'Duplicates',
        'issue': 'רשומות כפולות מדויקות',
        'count': exact_duplicates,
        'severity': 'Medium',
        'description': f'{exact_duplicates:,} רשומות זהות לחלוטין'
    })
    print(f"  ⚠️  נמצאו {exact_duplicates:,} רשומות כפולות מדויקות")
    all_solutions.append({
        'problem': 'רשומות כפולות',
        'solutions': [
            '1. הסרת כפילויות:',
            '   df_clean = df.drop_duplicates()',
            '',
            '2. שמירת כפילויות (אם רלוונטי):',
            '   df_clean = df.drop_duplicates(keep="first")  # או "last"',
            '',
            '3. בדיקת כפילויות בעמודות ספציפיות:',
            '   duplicates = df.duplicated(subset=["NCBIGeneID", "Symbol"])'
        ]
    })
else:
    print("  ✓ אין רשומות כפולות מדויקות")

# כפילויות בעמודות מפתח
key_columns = ['NCBIGeneID', 'Symbol', 'NucleotideSequence']
for col in key_columns:
    if col in all_data.columns:
        duplicates = all_data[col].duplicated().sum()
        unique_count = all_data[col].nunique()
        if duplicates > 0:
            print(f"  {col}: {duplicates:,} כפילויות מתוך {len(all_data):,} רשומות")
            if col == 'NCBIGeneID' and duplicates > len(all_data) * 0.1:
                all_problems.append({
                    'category': 'Duplicates',
                    'issue': f'כפילויות ב-{col}',
                    'count': duplicates,
                    'severity': 'Medium',
                    'description': f'אותו {col} מופיע מספר פעמים - ייתכן שיש גרסאות שונות'
                })

# ============================================================================
# 3. בעיות קלאסיות - ערכים חריגים (Outliers)
# ============================================================================
print("\n" + "="*80)
print("3. זיהוי ערכים חריגים - OUTLIERS")
print("="*80)

# חישוב אורך רצף
sequences_clean = all_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
all_data['SequenceLength'] = sequences_clean.str.len()

def detect_outliers_iqr(data, column):
    """זיהוי outliers בשיטת IQR"""
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers, lower_bound, upper_bound, Q1, Q3, IQR

outliers_seq, lower_seq, upper_seq, Q1_seq, Q3_seq, IQR_seq = detect_outliers_iqr(all_data, 'SequenceLength')
outlier_count = len(outliers_seq)
outlier_pct = (outlier_count / len(all_data)) * 100

print(f"  אורך רצף - סטטיסטיקה:")
print(f"    Q1: {Q1_seq:.0f}, Q3: {Q3_seq:.0f}, IQR: {IQR_seq:.0f}")
print(f"    גבולות: [{lower_seq:.0f}, {upper_seq:.0f}]")
print(f"    Min: {all_data['SequenceLength'].min()}, Max: {all_data['SequenceLength'].max()}")
print(f"    Mean: {all_data['SequenceLength'].mean():.2f}, Median: {all_data['SequenceLength'].median():.2f}")
print(f"    Outliers: {outlier_count:,} ({outlier_pct:.2f}%)")

if outlier_count > 0:
    severity = 'High' if outlier_pct > 10 else 'Medium' if outlier_pct > 5 else 'Low'
    all_problems.append({
        'category': 'Outliers',
        'issue': 'ערכים חריגים באורך רצף',
        'count': outlier_count,
        'percentage': outlier_pct,
        'severity': severity,
        'description': f'{outlier_count:,} רצפים באורכים חריגים ({outlier_pct:.2f}%)'
    })
    all_solutions.append({
        'problem': 'ערכים חריגים',
        'solutions': [
            '1. Capping (הגבלת ערכים קיצוניים):',
            '   Q1 = df["SequenceLength"].quantile(0.25)',
            '   Q3 = df["SequenceLength"].quantile(0.75)',
            '   IQR = Q3 - Q1',
            '   lower_bound = Q1 - 1.5 * IQR',
            '   upper_bound = Q3 + 1.5 * IQR',
            '   df["SequenceLength"] = df["SequenceLength"].clip(lower_bound, upper_bound)',
            '',
            '2. הסרה (אם לא ביולוגית משמעותיים):',
            '   df_clean = df[(df["SequenceLength"] >= lower_bound) &',
            '                 (df["SequenceLength"] <= upper_bound)]',
            '',
            '3. Log Transformation (אם יש skewness):',
            '   df["SequenceLength_log"] = np.log1p(df["SequenceLength"])',
            '',
            '4. Z-score method:',
            '   from scipy import stats',
            '   z_scores = np.abs(stats.zscore(df["SequenceLength"]))',
            '   df_clean = df[z_scores < 3]  # הסרת outliers עם |z| > 3'
        ]
    })

# בדיקת Skewness
skewness = all_data['SequenceLength'].skew()
print(f"  Skewness: {skewness:.2f}")
if abs(skewness) > 1:
    all_problems.append({
        'category': 'Distribution',
        'issue': 'התפלגות לא סימטרית (Skewness)',
        'severity': 'Medium',
        'description': f'Skewness = {skewness:.2f} - התפלגות מוטה'
    })

# ============================================================================
# 4. בעיות קלאסיות - אי-איזון במחלקות (Class Imbalance)
# ============================================================================
print("\n" + "="*80)
print("4. ניתוח אי-איזון במחלקות - CLASS IMBALANCE")
print("="*80)

gene_type_counts = all_data['GeneType'].value_counts()
max_class = gene_type_counts.max()
min_class = gene_type_counts.min()
imbalance_ratio = max_class / min_class

print(f"  התפלגות מחלקות:")
for gene_type, count in gene_type_counts.items():
    pct = (count / len(all_data)) * 100
    print(f"    {gene_type}: {count:,} ({pct:.2f}%)")

print(f"\n  יחס אי-איזון: {imbalance_ratio:.2f}:1")
print(f"    מחלקה גדולה: {gene_type_counts.idxmax()} ({max_class:,})")
print(f"    מחלקה קטנה: {gene_type_counts.idxmin()} ({min_class:,})")

if imbalance_ratio > 10:
    severity = 'High'
    print(f"  ⚠️  אי-איזון חמור!")
elif imbalance_ratio > 5:
    severity = 'Medium'
    print(f"  ⚠️  אי-איזון בינוני")
else:
    severity = 'Low'
    print(f"  ✓ איזון יחסית טוב")

all_problems.append({
    'category': 'Class Imbalance',
    'issue': 'אי-איזון במחלקות',
    'ratio': imbalance_ratio,
    'severity': severity,
    'description': f'יחס של {imbalance_ratio:.2f}:1 בין המחלקה הגדולה לקטנה'
})

all_solutions.append({
    'problem': 'אי-איזון במחלקות',
    'solutions': [
        '1. Class Weights (הכי פשוט ויעיל):',
        '   from sklearn.utils.class_weight import compute_class_weight',
        '   class_weights = compute_class_weight("balanced",',
        '                                         classes=np.unique(y_train),',
        '                                         y=y_train)',
        '   class_weight_dict = dict(zip(np.unique(y_train), class_weights))',
        '   model = RandomForestClassifier(class_weight=class_weight_dict)',
        '',
        '2. SMOTE - Synthetic Minority Oversampling:',
        '   from imblearn.over_sampling import SMOTE',
        '   smote = SMOTE(random_state=42, k_neighbors=5)',
        '   X_resampled, y_resampled = smote.fit_resample(X_train, y_train)',
        '',
        '3. Undersampling של מחלקות רוב:',
        '   from imblearn.under_sampling import RandomUnderSampler',
        '   undersampler = RandomUnderSampler(random_state=42)',
        '   X_resampled, y_resampled = undersampler.fit_resample(X_train, y_train)',
        '',
        '4. Stratified Sampling (לחלוקת train/test):',
        '   from sklearn.model_selection import train_test_split',
        '   X_train, X_test, y_train, y_test = train_test_split(',
        '       X, y, test_size=0.2, stratify=y, random_state=42)',
        '',
        '5. Focal Loss (למודלים עמוקים):',
        '   משקל גבוה יותר לדוגמאות קשות לניבוי'
    ]
})

# ============================================================================
# 5. בעיות קלאסיות - משתנים מיותרים (Redundant Variables)
# ============================================================================
print("\n" + "="*80)
print("5. זיהוי משתנים מיותרים - REDUNDANT VARIABLES")
print("="*80)

redundant_vars = []

# בדיקת Index
if 'Index' in all_data.columns:
    index_col = all_data['Index']
    is_sequential = (index_col.diff().dropna() == 1).all()
    is_unique = index_col.is_unique
    if is_sequential and is_unique:
        redundant_vars.append('Index')
        all_problems.append({
            'category': 'Redundant Variables',
            'issue': 'Index מיותר',
            'severity': 'High',
            'description': 'עמודת Index היא מספרים רציפים בלבד - לא מוסיפה מידע'
        })
        print("  ⚠️  Index מיותר - הסר!")

# בדיקת GeneGroupMethod
if 'GeneGroupMethod' in all_data.columns:
    method_counts = all_data['GeneGroupMethod'].value_counts()
    unique_count = len(method_counts)
    if unique_count == 1:
        redundant_vars.append('GeneGroupMethod')
        all_problems.append({
            'category': 'Redundant Variables',
            'issue': 'GeneGroupMethod מיותר',
            'severity': 'High',
            'description': f'כל הרשומות זהות: {method_counts.index[0]}'
        })
        print(f"  ⚠️  GeneGroupMethod מיותר - כל הרשומות: {method_counts.index[0]}")

if len(redundant_vars) > 0:
    all_solutions.append({
        'problem': 'משתנים מיותרים',
        'solutions': [
            '1. הסרת משתנים מיותרים:',
            f'   df_clean = df.drop({redundant_vars}, axis=1)',
            '',
            '2. בדיקת משתנים נוספים:',
            '   - משתנים עם שונות 0 (קבועים)',
            '   - משתנים עם קורלציה מושלמת (r=1.0)',
            '   - משתנים שניתן לגזור מאחרים'
        ]
    })
else:
    print("  ✓ לא נמצאו משתנים מיותרים ברורים")

# ============================================================================
# 6. בעיות קלאסיות - עקביות נתונים (Data Consistency)
# ============================================================================
print("\n" + "="*80)
print("6. בדיקת עקביות נתונים - DATA CONSISTENCY")
print("="*80)

# בדיקת עקביות רצף
all_data['A_count'] = sequences_clean.str.count('A')
all_data['T_count'] = sequences_clean.str.count('T')
all_data['G_count'] = sequences_clean.str.count('G')
all_data['C_count'] = sequences_clean.str.count('C')
all_data['Nucleotide_sum'] = all_data['A_count'] + all_data['T_count'] + all_data['G_count'] + all_data['C_count']
all_data['Length_match'] = (all_data['Nucleotide_sum'] == all_data['SequenceLength'])

mismatch_count = (~all_data['Length_match']).sum()
mismatch_pct = (mismatch_count / len(all_data)) * 100

print(f"  עקביות אורך רצף:")
print(f"    תואם: {(all_data['Length_match'].sum()):,} ({100-mismatch_pct:.2f}%)")
print(f"    לא תואם: {mismatch_count:,} ({mismatch_pct:.2f}%)")

if mismatch_count > 0:
    all_problems.append({
        'category': 'Data Consistency',
        'issue': 'אי-עקביות באורך רצף',
        'count': mismatch_count,
        'percentage': mismatch_pct,
        'severity': 'Medium' if mismatch_pct > 1 else 'Low',
        'description': f'{mismatch_count:,} רצפים עם נוקלאוטידים לא סטנדרטיים (N, R, Y, וכו\')'
    })
    all_solutions.append({
        'problem': 'אי-עקביות ברצפים',
        'solutions': [
            '1. בדיקת נוקלאוטידים לא סטנדרטיים:',
            '   sequences_clean = df["NucleotideSequence"].str.replace("<", "").str.replace(">", "")',
            '   non_standard = sequences_clean.str.contains("[^ATGC]", regex=True)',
            '',
            '2. אפשרויות טיפול:',
            '   - הסרה: df_clean = df[~non_standard]',
            '   - החלפה: df["NucleotideSequence"] = df["NucleotideSequence"].str.replace("N", "A")',
            '   - שמירה: אם זה תקין ביולוגית (N = unknown nucleotide)'
        ]
    })

# בדיקת Symbol-Description consistency
if 'Symbol' in all_data.columns and 'Description' in all_data.columns:
    symbol_to_desc = all_data.groupby('Symbol')['Description'].nunique()
    conflicting_symbols = symbol_to_desc[symbol_to_desc > 1]
    if len(conflicting_symbols) == 0:
        print("  ⚠️  Symbol קובע יחידית את Description - Description מיותר")
        all_problems.append({
            'category': 'Data Consistency',
            'issue': 'Description מיותר',
            'severity': 'Low',
            'description': 'Symbol קובע יחידית את Description - ניתן לגזור אחד מהשני'
        })

# ============================================================================
# 7. בעיות קלאסיות - Data Leakage
# ============================================================================
print("\n" + "="*80)
print("7. בדיקת Data Leakage - דליפת מידע")
print("="*80)

leakage_issues = []

# בדיקת קשר בין Symbol ל-GeneType
if 'Symbol' in all_data.columns and 'GeneType' in all_data.columns:
    # בדיקת תבניות ב-Symbol
    symbol_patterns = {
        'LOC': all_data['Symbol'].str.startswith('LOC').sum(),
        'MIR': all_data['Symbol'].str.startswith('MIR').sum(),
        'RN': all_data['Symbol'].str.startswith('RN').sum(),
    }
    
    # בדיקת קשר בין תבניות ל-GeneType
    for pattern, count in symbol_patterns.items():
        if count > 0:
            pattern_data = all_data[all_data['Symbol'].str.startswith(pattern)]
            if len(pattern_data) > 0:
                gene_type_dist = pattern_data['GeneType'].value_counts(normalize=True)
                dominant_type = gene_type_dist.idxmax()
                dominant_pct = gene_type_dist.max() * 100
                
                if dominant_pct > 80:
                    leakage_issues.append({
                        'pattern': pattern,
                        'gene_type': dominant_type,
                        'percentage': dominant_pct,
                        'count': count
                    })
                    print(f"  ⚠️  Symbol מתחיל ב-{pattern} → {dominant_pct:.1f}% הם {dominant_type}")

if len(leakage_issues) > 0:
    all_problems.append({
        'category': 'Data Leakage',
        'issue': 'דליפת מידע - Symbol מגלה GeneType',
        'severity': 'High',
        'description': 'תבניות ב-Symbol מנבאות את GeneType - זה עלול לגרום ל-overfitting'
    })
    all_solutions.append({
        'problem': 'Data Leakage',
        'solutions': [
            '1. הסרת משתנים דולפים:',
            '   - אם Symbol מגלה את GeneType, שקול להסיר אותו',
            '   - או להשתמש בו כ-feature (אם זה מידע לגיטימי)',
            '',
            '2. בדיקת Description:',
            '   - בדוק אם Description מכיל מילים שמגלות את GeneType',
            '   - אם כן, הסר או נקה את המילים הללו',
            '',
            '3. Feature Engineering זהיר:',
            '   - אל תיצור features שמבוססים על ה-target',
            '   - בדוק קורלציות גבוהות בין features ל-target'
        ]
    })

# ============================================================================
# 8. בעיות קלאסיות - Multicollinearity
# ============================================================================
print("\n" + "="*80)
print("8. בדיקת Multicollinearity - קורלציות גבוהות")
print("="*80)

# יצירת features מספריים
numerical_cols = ['SequenceLength', 'A_count', 'T_count', 'G_count', 'C_count']
numerical_cols = [col for col in numerical_cols if col in all_data.columns]

if len(numerical_cols) > 1:
    corr_matrix = all_data[numerical_cols].corr()
    
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            col1 = corr_matrix.columns[i]
            col2 = corr_matrix.columns[j]
            corr_val = corr_matrix.iloc[i, j]
            
            if abs(corr_val) > 0.95:
                high_corr_pairs.append((col1, col2, corr_val))
    
    if len(high_corr_pairs) > 0:
        print(f"  קורלציות גבוהות מאוד (|r| > 0.95): {len(high_corr_pairs)}")
        for col1, col2, corr in high_corr_pairs[:5]:
            print(f"    {col1} <-> {col2}: {corr:.4f}")
        
        all_problems.append({
            'category': 'Multicollinearity',
            'issue': 'קורלציות גבוהות מאוד',
            'count': len(high_corr_pairs),
            'severity': 'Medium',
            'description': f'{len(high_corr_pairs)} זוגות משתנים עם קורלציה > 0.95'
        })
        all_solutions.append({
            'problem': 'Multicollinearity',
            'solutions': [
                '1. הסרת משתנים קורלטיביים:',
                '   - הסר אחד מהמשתנים עם קורלציה מושלמת',
                '   - שמור את המשתנה החשוב יותר',
                '',
                '2. PCA (Principal Component Analysis):',
                '   from sklearn.decomposition import PCA',
                '   pca = PCA(n_components=0.95)  # שומר 95% מה-variance',
                '   X_pca = pca.fit_transform(X)',
                '',
                '3. VIF (Variance Inflation Factor):',
                '   from statsmodels.stats.outliers_influence import variance_inflation_factor',
                '   - VIF > 10 = multicollinearity גבוה',
                '   - הסר משתנים עם VIF גבוה'
            ]
        })
    else:
        print("  ✓ אין קורלציות גבוהות מאוד")

# ============================================================================
# 9. בעיות קלאסיות - בעיות פורמט (Format Issues)
# ============================================================================
print("\n" + "="*80)
print("9. בדיקת בעיות פורמט - FORMAT ISSUES")
print("="*80)

format_issues = []

# בדיקת סוגריים זוויתיים ברצפים
if 'NucleotideSequence' in all_data.columns:
    sequences_with_brackets = all_data['NucleotideSequence'].str.contains('^<.*>$', regex=True).sum()
    total_sequences = len(all_data)
    bracket_pct = (sequences_with_brackets / total_sequences) * 100
    
    print(f"  רצפים עם סוגריים זוויתיים: {sequences_with_brackets:,} ({bracket_pct:.2f}%)")
    
    if sequences_with_brackets < total_sequences:
        format_issues.append('Inconsistent bracket format')
        all_problems.append({
            'category': 'Format Issues',
            'issue': 'פורמט לא עקבי ברצפים',
            'severity': 'Low',
            'description': 'חלק מהרצפים עם סוגריים וחלק בלי'
        })

# בדיקת תווים לא תקינים
if 'NucleotideSequence' in all_data.columns:
    sample_size = min(1000, len(all_data))
    invalid_chars = set()
    for seq in all_data['NucleotideSequence'].head(sample_size):
        seq_clean = seq.replace('<', '').replace('>', '')
        invalid = set(seq_clean.upper()) - set('ATGC')
        invalid_chars.update(invalid)
    
    if invalid_chars:
        print(f"  תווים לא סטנדרטיים שנמצאו: {sorted(invalid_chars)}")
        all_problems.append({
            'category': 'Format Issues',
            'issue': 'נוקלאוטידים לא סטנדרטיים',
            'severity': 'Low',
            'description': f'תווים: {sorted(invalid_chars)} - ייתכן שזה תקין ביולוגית (N=unknown)'
        })

if len(format_issues) > 0:
    all_solutions.append({
        'problem': 'בעיות פורמט',
        'solutions': [
            '1. ניקוי סוגריים זוויתיים:',
            '   df["NucleotideSequence"] = df["NucleotideSequence"].str.replace("<", "").str.replace(">", "")',
            '',
            '2. טיפול בנוקלאוטידים לא סטנדרטיים:',
            '   - אם N = unknown: החלף ל-A או הסר',
            '   - אם R, Y, וכו\' = ambiguous: החלף או הסר',
            '',
            '3. אימות פורמט:',
            '   valid_pattern = re.compile("^[ATGC]+$", re.IGNORECASE)',
            '   df["is_valid"] = df["NucleotideSequence"].str.match(valid_pattern)'
        ]
    })
else:
    print("  ✓ אין בעיות פורמט משמעותיות")

# ============================================================================
# 10. בעיות קלאסיות - בעיות Scaling/Normalization
# ============================================================================
print("\n" + "="*80)
print("10. בדיקת צורך ב-Scaling/Normalization")
print("="*80)

if 'SequenceLength' in all_data.columns:
    seq_mean = all_data['SequenceLength'].mean()
    seq_std = all_data['SequenceLength'].std()
    seq_range = all_data['SequenceLength'].max() - all_data['SequenceLength'].min()
    
    print(f"  SequenceLength:")
    print(f"    Mean: {seq_mean:.2f}, Std: {seq_std:.2f}")
    print(f"    Range: [{all_data['SequenceLength'].min()}, {all_data['SequenceLength'].max()}]")
    print(f"    CV (Coefficient of Variation): {(seq_std/seq_mean)*100:.2f}%")
    
    if seq_range > seq_mean * 10:
        all_problems.append({
            'category': 'Scaling',
            'issue': 'צורך ב-Scaling',
            'severity': 'Medium',
            'description': 'טווח גדול של ערכים - מודלים רגישים לסקלה יושפעו'
        })
        all_solutions.append({
            'problem': 'Scaling/Normalization',
            'solutions': [
                '1. StandardScaler (Z-score normalization):',
                '   from sklearn.preprocessing import StandardScaler',
                '   scaler = StandardScaler()',
                '   X_scaled = scaler.fit_transform(X[["SequenceLength"]])',
                '',
                '2. MinMaxScaler (0-1 normalization):',
                '   from sklearn.preprocessing import MinMaxScaler',
                '   scaler = MinMaxScaler()',
                '   X_scaled = scaler.fit_transform(X[["SequenceLength"]])',
                '',
                '3. RobustScaler (עמיד ל-outliers):',
                '   from sklearn.preprocessing import RobustScaler',
                '   scaler = RobustScaler()',
                '   X_scaled = scaler.fit_transform(X[["SequenceLength"]])',
                '',
                '4. הערה:',
                '   - Random Forest לא דורש scaling',
                '   - Neural Networks, SVM, KNN דורשים scaling'
            ]
        })

# ============================================================================
# 11. בעיות קלאסיות - בעיות Encoding
# ============================================================================
print("\n" + "="*80)
print("11. בדיקת צורך ב-Encoding")
print("="*80)

if 'GeneType' in all_data.columns:
    unique_types = all_data['GeneType'].nunique()
    print(f"  GeneType: {unique_types} ערכים ייחודיים")
    print(f"    ערכים: {list(all_data['GeneType'].unique())}")
    
    all_solutions.append({
        'problem': 'Encoding של משתנים קטגוריאליים',
        'solutions': [
            '1. Label Encoding (למשתנה target):',
            '   from sklearn.preprocessing import LabelEncoder',
            '   label_encoder = LabelEncoder()',
            '   y_encoded = label_encoder.fit_transform(y)',
            '',
            '2. One-Hot Encoding (למשתנים קטגוריאליים ב-features):',
            '   from sklearn.preprocessing import OneHotEncoder',
            '   onehot = OneHotEncoder(sparse=False, drop="first")',
            '   X_onehot = onehot.fit_transform(X[["categorical_col"]])',
            '',
            '3. Target Encoding (למשתנים קטגוריאליים רבים):',
            '   - מחליף כל קטגוריה בממוצע ה-target שלה',
            '   - שימושי כשיש הרבה קטגוריות'
        ]
    })

# ============================================================================
# 12. בעיות קלאסיות - Data Drift בין Datasets
# ============================================================================
print("\n" + "="*80)
print("12. בדיקת Data Drift בין Datasets")
print("="*80)

# השוואת התפלגות GeneType
train_dist = train_df['GeneType'].value_counts(normalize=True).sort_index()
test_dist = test_df['GeneType'].value_counts(normalize=True).sort_index()
val_dist = validation_df['GeneType'].value_counts(normalize=True).sort_index()

drift_detected = False
for gene_type in train_dist.index:
    train_pct = train_dist[gene_type] * 100
    test_pct = test_dist.get(gene_type, 0) * 100
    val_pct = val_dist.get(gene_type, 0) * 100
    
    diff_test = abs(train_pct - test_pct)
    diff_val = abs(train_pct - val_pct)
    
    if diff_test > 5 or diff_val > 5:
        drift_detected = True
        print(f"  ⚠️  {gene_type}: Train={train_pct:.1f}%, Test={test_pct:.1f}%, Val={val_pct:.1f}%")

if drift_detected:
    all_problems.append({
        'category': 'Data Drift',
        'issue': 'הבדלים בהתפלגות בין datasets',
        'severity': 'High',
        'description': 'התפלגות GeneType שונה בין train/test/validation - עלול להשפיע על ביצועים'
    })
    all_solutions.append({
        'problem': 'Data Drift',
        'solutions': [
            '1. Stratified Split:',
            '   from sklearn.model_selection import train_test_split',
            '   X_train, X_test, y_train, y_test = train_test_split(',
            '       X, y, test_size=0.2, stratify=y, random_state=42)',
            '',
            '2. בדיקת התפלגות features:',
            '   - השווה ממוצעים וסטיות תקן',
            '   - בדוק אם יש שונות גדולה',
            '',
            '3. Re-sampling:',
            '   - אם יש drift, שקול ליצור מחדש את החלוקה'
        ]
    })
else:
    print("  ✓ התפלגות דומה בין datasets")

# ============================================================================
# יצירת דוח מקיף
# ============================================================================
print("\n" + "="*80)
print("יצירת דוח מקיף - GENERATING COMPREHENSIVE REPORT")
print("="*80)

report = []
report.append("# דוח מקיף - בעיות קיימות וקלאסיות בנתונים\n\n")
report.append("## סיכום ביצוע\n\n")
report.append(f"- **תאריך ניתוח**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
report.append(f"- **סה\"כ רשומות**: {len(all_data):,}\n")
report.append(f"- **מספר בעיות שזוהו**: {len(all_problems)}\n\n")

# קיבוץ בעיות לפי קטגוריה
categories = {}
for problem in all_problems:
    cat = problem['category']
    if cat not in categories:
        categories[cat] = []
    categories[cat].append(problem)

# דירוג לפי חומרה
severity_order = {'High': 3, 'Medium': 2, 'Low': 1}

report.append("## בעיות לפי קטגוריה וחומרה\n\n")

for severity_level in ['High', 'Medium', 'Low']:
    report.append(f"### בעיות חומרה {severity_level}\n\n")
    
    found_any = False
    for cat in sorted(categories.keys()):
        cat_problems = [p for p in categories[cat] if p.get('severity') == severity_level]
        if len(cat_problems) > 0:
            found_any = True
            report.append(f"#### {cat}\n\n")
            for idx, problem in enumerate(cat_problems, 1):
                report.append(f"{idx}. **{problem['issue']}**\n")
                report.append(f"   - {problem['description']}\n")
                if 'count' in problem:
                    report.append(f"   - כמות: {problem['count']:,}\n")
                if 'percentage' in problem:
                    report.append(f"   - אחוז: {problem['percentage']:.2f}%\n")
                if 'ratio' in problem:
                    report.append(f"   - יחס: {problem['ratio']:.2f}:1\n")
                report.append("\n")
    
    if not found_any:
        report.append("לא נמצאו בעיות ברמת חומרה זו.\n\n")

# פתרונות
report.append("## פתרונות מומלצים\n\n")

for sol in all_solutions:
    report.append(f"### {sol['problem']}\n\n")
    for line in sol['solutions']:
        report.append(f"{line}\n")
    report.append("\n")

# קוד מקיף לניקוי נתונים
report.append("## קוד מקיף לניקוי נתונים\n\n")
report.append("```python\n")
report.append("import pandas as pd\n")
report.append("import numpy as np\n")
report.append("from sklearn.preprocessing import StandardScaler, LabelEncoder\n")
report.append("from sklearn.utils.class_weight import compute_class_weight\n")
report.append("from imblearn.over_sampling import SMOTE\n")
report.append("from sklearn.model_selection import train_test_split\n\n")

report.append("def comprehensive_data_cleaning(df):\n")
report.append("    \"\"\"ניקוי מקיף של נתונים\"\"\"\n")
report.append("    df_clean = df.copy()\n\n")
report.append("    # 1. הסרת משתנים מיותרים\n")
report.append("    redundant_cols = ['Index', 'GeneGroupMethod']\n")
report.append("    df_clean = df_clean.drop([col for col in redundant_cols if col in df_clean.columns], axis=1)\n\n")
report.append("    # 2. ניקוי רצפי DNA\n")
report.append("    df_clean['NucleotideSequence'] = df_clean['NucleotideSequence'].str.replace('<', '').str.replace('>', '')\n\n")
report.append("    # 3. יצירת features נגזרים\n")
report.append("    df_clean['SequenceLength'] = df_clean['NucleotideSequence'].str.len()\n")
report.append("    df_clean['A_count'] = df_clean['NucleotideSequence'].str.count('A')\n")
report.append("    df_clean['T_count'] = df_clean['NucleotideSequence'].str.count('T')\n")
report.append("    df_clean['G_count'] = df_clean['NucleotideSequence'].str.count('G')\n")
report.append("    df_clean['C_count'] = df_clean['NucleotideSequence'].str.count('C')\n")
report.append("    df_clean['GC_content'] = (df_clean['G_count'] + df_clean['C_count']) / df_clean['SequenceLength'] * 100\n\n")
report.append("    # 4. טיפול בערכים חריגים (Capping)\n")
report.append("    Q1 = df_clean['SequenceLength'].quantile(0.25)\n")
report.append("    Q3 = df_clean['SequenceLength'].quantile(0.75)\n")
report.append("    IQR = Q3 - Q1\n")
report.append("    lower_bound = Q1 - 1.5 * IQR\n")
report.append("    upper_bound = Q3 + 1.5 * IQR\n")
report.append("    df_clean['SequenceLength'] = df_clean['SequenceLength'].clip(lower_bound, upper_bound)\n\n")
report.append("    # 5. הסרת רשומות כפולות\n")
report.append("    df_clean = df_clean.drop_duplicates()\n\n")
report.append("    # 6. הסרת ערכים חסרים\n")
report.append("    df_clean = df_clean.dropna()\n\n")
report.append("    return df_clean\n\n")

report.append("def handle_class_imbalance(X, y, method='class_weights'):\n")
report.append("    \"\"\"טיפול באי-איזון במחלקות\"\"\"\n")
report.append("    if method == 'class_weights':\n")
report.append("        class_weights = compute_class_weight('balanced',\n")
report.append("                                            classes=np.unique(y),\n")
report.append("                                            y=y)\n")
report.append("        class_weight_dict = dict(zip(np.unique(y), class_weights))\n")
report.append("        return X, y, class_weight_dict\n")
report.append("    elif method == 'smote':\n")
report.append("        smote = SMOTE(random_state=42, k_neighbors=5)\n")
report.append("        X_resampled, y_resampled = smote.fit_resample(X, y)\n")
report.append("        return X_resampled, y_resampled, None\n")
report.append("    return X, y, None\n\n")

report.append("# שימוש:\n")
report.append("# df_clean = comprehensive_data_cleaning(df)\n")
report.append("# X_train, X_test, y_train, y_test = train_test_split(\n")
report.append("#     X, y, test_size=0.2, stratify=y, random_state=42)\n")
report.append("# X_train, y_train, class_weights = handle_class_imbalance(X_train, y_train)\n")
report.append("```\n\n")

# המלצות לפי עדיפות
report.append("## המלצות לפי סדר עדיפות\n\n")

report.append("### עדיפות גבוהה (חובה) 🔴\n\n")
high_priority = [p for p in all_problems if p.get('severity') == 'High']
for idx, problem in enumerate(high_priority[:5], 1):
    report.append(f"{idx}. **{problem['issue']}** - {problem['description']}\n")

report.append("\n### עדיפות בינונית (מומלץ) 🟡\n\n")
medium_priority = [p for p in all_problems if p.get('severity') == 'Medium']
for idx, problem in enumerate(medium_priority[:5], 1):
    report.append(f"{idx}. **{problem['issue']}** - {problem['description']}\n")

report.append("\n### עדיפות נמוכה (אופציונלי) 🟢\n\n")
low_priority = [p for p in all_problems if p.get('severity') == 'Low']
for idx, problem in enumerate(low_priority[:5], 1):
    report.append(f"{idx}. **{problem['issue']}** - {problem['description']}\n")

# שמירת דוח
with open('comprehensive_problems_analysis/comprehensive_problems_report.md', 'w', encoding='utf-8') as f:
    f.write(''.join(report))

print("\n   ✓ נשמר: comprehensive_problems_analysis/comprehensive_problems_report.md")

# ============================================================================
# סיכום
# ============================================================================
print("\n" + "="*80)
print("סיום ניתוח - ANALYSIS COMPLETE")
print("="*80)

high_count = len([p for p in all_problems if p.get('severity') == 'High'])
medium_count = len([p for p in all_problems if p.get('severity') == 'Medium'])
low_count = len([p for p in all_problems if p.get('severity') == 'Low'])

print(f"\nסיכום:")
print(f"  - סה\"כ בעיות: {len(all_problems)}")
print(f"    * חומרה גבוהה: {high_count}")
print(f"    * חומרה בינונית: {medium_count}")
print(f"    * חומרה נמוכה: {low_count}")
print(f"\nקבצים שנוצרו:")
print(f"  1. comprehensive_problems_analysis/comprehensive_problems_report.md")
print("\n" + "="*80)

