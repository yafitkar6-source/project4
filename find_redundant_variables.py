#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
סקריפט מקיף לזיהוי קורלציות ומשתנים מיותרים
Comprehensive script for finding correlations and redundant variables
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')
import os

# הגדרת עברית
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

print("="*80)
print("ניתוח קורלציות ומשתנים מיותרים - Correlation & Redundancy Analysis")
print("="*80)

# טעינת נתונים
print("\nטוען נתונים...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
validation_df = pd.read_csv('validation.csv')

# שילוב כל הנתונים
all_data = pd.concat([train_df, test_df, validation_df], ignore_index=True)
print(f"סה\"כ רשומות: {len(all_data):,}")

# יצירת תיקיית פלט
os.makedirs('correlation_analysis', exist_ok=True)

# ============================================================================
# 1. ניתוח משתנים מיותרים - REDUNDANT VARIABLES ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("1. ניתוח משתנים מיותרים - REDUNDANT VARIABLES ANALYSIS")
print("="*80)

redundant_vars = []
redundant_info = []

# בדיקת עמודת Index
print("\n1.1 בדיקת עמודת Index:")
if 'Index' in all_data.columns:
    index_col = all_data['Index']
    is_sequential = (index_col.diff().dropna() == 1).all()
    is_unique = index_col.is_unique
    
    print(f"   - ערכים ייחודיים: {index_col.nunique():,}")
    print(f"   - רצף עוקב: {is_sequential}")
    print(f"   - ייחודי: {is_unique}")
    
    if is_sequential and is_unique:
        redundant_vars.append('Index')
        redundant_info.append({
            'variable': 'Index',
            'reason': 'מספרים רציפים בלבד (0,1,2,...)',
            'action': 'הסר לפני אימון מודל',
            'severity': 'high'
        })
        print("   ⚠️  Index מיותר - הסר!")
    else:
        print("   ✓ Index לא מיותר (יש ערכים לא רציפים)")

# בדיקת GeneGroupMethod
print("\n1.2 בדיקת GeneGroupMethod:")
if 'GeneGroupMethod' in all_data.columns:
    method_counts = all_data['GeneGroupMethod'].value_counts()
    unique_count = len(method_counts)
    
    print(f"   - ערכים ייחודיים: {unique_count}")
    print(f"   - התפלגות:")
    for method, count in method_counts.items():
        pct = (count / len(all_data)) * 100
        print(f"     * {method}: {count:,} ({pct:.2f}%)")
    
    if unique_count == 1:
        redundant_vars.append('GeneGroupMethod')
        redundant_info.append({
            'variable': 'GeneGroupMethod',
            'reason': f'כל הרשומות מכילות את אותו ערך: {method_counts.index[0]}',
            'action': 'הסר לפני אימון מודל',
            'severity': 'high'
        })
        print("   ⚠️  GeneGroupMethod מיותר - הסר!")
    elif unique_count < 5:
        print("   ⚠️  GeneGroupMethod עם שונות נמוכה מאוד")
    else:
        print("   ✓ GeneGroupMethod לא מיותר")

# בדיקת קשר בין Symbol ו-Description
print("\n1.3 בדיקת קשר בין Symbol ו-Description:")
if 'Symbol' in all_data.columns and 'Description' in all_data.columns:
    symbol_desc_pairs = all_data[['Symbol', 'Description']].drop_duplicates()
    unique_symbols = all_data['Symbol'].nunique()
    unique_descriptions = all_data['Description'].nunique()
    
    print(f"   - זוגות Symbol-Description ייחודיים: {len(symbol_desc_pairs):,}")
    print(f"   - Symbols ייחודיים: {unique_symbols:,}")
    print(f"   - Descriptions ייחודיים: {unique_descriptions:,}")
    
    # בדיקה אם Symbol קובע יחידית את Description
    symbol_to_desc = all_data.groupby('Symbol')['Description'].nunique()
    conflicting_symbols = symbol_to_desc[symbol_to_desc > 1]
    
    if len(conflicting_symbols) == 0:
        print("   ⚠️  Symbol קובע יחידית את Description - Description מיותר!")
        redundant_vars.append('Description')
        redundant_info.append({
            'variable': 'Description',
            'reason': 'Symbol קובע יחידית את Description',
            'action': 'שקול הסרה או שמירה למטרות NLP',
            'severity': 'medium'
        })
    else:
        print(f"   ✓ Symbol לא קובע יחידית את Description ({len(conflicting_symbols)} symbols עם מספר descriptions)")

# ============================================================================
# 2. יצירת features נגזרים לניתוח קורלציות
# ============================================================================
print("\n" + "="*80)
print("2. יצירת features נגזרים - CREATING DERIVED FEATURES")
print("="*80)

# אורך רצף
if 'NucleotideSequence' in all_data.columns:
    sequences_clean = all_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
    all_data['SequenceLength'] = sequences_clean.str.len()
    
    # ספירת נוקלאוטידים
    all_data['A_count'] = sequences_clean.str.count('A')
    all_data['T_count'] = sequences_clean.str.count('T')
    all_data['G_count'] = sequences_clean.str.count('G')
    all_data['C_count'] = sequences_clean.str.count('C')
    all_data['N_count'] = sequences_clean.str.count('N')  # נוקלאוטיד לא ידוע
    
    # תוכן GC
    all_data['GC_content'] = (all_data['G_count'] + all_data['C_count']) / all_data['SequenceLength'] * 100
    all_data['GC_content'] = all_data['GC_content'].fillna(0)
    
    # תדירויות נוקלאוטידים
    all_data['A_freq'] = all_data['A_count'] / all_data['SequenceLength'] * 100
    all_data['T_freq'] = all_data['T_count'] / all_data['SequenceLength'] * 100
    all_data['G_freq'] = all_data['G_count'] / all_data['SequenceLength'] * 100
    all_data['C_freq'] = all_data['C_count'] / all_data['SequenceLength'] * 100
    
    # בדיקת סכום נוקלאוטידים
    all_data['Nucleotide_sum'] = all_data['A_count'] + all_data['T_count'] + all_data['G_count'] + all_data['C_count']
    all_data['Sum_match_length'] = (all_data['Nucleotide_sum'] == all_data['SequenceLength']).astype(int)
    
    match_pct = all_data['Sum_match_length'].mean() * 100
    print(f"\n   בדיקת עקביות: A+T+G+C = Length ב-{match_pct:.2f}% מהרשומות")
    
    if match_pct > 99:
        print("   ⚠️  Nucleotide counts מיותרים - ניתן לגזור מ-SequenceLength")
        redundant_info.append({
            'variable': 'Nucleotide Counts (A_count, T_count, G_count, C_count)',
            'reason': f'סכום המונים שווה לאורך הרצף ב-{match_pct:.2f}% מהמקרים',
            'action': 'ניתן לחשב אחד מהאחרים, אבל שימושי לניתוח',
            'severity': 'low'
        })

# תבניות Symbol
if 'Symbol' in all_data.columns:
    all_data['Symbol_starts_with_LOC'] = all_data['Symbol'].str.startswith('LOC').astype(int)
    all_data['Symbol_starts_with_MIR'] = all_data['Symbol'].str.startswith('MIR').astype(int)
    all_data['Symbol_starts_with_RN'] = all_data['Symbol'].str.startswith('RN').astype(int)
    all_data['Symbol_length'] = all_data['Symbol'].str.len()

# אורך Description
if 'Description' in all_data.columns:
    all_data['Description_length'] = all_data['Description'].str.len()
    all_data['Description_length'] = all_data['Description_length'].fillna(0)

print("\n   ✓ Features נגזרים נוצרו בהצלחה")

# ============================================================================
# 3. ניתוח קורלציות מספריות - NUMERICAL CORRELATIONS
# ============================================================================
print("\n" + "="*80)
print("3. ניתוח קורלציות מספריות - NUMERICAL CORRELATIONS")
print("="*80)

# רשימת משתנים מספריים
numerical_cols = []
for col in ['SequenceLength', 'A_count', 'T_count', 'G_count', 'C_count', 'N_count',
            'GC_content', 'A_freq', 'T_freq', 'G_freq', 'C_freq',
            'Symbol_starts_with_LOC', 'Symbol_starts_with_MIR', 'Symbol_starts_with_RN',
            'Symbol_length', 'Description_length']:
    if col in all_data.columns:
        numerical_cols.append(col)

print(f"\n   משתנים מספריים לניתוח: {len(numerical_cols)}")
print(f"   {', '.join(numerical_cols[:5])}...")

# מטריצת קורלציה
corr_matrix = all_data[numerical_cols].corr()

# מציאת קורלציות גבוהות
high_corr_pairs = []
very_high_corr_pairs = []

for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        col1 = corr_matrix.columns[i]
        col2 = corr_matrix.columns[j]
        corr_val = corr_matrix.iloc[i, j]
        
        if abs(corr_val) > 0.95:
            very_high_corr_pairs.append((col1, col2, corr_val))
        elif abs(corr_val) > 0.7:
            high_corr_pairs.append((col1, col2, corr_val))

print(f"\n3.1 קורלציות גבוהות מאוד (|r| > 0.95): {len(very_high_corr_pairs)}")
for col1, col2, corr in very_high_corr_pairs:
    print(f"   ⚠️  {col1} <-> {col2}: {corr:.4f}")

print(f"\n3.2 קורלציות גבוהות (0.7 < |r| <= 0.95): {len(high_corr_pairs)}")
for col1, col2, corr in high_corr_pairs[:10]:  # הצגת 10 הראשונות
    print(f"   - {col1} <-> {col2}: {corr:.4f}")

# ויזואליזציה של מטריצת קורלציה
fig, ax = plt.subplots(figsize=(14, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # מסתיר חצי עליון
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": .8}, 
            mask=mask, ax=ax, vmin=-1, vmax=1)
ax.set_title('מטריצת קורלציות - משתנים מספריים\nCorrelation Matrix - Numerical Features', 
             fontsize=16, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('correlation_analysis/numerical_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n   ✓ נשמר: correlation_analysis/numerical_correlation_matrix.png")

# ============================================================================
# 4. ניתוח VIF לזיהוי Multicollinearity
# ============================================================================
print("\n" + "="*80)
print("4. ניתוח VIF לזיהוי Multicollinearity")
print("="*80)

# הכנת נתונים ל-VIF (רק משתנים מספריים ללא ערכים חסרים)
vif_cols = [col for col in numerical_cols if col not in ['Nucleotide_sum', 'Sum_match_length']]
vif_data = all_data[vif_cols].dropna()

if len(vif_data) > 0 and len(vif_cols) > 1:
    try:
        vif_scores = []
        for i in range(len(vif_cols)):
            try:
                vif = variance_inflation_factor(vif_data.values, i)
                vif_scores.append({
                    'Variable': vif_cols[i],
                    'VIF': vif
                })
            except:
                continue
        
        vif_df = pd.DataFrame(vif_scores).sort_values('VIF', ascending=False)
        
        print("\n4.1 VIF Scores (Variance Inflation Factor):")
        print("   VIF > 10 = multicollinearity גבוה")
        print("   VIF > 5 = multicollinearity בינוני")
        print("\n" + vif_df.to_string(index=False))
        
        high_vif = vif_df[vif_df['VIF'] > 10]
        if len(high_vif) > 0:
            print(f"\n   ⚠️  {len(high_vif)} משתנים עם VIF > 10 (multicollinearity גבוה):")
            for _, row in high_vif.iterrows():
                print(f"      - {row['Variable']}: VIF = {row['VIF']:.2f}")
                redundant_info.append({
                    'variable': row['Variable'],
                    'reason': f'VIF גבוה ({row["VIF"]:.2f}) - multicollinearity',
                    'action': 'שקול הסרה או שימוש ב-PCA',
                    'severity': 'medium'
                })
    except Exception as e:
        print(f"   ⚠️  לא ניתן לחשב VIF: {e}")

# ============================================================================
# 5. ניתוח קורלציות קטגוריאליות - CATEGORICAL CORRELATIONS
# ============================================================================
print("\n" + "="*80)
print("5. ניתוח קורלציות קטגוריאליות - CATEGORICAL CORRELATIONS")
print("="*80)

def cramers_v(x, y):
    """חישוב Cramér's V לקטגוריות"""
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    min_dim = min(confusion_matrix.shape) - 1
    return np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0

categorical_cols = []
for col in ['GeneType', 'GeneGroupMethod']:
    if col in all_data.columns:
        categorical_cols.append(col)

if len(categorical_cols) > 0:
    cramers_matrix = pd.DataFrame(index=categorical_cols, columns=categorical_cols)
    
    for col1 in categorical_cols:
        for col2 in categorical_cols:
            if col1 == col2:
                cramers_matrix.loc[col1, col2] = 1.0
            else:
                cramers_matrix.loc[col1, col2] = cramers_v(all_data[col1], all_data[col2])
    
    cramers_matrix = cramers_matrix.astype(float)
    print("\n5.1 מטריצת Cramér's V:")
    print(cramers_matrix.round(3))
    
    # ויזואליזציה
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cramers_matrix, annot=True, fmt='.3f', cmap='YlOrRd', vmin=0, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title("Cramér's V - קשרים בין משתנים קטגוריאליים\nCategorical Features Association", 
                 fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('correlation_analysis/categorical_correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n   ✓ נשמר: correlation_analysis/categorical_correlation_matrix.png")

# ============================================================================
# 6. ניתוח קשרים בין קטגוריות למשתנים מספריים
# ============================================================================
print("\n" + "="*80)
print("6. ניתוח קשרים בין GeneType למשתנים מספריים")
print("="*80)

if 'GeneType' in all_data.columns:
    # ANOVA tests
    anova_results = []
    for col in numerical_cols[:10]:  # בדיקת 10 הראשונים
        try:
            groups = [group[col].dropna().values for name, group in all_data.groupby('GeneType')]
            if len(groups) > 1 and all(len(g) > 0 for g in groups):
                f_stat, p_value = stats.f_oneway(*groups)
                anova_results.append({
                    'Feature': col,
                    'F-statistic': f_stat,
                    'P-value': p_value,
                    'Significant': 'Yes' if p_value < 0.05 else 'No'
                })
        except:
            continue
    
    if anova_results:
        anova_df = pd.DataFrame(anova_results).sort_values('P-value')
        print("\n6.1 ANOVA Tests (GeneType vs Numerical Features):")
        print(anova_df.to_string(index=False))
        
        significant_features = anova_df[anova_df['Significant'] == 'Yes']
        print(f"\n   ✓ {len(significant_features)} משתנים עם קשר מובהק ל-GeneType")

# ============================================================================
# 7. יצירת דוח מקיף
# ============================================================================
print("\n" + "="*80)
print("7. יצירת דוח מקיף - GENERATING COMPREHENSIVE REPORT")
print("="*80)

report = []
report.append("# דוח ניתוח קורלציות ומשתנים מיותרים - מקיף\n\n")
report.append("## סיכום ביצוע\n\n")
report.append(f"- **תאריך ניתוח**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
report.append(f"- **סה\"כ רשומות**: {len(all_data):,}\n")
report.append(f"- **מספר משתנים מיותרים שזוהו**: {len(redundant_vars)}\n")
report.append(f"- **מספר קורלציות גבוהות**: {len(very_high_corr_pairs) + len(high_corr_pairs)}\n\n")

# משתנים מיותרים
report.append("## 1. משתנים מיותרים - REDUNDANT VARIABLES\n\n")
if redundant_vars:
    report.append("### משתנים להסרה מוחלטת:\n\n")
    for var in redundant_vars:
        info = next((x for x in redundant_info if x['variable'] == var), None)
        if info:
            report.append(f"#### {var}\n")
            report.append(f"- **סיבה**: {info['reason']}\n")
            report.append(f"- **פעולה**: {info['action']}\n")
            report.append(f"- **חומרה**: {info['severity']}\n\n")
else:
    report.append("לא נמצאו משתנים מיותרים להסרה מוחלטת.\n\n")

if len(redundant_info) > len(redundant_vars):
    report.append("### משתנים שניתן לגזור מאחרים:\n\n")
    for info in redundant_info:
        if info['variable'] not in redundant_vars:
            report.append(f"#### {info['variable']}\n")
            report.append(f"- **סיבה**: {info['reason']}\n")
            report.append(f"- **פעולה**: {info['action']}\n")
            report.append(f"- **חומרה**: {info['severity']}\n\n")

# קורלציות
report.append("## 2. קורלציות גבוהות - HIGH CORRELATIONS\n\n")
if very_high_corr_pairs:
    report.append("### קורלציות גבוהות מאוד (|r| > 0.95):\n\n")
    report.append("| משתנה 1 | משתנה 2 | קורלציה |\n")
    report.append("|----------|----------|----------|\n")
    for col1, col2, corr in very_high_corr_pairs:
        report.append(f"| {col1} | {col2} | {corr:.4f} |\n")
    report.append("\n")

if high_corr_pairs:
    report.append("### קורלציות גבוהות (0.7 < |r| <= 0.95):\n\n")
    report.append("| משתנה 1 | משתנה 2 | קורלציה |\n")
    report.append("|----------|----------|----------|\n")
    for col1, col2, corr in high_corr_pairs[:20]:  # 20 הראשונות
        report.append(f"| {col1} | {col2} | {corr:.4f} |\n")
    report.append("\n")

# VIF
if 'vif_df' in locals() and len(vif_df) > 0:
    report.append("## 3. ניתוח VIF (Multicollinearity)\n\n")
    report.append("| משתנה | VIF | הערה |\n")
    report.append("|-------|-----|------|\n")
    for _, row in vif_df.iterrows():
        note = "גבוה מאוד" if row['VIF'] > 10 else "בינוני" if row['VIF'] > 5 else "נמוך"
        report.append(f"| {row['Variable']} | {row['VIF']:.2f} | {note} |\n")
    report.append("\n")

# המלצות
report.append("## 4. המלצות למודל Machine Learning\n\n")
report.append("### משתנים להסרה:\n\n")
for var in redundant_vars:
    report.append(f"1. **{var}** - הסר לפני אימון מודל\n")
report.append("\n")

report.append("### משתנים לשמירה:\n\n")
important_vars = ['GeneType', 'NucleotideSequence', 'SequenceLength', 'GC_content', 'Symbol']
for var in important_vars:
    if var in all_data.columns:
        report.append(f"- **{var}** - חשוב למודל\n")
report.append("\n")

report.append("### Feature Engineering מומלץ:\n\n")
report.append("1. שמור את כל ה-features הנגזרים (SequenceLength, GC_content, etc.)\n")
report.append("2. שקול יצירת features נוספים:\n")
report.append("   - תדירויות נוקלאוטידים\n")
report.append("   - תבניות ברצף\n")
report.append("   - תבניות ב-Symbol\n")
report.append("\n")

# שמירת דוח
with open('correlation_analysis/comprehensive_correlation_report.md', 'w', encoding='utf-8') as f:
    f.write(''.join(report))

print("\n   ✓ נשמר: correlation_analysis/comprehensive_correlation_report.md")

# ============================================================================
# סיכום
# ============================================================================
print("\n" + "="*80)
print("סיום ניתוח - ANALYSIS COMPLETE")
print("="*80)
print(f"\nסיכום:")
print(f"  - משתנים מיותרים: {len(redundant_vars)}")
print(f"  - קורלציות גבוהות מאוד: {len(very_high_corr_pairs)}")
print(f"  - קורלציות גבוהות: {len(high_corr_pairs)}")
print(f"\nקבצים שנוצרו:")
print(f"  1. correlation_analysis/comprehensive_correlation_report.md")
print(f"  2. correlation_analysis/numerical_correlation_matrix.png")
print(f"  3. correlation_analysis/categorical_correlation_matrix.png")
print("\n" + "="*80)

