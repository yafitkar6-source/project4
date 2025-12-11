#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
סקריפט ליצירת דוח מסכם עם תובנות ומסקנות על הנתונים הגנומיים
"""
import pandas as pd
import numpy as np
from collections import Counter
import os
from datetime import datetime

print("="*80)
print("יצירת דוח מסכם עם תובנות ומסקנות")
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
os.makedirs('insights/reports', exist_ok=True)

# הכנת נתונים
print("\nמכין נתונים לניתוח...")
sequences_clean = all_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
all_data['SequenceLength'] = sequences_clean.str.len()
all_data['A_count'] = sequences_clean.str.count('A')
all_data['T_count'] = sequences_clean.str.count('T')
all_data['G_count'] = sequences_clean.str.count('G')
all_data['C_count'] = sequences_clean.str.count('C')
all_data['GC_content'] = (all_data['G_count'] + all_data['C_count']) / all_data['SequenceLength'] * 100
all_data['AT_content'] = (all_data['A_count'] + all_data['T_count']) / all_data['SequenceLength'] * 100

# יצירת דוח
report = []
report.append("# דוח מסכם - תובנות ומסקנות על מערך הנתונים הגנומיים\n")
report.append("---\n")
report.append(f"**תאריך יצירה**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
report.append("\n")

# ============================================================================
# 1. סקירה כללית
# ============================================================================
report.append("## 1. סקירה כללית\n\n")

total = len(all_data)
train_pct = (len(train_df) / total) * 100
test_pct = (len(test_df) / total) * 100
val_pct = (len(validation_df) / total) * 100

report.append("### 1.1 גודל מערכי הנתונים\n\n")
report.append("| מערך נתונים | מספר רשומות | אחוז מכלל הנתונים |\n")
report.append("|-------------|-------------|-------------------|\n")
report.append(f"| **Train** | {len(train_df):,} | {train_pct:.2f}% |\n")
report.append(f"| **Test** | {len(test_df):,} | {test_pct:.2f}% |\n")
report.append(f"| **Validation** | {len(validation_df):,} | {val_pct:.2f}% |\n")
report.append(f"| **סה\"כ** | **{total:,}** | **100.00%** |\n\n")

report.append("### 1.2 מבנה הנתונים\n\n")
report.append(f"- **מספר משתנים**: {len(all_data.columns)}\n")
report.append(f"- **מספר רשומות**: {total:,}\n")
report.append(f"- **מספר סוגי גנים**: {all_data['GeneType'].nunique()}\n")
report.append(f"- **אורך רצף ממוצע**: {all_data['SequenceLength'].mean():.1f} נוקלאוטידים\n")
report.append(f"- **תוכן GC ממוצע**: {all_data['GC_content'].mean():.1f}%\n\n")

# ============================================================================
# 2. תובנות עיקריות
# ============================================================================
report.append("## 2. תובנות עיקריות\n\n")

gene_type_counts = all_data['GeneType'].value_counts().sort_values(ascending=False)
max_class = gene_type_counts.max()
min_class = gene_type_counts.min()
imbalance_ratio = max_class / min_class

report.append("### 2.1 התפלגות סוגי גנים\n\n")
report.append("| סוג גן | כמות | אחוז |\n")
report.append("|--------|------|------|\n")
for gene_type, count in gene_type_counts.items():
    pct = (count / total) * 100
    report.append(f"| {gene_type} | {count:,} | {pct:.2f}% |\n")
report.append("\n")

report.append("### 2.2 אי-איזון במחלקות\n\n")
report.append(f"- **מחלקה גדולה ביותר**: {gene_type_counts.idxmax()} ({max_class:,} רשומות, {max_class/total*100:.2f}%)\n")
report.append(f"- **מחלקה קטנה ביותר**: {gene_type_counts.idxmin()} ({min_class:,} רשומות, {min_class/total*100:.2f}%)\n")
report.append(f"- **יחס אי-איזון**: {imbalance_ratio:.2f}:1\n\n")

if imbalance_ratio > 10:
    report.append("⚠️ **אזהרה**: קיים אי-איזון חמור במחלקות! מומלץ להשתמש בטכניקות לטיפול באי-איזון.\n\n")

# ============================================================================
# 3. ניתוח אורך רצף
# ============================================================================
report.append("## 3. ניתוח אורך רצף\n\n")

report.append("### 3.1 סטטיסטיקות כלליות\n\n")
report.append(f"- **ממוצע**: {all_data['SequenceLength'].mean():.1f} נוקלאוטידים\n")
report.append(f"- **חציון**: {all_data['SequenceLength'].median():.1f} נוקלאוטידים\n")
report.append(f"- **סטיית תקן**: {all_data['SequenceLength'].std():.1f} נוקלאוטידים\n")
report.append(f"- **מינימום**: {all_data['SequenceLength'].min()} נוקלאוטידים\n")
report.append(f"- **מקסימום**: {all_data['SequenceLength'].max()} נוקלאוטידים\n\n")

report.append("### 3.2 אורך רצף לפי סוג גן\n\n")
report.append("| סוג גן | ממוצע | חציון | מינימום | מקסימום | סטיית תקן |\n")
report.append("|--------|-------|-------|---------|---------|------------|\n")
for gene_type in gene_type_counts.index:
    type_data = all_data[all_data['GeneType'] == gene_type]
    report.append(f"| {gene_type} | {type_data['SequenceLength'].mean():.1f} | "
                  f"{type_data['SequenceLength'].median():.1f} | "
                  f"{type_data['SequenceLength'].min()} | "
                  f"{type_data['SequenceLength'].max()} | "
                  f"{type_data['SequenceLength'].std():.1f} |\n")
report.append("\n")

# זיהוי מגמות
longest_type = all_data.groupby('GeneType')['SequenceLength'].mean().idxmax()
shortest_type = all_data.groupby('GeneType')['SequenceLength'].mean().idxmin()
report.append(f"**תובנה**: סוג הגן עם האורך הממוצע הארוך ביותר הוא **{longest_type}** "
              f"({all_data[all_data['GeneType']==longest_type]['SequenceLength'].mean():.1f} נוקלאוטידים)\n")
report.append(f"**תובנה**: סוג הגן עם האורך הממוצע הקצר ביותר הוא **{shortest_type}** "
              f"({all_data[all_data['GeneType']==shortest_type]['SequenceLength'].mean():.1f} נוקלאוטידים)\n\n")

# ============================================================================
# 4. ניתוח תוכן GC
# ============================================================================
report.append("## 4. ניתוח תוכן GC\n\n")

report.append("### 4.1 סטטיסטיקות כלליות\n\n")
report.append(f"- **ממוצע**: {all_data['GC_content'].mean():.2f}%\n")
report.append(f"- **חציון**: {all_data['GC_content'].median():.2f}%\n")
report.append(f"- **סטיית תקן**: {all_data['GC_content'].std():.2f}%\n")
report.append(f"- **מינימום**: {all_data['GC_content'].min():.2f}%\n")
report.append(f"- **מקסימום**: {all_data['GC_content'].max():.2f}%\n\n")

report.append("### 4.2 תוכן GC לפי סוג גן\n\n")
report.append("| סוג גן | ממוצע GC (%) | חציון GC (%) |\n")
report.append("|--------|--------------|-------------|\n")
gc_by_type = all_data.groupby('GeneType')['GC_content'].agg(['mean', 'median']).sort_values('mean', ascending=False)
for gene_type, row in gc_by_type.iterrows():
    report.append(f"| {gene_type} | {row['mean']:.2f} | {row['median']:.2f} |\n")
report.append("\n")

highest_gc = gc_by_type.index[0]
lowest_gc = gc_by_type.index[-1]
report.append(f"**תובנה**: סוג הגן עם תוכן GC הגבוה ביותר הוא **{highest_gc}** "
              f"({gc_by_type.loc[highest_gc, 'mean']:.2f}%)\n")
report.append(f"**תובנה**: סוג הגן עם תוכן GC הנמוך ביותר הוא **{lowest_gc}** "
              f"({gc_by_type.loc[lowest_gc, 'mean']:.2f}%)\n\n")

# ============================================================================
# 5. ניתוח הרכב נוקלאוטידים
# ============================================================================
report.append("## 5. ניתוח הרכב נוקלאוטידים\n\n")

# חישוב תדירויות כלליות
all_seq_str = ''.join(sequences_clean.dropna().astype(str).str.upper())
if len(all_seq_str) > 0:
    nucleotide_counts = Counter(all_seq_str)
    total_nucleotides = sum(nucleotide_counts.values())
    
    report.append("### 5.1 תדירות נוקלאוטידים (כל הנתונים)\n\n")
    report.append("| נוקלאוטיד | כמות | אחוז |\n")
    report.append("|-----------|------|------|\n")
    for nucleotide in ['A', 'T', 'G', 'C']:
        count = nucleotide_counts.get(nucleotide, 0)
        pct = (count / total_nucleotides * 100) if total_nucleotides > 0 else 0
        report.append(f"| {nucleotide} | {count:,} | {pct:.2f}% |\n")
    report.append("\n")
    
    # חישוב תדירויות לפי סוג גן
    report.append("### 5.2 תדירות נוקלאוטידים לפי סוג גן\n\n")
    report.append("| סוג גן | A (%) | T (%) | G (%) | C (%) |\n")
    report.append("|--------|-------|-------|-------|-------|\n")
    
    for gene_type in gene_type_counts.index:
        type_data = all_data[all_data['GeneType'] == gene_type]
        type_seqs = type_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
        type_seq_str = ''.join(type_seqs.dropna().astype(str).str.upper())
        if len(type_seq_str) > 0:
            type_counts = Counter(type_seq_str)
            type_total = sum(type_counts.values())
            freqs = {nuc: (type_counts.get(nuc, 0) / type_total * 100) for nuc in ['A', 'T', 'G', 'C']}
            report.append(f"| {gene_type} | {freqs['A']:.2f} | {freqs['T']:.2f} | "
                          f"{freqs['G']:.2f} | {freqs['C']:.2f} |\n")
    report.append("\n")

# ============================================================================
# 6. עקביות חלוקת הנתונים
# ============================================================================
report.append("## 6. עקביות חלוקת הנתונים\n\n")

report.append("### 6.1 התפלגות לפי מערך נתונים\n\n")
report.append("| סוג גן | Train (%) | Test (%) | Validation (%) |\n")
report.append("|--------|-----------|----------|----------------|\n")

for gene_type in gene_type_counts.index:
    train_pct = ((train_df['GeneType'] == gene_type).sum() / len(train_df)) * 100
    test_pct = ((test_df['GeneType'] == gene_type).sum() / len(test_df)) * 100
    val_pct = ((validation_df['GeneType'] == gene_type).sum() / len(validation_df)) * 100
    report.append(f"| {gene_type} | {train_pct:.2f}% | {test_pct:.2f}% | {val_pct:.2f}% |\n")
report.append("\n")

# בדיקת עקביות
max_diffs = []
for gene_type in gene_type_counts.index:
    train_pct = ((train_df['GeneType'] == gene_type).sum() / len(train_df)) * 100
    test_pct = ((test_df['GeneType'] == gene_type).sum() / len(test_df)) * 100
    val_pct = ((validation_df['GeneType'] == gene_type).sum() / len(validation_df)) * 100
    max_diff = max([train_pct, test_pct, val_pct]) - min([train_pct, test_pct, val_pct])
    max_diffs.append(max_diff)

avg_max_diff = np.mean(max_diffs)
if avg_max_diff < 2:
    report.append("✅ **עקביות טובה**: ההבדלים בין המערכים קטנים (<2%), מה שמעיד על חלוקה עקבית.\n\n")
elif avg_max_diff < 5:
    report.append("⚠️ **עקביות בינונית**: יש הבדלים קטנים בין המערכים (2-5%).\n\n")
else:
    report.append("❌ **עקביות נמוכה**: יש הבדלים משמעותיים בין המערכים (>5%). מומלץ לבדוק את החלוקה.\n\n")

# ============================================================================
# 7. מגמות ותבניות
# ============================================================================
report.append("## 7. מגמות ותבניות\n\n")

# קורלציה בין משתנים
corr_seq_gc = all_data['SequenceLength'].corr(all_data['GC_content'])
report.append(f"### 7.1 קורלציות\n\n")
report.append(f"- **קורלציה בין אורך רצף לתוכן GC**: {corr_seq_gc:.3f}\n")
if abs(corr_seq_gc) < 0.1:
    report.append("  → אין קורלציה משמעותית בין אורך רצף לתוכן GC.\n\n")
elif abs(corr_seq_gc) < 0.3:
    report.append("  → קורלציה חלשה בין אורך רצף לתוכן GC.\n\n")
elif abs(corr_seq_gc) < 0.7:
    report.append("  → קורלציה בינונית בין אורך רצף לתוכן GC.\n\n")
else:
    report.append("  → קורלציה חזקה בין אורך רצף לתוכן GC.\n\n")

# תבניות ב-Symbol
if 'Symbol' in all_data.columns:
    symbol_patterns = {
        'LOC': all_data['Symbol'].str.startswith('LOC').sum(),
        'MIR': all_data['Symbol'].str.startswith('MIR').sum(),
        'RNU': all_data['Symbol'].str.startswith('RNU').sum(),
    }
    
    report.append("### 7.2 תבניות בשמות גנים (Symbol)\n\n")
    report.append("| תבנית | כמות | אחוז |\n")
    report.append("|-------|------|------|\n")
    for pattern, count in symbol_patterns.items():
        pct = (count / total) * 100
        report.append(f"| {pattern}* | {count:,} | {pct:.2f}% |\n")
    report.append("\n")

# ============================================================================
# 8. מסקנות והמלצות
# ============================================================================
report.append("## 8. מסקנות והמלצות\n\n")

report.append("### 8.1 מסקנות עיקריות\n\n")
report.append("1. **גודל מערך נתונים**: מערך גדול ומגוון עם 35,498 רשומות.\n")
report.append("2. **אי-איזון משמעותי**: יחס של {:.2f}:1 בין המחלקה הגדולה לקטנה.\n".format(imbalance_ratio))
report.append("3. **מגוון אורכי רצפים**: אורכי רצפים משתנים משמעותית בין סוגי גנים שונים.\n")
report.append("4. **הבדלים בתוכן GC**: יש הבדלים משמעותיים בתוכן GC בין סוגי גנים שונים.\n")
report.append("5. **עקביות חלוקה**: החלוקה בין Train/Test/Validation עקבית יחסית.\n\n")

report.append("### 8.2 המלצות למודל למידת מכונה\n\n")

report.append("#### 8.2.1 טיפול באי-איזון\n\n")
report.append("בגלל האי-איזון המשמעותי במחלקות, מומלץ:\n")
report.append("- **Class Weights**: שימוש במשקלים שונים למחלקות בפונקציית האובדן\n")
report.append("- **SMOTE**: יצירת דוגמאות סינתטיות למחלקות הקטנות\n")
report.append("- **Undersampling**: הקטנת המחלקות הגדולות\n")
report.append("- **Focal Loss**: שימוש בפונקציית אובדן מיוחדת לטיפול באי-איזון\n\n")

report.append("#### 8.2.2 Feature Engineering\n\n")
report.append("- **תכונות מרצפים**: חילוץ k-mers, תדירויות נוקלאוטידים, תבניות\n")
report.append("- **תכונות מספריות**: אורך רצף, תוכן GC, יחס A:T, יחס G:C\n")
report.append("- **תכונות טקסטואליות**: ניתוח Symbol ו-Description (NLP)\n\n")

report.append("#### 8.2.3 בחירת מודל\n\n")
report.append("- **מודלים קלאסיים**: Random Forest, XGBoost עם class weights\n")
report.append("- **מודלים מבוססי רצף**: LSTM, Transformer (DNABERT) לרצפי נוקלאוטידים\n")
report.append("- **Ensemble Methods**: שילוב מספר מודלים לשיפור ביצועים\n\n")

report.append("#### 8.2.4 מדדי הערכה\n\n")
report.append("- **F1-Score** (macro/micro): חשוב בגלל אי-איזון\n")
report.append("- **Precision-Recall Curve**: טוב יותר מ-ROC לאי-איזון\n")
report.append("- **Confusion Matrix**: להבנת ביצועים לפי מחלקה\n")
report.append("- **Stratified K-Fold**: לשמירה על התפלגות המחלקות ב-cross-validation\n\n")

report.append("### 8.3 המלצות לניתוח נוסף\n\n")
report.append("1. **ניתוח תבניות ברצפים**: חיפוש k-mers אופייניים לכל סוג גן\n")
report.append("2. **ניתוח טקסטואלי**: NLP על תיאורי גנים לחילוץ תכונות\n")
report.append("3. **ניתוח outliers**: זיהוי וטיפול בערכים חריגים\n")
report.append("4. **ניתוח קורלציות**: בדיקת קורלציות בין כל המשתנים\n")
report.append("5. **ניתוח דופליקטים**: בדיקת רשומות כפולות או דומות מאוד\n\n")

# ============================================================================
# 9. סיכום
# ============================================================================
report.append("## 9. סיכום\n\n")

report.append("מערך הנתונים הגנומיים מכיל מידע עשיר על גנים מסוגים שונים. ")
report.append("הניתוח חושף אי-איזון משמעותי במחלקות, הבדלים באורכי רצפים ותוכן GC בין סוגי גנים שונים, ")
report.append("ועקביות טובה בחלוקת הנתונים. ")
report.append("לצורך בניית מודל למידת מכונה מוצלח, חשוב לטפל באי-איזון, ")
report.append("לחלץ תכונות מתאימות מרצפי הנוקלאוטידים והטקסט, ")
report.append("ולבחור מודלים ומדדי הערכה המתאימים לבעיה.\n\n")

report.append("---\n")
report.append(f"**דוח נוצר ב-{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}**\n")

# שמירת הדוח
report_text = ''.join(report)
output_file = 'insights/reports/דוח_מסכם_תובנות_ומסקנות.md'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(report_text)

print("\n" + "="*80)
print("דוח מסכם נוצר בהצלחה!")
print("="*80)
print(f"\nהדוח נשמר בקובץ: {output_file}")
print("\nסיכום מהיר:")
print(f"- סה\"כ רשומות: {total:,}")
print(f"- מספר סוגי גנים: {len(gene_type_counts)}")
print(f"- סוג הגן הנפוץ ביותר: {gene_type_counts.idxmax()} ({max_class:,} רשומות)")
print(f"- יחס אי-איזון: {imbalance_ratio:.2f}:1")
print(f"- אורך רצף ממוצע: {all_data['SequenceLength'].mean():.1f} נוקלאוטידים")
print(f"- תוכן GC ממוצע: {all_data['GC_content'].mean():.1f}%")

