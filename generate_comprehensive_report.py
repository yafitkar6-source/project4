#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
סקריפט ליצירת דוח מסכם מקיף על המשתנים והתיוגים במערך הנתונים
"""
import pandas as pd
import numpy as np
from collections import Counter
import os

def generate_comprehensive_report():
    """יצירת דוח מסכם מקיף על המשתנים והתיוגים"""
    
    print("טוען מערכי נתונים...")
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    validation_df = pd.read_csv('validation.csv')
    
    # שילוב כל מערכי הנתונים לסטטיסטיקות כוללות
    all_data = pd.concat([train_df, test_df, validation_df], ignore_index=True)
    
    report = []
    report.append("# דוח מסכם מקיף - משתנים ותיוגים\n")
    report.append("---\n")
    report.append(f"**תאריך יצירה**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # ========== סקירה כללית ==========
    report.append("## 1. סקירה כללית\n")
    report.append("### 1.1 גודל מערכי הנתונים\n")
    report.append("| מערך נתונים | מספר רשומות | אחוז מכלל הנתונים |")
    report.append("|-------------|-------------|-------------------|")
    total = len(all_data)
    train_pct = (len(train_df) / total) * 100
    test_pct = (len(test_df) / total) * 100
    val_pct = (len(validation_df) / total) * 100
    report.append(f"| **Train** | {len(train_df):,} | {train_pct:.2f}% |")
    report.append(f"| **Test** | {len(test_df):,} | {test_pct:.2f}% |")
    report.append(f"| **Validation** | {len(validation_df):,} | {val_pct:.2f}% |")
    report.append(f"| **סה\"כ** | **{total:,}** | **100.00%** |\n")
    
    # ========== משתנים (עמודות) ==========
    report.append("## 2. משתנים (עמודות) במערך הנתונים\n")
    report.append("### 2.1 רשימת משתנים מלאה\n")
    report.append("| שם משתנה | סוג נתונים | תיאור | דוגמה |")
    report.append("|-----------|------------|-------|-------|")
    
    # בדיקת דוגמאות מהנתונים
    sample_row = all_data.iloc[0]
    report.append(f"| Index | Integer | אינדקס רשומה | {all_data.index[0]} |")
    report.append(f"| NCBIGeneID | Integer | מזהה גן ייחודי מ-NCBI | {sample_row.get('NCBIGeneID', 'N/A')} |")
    report.append(f"| Symbol | String | שם/סמל הגן | {str(sample_row.get('Symbol', 'N/A'))[:30]}... |")
    report.append(f"| Description | String | תיאור הגן | {str(sample_row.get('Description', 'N/A'))[:30]}... |")
    report.append(f"| GeneType | Categorical | סוג הגן (תיוג) | {sample_row.get('GeneType', 'N/A')} |")
    report.append(f"| GeneGroupMethod | String | שיטת קיבוץ הגנים | {sample_row.get('GeneGroupMethod', 'N/A')} |")
    report.append(f"| NucleotideSequence | String | רצף נוקלאוטידים (DNA) | {str(sample_row.get('NucleotideSequence', 'N/A'))[:30]}... |\n")
    
    # ========== ניתוח מפורט של כל משתנה ==========
    report.append("### 2.2 ניתוח מפורט של כל משתנה\n")
    
    # NCBIGeneID
    report.append("#### 2.2.1 NCBIGeneID\n")
    unique_ids = all_data['NCBIGeneID'].nunique()
    missing_ids = all_data['NCBIGeneID'].isna().sum()
    duplicate_ids = len(all_data) - unique_ids
    report.append(f"- **ערכים ייחודיים**: {unique_ids:,}")
    report.append(f"- **ערכים חסרים**: {missing_ids}")
    report.append(f"- **ערכים כפולים**: {duplicate_ids}")
    report.append(f"- **טווח ערכים**: {all_data['NCBIGeneID'].min():,} - {all_data['NCBIGeneID'].max():,}")
    report.append("")
    
    # Symbol
    report.append("#### 2.2.2 Symbol\n")
    unique_symbols = all_data['Symbol'].nunique()
    missing_symbols = all_data['Symbol'].isna().sum()
    empty_symbols = (all_data['Symbol'] == '').sum()
    report.append(f"- **ערכים ייחודיים**: {unique_symbols:,}")
    report.append(f"- **ערכים חסרים**: {missing_symbols}")
    report.append(f"- **ערכים ריקים**: {empty_symbols}")
    if unique_symbols > 0:
        symbol_lengths = all_data['Symbol'].str.len()
        report.append(f"- **אורך ממוצע**: {symbol_lengths.mean():.2f} תווים")
        report.append(f"- **אורך מינימלי**: {symbol_lengths.min()} תווים")
        report.append(f"- **אורך מקסימלי**: {symbol_lengths.max()} תווים")
    report.append("")
    
    # Description
    report.append("#### 2.2.3 Description\n")
    unique_descriptions = all_data['Description'].nunique()
    missing_descriptions = all_data['Description'].isna().sum()
    report.append(f"- **ערכים ייחודיים**: {unique_descriptions:,}")
    report.append(f"- **ערכים חסרים**: {missing_descriptions}")
    if unique_descriptions > 0:
        desc_lengths = all_data['Description'].str.len()
        report.append(f"- **אורך ממוצע**: {desc_lengths.mean():.2f} תווים")
        report.append(f"- **אורך מינימלי**: {desc_lengths.min()} תווים")
        report.append(f"- **אורך מקסימלי**: {desc_lengths.max()} תווים")
    report.append("")
    
    # GeneGroupMethod
    report.append("#### 2.2.4 GeneGroupMethod\n")
    method_counts = all_data['GeneGroupMethod'].value_counts()
    report.append("| שיטה | כמות | אחוז |")
    report.append("|------|------|------|")
    for method, count in method_counts.items():
        percentage = (count / total) * 100
        report.append(f"| {method} | {count:,} | {percentage:.2f}% |")
    report.append("")
    
    # NucleotideSequence
    report.append("#### 2.2.5 NucleotideSequence\n")
    sequences = all_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
    seq_lengths = sequences.str.len()
    missing_sequences = all_data['NucleotideSequence'].isna().sum()
    report.append(f"- **ערכים חסרים**: {missing_sequences}")
    report.append(f"- **אורך ממוצע**: {seq_lengths.mean():.2f} נוקלאוטידים")
    report.append(f"- **אורך מינימלי**: {seq_lengths.min()} נוקלאוטידים")
    report.append(f"- **אורך מקסימלי**: {seq_lengths.max()} נוקלאוטידים")
    report.append(f"- **סטיית תקן**: {seq_lengths.std():.2f} נוקלאוטידים")
    report.append(f"- **חציון**: {seq_lengths.median():.2f} נוקלאוטידים")
    report.append("")
    
    # ניתוח הרכב נוקלאוטידים
    report.append("##### הרכב נוקלאוטידים (כל הנתונים)\n")
    all_seq_str = ''.join(sequences.dropna().astype(str))
    if len(all_seq_str) > 0:
        nucleotide_counts = Counter(all_seq_str.upper())
        total_nucleotides = sum(nucleotide_counts.values())
        report.append("| נוקלאוטיד | כמות | אחוז |")
        report.append("|-----------|------|------|")
        for nucleotide in ['A', 'T', 'G', 'C']:
            count = nucleotide_counts.get(nucleotide, 0)
            pct = (count / total_nucleotides * 100) if total_nucleotides > 0 else 0
            report.append(f"| {nucleotide} | {count:,} | {pct:.2f}% |")
    report.append("")
    
    # ========== תיוגים (GeneType) ==========
    report.append("## 3. תיוגים (GeneType) - ניתוח מפורט\n")
    
    # התפלגות כללית
    report.append("### 3.1 התפלגות כללית של תיוגים\n")
    gene_type_counts = all_data['GeneType'].value_counts().sort_values(ascending=False)
    report.append("| סוג גן | כמות | אחוז | אחוז מצטבר |")
    report.append("|--------|------|------|------------|")
    cumulative = 0
    for gene_type, count in gene_type_counts.items():
        percentage = (count / total) * 100
        cumulative += percentage
        report.append(f"| {gene_type} | {count:,} | {percentage:.2f}% | {cumulative:.2f}% |")
    report.append("")
    
    # התפלגות לפי מערך נתונים
    report.append("### 3.2 התפלגות תיוגים לפי מערך נתונים\n")
    report.append("| סוג גן | Train | Test | Validation | סה\"כ |")
    report.append("|--------|-------|------|------------|------|")
    all_types = sorted(gene_type_counts.index)
    for gene_type in all_types:
        train_count = (train_df['GeneType'] == gene_type).sum()
        test_count = (test_df['GeneType'] == gene_type).sum()
        val_count = (validation_df['GeneType'] == gene_type).sum()
        total_count = train_count + test_count + val_count
        report.append(f"| {gene_type} | {train_count:,} | {test_count:,} | {val_count:,} | {total_count:,} |")
    report.append("")
    
    # אחוזים לפי מערך נתונים
    report.append("#### אחוזים לפי מערך נתונים\n")
    report.append("| סוג גן | Train (%) | Test (%) | Validation (%) |")
    report.append("|--------|-----------|----------|----------------|")
    for gene_type in all_types:
        train_pct = ((train_df['GeneType'] == gene_type).sum() / len(train_df)) * 100
        test_pct = ((test_df['GeneType'] == gene_type).sum() / len(test_df)) * 100
        val_pct = ((validation_df['GeneType'] == gene_type).sum() / len(validation_df)) * 100
        report.append(f"| {gene_type} | {train_pct:.2f}% | {test_pct:.2f}% | {val_pct:.2f}% |")
    report.append("")
    
    # אורך רצף לפי סוג גן
    report.append("### 3.3 אורך רצף נוקלאוטידים לפי סוג גן\n")
    report.append("| סוג גן | אורך ממוצע | אורך מינימלי | אורך מקסימלי | חציון | סטיית תקן |")
    report.append("|--------|------------|------------|------------|------|------------|")
    for gene_type in all_types:
        type_data = all_data[all_data['GeneType'] == gene_type]
        type_sequences = type_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
        type_lengths = type_sequences.str.len()
        report.append(f"| {gene_type} | {type_lengths.mean():.1f} | {type_lengths.min()} | {type_lengths.max()} | {type_lengths.median():.1f} | {type_lengths.std():.1f} |")
    report.append("")
    
    # ========== ניתוח אי-איזון ==========
    report.append("## 4. ניתוח אי-איזון במחלקות\n")
    max_class = gene_type_counts.max()
    min_class = gene_type_counts.min()
    imbalance_ratio = max_class / min_class
    report.append(f"- **מחלקה גדולה ביותר**: {gene_type_counts.idxmax()} ({max_class:,} רשומות, {max_class/total*100:.2f}%)")
    report.append(f"- **מחלקה קטנה ביותר**: {gene_type_counts.idxmin()} ({min_class:,} רשומות, {min_class/total*100:.2f}%)")
    report.append(f"- **יחס אי-איזון**: {imbalance_ratio:.2f}:1")
    report.append("")
    
    # חישוב מדדי אי-איזון נוספים
    mean_class_size = gene_type_counts.mean()
    std_class_size = gene_type_counts.std()
    cv = (std_class_size / mean_class_size) * 100  # Coefficient of Variation
    report.append(f"- **גודל ממוצע של מחלקה**: {mean_class_size:.0f} רשומות")
    report.append(f"- **סטיית תקן**: {std_class_size:.0f} רשומות")
    report.append(f"- **מקדם שונות**: {cv:.2f}%")
    report.append("")
    
    # ========== ערכים חסרים ==========
    report.append("## 5. ניתוח ערכים חסרים\n")
    report.append("| משתנה | כמות חסרים | אחוז חסרים |")
    report.append("|--------|------------|------------|")
    for col in all_data.columns:
        missing = all_data[col].isna().sum()
        missing_pct = (missing / total) * 100
        report.append(f"| {col} | {missing:,} | {missing_pct:.2f}% |")
    report.append("")
    
    # ========== עקביות חלוקת הנתונים ==========
    report.append("## 6. עקביות חלוקת הנתונים\n")
    report.append("### 6.1 בדיקת עקביות התפלגות\n")
    report.append("החלוקה בין מערכי הנתונים נחשבת עקבית אם היחסים בין המחלקות נשמרים.\n")
    
    # חישוב יחסים
    train_ratios = {}
    test_ratios = {}
    val_ratios = {}
    
    for gene_type in all_types:
        train_ratios[gene_type] = (train_df['GeneType'] == gene_type).sum() / len(train_df)
        test_ratios[gene_type] = (test_df['GeneType'] == gene_type).sum() / len(test_df)
        val_ratios[gene_type] = (validation_df['GeneType'] == gene_type).sum() / len(validation_df)
    
    report.append("| סוג גן | יחס Train | יחס Test | יחס Validation | הבדל מקסימלי |")
    report.append("|--------|-----------|-----------|----------------|--------------|")
    for gene_type in all_types:
        ratios = [train_ratios[gene_type], test_ratios[gene_type], val_ratios[gene_type]]
        max_diff = max(ratios) - min(ratios)
        report.append(f"| {gene_type} | {train_ratios[gene_type]:.4f} | {test_ratios[gene_type]:.4f} | {val_ratios[gene_type]:.4f} | {max_diff:.4f} |")
    report.append("")
    
    # ========== סיכום והמלצות ==========
    report.append("## 7. סיכום והמלצות\n")
    report.append("### 7.1 סיכום עיקרי\n")
    report.append(f"- מערך הנתונים מכיל **{total:,} רשומות** של גנים")
    report.append(f"- **{len(gene_type_counts)} סוגי גנים שונים** מזוהים במערך")
    report.append(f"- המחלקה הגדולה ביותר היא **{gene_type_counts.idxmax()}** ({max_class/total*100:.2f}%)")
    report.append(f"- המחלקה הקטנה ביותר היא **{gene_type_counts.idxmin()}** ({min_class/total*100:.2f}%)")
    report.append(f"- קיים אי-איזון משמעותי בין המחלקות (יחס {imbalance_ratio:.2f}:1)")
    report.append(f"- אורך רצף ממוצע: **{seq_lengths.mean():.1f} נוקלאוטידים**")
    report.append("")
    
    report.append("### 7.2 המלצות לניתוח נוסף\n")
    report.append("1. **טיפול באי-איזון**: מומלץ להשתמש בטכניקות כמו:")
    report.append("   - SMOTE (Synthetic Minority Oversampling Technique)")
    report.append("   - Undersampling של המחלקות הגדולות")
    report.append("   - Class weights במודל")
    report.append("")
    report.append("2. **ניתוח רצפים**:")
    report.append("   - בדיקת תבניות ברצפי נוקלאוטידים")
    report.append("   - ניתוח k-mers (תת-רצפים)")
    report.append("   - בדיקת קורלציה בין אורך רצף לסוג גן")
    report.append("")
    report.append("3. **ניתוח טקסטואלי**:")
    report.append("   - ניתוח תיאורי גנים (NLP)")
    report.append("   - חילוץ תכונות מסמלי גנים")
    report.append("")
    report.append("4. **אימות נתונים**:")
    report.append("   - בדיקת עקביות בין Symbol ל-NCBIGeneID")
    report.append("   - אימות תקינות רצפי נוקלאוטידים")
    report.append("")
    
    # כתיבת הדוח לקובץ
    report_text = "\n".join(report)
    output_file = 'דוח_מסכם_מקיף.md'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print("\n" + "="*60)
    print("דוח מסכם מקיף נוצר בהצלחה!")
    print("="*60)
    print(f"\nהדוח נשמר בקובץ: {output_file}")
    print(f"\nסיכום מהיר:")
    print(f"- סה\"כ רשומות: {total:,}")
    print(f"- מספר סוגי גנים: {len(gene_type_counts)}")
    print(f"- סוג הגן הנפוץ ביותר: {gene_type_counts.idxmax()} ({max_class:,} רשומות)")
    print(f"- יחס אי-איזון: {imbalance_ratio:.2f}:1")
    print(f"- אורך רצף ממוצע: {seq_lengths.mean():.1f} נוקלאוטידים")
    
    return report_text

if __name__ == "__main__":
    generate_comprehensive_report()

