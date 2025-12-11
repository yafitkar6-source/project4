#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
סקריפט מקיף ליצירת ויזואליזציות ותובנות על הנתונים הגנומיים
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os
import warnings
warnings.filterwarnings('ignore')

# הגדרת עברית
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

print("="*80)
print("יצירת ויזואליזציות מקיפות ותובנות")
print("="*80)

# טעינת נתונים
print("\nטוען נתונים...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
validation_df = pd.read_csv('validation.csv')

# הוספת תווית dataset
train_df['Dataset'] = 'Train'
test_df['Dataset'] = 'Test'
validation_df['Dataset'] = 'Validation'

# שילוב כל הנתונים
all_data = pd.concat([train_df, test_df, validation_df], ignore_index=True)
print(f"סה\"כ רשומות: {len(all_data):,}")

# יצירת תיקיות פלט
os.makedirs('insights/visualizations', exist_ok=True)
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

# צבעים לכל סוג גן
colors_map = {
    'PSEUDO': '#3498db',
    'BIOLOGICAL_REGION': '#e74c3c',
    'ncRNA': '#2ecc71',
    'snoRNA': '#f39c12',
    'tRNA': '#9b59b6',
    'PROTEIN_CODING': '#1abc9c',
    'OTHER': '#34495e'
}

# ============================================================================
# 1. דשבורד סקירה כללית
# ============================================================================
print("\n1. יוצר דשבורד סקירה כללית...")
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# גודל מערכי נתונים
dataset_sizes = [len(train_df), len(test_df), len(validation_df)]
dataset_names = ['Train', 'Test', 'Validation']
colors_dataset = ['#3498db', '#e74c3c', '#2ecc71']
bars = axes[0, 0].bar(dataset_names, dataset_sizes, color=colors_dataset)
axes[0, 0].set_title('גודל מערכי הנתונים', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('מספר רשומות', fontsize=12)
for i, (name, size) in enumerate(zip(dataset_names, dataset_sizes)):
    axes[0, 0].text(i, size + 200, f'{size:,}', ha='center', va='bottom', fontweight='bold')

# התפלגות GeneType (עוגה)
gene_type_counts = all_data['GeneType'].value_counts()
axes[0, 1].pie(gene_type_counts.values, labels=gene_type_counts.index, autopct='%1.1f%%',
               colors=[colors_map.get(g, '#95a5a6') for g in gene_type_counts.index],
               startangle=90, textprops={'fontsize': 10})
axes[0, 1].set_title('התפלגות סוגי גנים', fontsize=14, fontweight='bold')

# התפלגות אורך רצף
axes[0, 2].hist(all_data['SequenceLength'], bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[0, 2].axvline(all_data['SequenceLength'].mean(), color='r', linestyle='--', 
                   label=f'ממוצע: {all_data["SequenceLength"].mean():.0f}')
axes[0, 2].axvline(all_data['SequenceLength'].median(), color='g', linestyle='--',
                   label=f'חציון: {all_data["SequenceLength"].median():.0f}')
axes[0, 2].set_title('התפלגות אורך רצף', fontsize=14, fontweight='bold')
axes[0, 2].set_xlabel('אורך רצף (נוקלאוטידים)', fontsize=11)
axes[0, 2].set_ylabel('תדירות', fontsize=11)
axes[0, 2].legend()

# התפלגות GC content
axes[1, 0].hist(all_data['GC_content'], bins=50, color='#e74c3c', edgecolor='black', alpha=0.7)
axes[1, 0].axvline(all_data['GC_content'].mean(), color='r', linestyle='--',
                   label=f'ממוצע: {all_data["GC_content"].mean():.1f}%')
axes[1, 0].set_title('התפלגות תוכן GC', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('תוכן GC (%)', fontsize=11)
axes[1, 0].set_ylabel('תדירות', fontsize=11)
axes[1, 0].legend()

# התפלגות לפי dataset
gene_type_by_dataset = pd.crosstab(all_data['GeneType'], all_data['Dataset'])
gene_type_by_dataset.plot(kind='bar', ax=axes[1, 1], color=['#3498db', '#e74c3c', '#2ecc71'], width=0.8)
axes[1, 1].set_title('התפלגות לפי מערך נתונים', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('סוג גן', fontsize=11)
axes[1, 1].set_ylabel('כמות', fontsize=11)
axes[1, 1].legend(title='מערך נתונים', fontsize=9)
axes[1, 1].tick_params(axis='x', rotation=45)

# יחס אי-איזון
imbalance_ratios = gene_type_counts.max() / gene_type_counts.values
axes[1, 2].barh(gene_type_counts.index, imbalance_ratios,
               color=[colors_map.get(g, '#95a5a6') for g in gene_type_counts.index])
axes[1, 2].set_title('יחס אי-איזון במחלקות', fontsize=14, fontweight='bold')
axes[1, 2].set_xlabel('יחס אי-איזון', fontsize=11)
for i, ratio in enumerate(imbalance_ratios):
    axes[1, 2].text(ratio + 0.5, i, f'{ratio:.1f}:1', va='center', fontweight='bold')

plt.suptitle('דשבורד סקירה כללית - מערך נתונים גנומיים', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('insights/visualizations/01_overview_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 2. ניתוח אורך רצף לפי סוג גן
# ============================================================================
print("2. יוצר ניתוח אורך רצף...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Box plot
gene_types_sorted = all_data.groupby('GeneType')['SequenceLength'].median().sort_values().index
data_by_type = [all_data[all_data['GeneType'] == gt]['SequenceLength'].values for gt in gene_types_sorted]
bp = axes[0, 0].boxplot(data_by_type, labels=gene_types_sorted, patch_artist=True)
for patch, gene_type in zip(bp['boxes'], gene_types_sorted):
    patch.set_facecolor(colors_map.get(gene_type, '#95a5a6'))
axes[0, 0].set_title('אורך רצף לפי סוג גן (Box Plot)', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('סוג גן', fontsize=11)
axes[0, 0].set_ylabel('אורך רצף', fontsize=11)
axes[0, 0].tick_params(axis='x', rotation=45)

# Violin plot
data_for_violin = []
labels_for_violin = []
for gt in gene_types_sorted:
    data_for_violin.append(all_data[all_data['GeneType'] == gt]['SequenceLength'].values)
    labels_for_violin.append(gt)
parts = axes[0, 1].violinplot(data_for_violin, positions=range(len(labels_for_violin)),
                              showmeans=True, showmedians=True)
for pc, gene_type in zip(parts['bodies'], gene_types_sorted):
    pc.set_facecolor(colors_map.get(gene_type, '#95a5a6'))
axes[0, 1].set_xticks(range(len(labels_for_violin)))
axes[0, 1].set_xticklabels(labels_for_violin, rotation=45)
axes[0, 1].set_title('התפלגות אורך רצף לפי סוג גן (Violin Plot)', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('סוג גן', fontsize=11)
axes[0, 1].set_ylabel('אורך רצף', fontsize=11)

# סטטיסטיקות
stats_by_type = all_data.groupby('GeneType')['SequenceLength'].agg(['mean', 'median', 'std', 'min', 'max'])
axes[1, 0].axis('tight')
axes[1, 0].axis('off')
table = axes[1, 0].table(cellText=stats_by_type.round(1).values,
                         rowLabels=stats_by_type.index,
                         colLabels=['ממוצע', 'חציון', 'סטיית תקן', 'מינימום', 'מקסימום'],
                         cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.5)
axes[1, 0].set_title('סטטיסטיקות אורך רצף לפי סוג גן', fontsize=14, fontweight='bold', pad=20)

# היסטוגרמה מושלבת
for gene_type in gene_types_sorted[:4]:
    data = all_data[all_data['GeneType'] == gene_type]['SequenceLength']
    axes[1, 1].hist(data, bins=30, alpha=0.5, label=gene_type,
                   color=colors_map.get(gene_type, '#95a5a6'))
axes[1, 1].set_title('התפלגות אורך רצף (4 סוגי גנים עיקריים)', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('אורך רצף', fontsize=11)
axes[1, 1].set_ylabel('תדירות', fontsize=11)
axes[1, 1].legend()

plt.suptitle('ניתוח אורך רצף לפי סוג גן', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('insights/visualizations/02_sequence_length_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 3. ניתוח תוכן GC
# ============================================================================
print("3. יוצר ניתוח תוכן GC...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# GC content לפי סוג גן
gc_by_type = [all_data[all_data['GeneType'] == gt]['GC_content'].values for gt in gene_types_sorted]
bp = axes[0, 0].boxplot(gc_by_type, labels=gene_types_sorted, patch_artist=True)
for patch, gene_type in zip(bp['boxes'], gene_types_sorted):
    patch.set_facecolor(colors_map.get(gene_type, '#95a5a6'))
axes[0, 0].set_title('תוכן GC לפי סוג גן', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('סוג גן', fontsize=11)
axes[0, 0].set_ylabel('תוכן GC (%)', fontsize=11)
axes[0, 0].tick_params(axis='x', rotation=45)

# GC content vs Sequence Length
for gene_type in gene_types_sorted[:4]:
    data = all_data[all_data['GeneType'] == gene_type]
    axes[0, 1].scatter(data['SequenceLength'], data['GC_content'],
                       alpha=0.5, label=gene_type, s=20,
                       color=colors_map.get(gene_type, '#95a5a6'))
axes[0, 1].set_title('תוכן GC לעומת אורך רצף', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('אורך רצף', fontsize=11)
axes[0, 1].set_ylabel('תוכן GC (%)', fontsize=11)
axes[0, 1].legend()
axes[0, 1].set_xscale('log')

# התפלגות GC content
for gene_type in gene_types_sorted[:4]:
    data = all_data[all_data['GeneType'] == gene_type]['GC_content']
    axes[1, 0].hist(data, bins=30, alpha=0.5, label=gene_type,
                   color=colors_map.get(gene_type, '#95a5a6'))
axes[1, 0].set_title('התפלגות תוכן GC לפי סוג גן', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('תוכן GC (%)', fontsize=11)
axes[1, 0].set_ylabel('תדירות', fontsize=11)
axes[1, 0].legend()

# ממוצע GC content
gc_stats = all_data.groupby('GeneType')['GC_content'].agg(['mean', 'median', 'std'])
axes[1, 1].barh(gc_stats.index, gc_stats['mean'],
               color=[colors_map.get(g, '#95a5a6') for g in gc_stats.index])
axes[1, 1].set_title('ממוצע תוכן GC לפי סוג גן', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('ממוצע תוכן GC (%)', fontsize=11)
for i, (gene_type, mean_gc) in enumerate(zip(gc_stats.index, gc_stats['mean'])):
    axes[1, 1].text(mean_gc + 1, i, f'{mean_gc:.1f}%', va='center', fontweight='bold')

plt.suptitle('ניתוח תוכן GC', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('insights/visualizations/03_gc_content_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 4. ניתוח הרכב נוקלאוטידים
# ============================================================================
print("4. יוצר ניתוח הרכב נוקלאוטידים...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# חישוב תדירויות נוקלאוטידים לפי סוג גן
nucleotide_data = []
for gene_type in gene_types_sorted:
    type_data = all_data[all_data['GeneType'] == gene_type]
    type_seqs = type_data['NucleotideSequence'].str.replace('<', '').str.replace('>', '')
    all_seq_str = ''.join(type_seqs.dropna().astype(str).str.upper())
    if len(all_seq_str) > 0:
        counts = Counter(all_seq_str)
        total = sum(counts.values())
        freqs = {nuc: (counts.get(nuc, 0) / total * 100) for nuc in ['A', 'T', 'G', 'C']}
        nucleotide_data.append({
            'GeneType': gene_type,
            'A': freqs['A'],
            'T': freqs['T'],
            'G': freqs['G'],
            'C': freqs['C']
        })

nuc_df = pd.DataFrame(nucleotide_data).set_index('GeneType')

# Heatmap של תדירויות נוקלאוטידים
sns.heatmap(nuc_df, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[0, 0],
            cbar_kws={'label': 'אחוז (%)'}, linewidths=0.5)
axes[0, 0].set_title('תדירות נוקלאוטידים לפי סוג גן (Heatmap)', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('נוקלאוטיד', fontsize=11)
axes[0, 0].set_ylabel('סוג גן', fontsize=11)

# Bar chart של תדירויות
x = np.arange(len(nuc_df.index))
width = 0.2
axes[0, 1].bar(x - 1.5*width, nuc_df['A'], width, label='A', color='#e74c3c')
axes[0, 1].bar(x - 0.5*width, nuc_df['T'], width, label='T', color='#3498db')
axes[0, 1].bar(x + 0.5*width, nuc_df['G'], width, label='G', color='#2ecc71')
axes[0, 1].bar(x + 1.5*width, nuc_df['C'], width, label='C', color='#f39c12')
axes[0, 1].set_title('תדירות נוקלאוטידים לפי סוג גן', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('סוג גן', fontsize=11)
axes[0, 1].set_ylabel('אחוז (%)', fontsize=11)
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(nuc_df.index, rotation=45)
axes[0, 1].legend()

# יחס A:T ו-G:C
axes[1, 0].scatter(nuc_df['A'], nuc_df['T'], s=100, alpha=0.7,
                   c=[colors_map.get(g, '#95a5a6') for g in nuc_df.index])
for gene_type in nuc_df.index:
    axes[1, 0].annotate(gene_type, (nuc_df.loc[gene_type, 'A'], nuc_df.loc[gene_type, 'T']),
                        fontsize=9)
axes[1, 0].plot([0, 50], [0, 50], 'r--', alpha=0.3)
axes[1, 0].set_title('יחס A לעומת T', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('תדירות A (%)', fontsize=11)
axes[1, 0].set_ylabel('תדירות T (%)', fontsize=11)
axes[1, 0].set_xlim(0, max(nuc_df['A'].max(), nuc_df['T'].max()) * 1.1)
axes[1, 0].set_ylim(0, max(nuc_df['A'].max(), nuc_df['T'].max()) * 1.1)

axes[1, 1].scatter(nuc_df['G'], nuc_df['C'], s=100, alpha=0.7,
                   c=[colors_map.get(g, '#95a5a6') for g in nuc_df.index])
for gene_type in nuc_df.index:
    axes[1, 1].annotate(gene_type, (nuc_df.loc[gene_type, 'G'], nuc_df.loc[gene_type, 'C']),
                        fontsize=9)
axes[1, 1].plot([0, 50], [0, 50], 'r--', alpha=0.3)
axes[1, 1].set_title('יחס G לעומת C', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('תדירות G (%)', fontsize=11)
axes[1, 1].set_ylabel('תדירות C (%)', fontsize=11)
axes[1, 1].set_xlim(0, max(nuc_df['G'].max(), nuc_df['C'].max()) * 1.1)
axes[1, 1].set_ylim(0, max(nuc_df['G'].max(), nuc_df['C'].max()) * 1.1)

plt.suptitle('ניתוח הרכב נוקלאוטידים', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('insights/visualizations/04_nucleotide_composition.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 5. ניתוח מגמות וקורלציות
# ============================================================================
print("5. יוצר ניתוח מגמות וקורלציות...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# מטריצת קורלציה
numerical_cols = ['SequenceLength', 'GC_content', 'A_count', 'T_count', 'G_count', 'C_count']
corr_matrix = all_data[numerical_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, ax=axes[0, 0], cbar_kws={'label': 'קורלציה'}, linewidths=0.5)
axes[0, 0].set_title('מטריצת קורלציה בין משתנים מספריים', fontsize=14, fontweight='bold')

# אורך רצף לעומת GC content לפי סוג גן
for gene_type in gene_types_sorted:
    data = all_data[all_data['GeneType'] == gene_type]
    axes[0, 1].scatter(data['SequenceLength'], data['GC_content'],
                       alpha=0.3, label=gene_type, s=10,
                       color=colors_map.get(gene_type, '#95a5a6'))
axes[0, 1].set_title('אורך רצף לעומת תוכן GC לפי סוג גן', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('אורך רצף', fontsize=11)
axes[0, 1].set_ylabel('תוכן GC (%)', fontsize=11)
axes[0, 1].set_xscale('log')
axes[0, 1].legend(fontsize=8, ncol=2)

# התפלגות לפי dataset (stacked)
gene_type_by_dataset_pct = pd.crosstab(all_data['GeneType'], all_data['Dataset'],
                                       normalize='columns') * 100
gene_type_by_dataset_pct.plot(kind='bar', stacked=True, ax=axes[1, 0],
                               color=[colors_map.get(g, '#95a5a6') for g in gene_type_by_dataset_pct.index])
axes[1, 0].set_title('הרכב מערכי נתונים לפי סוג גן (Stacked)', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('סוג גן', fontsize=11)
axes[1, 0].set_ylabel('אחוז (%)', fontsize=11)
axes[1, 0].legend(title='מערך נתונים', fontsize=9)
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].set_ylim(0, 100)

# Heatmap של התפלגות לפי dataset
percentage_matrix = pd.crosstab(all_data['GeneType'], all_data['Dataset'],
                                normalize='columns') * 100
sns.heatmap(percentage_matrix, annot=True, fmt='.1f', cmap='YlOrRd',
            cbar_kws={'label': 'אחוז (%)'}, ax=axes[1, 1], linewidths=0.5)
axes[1, 1].set_title('Heatmap - התפלגות אחוזים לפי מערך נתונים', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('מערך נתונים', fontsize=11)
axes[1, 1].set_ylabel('סוג גן', fontsize=11)

plt.suptitle('ניתוח מגמות וקורלציות', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('insights/visualizations/05_trends_correlations.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 6. ניתוח אי-איזון מפורט
# ============================================================================
print("6. יוצר ניתוח אי-איזון מפורט...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# כמות מוחלטת
gene_type_counts_sorted = gene_type_counts.sort_values(ascending=False)
bars = axes[0, 0].bar(range(len(gene_type_counts_sorted)), gene_type_counts_sorted.values,
                      color=[colors_map.get(g, '#95a5a6') for g in gene_type_counts_sorted.index])
axes[0, 0].set_title('כמות רשומות לפי סוג גן', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('סוג גן', fontsize=11)
axes[0, 0].set_ylabel('כמות רשומות', fontsize=11)
axes[0, 0].set_xticks(range(len(gene_type_counts_sorted)))
axes[0, 0].set_xticklabels(gene_type_counts_sorted.index, rotation=45, ha='right')
for i, (gene_type, count) in enumerate(gene_type_counts_sorted.items()):
    axes[0, 0].text(i, count + 200, f'{count:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# אחוזים
percentages = (gene_type_counts_sorted / len(all_data)) * 100
bars = axes[0, 1].barh(gene_type_counts_sorted.index, percentages.values,
                       color=[colors_map.get(g, '#95a5a6') for g in gene_type_counts_sorted.index])
axes[0, 1].set_title('אחוז רשומות לפי סוג גן', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('אחוז (%)', fontsize=11)
for i, (gene_type, pct) in enumerate(percentages.items()):
    axes[0, 1].text(pct + 0.5, i, f'{pct:.1f}%', va='center', fontsize=9, fontweight='bold')

# יחס אי-איזון
max_count = gene_type_counts_sorted.max()
imbalance_ratios = max_count / gene_type_counts_sorted.values
bars = axes[1, 0].barh(gene_type_counts_sorted.index, imbalance_ratios,
                       color=[colors_map.get(g, '#95a5a6') for g in gene_type_counts_sorted.index])
axes[1, 0].set_title('יחס אי-איזון (לעומת המחלקה הגדולה)', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('יחס אי-איזון', fontsize=11)
for i, ratio in enumerate(imbalance_ratios):
    axes[1, 0].text(ratio + 0.5, i, f'{ratio:.1f}:1', va='center', fontsize=9, fontweight='bold')

# התפלגות לפי dataset
gene_type_by_dataset.plot(kind='bar', ax=axes[1, 1], color=['#3498db', '#e74c3c', '#2ecc71'], width=0.8)
axes[1, 1].set_title('התפלגות לפי מערך נתונים', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('סוג גן', fontsize=11)
axes[1, 1].set_ylabel('כמות', fontsize=11)
axes[1, 1].legend(title='מערך נתונים', fontsize=9)
axes[1, 1].tick_params(axis='x', rotation=45)

plt.suptitle('ניתוח אי-איזון במחלקות', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('insights/visualizations/06_class_imbalance_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*80)
print("כל הויזואליזציות נוצרו בהצלחה!")
print("="*80)
print("\nקבצים שנוצרו:")
print("1. insights/visualizations/01_overview_dashboard.png")
print("2. insights/visualizations/02_sequence_length_analysis.png")
print("3. insights/visualizations/03_gc_content_analysis.png")
print("4. insights/visualizations/04_nucleotide_composition.png")
print("5. insights/visualizations/05_trends_correlations.png")
print("6. insights/visualizations/06_class_imbalance_analysis.png")

