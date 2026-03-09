import pandas as pd
import json
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import matplotlib.patches as mpatches
from difflib import SequenceMatcher

class Evaluator:
    def __init__(self, gt_csv_path, poem_json_path, match_threshold=0.83):
        self.gt_df = pd.read_csv(gt_csv_path)
        self.match_threshold = match_threshold
        
        with open(poem_json_path, 'r', encoding='utf-8') as f:
            self.poem_data = json.load(f)
        
        self.gt_df['name_clean'] = self.gt_df['name'].apply(self.quick_clean)
        
        self.gt_lookup = (
            self.gt_df.groupby(['Canto', 'Ottava'])['name_clean']
            .apply(lambda x: {str(n) for n in x.unique() if n and not pd.isna(n)})
            .to_dict()
        )

    def quick_clean(self, n):
        """Standardizes names for matching."""
        if not n or pd.isna(n): return ""
        n = str(n).upper().strip()
        n = re.sub(r"^(IL|LA|LO|L|D|I|LE|GLI|DEL|DELLA|DEGLI|DELLE|AI|AGLI|ALLA|ALLE|ALLO)['\s]+", "", n)
        return n.replace(" ", "_").replace("'", "_").strip(".,:;_")

    def fuzzy_match_name(self, extracted_name, gt_set):
        """Returns (best_match_name, similarity_score) only if >= threshold."""
        if not gt_set: return None, 0
        
        best_match = None
        highest_score = 0
        
        for gt_name in gt_set:
            score = SequenceMatcher(None, extracted_name, gt_name).ratio()
            if score > highest_score:
                highest_score = score
                best_match = gt_name
                
        if highest_score >= self.match_threshold:
            return best_match, round(highest_score, 3)
        return None, 0

    def is_in_skip_range(self, canto, stanza):
        if canto == 3 and 22 <= stanza <= 62: return True
        if canto == 10 and 77 <= stanza <= 89: return True
        return False

    def evaluate(self, target_csv_path, max_canto_limit=12):
        target_df = pd.read_csv(target_csv_path)
        if target_df.empty:
            return {"metrics": {}, "counts": {}, "per_stanza": [], "detailed_matches": []}

        tp, fp, fn, tn = 0, 0, 0, 0
        gt_empty_stanzas, total_stanzas_evaluated = 0, 0
        per_stanza_results = []
        detailed_matches = [] 
        logged_variants = set() 

        for canto_entry in self.poem_data:
            canto = int(canto_entry['canto'])
            if canto > max_canto_limit: continue 

            llm_canto_data = target_df[target_df['canto'] == canto]

            for octave in canto_entry['octaves']:
                stanza = int(octave['octave_number'])
                if self.is_in_skip_range(canto, stanza): continue

                total_stanzas_evaluated += 1
                gt_chars = self.gt_lookup.get((canto, stanza), set())
                
                if not gt_chars: 
                    gt_empty_stanzas += 1

                l_mask = llm_canto_data['stanza'] == stanza
                llm_raw = llm_canto_data[l_mask]['character_name'].astype(str).tolist()
                
                llm_knowns = {self.quick_clean(n) for n in llm_raw if n.upper() != "UNKNOWN_CHARACTER"}

                curr_tp_set = set()
                curr_fp_set = set()
                
                for l_name in llm_knowns:
                    matched_gt, score = self.fuzzy_match_name(l_name, gt_chars)
                    
                    if matched_gt:
                        curr_tp_set.add(matched_gt)
                        
                        variant_key = f"{l_name}->{matched_gt}"
                        if self.match_threshold <= score < 1.0 and variant_key not in logged_variants:
                            detailed_matches.append({
                                "llm_extracted": l_name,
                                "gt_resolved": matched_gt,
                                "similarity_score": round(score,3),
                                "threshold": self.match_threshold
                            })
                            logged_variants.add(variant_key)
                    else:
                        curr_fp_set.add(l_name)

                curr_fn_set = gt_chars - curr_tp_set
                curr_tn = 1 if (not gt_chars and not llm_raw) else 0

                tp += len(curr_tp_set)
                fp += len(curr_fp_set)
                fn += len(curr_fn_set)
                tn += curr_tn

                per_stanza_results.append({
                    "canto": canto, "stanza": stanza,
                    "gt_characters": sorted(list(gt_chars)),
                    "tp": sorted(list(curr_tp_set)), 
                    "fp": sorted(list(curr_fp_set)), 
                    "fn": sorted(list(curr_fn_set)),
                    "is_tn": bool(curr_tn)
                })

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "metrics": {
                "precision": round(precision, 4), 
                "recall": round(recall, 4),
                "f1_score": round(f1, 4), 
                "tn_total": tn,
                "gt_empty_stanzas": gt_empty_stanzas, 
                "total_stanzas_evaluated": total_stanzas_evaluated
            },
            "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "detailed_matches": detailed_matches,
            "per_stanza": per_stanza_results
             
        }

# PLOTS    
def save_plots(results, output_dir, base_filename):
    folders = {
        "metrics": os.path.join(output_dir, "plots", "metrics"),
        "characters": os.path.join(output_dir, "plots", "characters")
    }
    for path in folders.values(): os.makedirs(path, exist_ok=True)
    
    df_stanza = pd.DataFrame(results['per_stanza'])
    df_stanza['tp_count'] = df_stanza['tp'].apply(len)
    df_stanza['fp_count'] = df_stanza['fp'].apply(len)
    df_stanza['fn_count'] = df_stanza['fn'].apply(len)

 
    counts = results['counts']
    cm = [[counts['tn'], counts['fp']], [counts['fn'], counts['tp']]]
    
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', 
                xticklabels=['Negative', 'Positive'], 
                yticklabels=['Negative', 'Positive'])
    plt.title(f"Confusion Matrix:\n{base_filename}")
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Extracted (LLM)')
    plt.savefig(os.path.join(folders["metrics"], f"cm_{base_filename}.png"))
    plt.close()

    canto_perf = df_stanza.groupby('canto')[['tp_count', 'fp_count', 'fn_count']].sum()
    

    canto_perf['f1'] = (2 * canto_perf['tp_count']) / (2 * canto_perf['tp_count'] + canto_perf['fp_count'] + canto_perf['fn_count'])
    canto_perf['f1'] = canto_perf['f1'].fillna(0) 

    colors = ['#1a9850', '#d73027', '#4575b4'] 
    
    fig, ax1 = plt.subplots(figsize=(15, 7))

    canto_perf[['tp_count', 'fp_count', 'fn_count']].plot(
        kind='bar', 
        ax=ax1,
        stacked=False, 
        color=colors, 
        width=0.8,
        edgecolor='white',
        linewidth=0.5
    )
    
    ax2 = ax1.twinx()
    
    
    line = ax2.plot(range(len(canto_perf)), canto_perf['f1'], 
                    color="#84437D", marker='o', linewidth=2, 
                    markersize=5, label="F1 Score", zorder=100, alpha= 0.6)
    
    for i, val in enumerate(canto_perf['f1']):
        ax2.annotate(f'{val:.1%}', 
                    (i, val), 
                    textcoords="offset points", 
                    xytext=(0, 10), 
                    ha='center', 
                    fontsize=9, 
                    )

    ax1.set_title(f"Performance and F1 Score by Canto for Best Run", fontsize=16, pad=20)
    ax1.set_ylabel("Counts", fontsize=12)
    ax1.set_xlabel("Canto", fontsize=12)
    ax2.set_ylabel("F1 Score")
    
    ax2.set_ylim(0, 1.1)
    ax1.set_xticklabels(canto_perf.index, rotation=0)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, 
               ["True Positives", "False Positives", "False Negatives", "F1 Score"], 
               loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=10)

    ax1.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    ax1.set_axisbelow(True) 

    for p in ax1.patches:
        if p.get_height() > 0:
            ax1.annotate(str(int(p.get_height())), 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 7), 
                        textcoords='offset points', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(folders["metrics"], f"combined_perf_f1_{base_filename}.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # PLOT: Character Recall
    all_gt = [char for s in results['per_stanza'] for char in s['gt_characters']]
    all_tp = [char for s in results['per_stanza'] for char in s['tp']]
    if all_gt:
        gt_cnt = Counter(all_gt)
        tp_cnt = Counter(all_tp)
        top_chars = [item[0] for item in gt_cnt.most_common(20)]
        char_recall = {c: (tp_cnt.get(c, 0) / gt_cnt[c]) for c in top_chars}
        char_df = pd.DataFrame(list(char_recall.items()), columns=['Character', 'Recall']).sort_values('Recall', ascending=False)
        plt.figure(figsize=(10, 8))
        sns.barplot(data=char_df, x='Recall', y='Character', hue='Character', palette='magma', legend=False)
        plt.axvline(x=results['metrics']['recall'], color='red', linestyle='--', label=f"Avg Recall: {results['metrics']['recall']}")
        plt.title("Recognition Recall (Top 20 Characters)")
        plt.legend()
        plt.xlim(0, 1)
        plt.savefig(os.path.join(folders["characters"], f"char_recall_{base_filename}.png"))
        plt.close()

    # PLOT: F1-Score Trend
    canto_metrics = []
    for c, group in df_stanza.groupby('canto'):
        tp_s = group['tp_count'].sum()
        fp_s = group['fp_count'].sum()
        fn_s = group['fn_count'].sum()
        f1 = (2 * tp_s) / (2 * tp_s + fp_s + fn_s) if (2 * tp_s + fp_s + fn_s) > 0 else 0
        canto_metrics.append({'canto': c, 'f1': f1})
    print(canto_metrics)
    trend_df = pd.DataFrame(canto_metrics)
    plt.figure(figsize=(12, 5))
    plt.plot(trend_df['canto'], trend_df['f1'], marker='o', color='#8e44ad', linewidth=2)
    plt.fill_between(trend_df['canto'], trend_df['f1'], color='#8e44ad', alpha=0.1)
    plt.title("F1-Score Trend across Cantos", fontsize=14)
    plt.ylabel("F1 Score")
    plt.xlabel("Canto Number")
    plt.ylim(0, 1.1)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.savefig(os.path.join(folders["metrics"], f"f1_trend_{base_filename}.png"))
    plt.close()

    all_gt = [char for s in results['per_stanza'] for char in s['gt_characters']]
    gt_total_counts = Counter(all_gt)


    # PLOT: Hallucinations (False Positives)
    all_fps = [char for s in results['per_stanza'] for char in s['fp']]
    if all_fps:
        fp_counts = Counter(all_fps).most_common(10) 
        names, freqs = zip(*fp_counts)
        
        unique_freqs = sorted(set(freqs), reverse=True)
        val_palette = sns.color_palette("Reds_r", n_colors=len(unique_freqs))
        color_map = dict(zip(unique_freqs, val_palette))
        bar_colors = [color_map[f] for f in freqs]

        plt.figure(figsize=(11, len(names) * 0.35))
        ax = sns.barplot(x=list(freqs), y=list(names), palette=bar_colors, hue=list(names), legend=False)
        
        max_f = max(freqs) if freqs else 1
        ax.set_xlim(0, max_f * 1.195) 

        for i, p in enumerate(ax.patches):
            width = p.get_width()
            char_name = names[i]
            gt_count = gt_total_counts.get(char_name, 0)
            if gt_count > 0:
                perc_text = f"{int(width)} ({ (width/gt_count)*100 :.1f}% of GT)"
            else:
                perc_text = f"{int(width)} (not in GT)"

            ax.text(width + 0.1, p.get_y() + p.get_height()/2, perc_text, 
                    va='center', fontsize=9, color='maroon', fontweight='bold')

        plt.title("False Positives", fontsize=14, pad=15)
        plt.xlabel("Frequency of Hallucination")
        plt.ylabel("Labels (Normalized)")
        plt.tight_layout()
        plt.savefig(os.path.join(folders["characters"], f"hallucinations_{base_filename}.png"), bbox_inches='tight')
        plt.close()

    # PLOT: Misses (False Negatives)
    all_fns = [char for s in results['per_stanza'] for char in s['fn']]
    if all_fns:
        fn_counts = Counter(all_fns).most_common(10)
        names, freqs = zip(*fn_counts)

        unique_freqs_fn = sorted(set(freqs), reverse=True)
        val_palette_fn = sns.color_palette("Blues_r", n_colors=len(unique_freqs_fn))
        color_map_fn = dict(zip(unique_freqs_fn, val_palette_fn))
        bar_colors_fn = [color_map_fn[f] for f in freqs]
        
        plt.figure(figsize=(11, len(names) * 0.35))
        ax = sns.barplot(x=list(freqs), y=list(names), palette=bar_colors_fn, hue=list(names), legend=False)
        
        max_f = max(freqs) if freqs else 1
        ax.set_xlim(0, max_f * 1.21) 

        for i, p in enumerate(ax.patches):
            width = p.get_width()
            char_name = names[i]
            gt_count = gt_total_counts.get(char_name, 1) 
            miss_rate = (width / gt_count) * 100
            
            ax.text(width + 0.1, p.get_y() + p.get_height()/2, 
                    f'{int(width)} ({miss_rate:.1f}% miss rate)', 
                    va='center', fontsize=9, color='midnightblue', fontweight='bold')

        plt.title("False Negatives", fontsize=14, pad=15)
        plt.xlabel("Frequency of Misses")
        plt.ylabel("Labels (Normalized)")
        plt.tight_layout()
        plt.savefig(os.path.join(folders["characters"], f"misses_fn_{base_filename}.png"), bbox_inches='tight')
        plt.close()

    # PLOT: Stanza-level Barcode Strip

    cantos_sorted = sorted(df_stanza['canto'].unique())
    n_cantos = len(cantos_sorted)
    max_stanza_global = df_stanza['stanza'].max()
    
    global_max_count = max(
        df_stanza['tp_count'].max(), 
        df_stanza['fp_count'].max(), 
        df_stanza['fn_count'].max()
    )
    norm_factor = global_max_count if global_max_count > 0 else 1


    fig, axes = plt.subplots(nrows=n_cantos, ncols=1, 
                             figsize=(20, max(4, n_cantos * 1.2)), 
                             sharex=True, squeeze=False)
    axes = axes.flatten() 

    base_colors_rgb = np.array([
        [1, 0, 0], 
        [0, 1, 0], 
        [0, 0, 1]  
    ])

    for ax, canto_idx in zip(axes, cantos_sorted):
        canto_data = df_stanza[df_stanza['canto'] == canto_idx].set_index('stanza')
 
        img_grid = np.full((3, max_stanza_global, 4), 0.95) 

        for s in range(1, max_stanza_global + 1):
            col_idx = s - 1
            
            if s in canto_data.index:
                row_data = canto_data.loc[s]
                counts = [row_data['fp_count'], row_data['tp_count'], row_data['fn_count']]
                
                for row_idx in range(3):
                    img_grid[row_idx, col_idx, :3] = base_colors_rgb[row_idx]
                    normalized_intensity = np.sqrt(counts[row_idx] / norm_factor)
                    img_grid[row_idx, col_idx, 3] = min(1.0, normalized_intensity)

        ax.imshow(img_grid, aspect='auto', interpolation='nearest', extent=[0.5, max_stanza_global + 0.5, -0.5, 2.5])

        ax.set_ylabel(f"Canto {canto_idx}", rotation=0, ha='right', va='center', fontsize=10, fontweight='bold')
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['FN (Miss)', 'TP (Match)', 'FP (Hallu)'], fontsize=7)
        ax.tick_params(axis='y', length=0) 
        ax.grid(False) 

    axes[-1].set_xlabel("Stanza Number", fontsize=12)
    
    tick_step = 20 if max_stanza_global > 150 else (10 if max_stanza_global > 50 else 5)
    xticks = np.arange(1, max_stanza_global + 1, tick_step)
    axes[-1].set_xticks(xticks)
    axes[-1].set_xticklabels(xticks)
    
    fig.suptitle(f"Stanza-Level Performance Barcode: {base_filename}\n(Color Intensity relates to Count. Max intensity = {global_max_count} mentions in one stanza)", 
                 y=1.01, fontsize=14)
    
    legend_patches = [
        mpatches.Patch(color='#d73027', label='Red: Hallucinations (FP)'),
        mpatches.Patch(color='#1a9850', label='Green: Matches (TP)'),
        mpatches.Patch(color='#4575b4', label='Blue: Misses (FN)'),
        mpatches.Patch(color='#f2f2f2', label='Gray: No Stanza exists')
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.05), frameon=False)

    plt.subplots_adjust(hspace=0.05, bottom=0.1)
    
    barcode_path = os.path.join(folders["metrics"], f"barcode_stanza_perf_{base_filename}.png")
    plt.savefig(barcode_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Barcode plot saved: {barcode_path}")