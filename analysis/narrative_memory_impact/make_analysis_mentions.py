import pandas as pd
import numpy as np
import os

def create_retrieval_analysis_table(merged_results_path, gt_mentions_path):
    df_results = pd.read_csv(merged_results_path)
    df_gt_names = pd.read_csv(gt_mentions_path)
    df_gt_names = df_gt_names.rename(columns={'octave': 'stanza'})
    
    df = pd.merge(
        df_results, 
        df_gt_names[['canto', 'stanza', 'character_name', 'is_proper_name_present']], 
        on=['canto', 'stanza', 'character_name'], 
        how='left'
    )
    
    def process_batch_context(group):
        group = group.sort_values('batch_pos')
        
        mention_positions = group[group['is_proper_name_present'] == 'yes']['batch_pos']
        has_mention = not mention_positions.empty
        
        group['batch_has_mention'] = 'yes' if has_mention else 'no'
        
        if not has_mention:
            group['mention_chronology'] = 'never_mentioned_in_batch'
            group['is_first_mention_in_batch'] = 'no'
        else:
            first_pos = mention_positions.min()
            
            group['is_first_mention_in_batch'] = group['batch_pos'].apply(
                lambda x: 'yes' if x == first_pos else 'no'
            )
            
            def categorize(pos):
                if pos < first_pos: return 'before_mention'
                if pos == first_pos: return 'at_mention'
                return 'after_mention'
            group['mention_chronology'] = group['batch_pos'].apply(categorize)
            
        return group

    enriched_df = df.groupby(['canto', 'batch_index', 'character_name'], group_keys=False).apply(process_batch_context)
    

    gt_only = enriched_df[enriched_df['status'].isin(['MATCH (TP)', 'MISS (FN)'])].copy()
    
    timing_groups = ['never_mentioned_in_batch', 'before_mention', 'at_mention', 'after_mention']
    
    print(f"\n{'Timing Category':<25} | {'Explicit?':<10} | {'Perf %':<10} | {'Distribution (TP/Total)'}")
    print("-" * 75)

    for group_name in timing_groups:
        subset = gt_only[gt_only['mention_chronology'] == group_name]
        total_tp = len(subset[subset['status'] == 'MATCH (TP)'])
        total_possible = len(subset)
        
        if total_possible == 0: continue

        main_perc = (total_tp / total_possible * 100)
        print(f"{group_name:<25} | {'ALL':<10} | {main_perc:>7.2f}% | {total_tp}/{total_possible}")

        if group_name == 'after_mention':
            for explicit in ['no', 'yes']:
                sub = subset[subset['is_proper_name_present'] == explicit]
                sub_tp = len(sub[sub['status'] == 'MATCH (TP)'])
                dist_perc = (sub_tp / total_tp * 100) if total_tp > 0 else 0
                print(f"  > {group_name:<21} | {explicit:<10} | {dist_perc:>7.2f}% | {sub_tp}/{total_tp}")
    
    return enriched_df

input_results = "merged_Qwen2.5-72B-Instruct_C1-O1_to_C12-O94_batch8_baseline_normalized.csv"
input_gt = "GT_mentions.csv"
output_csv = "NarrMemImpact_Qwen2.5-72B-Instruct_C1-O1_to_C12-O94_batch8_baseline_normalized.csv"

final_df = create_retrieval_analysis_table(input_results, input_gt)

final_df.to_csv(output_csv, index=False)