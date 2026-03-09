import pandas as pd
import re
import os
from collections import defaultdict
from difflib import SequenceMatcher


def quick_clean(n):
    if not n or pd.isna(n): return ""
    n = str(n).upper().strip()
    n = re.sub(r"^(IL|LA|LO|L|D|I|LE|GLI|DEL|DELLA|DEGLI|DELLE|AI|AGLI|ALLA|ALLE|ALLO)['\s]+", "", n)
    return n.replace(" ", "_").replace("'", "_").strip(".,:;_")

def is_in_skip_range(canto, stanza):
    if canto == 3 and 22 <= stanza <= 62: return True
    if canto == 10 and 77 <= stanza <= 89: return True
    return False

def fuzzy_match_name(extracted_name, gt_set, threshold=0.83):
    if not gt_set: return None
    best_match = None
    highest_score = 0
    for gt_name in gt_set:
        score = SequenceMatcher(None, extracted_name, gt_name).ratio()
        if score > highest_score:
            highest_score = score
            best_match = gt_name
    if highest_score >= threshold:
        return best_match
    return None

def merge_gt_run_with_batch(file_path):
    match = re.search(r'batch(\d+)', os.path.basename(file_path))
    batch_size = int(match.group(1)) if match else 8 
    
    df_gt = pd.read_csv("../data/GroundTruth_OF_1-12.csv")
    df_extracted = pd.read_csv(file_path)

    df_gt = df_gt.rename(columns={'Canto': 'canto', 'Ottava': 'stanza', 'name': 'character_name'})

    df_gt['name_clean'] = df_gt['character_name'].apply(quick_clean)
    df_extracted['name_clean'] = df_extracted['character_name'].apply(quick_clean)

    gt_lookup = (
        df_gt.groupby(['canto', 'stanza'])['name_clean']
        .apply(lambda x: {str(n) for n in x.unique() if n and not pd.isna(n)})
        .to_dict()
    )

    scoring_events = []
    all_cantos = sorted(df_extracted['canto'].unique())

    for canto in all_cantos:
        canto_df_ext = df_extracted[df_extracted['canto'] == canto]
        stanzas_ext = set(canto_df_ext['stanza'].unique())
        stanzas_gt = {k[1] for k in gt_lookup.keys() if k[0] == canto}
        all_stanzas = sorted(list(stanzas_ext | stanzas_gt))

        for stanza in all_stanzas:
            if is_in_skip_range(canto, stanza): 
                continue

            gt_chars = gt_lookup.get((canto, stanza), set())
            l_mask = (df_extracted['canto'] == canto) & (df_extracted['stanza'] == stanza)
            llm_pairs = df_extracted[l_mask][['name_clean', 'textual_mention']].values.tolist()
            
            curr_tp_map = defaultdict(set)
            curr_fp_map = defaultdict(set)
            curr_unknowns = set()

            for clean_name, raw_mention in llm_pairs:
                if clean_name == "UNKNOWN_CHARACTER":
                    curr_unknowns.add(raw_mention)
                    continue

                matched_gt = fuzzy_match_name(clean_name, gt_chars)
                if matched_gt:
                    curr_tp_map[matched_gt].add(raw_mention)
                else:
                    curr_fp_map[clean_name].add(raw_mention)

            b_index = (int(stanza) - 1) // batch_size + 1
            b_pos = (int(stanza) - 1) % batch_size + 1

            def add_event(name, mention, status):
                scoring_events.append({
                    'canto': canto,
                    'stanza': stanza,
                    'batch_index': b_index,
                    'batch_pos': b_pos,
                    'character_name': name,
                    'textual_mention': mention,
                    'status': status
                })

            for name, mentions in curr_tp_map.items():
                add_event(name, ", ".join(sorted(mentions)), 'MATCH (TP)')
            for name, mentions in curr_fp_map.items():
                add_event(name, ", ".join(sorted(mentions)), 'HALLUCINATION (FP)')
            for name in gt_chars - set(curr_tp_map.keys()):
                add_event(name, "N/A", 'MISS (FN)')
            for raw_u in curr_unknowns:
                add_event("UNKNOWN_CHARACTER", raw_u, 'UNKNOWN')

    final_df = pd.DataFrame(scoring_events)
    final_df.to_csv("merged_Qwen2.5-72B-Instruct_C1-O1_to_C12-O94_batch8_baseline_normalized.csv", index=False)
    return final_df

merge_gt_run_with_batch("../output/baseline/Qwen2.5-72B-Instruct_C1-O1_to_C12-O94_batch8_baseline_normalized.csv")