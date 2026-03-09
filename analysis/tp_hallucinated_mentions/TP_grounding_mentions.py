import pandas as pd
import json
import os
import re
import unicodedata
from difflib import SequenceMatcher

class GroundingEvaluator:
    
    def __init__(self, gt_csv_path, poem_json_path, match_threshold=0.70, grounding_threshold=0.80):
        self.gt_df = pd.read_csv(gt_csv_path)
        self.match_threshold = match_threshold
        self.grounding_threshold = grounding_threshold
        
        with open(poem_json_path, 'r', encoding='utf-8') as f:
            self.poem_data = json.load(f)
        
        self.text_lookup = {}
        self.gt_df['name_clean'] = self.gt_df['name'].apply(self.quick_clean)
        self.gt_lookup = (
            self.gt_df.groupby(['Canto', 'Ottava'])['name_clean']
            .apply(lambda x: {str(n) for n in x.unique() if n and not pd.isna(n)})
            .to_dict()
        )
        
        for c_entry in self.poem_data:
            canto = int(c_entry['canto'])
            for oct_data in c_entry['octaves']:
                stanza = int(oct_data['octave_number'])
                stanza_text = oct_data.get('text', "")
                self.text_lookup[(canto, stanza)] = stanza_text.replace('\n', ' ')

    def normalize_text(self, t):
        if not t: return ""
        t = str(t).lower().strip()
        return "".join(
            c for c in unicodedata.normalize('NFD', t)
            if unicodedata.category(c) != 'Mn'
        )

    def quick_clean(self, n):
        if not n or pd.isna(n): return ""
        n = str(n).upper().strip()
        n = re.sub(r"^(IL|LA|LO|L|D|I|LE|GLI|DEL|DELLA|DEGLI|DELLE|AI|AGLI|ALLA|ALLE|ALLO)['\s]+", "", n)
        return n.replace(" ", "_").replace("'", "_").strip(".,:;_")

    def fuzzy_match_name(self, extracted_name, gt_set):
        if not gt_set: return None, 0
        best_match, highest_score = None, 0
        for gt_name in gt_set:
            score = SequenceMatcher(None, extracted_name, gt_name).ratio()
            if score > highest_score:
                highest_score, best_match = score, gt_name
        if highest_score >= self.match_threshold:
            return best_match, round(highest_score, 3)
        return None, 0

    def find_textual_match(self, query, source_text):
        if not query or str(query).upper() == "NAN":
            return False, "N/A", 0, "NONE"
        q_norm = self.normalize_text(query)
        s_norm = self.normalize_text(source_text)
        if q_norm in s_norm:
            return True, query, 1.0, "DIRECT"
        words = s_norm.split()
        q_words = q_norm.split()
        win_size = max(1, len(q_words) + 1)
        best_s, best_f = 0, None
        for i in range(len(words) - win_size + 1):
            window = " ".join(words[i : i + win_size])
            score = SequenceMatcher(None, q_norm, window).ratio()
            if score > best_s:
                best_s, best_f = score, window
        if best_s >= self.grounding_threshold:
            return True, best_f, round(best_s, 3), "FUZZY"
        return False, "NOT_FOUND_IN_TEXT", round(best_s, 3), "FAILED"

    def is_in_skip_range(self, canto, stanza):
        if canto == 3 and 22 <= stanza <= 62: return True
        if canto == 10 and 77 <= stanza <= 89: return True
        return False

    def evaluate(self, target_csv_path, max_canto_limit=12):
        target_df = pd.read_csv(target_csv_path)
        tp_total, fp_total, fn_total = 0, 0, 0
        csv_rows = [] 
        
        grounding_stats = {
            "TP": {"total": 0, "found": 0, "direct": 0, "fuzzy": 0},
            "FP": {"total": 0, "found": 0, "direct": 0, "fuzzy": 0},
            "UNKNOWN": {"total": 0, "found": 0, "direct": 0, "fuzzy": 0}
        }

        for canto_entry in self.poem_data:
            canto = int(canto_entry['canto'])
            if canto > max_canto_limit: continue

            for octave in canto_entry['octaves']:
                stanza = int(octave['octave_number'])
                if self.is_in_skip_range(canto, stanza): continue

                gt_chars = self.gt_lookup.get((canto, stanza), set())
                source_text = self.text_lookup.get((canto, stanza), "")
                
                l_mask = (target_df['canto'] == canto) & (target_df['stanza'] == stanza)
                llm_rows = target_df[l_mask]

                known_rows = llm_rows[llm_rows['character_name'].str.upper() != "UNKNOWN_CHARACTER"]
                llm_knowns_set = {self.quick_clean(n) for n in known_rows['character_name'].astype(str)}

                curr_tp_set = set()
                curr_fp_set = set()

                for l_name in llm_knowns_set:
                    matched_gt, _ = self.fuzzy_match_name(l_name, gt_chars)
                    if matched_gt:
                        curr_tp_set.add(matched_gt)
                    else:
                        curr_fp_set.add(l_name)

                curr_fn_set = gt_chars - curr_tp_set
                tp_total += len(curr_tp_set)
                fp_total += len(curr_fp_set)
                fn_total += len(curr_fn_set)

                for _, row in llm_rows.iterrows():
                    raw_name = str(row['character_name'])
                    text_mention = str(row['textual_mention'])
                    clean_name = self.quick_clean(raw_name)
                    
                    if raw_name.upper() == "UNKNOWN_CHARACTER":
                        cat = "UNKNOWN"
                    else:
                        matched_gt, _ = self.fuzzy_match_name(clean_name, gt_chars)
                        cat = "TP" if matched_gt else "FP"

                    is_found, fragment, g_score, m_type = self.find_textual_match(text_mention, source_text)
                    
                    grounding_stats[cat]["total"] += 1
                    if is_found: 
                        grounding_stats[cat]["found"] += 1
                        if m_type == "DIRECT": grounding_stats[cat]["direct"] += 1
                        else: grounding_stats[cat]["fuzzy"] += 1

                    csv_rows.append({
                        "canto": canto,
                        "stanza": stanza,
                        "category": cat,
                        "character_name": raw_name,
                        "textual_mention_extracted": text_mention,
                        "grounded": is_found,
                        "match_type": m_type,
                        "text_match_result": fragment,
                        "similarity_score": g_score
                    })

        return pd.DataFrame(csv_rows)

if __name__ == "__main__":
    GT_PATH = "data/GroundTruth_OF_1-12.csv"
    POEM_JSON = "data/orlando_furioso.json"
    TARGET_CSV = "output/normalization/Qwen2.5-72B-Instruct_C1-O1_to_C12-O94_batch8_baseline_wMemQwen_normalized.csv"

    evaluator = GroundingEvaluator(GT_PATH, POEM_JSON)
    df_results = evaluator.evaluate(TARGET_CSV)
    df_results.to_csv("TP_grounding_mentions.csv", index=False)
