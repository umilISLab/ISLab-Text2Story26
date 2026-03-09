import pandas as pd
import json
import re
from difflib import SequenceMatcher

def create_gt_text_mapping(gt_path, poem_json_path, match_threshold=0.80, output_file="GT_mentions.csv"):
    df_gt = pd.read_csv(gt_path)
    with open(poem_json_path, 'r', encoding='utf-8') as f:
        poem_data = json.load(f)

    def normalize(t):
        if not t: return ""
        t = t.lower()
        t = re.sub(r'[àá]', 'a', t); t = re.sub(r'[èé]', 'e', t)
        t = re.sub(r'[ìí]', 'i', t); t = re.sub(r'[òó]', 'o', t)
        t = re.sub(r'[ùú]', 'u', t)
        return re.sub(r'[^a-z\s]', '', t)

    def is_name_in_text(name, text, threshold):
        norm_name = normalize(name)
        norm_text = normalize(text)
        
        if norm_name in norm_text:
            return "yes"
        
        words = norm_text.split()
        name_words = norm_name.split()
        win_size = len(name_words)
        
        for i in range(len(words) - win_size + 1):
            window = " ".join(words[i : i + win_size])
            if SequenceMatcher(None, norm_name, window).ratio() >= threshold:
                return "yes"

        if len(norm_name) >= 5:
            root = norm_name[:4]
            if re.search(rf"\b{root}[a-z]*", norm_text):
                return "yes"

        return "no"

    all_rows = []

    for canto_entry in poem_data:
        canto = int(canto_entry['canto'])
        for oct_data in canto_entry['octaves']:
            stanza_num = int(oct_data['octave_number'])
            raw_text = oct_data.get('text', "")
            
            stanza_gt = df_gt[(df_gt['Canto'] == canto) & (df_gt['Ottava'] == stanza_num)]
            characters_in_stanza = sorted(stanza_gt['name'].unique())
            
            if not characters_in_stanza:
                all_rows.append({
                    "canto": canto, "octave": stanza_num,
                    "character_name": "NONE", "is_proper_name_present": "no"
                })
            else:
                for char_name in characters_in_stanza:
                    present = is_name_in_text(char_name, raw_text, match_threshold)
                    all_rows.append({
                        "canto": canto, "octave": stanza_num,
                        "character_name": char_name, "is_proper_name_present": present
                    })

    final_df = pd.DataFrame(all_rows)
    final_df.to_csv(output_file, index=False)
    return final_df

create_gt_text_mapping("../data/GroundTruth_OF_1-12.csv", "../data/orlando_furioso.json")