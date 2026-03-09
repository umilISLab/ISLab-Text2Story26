import pandas as pd
import re
import os
import json
from difflib import SequenceMatcher
from collections import Counter

class NameNormalizer:
    def __init__(self, threshold=0.85):
        self.threshold = threshold
        self.log_data = []

    def clear_logs(self):
        """Resets the logs between different passes."""
        self.log_data = []

    def _normalize_string(self, text):
        """Standardizes strings: Uppercase, removes articles/prepositions, underscores."""
        if not text or pd.isna(text): return ""
        n = str(text).upper().strip()
        pattern = r"^(IL|LA|LO|L|D|I|LE|GLI|DEL|DELLA|DEGLI|DELLE|AI|AGLI|ALLA|ALLE|ALLO|DI|DA|A|IN|CON|SU|PER|TRA|FRA)['\s]+"
        n = re.sub(pattern, "", n)
        n = n.replace(" ", "_").replace("'", "_")
        return n.strip(".,:;_")

    def fit_and_normalize(self, df):
        """Clusters names based on frequency and similarity."""
        self.clear_logs()
        
        temp_df = df[df['character_name'].str.upper() != "UNKNOWN_CHARACTER"].copy()
        if temp_df.empty:
            return df

        temp_df['norm_form'] = temp_df['character_name'].apply(self._normalize_string)
        
        norm_counts = Counter(temp_df['norm_form'].tolist())
        unique_norms = [item for item, count in norm_counts.most_common()]
        
        norm_to_winner = {}
        processed_norms = set()
        resolutions_count = 0

        for i, norm_a in enumerate(unique_norms):
            if norm_a in processed_norms:
                continue
            
            norm_to_winner[norm_a] = norm_a
            processed_norms.add(norm_a)
            
            
            for j in range(i + 1, len(unique_norms)):
                norm_b = unique_norms[j]
                if norm_b in processed_norms:
                    continue
                
                score = SequenceMatcher(None, norm_a, norm_b).ratio()
                
                if score >= self.threshold:
                    norm_to_winner[norm_b] = norm_a
                    processed_norms.add(norm_b)
                    resolutions_count += 1
                    
                    self.log_data.append({
                        "retained_name": norm_a,
                        "retained_count": norm_counts[norm_a],
                        "subsumed_name": norm_b,
                        "subsumed_count": norm_counts[norm_b],
                        "score": round(score, 3)
                    })
        self.log_data.append({
            "applied_threshold": self.threshold,
            "total_resolutions": resolutions_count
        })

        def final_resolver(raw_name):
            if str(raw_name).upper() == "UNKNOWN_CHARACTER":
                return "UNKNOWN_CHARACTER"
            normalized = self._normalize_string(raw_name)
            return norm_to_winner.get(normalized, normalized)

        df['character_name'] = df['character_name'].apply(final_resolver)
        return df

class EntityLinker:
    def __init__(self, name_threshold=0.85, mention_threshold=0.90, neighbor_count=5):
        self.name_threshold = name_threshold
        self.mention_threshold = mention_threshold
        self.neighbor_count = neighbor_count
        self.mention_log = []
        self.resolution_log = []

    def clean_string(self, text):
        if not text or pd.isna(text): return ""
        text = str(text).lower().strip()
        pattern = r"^(il|la|lo|l|i|gli|le|un|una|uno|un'|di|a|da|in|con|su|per|tra|fra|del|della|dei|degli|delle|al|alla|ai|agli|alle|dal|dalla|dai|dagli|dalle|nel|nella|nei|negli|nelle|col|coi|sul|sulla|sui|sugli|sulle)['\s]+"
        cleaned = re.sub(pattern, "", text)
        return cleaned if cleaned.strip() else text

    def normalize_mentions(self, df):
        self.mention_log = []
        mentions = df['textual_mention'].unique().tolist()
        cleaned_map = {m: self.clean_string(m) for m in mentions}
        all_cleaned = [cleaned_map[m] for m in df['textual_mention']]
        counts = Counter(all_cleaned)
        unique_cleaned = [m for m, _ in counts.most_common()]
        clusters = {}
        processed = set()
        for i, m_a in enumerate(unique_cleaned):
            if m_a in processed: continue
            winner = m_a.upper().replace(" ", "_")
            clusters[m_a] = winner
            processed.add(m_a)
            for j in range(i + 1, len(unique_cleaned)):
                m_b = unique_cleaned[j]
                if m_b in processed: continue
                score = SequenceMatcher(None, m_a, m_b).ratio()
                if score >= self.mention_threshold:
                    clusters[m_b] = winner
                    processed.add(m_b)
                    self.mention_log.append({"retained": winner, "subsumed": m_b.upper(), "score": round(score, 3)})
        df['mention_norm'] = df['textual_mention'].apply(lambda x: clusters.get(cleaned_map[x]))
        return df

    def get_dynamic_context(self, df, current_idx, candidates):
        found = []
        max_search = max(current_idx, len(df) - current_idx)
        for dist in range(1, max_search):
            for idx in [current_idx - dist, current_idx + dist]:
                if 0 <= idx < len(df):
                    char_name = str(df.iloc[idx]['character_name']).upper()
                    if char_name in candidates:
                        found.append({"name": char_name, "dist": dist})
            if len(found) >= self.neighbor_count: break
        if not found: return {}, {}
        counts = Counter([f['name'] for f in found])
        min_dists = {c: min([f['dist'] for f in found if f['name'] == c]) for c in candidates if any(f['name'] == c for f in found)}
        return counts, min_dists

    def resolve(self, df, bert_path=None):
        self.resolution_log = []
        bert_set = set()
        if bert_path and os.path.exists(bert_path):
            bert_df = pd.read_csv(bert_path)
            bert_set = set(bert_df['character_name'].str.upper().unique())

        df = self.normalize_mentions(df)
        
        known_df = df[df['character_name'].str.upper() != "UNKNOWN_CHARACTER"]
        lexicon = {}
        for _, row in known_df.iterrows():
            m, c = row['mention_norm'], row['character_name']
            if m not in lexicon: lexicon[m] = Counter()
            lexicon[m][c] += 1

        df_work = df.reset_index(drop=True)
        resolved_data = []

        for idx, row in df_work.iterrows():
            current_row = row.to_dict()
            char_name = str(current_row['character_name']).upper()
            mention = current_row['mention_norm']
            is_unknown = char_name == "UNKNOWN_CHARACTER"
            
            current_row['is_changed'] = False
            
            if is_unknown or (bert_set and char_name not in bert_set):
                candidates = list(lexicon.get(mention, {}).keys())
                
                if candidates:
                    counts, dists = self.get_dynamic_context(df_work, idx, candidates)
                    
                    if counts:
                        winner = sorted(candidates, key=lambda x: (counts.get(x, 0), -dists.get(x, 999)), reverse=True)[0]
                    else:
                        winner = lexicon[mention].most_common(1)[0][0]

                    if winner != char_name:
                        self.resolution_log.append({
                            "idx": idx,
                            "canto": int(current_row['canto']),
                            "stanza": int(current_row['stanza']),
                            "original": char_name,
                            "mention": current_row['textual_mention'],
                            "resolved_to": winner,
                            "reason": "unknown_res" if is_unknown else "bert_val_fail"
                        })
                        current_row['character_name'] = winner
                        current_row['is_changed'] = True

            resolved_data.append(current_row)
            
        return pd.DataFrame(resolved_data)