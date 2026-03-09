import json
import re
import os
import datetime
import yaml
import networkx as nx
from networkx.readwrite import json_graph

# Config
def load_config(config_path="config/settings.yaml"):
    """Loads settings from the YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
    
# Text processing and batching
def format_chunk_for_prompt(canto, start, end, octaves):
    formatted_text = f"### Canto {canto}, Octaves {start}-{end} ###\n\n"
    for octave in octaves:
        num = octave['octave_number']
        text = octave.get('text', '').strip()
        formatted_text += f"[Octave {num}]\n{text}\n\n"
    return formatted_text.strip()

def iterate_batches(data, min_canto=1, max_canto=None, min_stanza=1, max_stanza=None, batch_size=4):
    for canto_data in data:
        try:
            canto_id = int(canto_data["canto"])
        except (ValueError, KeyError):
            continue
        
        if canto_id < min_canto:
            continue
            
        if max_canto is not None and canto_id > max_canto:
            break

        all_octaves = canto_data.get("octaves", [])
        filtered_octaves = []

        for oct in all_octaves:
            try:
                o_num = int(oct['octave_number'])
            except (ValueError, KeyError):
                continue
                
            if canto_id == min_canto and o_num < min_stanza:
                continue
                
            if max_canto is not None and canto_id == max_canto:
                if max_stanza is not None and o_num > max_stanza:
                    continue
            
            filtered_octaves.append(oct)

        if not filtered_octaves:
            continue

        for i in range(0, len(filtered_octaves), batch_size):
            batch = filtered_octaves[i : i + batch_size]
            if not batch: 
                continue
            
            start_num = batch[0]['octave_number']
            end_num = batch[-1]['octave_number']
            
            prompt_text = format_chunk_for_prompt(canto_id, start_num, end_num, batch)
            
            yield {
                "canto": canto_id,
                "range_label": f"{start_num}-{end_num}",
                "octaves": batch,
                "prompt_text": prompt_text 
            }

# Naming files
def generate_run_id(config, raw_data, MODE):
    p_cfg = config['pipeline']
    mode = MODE
    batch_size = int(p_cfg["batch_size"])
    c_start, s_start = p_cfg['min_canto'], p_cfg['min_stanza']
    c_end = p_cfg.get('max_canto') or raw_data[-1]['canto']
    s_end = p_cfg.get('max_stanza')
    if s_end is None:
        for canto_data in raw_data:
            if int(canto_data['canto']) == int(c_end):
                s_end = canto_data['octaves'][-1]['octave_number']
                break
    model_entry = config.get('llm', {}).get('model')
    model_name = model_entry.split("/")[-1] if model_entry else "MockType"
    mem_suffix = "_wMemQwen" if p_cfg.get('use_memory') else ""
    return f"{model_name}_C{c_start}-O{s_start}_to_C{c_end}-O{s_end}_batch{batch_size}_{mode}{mem_suffix}"


# Save baseline CSV
def save_baseline_csv(filepath, data):
    import csv, os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    keys = ["canto", "stanza", "character_name", "textual_mention"]
    
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in data:
            for char in row["characters"]:
                writer.writerow({
                    "canto": row["canto"],
                    "stanza": row["stanza"],
                    "character_name": char["name"],
                    "textual_mention": char["text"]
                })
    print(f"CSV saved to: {filepath}")


# Logging and JSON
class PipelineLogger:
    def __init__(self, mode, run_id, log_dir=None):
        if log_dir:
            self.log_dir = log_dir
        else:
            self.log_dir = os.path.join("output", mode, "logs")
            
        os.makedirs(self.log_dir, exist_ok=True)
        self.filepath = os.path.join(self.log_dir, f"{run_id}.jsonl")
        
        self.current_entry = {}
        self.first_write = True
        self._write_line({
            "run_id": run_id, 
            "mode": mode, 
            "time": datetime.datetime.now().isoformat()
        })
    def start_batch(self, batch_data):
        self.current_entry = {"batch": {"canto": batch_data['canto'], "range": batch_data['range_label']}}

    def log_step(self, step, prompt, raw, parsed):
        self.current_entry[step] = {"prompt": prompt, "raw": raw, "parsed": parsed}

    def end_batch(self):
        self._write_line(self.current_entry)
        self.current_entry = {}

    def _write_line(self, data):
        def serial(obj):
            if hasattr(obj, 'dict'): return obj.dict()
            if hasattr(obj, 'model_dump'): return obj.model_dump()
            return str(obj)
        mode = 'w' if self.first_write else 'a'
        with open(self.filepath, mode, encoding='utf-8') as f:
            f.write(json.dumps(data, ensure_ascii=False, default=serial) + "\n")
        self.first_write = False


def extract_json_safe(text):
    if not text:
        return {}

    match = re.search(r'```(?:json|JSON)?\s*([\s\S]*?)\s*```', text)
    if match:
        text = match.group(1)

    start_index = text.find('{')
    end_index = text.rfind('}')
    
    if start_index == -1 or end_index == -1:
        return {}
    
    json_str = text[start_index : end_index + 1]

    json_str = re.sub(r'\}\s*\{', '}, {', json_str)

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        try:
            return json.loads(json_str.replace('\n', ' '))
        except:
            return {}
        

# Handle summary
def load_summary_lookup(summary_filepath):
    with open(summary_filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    lookup = {}
    for item in data:
        key = f"{item['canto']}_{item['range']}"
        lookup[key] = item['summary']
    return lookup

def get_aggregated_context(canto, batch_range_label, summary_lookup, current_batch_size):
    try:
        current_start = int(batch_range_label.split('-')[0])
        
        relevant_summaries = []

 
        if current_start == 1:
            prev_canto = canto - 1
            
            prev_canto_summaries = []
            for key, text in summary_lookup.items():
                k_canto, k_range = key.split('_')
                if int(k_canto) == prev_canto:
                    s_start = int(k_range.split('-')[0])
                    prev_canto_summaries.append((s_start, text))
            
            if not prev_canto_summaries:
                return None
            
            prev_canto_summaries.sort()
            
            # Determine how many summaries to take. 
            # Since summaries are size 4:
            # If batch_size=8, we need the last 2 summaries (8/4).
            # If batch_size=4, we need the last 1 summary.
            chunks_needed = max(1, current_batch_size // 4)
            
            relevant_summaries = prev_canto_summaries[-chunks_needed:]
            
            return " ".join([item[1] for item in relevant_summaries])

        else:
            lookback_start_target = current_start - current_batch_size
            
            for key, text in summary_lookup.items():
                k_canto, k_range = key.split('_')
                
                if int(k_canto) == canto:
                    s_start = int(k_range.split('-')[0])
                    s_end = int(k_range.split('-')[1])
                    
                    if s_end < current_start and s_start >= lookback_start_target:
                        relevant_summaries.append((s_start, text))
            
            if not relevant_summaries:
                return None
                
            relevant_summaries.sort()
            return " ".join([item[1] for item in relevant_summaries])
        
    except (ValueError, IndexError):
        return None