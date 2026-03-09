import json, os
from utils.utils import (
    load_config, iterate_batches, PipelineLogger, 
    generate_run_id, save_baseline_csv, load_summary_lookup, get_aggregated_context
)
from utils.llm_client import LLMClient
from src.baseline import extract_baseline


def main():
    MODE = "baseline"
    cfg = load_config()
    p_cfg = cfg['pipeline']
    batch_size = p_cfg.get('batch_size', 4) # Default to 4 if not set
    
    client = LLMClient(cfg) if cfg.get('llm', {}).get('model') else None

    with open(p_cfg['data_path'], 'r') as f:
        raw_data = json.load(f)

    summary_lookup = {}
    use_mem = p_cfg.get('use_memory', False)

    if use_mem:
        summary_file = p_cfg.get('summary_file')
        if summary_file and os.path.exists(summary_file):
            summary_lookup = load_summary_lookup(summary_file)
        else:
            print(f"Warning: summary_file not found. Memory disabled.")
            use_mem = False

    run_id = generate_run_id(cfg, raw_data, MODE)
    logger = PipelineLogger(MODE, run_id)
    final_results = []

    batch_gen = iterate_batches(
        raw_data, p_cfg['min_canto'], p_cfg['max_canto'], 
        p_cfg['min_stanza'], p_cfg['max_stanza'], batch_size
    )

    for batch in batch_gen:
        print(f"[BASELINE] Canto {batch['canto']} {batch['range_label']} (Memory: {'ON' if use_mem else 'OFF'})...")
        logger.start_batch(batch)
        
        # Find only the N-previous summaries
        prev_summary = None
        if use_mem:
            prev_summary = get_aggregated_context(
                batch['canto'], 
                batch['range_label'], 
                summary_lookup,
                batch_size  
            ) 

        res = extract_baseline(batch, prev_summary, logger, client, batch_size)
        
        for s_res in res.results:
            final_results.append({
                "canto": batch["canto"],
                "stanza": s_res.stanza,
                "characters": [{"name": c.name, "text": c.mention_text} for c in s_res.characters]
            })
        
        logger.end_batch()

    out_path = os.path.join("output", MODE, f"{run_id}.csv")
    save_baseline_csv(out_path, final_results)
    print(f"Baseline complete. CSV saved to: {out_path}")

if __name__ == "__main__":
    main()