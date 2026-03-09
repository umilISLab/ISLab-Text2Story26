import json, os
from utils.utils import load_config, iterate_batches, PipelineLogger, generate_run_id
from utils.llm_client import LLMClient
from src.summarizer import generate_summary


def main():
    MODE = "summarization"
    cfg = load_config()
    
    model_name = cfg.get('llm', {}).get('model')
    if not model_name:
        print("--- RUNNING IN MOCK MODE (No model specified in config) ---")
        client = None
    else:
        client = LLMClient(cfg)

    with open(cfg['pipeline']['data_path'], 'r') as f:
        raw_data = json.load(f)

    run_id = generate_run_id(cfg, raw_data, MODE)
    logger = PipelineLogger(MODE, run_id)
    
    results = []
    last_summary = "Inizio del poema."
    p = cfg['pipeline']

    for batch in iterate_batches(raw_data, p['min_canto'], p['max_canto'], p['min_stanza'], p['max_stanza'], p['batch_size']):
        print(f"[SUMMARY] Canto {batch['canto']} {batch['range_label']}...")
        logger.start_batch(batch)
        
        current_summary = generate_summary(batch, last_summary, logger, client)
        
        results.append({
            "canto": batch['canto'], 
            "range": batch['range_label'], 
            "summary": current_summary
        })
        
        last_summary = current_summary
        logger.end_batch()

    out_dir = os.path.join("output", MODE)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{run_id}.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()