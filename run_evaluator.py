import os
import json
import datetime
import pandas as pd
from utils.utils import load_config
from src.evaluator import Evaluator, save_plots

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def main():
    cfg = load_config("config/settings.yaml")
    e_cfg = cfg.get('evaluation', {})
    
    target_path = e_cfg.get('target_path')
    gt_path = e_cfg.get('ground_truth_path')
    similarity_threshold= e_cfg.get("similarity_threshold", 0.83)
    poem_structure_path = 'data/orlando_furioso.json'
    
    clean_name = os.path.basename(target_path).replace('.csv', '')
    evaluation_root = "evaluation"
    target_eval_dir = os.path.join(evaluation_root, clean_name)
    os.makedirs(target_eval_dir, exist_ok=True)
    
    evaluator = Evaluator(
        gt_csv_path=gt_path, 
        poem_json_path=poem_structure_path,
        match_threshold=similarity_threshold
    )
    
    results = evaluator.evaluate(target_path, max_canto_limit=12)
    
    base_filename = f"eval_{clean_name}"
    results['metadata'] = {
        "run_date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_file": target_path,
        "poem_structure": poem_structure_path, 
        "threshold": e_cfg.get('similarity_threshold', 0.85),
        "gt_deduplicated": True,
        "excluded_ranges": ["Canto 3 (22-62)", "Canto 10 (77-89)"] 
    }

    output_json_path = os.path.join(target_eval_dir, f"{base_filename}.json")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)

    # Generate plots
    save_plots(results, target_eval_dir, base_filename)

    print(f"\n--- EVALUATION COMPLETE ---")
    print(f"FOLDER: {target_eval_dir}")
    print(f"F1 Score:  {results['metrics']['f1_score']:.4f}")
    print(f"Recall:    {results['metrics']['recall']:.4f}")
    print(f"Precision: {results['metrics']['precision']:.4f}")
    print(f"Total TN:  {results['metrics']['tn_total']}")

if __name__ == "__main__":
    main()