import json
import os
import pandas as pd
import spacy
from transformers import pipeline
from utils.utils import load_config


def generate_ner_filename(model_name, p_cfg, raw_data):
    c_start, s_start = p_cfg['min_canto'], p_cfg['min_stanza']
    c_end = p_cfg.get('max_canto') or raw_data[-1]['canto']
    
    s_end = p_cfg.get('max_stanza')
    if s_end is None:
        for canto_data in raw_data:
            if int(canto_data['canto']) == int(c_end):
                s_end = canto_data['octaves'][-1]['octave_number']
                break
                
    clean_model_name = model_name.split('/')[-1]
    return f"{clean_model_name}_C{c_start}-O{s_start}_to_C{c_end}-O{s_end}_NER.csv"

def main():
    MODE = "NER"
    cfg = load_config()
    p_cfg = cfg['pipeline']
    
    with open(p_cfg['data_path'], 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # SpaCy
    nlp_spacy = spacy.load("it_core_news_lg")
    
    # BERT Transformer
    nlp_trans = pipeline(
        "ner", 
        model="osiria/bert-italian-cased-ner", 
        aggregation_strategy="simple",
        device=0 
    )

    spacy_rows = []
    transformer_rows = []

    for canto_data in raw_data:
        canto_num = int(canto_data['canto'])
        
        if canto_num < p_cfg['min_canto']: continue
        if p_cfg.get('max_canto') and canto_num > p_cfg['max_canto']: break
        
        octaves = canto_data['octaves']
        texts = [o['text'] for o in octaves]
        nums = [o['octave_number'] for o in octaves]

        # SpaCy
        docs = list(nlp_spacy.pipe(texts))
        for i, doc in enumerate(docs):
            names = {ent.text for ent in doc.ents if ent.label_ == "PER"}
            for name in names:
                spacy_rows.append({"canto": canto_num, "stanza": nums[i], "character_name": name})

        # BERT Transformer
        trans_results = nlp_trans(texts)
        for i, entities in enumerate(trans_results):
            names = {ent['word'] for ent in entities if ent['entity_group'] == 'PER'}
            for name in names:
                transformer_rows.append({"canto": canto_num, "stanza": nums[i], "character_name": name})

    out_dir = os.path.join("output", MODE)
    os.makedirs(out_dir, exist_ok=True)

    # SpaCy
    df_spacy = pd.DataFrame(spacy_rows)
    spacy_filename = generate_ner_filename("it_core_news_lg", p_cfg, raw_data)
    df_spacy.to_csv(os.path.join(out_dir, spacy_filename), index=False)

    # BERT Transformer
    df_trans = pd.DataFrame(transformer_rows)
    trans_filename = generate_ner_filename("bert-italian-cased-ner", p_cfg, raw_data)
    df_trans.to_csv(os.path.join(out_dir, trans_filename), index=False)

    print(f"Files saved in {out_dir}:")
    print(f"- {spacy_filename}")
    print(f"- {trans_filename}")

if __name__ == "__main__":
    main()