from utils.schemas import BaselineBatch
from utils.utils import extract_json_safe

def extract_baseline(batch_data, previous_summary=None, logger=None, client=None, batch_size=""):
    text = batch_data["prompt_text"]

    context_block = ""
    if previous_summary:
        context_block = (
            f"PREVIOUS CONTEXT:\n"
            f"To maintain narrative continuity, here is the summary (in Italian) of the {batch_size} stanzas immediately preceding the current ones:\n"
            f"{previous_summary}\n"
            f"You should use this context to resolve ambiguous character mentions (i.e., pronouns, titles, generic nouns, epithets, and noun phrases)"
            f"in the current text into their canonical Italian proper names whenever the identification is clear.\n"
        )
    
    
    prompt = f"""
    You are given an excerpt from Ludovico Ariosto's 16th-century Italian chivalric epic poem Orlando Furioso.

    YOUR TASK:
    Extract character names for Canto {batch_data['canto']}, Stanzas {batch_data['range_label']}.
    Process the text stanza by stanza, using intra-batch narrative logic to resolve references.

    {context_block}

    CURRENT TEXT:
    {text}

    INSTRUCTIONS:
    - If a character is named explicitly, return the proper name.
    - If a character is referred to by a pronoun, title, generic noun, epithet, or noun phrase, you must resolve it to their canonical Italian proper name if the context allows for a clear identification.
    - If a character appears but cannot be identified, return "unknown_character" as the name.
    - Extract the exact, strict textual mention used in the poem for the "text" field.
    - Include all individual characters specifically mentioned who exist within the fictional story world (diegesis). Do NOT generalize.
    
    EXCLUSIONS:
    - EXCLUDE groups, collective nouns, and animals (such as steeds).
    - EXCLUDE the narrator, narratee, or any figure from outside the story world.
    - EXCLUDE allegorical or metaphorical personifications unless they appear as physical, speaking characters in the scene.
    

    OUTPUT:
    - Return ONLY valid JSON in the specified format.

    FORMAT: 
    {{
    "results": [
        {{
        "stanza": int,
        "characters": [
            {{
            "name": "CanonicalName",
            "text": "textual_mention"
            }}
        ]
        }}
    ]
    }}
    """

    
    if client:
        raw = client.call_llm(prompt)
    else:
        raw = '{ "results": [ { "stanza": 1, "characters": [{"name": "Angelica", "text": "Angelica"}] } ] }'
        
    parsed = extract_json_safe(raw)
    
    if logger: 
        logger.log_step("baseline", prompt, raw, parsed)
    
    
    try:
        return BaselineBatch(**parsed)
    except Exception as e:
        print(f"Pydantic Validation Error in Baseline: {e}")
        return BaselineBatch(results=[])