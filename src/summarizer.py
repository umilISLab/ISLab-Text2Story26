from utils.utils import extract_json_safe

def generate_summary(batch_data, previous_summary=None, logger=None, client=None):
    text = batch_data["prompt_text"]

    if previous_summary is None:
        print(f"WARNING: No previous summary provided for Canto {batch_data['canto']}, {batch_data['range_label']}. Continuity might be lost.")

    if client:
        context_block = ""
        if previous_summary:
            context_block = (
                f"PREVIOUS CONTEXT:\n"
                f"To maintain continuity, here is the summary in Italian of the previous stanzas:\n"
                f"{previous_summary}\n"
                f"Use the provided context only to disambiguate references; do NOT introduce events or characters that are not explicitly present in the current text.\n" 
            )

        prompt = f"""
        You are given an excerpt from Ludovico Ariosto's 16th-century Italian chivalric epic poem Orlando Furioso.

        YOUR TASK:
        Summarize the literal plot of Canto {batch_data['canto']}, Stanzas {batch_data['range_label']}.
        The summary must be in ITALIAN.

        {context_block}
        
        CURRENT TEXT:
        {text}

        INSTRUCTIONS:
        - Write a concise but complete summary in 2-3 sentences.
        - Focus exclusively on active characters, and their physical movements or dialogue.
        - Include clear plot transitions or changes of situation.
        - Do NOT include literary analysis, metaphors, or moral themes.
        - Return ONLY valid JSON and nothing else.

        FORMAT:
        {{
        "narrative_summary": "..."
        }}
        """
        raw = client.call_llm(prompt)
        parsed = extract_json_safe(raw)

    else:
        # Mock summary for testing without LLM
        prompt = f"MOCK_PROMPT\n{text}"
        raw = '{"narrative_summary": "Mock summary for testing."}'
        parsed = {"narrative_summary": "Mock summary for testing."}

    if logger: 
        logger.log_step("summarizer", prompt, raw, parsed)
    return parsed.get("narrative_summary")