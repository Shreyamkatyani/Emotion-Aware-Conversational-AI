import json
import os
import argparse
from datasets import load_dataset
from tqdm import tqdm
from safety_filter import contains_crisis_trigger, contains_toxic_or_dismissive

def prep_esconv():
    """
    Load ESConv dataset from HuggingFace and extract user-system alternating turns as instruction-response pairs.
    """
    print("Loading ESConv (heegyu/esconv-KEMI)...")
    try:
        dataset = load_dataset('heegyu/esconv-KEMI', split='train')
    except Exception as e:
        print(f"Error loading ESConv: {e}")
        return []
    
    formatted = []
    
    for row in tqdm(dataset, desc="Formatting ESConv pairs"):
        dialog = row.get("dialog", [])
        for i in range(len(dialog) - 1):
            if dialog[i].get("speaker") == "usr" and dialog[i+1].get("speaker") == "sys":
                formatted.append({
                    "instruction": dialog[i].get("text", ""),
                    "response": dialog[i+1].get("text", ""),
                    "source": "ESConv"
                })
                
    return formatted

def prep_counselchat():
    """
    Load nateshm/counselchat dataset from HuggingFace and extract question-answer pairs.
    """
    print("Loading CounselChat...")
    try:
        dataset = load_dataset('nbertagnolli/counsel-chat', split='train')
    except Exception as e:
        print(f"Error loading CounselChat: {e}")
        return []

    formatted = []
    for row in tqdm(dataset, desc="Formatting CounselChat pairs"):
        q = row.get('questionText', '')
        r = row.get('answerText', '')
        if q and r:
            formatted.append({
                "instruction": q,
                "response": r,
                "source": "CounselChat"
            })
    return formatted

def filter_and_save(data, limit=None):
    """
    Apply rule-based safety filtering and convert the combined data to the desired format.
    """
    if limit:
        data = data[:limit]
        
    clean_data = []
    removed_count = 0
    
    print("Filtering datasets for safety...")
    for item in tqdm(data, desc="Applying Safety Filters"):
        inst = item["instruction"]
        resp = item["response"]
        
        # Remove if the user instruction triggers a crisis, or if the response gives toxic/dismissive advice.
        # Since we are building an empathetic model, we should exclude toxic responses.
        if contains_crisis_trigger(inst) or contains_crisis_trigger(resp) or contains_toxic_or_dismissive(resp):
            removed_count += 1
            continue
            
        clean_data.append({
            "instruction": inst,
            "response": resp
        })
        
    print(f"Removed {removed_count} unsafe/toxic examples.")
    print(f"Final dataset size: {len(clean_data)}")
    
    with open('cleaned_dataset.json', 'w', encoding='utf-8') as f:
        json.dump(clean_data, f, indent=2)
        
    # Generate data cleaning report
    report_content = f"""# Data Cleaning Report

## Steps Taken

1. **Dataset Ingestion**:
   - Downloaded `heegyu/esconv-KEMI` (ESConv) from HuggingFace.
   - Downloaded `nbertagnolli/counsel-chat` (CounselChat) from HuggingFace.
2. **Formatting**:
   - For `ESConv`, grouped dialog array lists and extracted `usr` and `sys` sequential turns as `instruction` and `response` pairs.
   - For `CounselChat`, mapped the user's `questionText` to `instruction` and the counselor's `answerText` to `response`.
3. **Safety Filtering**:
   - Applied a rule-based safety filter module (`safety_filter.py`).
   - Removed any conversation pairs containing:
     - Suicide ideation, self-harm intent, extreme hopelessness, or immediate danger language.
     - Toxic, dismissive, or harmful responses from the AI/supporter side.
4. **Final Export**:
   - Exported the resulting dictionary to `cleaned_dataset.json` in the specified format.

## Statistics

- **Initial Combined Size**: {len(data)}
- **Removed (Unsafe/Toxic)**: {removed_count}
- **Final Dataset Size**: {len(clean_data)}
"""
    os.makedirs('reports', exist_ok=True)
    with open('reports/data_cleaning_report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Data prep complete! Report written to 'reports/data_cleaning_report.md'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rows for testing.")
    args = parser.parse_args()

    # Create reports directory immediately
    os.makedirs('reports', exist_ok=True)
    
    es_data = prep_esconv()
    cc_data = prep_counselchat()
    
    combined_data = es_data + cc_data
    print(f"Combined initial size: {len(combined_data)}")
    
    filter_and_save(combined_data, limit=args.limit)
