from huggingface_hub import HfApi
api = HfApi()

with open("hub_results.txt", "w", encoding="utf-8") as f:
    for term in ["empathetic_dialogues", "counsel_chat", "ESConv", "MentalChat"]:
        f.write(f"--- {term} ---\n")
        datasets = list(api.list_datasets(search=term, limit=10))
        for d in datasets:
            f.write(d.id + "\n")
