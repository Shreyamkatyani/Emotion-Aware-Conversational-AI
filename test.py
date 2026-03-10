import traceback
import json
from datasets import load_dataset
with open("test_out.txt", "w", encoding="utf-8") as f:
    for repo in ['bdotloh/empathetic-dialogues-contexts', 'heegyu/esconv-KEMI']:
        try:
            d = load_dataset(repo, split='train', trust_remote_code=True)
            f.write(f"{repo} length: {len(d)}\n")
            f.write(f"{repo} sample: {json.dumps(d[0])}\n")
        except Exception as e:
            f.write(f"{repo} Error:\n{traceback.format_exc()}\n")
