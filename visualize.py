import json
from datasets import load_dataset

ds = load_dataset("qasper")

out_path = "qasper_test_preview_pretty.json"
N = 5

preview = [ds["test"][i] for i in range(N)]

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(preview, f, ensure_ascii=False, indent=2)

print("saved:", out_path)
