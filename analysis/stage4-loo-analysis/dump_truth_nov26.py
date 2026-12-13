import json
import torch
from credit import shapley
out = {}
for run in ("run12x", "rundup", "run8b", "run8c"):
    try:
        saved = torch.load(f"{run}/utility.pt")
        held = saved["held_out"].double()
        out[run] = {"authors": list(saved["authors"]), "runs": len(held),
                    "truth_credit_author_by_text": shapley(held.mean(0)).tolist()}
    except Exception as e:
        out[run] = {"error": repr(e)}
json.dump(out, open("truth_nov26.json", "w"))
print({k: (v.get("runs"), v.get("authors"), v.get("error")) for k, v in out.items()})
