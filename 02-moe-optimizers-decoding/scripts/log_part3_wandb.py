"""
scripts/log_part3_wandb.py — upload ALREADY COMPUTED Part 3 results to WandB (no model, no GPU, no re-running).

    WANDB_API_KEY=... python scripts/log_part3_wandb.py [assets/part3_results.json]

Creates one WandB run per decoding configuration (same names the evaluation would have used), plus a summary table.
"""

import json
import os
import sys

import wandb

path = sys.argv[1] if len(sys.argv) > 1 else "assets/part3_results.json"
results = json.load(open(path, encoding="utf-8"))
project = os.environ.get("WANDB_PROJECT", "anlp-a2-part3")

for r in results:
    run = wandb.init(project=project, name=f"decoding-{r['label']}", tags=["part3", r["strategy"], "uploaded-from-json"],
                     config={"strategy": r["strategy"], **{k: v for k, v in r["params"].items() if v is not None}},
                     reinit=True)
    run.log({k: v for k, v in r.items() if isinstance(v, (int, float))})
    run.finish()

summary = wandb.init(project=project, name="part3-summary", tags=["part3", "summary"], reinit=True)
cols = ["label", "gen_ppl", "ref_ppl", "accuracy_token_f1", "bleu", "distinct_2", "rep_rate_4gram",
        "avg_time_per_sample_s", "total_time_s"]
summary.log({"results": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in results])})
summary.finish()
print(f"logged {len(results)} configurations to WandB project '{project}'")
