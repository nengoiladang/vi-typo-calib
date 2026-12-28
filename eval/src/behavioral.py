"""Score the frozen Vietnamese INV/DIR groups separately from Belebele."""
from collections import defaultdict
from pathlib import Path

from eval.src.data_belebele import CONDITIONS, sha256_text
from eval.src.prompt import LABELS, compute_prompt_hash
from eval.src.run_eval import validate_saved_rows
from eval.src.scoring import score_items
from vi_typo_calib.data import file_digest, read_jsonl

SOURCE = Path(__file__).resolve().parents[2] / "data/tv2/week2/behavioral_inputs.jsonl"
KINDS = (*CONDITIONS, "directional")


def load_groups(policy, path=SOURCE):
    plan = policy["behavioral"]
    if (plan["planned"] is not True or plan["include_in_G"] is not False
            or plan["models"] != ["F", "C17", "R17", "S17"] or plan["tests"] != ["INV", "DIR"]
            or plan["inputs"] != 80 or file_digest(path) != plan["inputs_sha256"]):
        raise ValueError("INV/DIR differs from day 14")
    groups = defaultdict(dict)
    rows = read_jsonl(path)
    for row in rows:
        group, kind = row["group_id"], row["condition"]
        if (kind not in KINDS or kind in groups[group] or row["item_id"] != f"{group}/{kind}"
                or row["answer"] not in LABELS):
            raise ValueError(f"Invalid INV/DIR item {row['item_id']}")
        groups[group][kind] = row
    if len(rows) != 80 or len(groups) != 20:
        raise ValueError("Expected 20 complete groups")
    for group, items in groups.items():
        if set(items) != set(KINDS):
            raise ValueError(f"Incomplete group {group}")
        clean = items["clean"]
        for kind, item in items.items():
            if (any(item[k] != clean[k] for k in ("passage", "choice_A", "choice_B", "choice_C", "choice_D"))
                    or (item["answer"] != clean["answer"]) != (kind == "directional")):
                raise ValueError(f"Invalid choices, passage or target in {group}")
    return [dict(r, passage_id=r["group_id"], split="behavioral",
                 question_variant_hash=sha256_text(r["question"])) for r in rows]


def predict(items, model, tokenizer, cfg, method, seed, device):
    result = []
    for kind in KINDS:
        batch = [i for i in items if i["condition"] == kind]
        result.extend(score_items(batch, model, tokenizer, cfg, device=device,
                                  prompt_hash=compute_prompt_hash(cfg), config_id=method,
                                  seed=seed, condition=kind))
    return result


def summarize(rows, items, method, seed, prompt_hash):
    """A stable but wrong answer fails INV. Changing to the wrong answer fails DIR."""
    if len(rows) != len(items):
        raise ValueError("Wrong INV/DIR row count")
    groups = defaultdict(dict)
    for kind in KINDS:
        expected = [i for i in items if i["condition"] == kind]
        subset = [r for r in rows if r["condition"] == kind]
        if len(subset) != len(expected):
            raise ValueError(f"Missing or unexpected {kind} rows")
        validate_saved_rows(subset, expected, dict(config_id=method, seed=seed,
                                                  condition=kind, prompt_hash=prompt_hash))
        for r in subset:
            groups[r["passage_id"]][kind] = r["correct"]
    return [dict(config_id=method, seed=seed, test="DIR" if kind == "directional" else "INV",
                 condition=kind, groups=len(groups),
                 both_correct=sum(g["clean"] and g[kind] for g in groups.values()))
            for kind in KINDS[1:]]
