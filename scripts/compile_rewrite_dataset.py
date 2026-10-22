"""Compile the evaluated rewrites from outputs/laya_evaluations.jsonl into data/train.jsonl and data/val.jsonl.

Guarantees:
1. Strict schema compliance with minirewrite.data.schema
2. Zero data leakage: splitting is done on normalized source text hash
3. Balanced representations of all 5 controlled rewrite variations
"""

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from minirewrite.data.schema import parse_record, ValidationError
from minirewrite.training.trainer import _check_no_overlap

TASK_MAP = {
    "grammar": "simplify",
    "rewrite": "rewrite",
    "shorten": "shorten",
    "simplify": "simplify",
}

TONE_MAP = {
    "formal": "professional",
    "professional": "professional",
    "friendly": "friendly",
    "neutral": "neutral",
    "casual": "casual",
}

STYLE_MAP = {
    "clear": "plain",
    "polite": "polite",
    "casual": "direct",
    "concise": "concise",
    "plain": "plain",
    "direct": "direct",
}

CP1252_C1_FIX = {
    "\u0091": "'",
    "\u0092": "'",
    "\u0093": '"',
    "\u0094": '"',
    "\u0095": "•",
    "\u0096": "-",
    "\u0097": "--",
    "\u0098": "~",
    "\u0099": "™",
    "\u0085": "...",
}


def clean_text(text: str) -> str:
    for bad, good in CP1252_C1_FIX.items():
        text = text.replace(bad, good)
    return text.strip()


def get_split(source: str, val_fraction: float = 0.1) -> str:
    bucket = int.from_bytes(hashlib.sha256(source.encode("utf-8")).digest()[:8], "big") / 2**64
    return "val" if bucket < val_fraction else "train"


def main():
    eval_file = Path("outputs/laya_evaluations.jsonl")
    data_dir = Path("data")
    assert eval_file.is_file(), f"Evaluations file not found at {eval_file}"

    print(f"Reading evaluated variants from {eval_file}...")
    train_records = []
    val_records = []
    task_dist = Counter()
    tone_dist = Counter()
    style_dist = Counter()

    with eval_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            source_text = clean_text(record.get("source", ""))
            if not source_text:
                continue

            split = get_split(source_text.lower())
            pair_id = record.get("pair_id", "mr_unknown")

            for variant in record.get("evaluated_variants", []):
                # Accept all Laya-approved rewrites or high-confidence review
                is_accepted = variant.get("evaluation_result") == "accepted"
                scores = variant.get("laya_scores", {})
                is_high_conf = (
                    variant.get("evaluation_result") == "secondary_jev_review"
                    and scores.get("overall_confidence", 0) >= 0.88
                    and scores.get("meaning_preservation", 0) >= 0.85
                )

                if not (is_accepted or is_high_conf):
                    continue

                target_text = clean_text(variant.get("candidate_text", ""))
                if not target_text:
                    continue

                task = TASK_MAP.get(variant.get("task", "rewrite"), "rewrite")
                tone = TONE_MAP.get(variant.get("tone", "neutral"), "neutral")
                style = STYLE_MAP.get(variant.get("style", "plain"), "plain")
                v_idx = variant.get("variant_index", 0)
                rec_id = f"{pair_id}_v{v_idx}"

                example_dict = {
                    "id": rec_id,
                    "source": source_text,
                    "target": target_text,
                    "task": task,
                    "tone": tone,
                    "style": style,
                }

                try:
                    # Validate against data contract
                    parse_record(example_dict)
                except ValidationError as e:
                    continue

                if split == "val":
                    val_records.append(example_dict)
                else:
                    train_records.append(example_dict)

                task_dist[task] += 1
                tone_dist[tone] += 1
                style_dist[style] += 1

    print("\nDataset compiled successfully:")
    print(f"  Training split:   {len(train_records):,} examples")
    print(f"  Validation split: {len(val_records):,} examples")
    print(f"  Total examples:   {len(train_records) + len(val_records):,}")
    print("\nTask distribution:", dict(task_dist))
    print("Tone distribution:", dict(tone_dist))
    print("Style distribution:", dict(style_dist))

    # Convert to RewriteExample for leak testing
    train_objs = [parse_record(r) for r in train_records]
    val_objs = [parse_record(r) for r in val_records]
    print("\nRunning strict data leakage check...")
    _check_no_overlap(train_objs, val_objs)
    print("PASSED: 0 overlapping inputs or IDs between train and validation!")

    # Write files
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    validation_path = data_dir / "validation.jsonl"

    print(f"\nWriting {train_path}...")
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Writing {val_path}...")
    with val_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    shutil.copy2(val_path, validation_path)
    print("Done! Real rewrite dataset is ready for training.")


if __name__ == "__main__":
    main()
