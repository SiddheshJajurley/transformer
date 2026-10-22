"""Prepare and format the local dataset splits for MiniRewrite training.

Adapts raw data:
- maps pair_id -> id
- fixes any latin-1/cp1252 control characters (e.g. U+0092 -> apostrophe)
- maps task labels to ALLOWED_TASKS ("rewrite", "simplify", "shorten")
- fills unconditioned tone with "neutral" and style with "plain"
- validates every single record against minirewrite.data.schema.parse_record
- saves clean data/train.jsonl, data/val.jsonl, and data/test.jsonl
"""

import json
import shutil
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from minirewrite.data.schema import parse_record, ValidationError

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

TASK_MAP = {
    "paraphrasing": "rewrite",
    "simplification": "simplify",
    "grammar": "rewrite",
    "gec": "rewrite",
    "rewrite": "rewrite",
    "shorten": "shorten",
    "simplify": "simplify",
}


def clean_text(text: str) -> str:
    for bad_char, good_char in CP1252_C1_FIX.items():
        text = text.replace(bad_char, good_char)
    return text


def format_split(input_path: Path, output_path: Path, split_name: str) -> int:
    print(f"Processing {split_name} from {input_path} -> {output_path}...")
    valid_records = []
    seen_ids = set()
    skipped_duplicates = 0
    errors = 0

    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            raw = json.loads(line_str)
            rec_id = str(raw.get("pair_id") or raw.get("id") or f"{split_name}_{line_no:06d}")
            if rec_id in seen_ids:
                rec_id = f"{rec_id}_{line_no}"
            seen_ids.add(rec_id)

            rec = {
                "id": rec_id,
                "source": clean_text(raw.get("source", "")),
                "target": clean_text(raw.get("target", "")),
                "task": TASK_MAP.get(raw.get("task", "rewrite"), "rewrite"),
                "tone": str(raw.get("tone") or "neutral").lower(),
                "style": str(raw.get("style") or "plain").lower(),
            }

            try:
                example = parse_record(rec)
                valid_records.append(rec)
            except ValidationError as e:
                errors += 1
                if errors <= 3:
                    print(f"  Line {line_no} error: {e}")

    if errors > 0:
        print(f"  WARNING: {errors} records had validation errors!")
    else:
        print(f"  All {len(valid_records):,} records validated perfectly!")

    # Write clean JSONL
    with output_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for r in valid_records:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"  Saved {len(valid_records):,} valid records to {output_path}")
    return len(valid_records)


def main():
    data_dir = Path("data")
    assert data_dir.is_dir(), "data directory not found"

    # Backup originals if not already backed up
    for name in ["train", "validation", "test"]:
        orig = data_dir / f"{name}.jsonl"
        raw_backup = data_dir / f"raw_{name}.jsonl"
        if orig.exists() and not raw_backup.exists():
            print(f"Backing up original {orig} -> {raw_backup}")
            shutil.copy2(orig, raw_backup)

    # Format train
    format_split(data_dir / "raw_train.jsonl", data_dir / "train.jsonl", "train")

    # Format val (save both val.jsonl and validation.jsonl)
    val_count = format_split(data_dir / "raw_validation.jsonl", data_dir / "val.jsonl", "val")
    shutil.copy2(data_dir / "val.jsonl", data_dir / "validation.jsonl")

    # Format test
    format_split(data_dir / "raw_test.jsonl", data_dir / "test.jsonl", "test")

    print("\nDataset preparation complete! All splits conform 100% to MiniRewrite data contract.")


if __name__ == "__main__":
    main()
