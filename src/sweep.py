import json
from pathlib import Path


def read_jsonl(path: str | Path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def grid_rows(path: str | Path) -> list[dict]:
    runs = {}
    source = "unknown"
    rows = []

    for record in read_jsonl(path):
        record_type = record.get("record_type")
        if record_type == "header":
            source = record.get("source", source)
        elif record_type == "generation_start":
            runs[record["run_id"]] = record
        elif record_type == "step":
            run = runs[record["run_id"]]
            common = {
                "source": source,
                "run_id": record["run_id"],
                "model": run["model"],
                "schema": run["schema"],
                "condition": run["condition"],
                "step": record["step"],
                "grammar_position": record["grammar_position"],
                "field_path": record["field_path"],
            }
            for key in ["schema_in_prompt", "prompt_tokens", "seed"]:
                if key in run:
                    common[key] = run[key]
            for cell in record["grid"]:
                rows.append(common | cell)
    return rows


def topk_coverage_rows(path: str | Path) -> list[dict]:
    runs = {}
    source = "unknown"
    rows = []

    for record in read_jsonl(path):
        if record.get("record_type") == "header":
            source = record.get("source", source)
        elif record.get("record_type") == "generation_start":
            runs[record["run_id"]] = record
        elif record.get("record_type") == "step":
            run = runs[record["run_id"]]
            for temperature, values in record["topk_coverage"].items():
                rows.append(
                    {
                        "source": source,
                        "run_id": record["run_id"],
                        "model": run["model"],
                        "schema": run["schema"],
                        "condition": run["condition"],
                        "step": record["step"],
                        "temperature": float(temperature),
                        "free_coverage": values["free"],
                        "constrained_coverage": values["constrained"],
                        "free_tail": values.get("free_tail", 1.0 - values["free"]),
                        "constrained_tail": values.get(
                            "constrained_tail",
                            1.0 - values["constrained"],
                        ),
                    }
                )
    return rows


def generation_rows(path: str | Path) -> list[dict]:
    runs = {}
    source = "unknown"
    rows = []

    for record in read_jsonl(path):
        if record.get("record_type") == "header":
            source = record.get("source", source)
        elif record.get("record_type") == "generation_start":
            runs[record["run_id"]] = record
        elif record.get("record_type") == "generation_end":
            run = runs[record["run_id"]]
            try:
                json.loads(record["output"])
                json_valid = True
            except json.JSONDecodeError:
                json_valid = False
            rows.append(
                {
                    "source": source,
                    "run_id": record["run_id"],
                    "model": run["model"],
                    "schema": run["schema"],
                    "condition": run["condition"],
                    "finished": record["finished"],
                    "json_valid": json_valid,
                    "output_tokens": len(record["token_ids"]),
                }
            )
    return rows
