"""Offline FAME inference for one recording or a JSONL test set."""
import argparse
from contextlib import nullcontext
from itertools import islice
import json
import math
from pathlib import Path
import sys


def read_manifest(path, data_root=None):
    path = Path(path).resolve()
    base = Path(data_root).expanduser().resolve() if data_root is not None else path.parent
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                if not isinstance(row.get("id"), str) or not row["id"]:
                    raise ValueError("id must be a nonempty string")
                if row["id"] in seen:
                    raise ValueError(f"duplicate id: {row['id']}")
                for key in ("audio", "enrollment"):
                    if not isinstance(row.get(key), str) or not row[key]:
                        raise ValueError(f"{key} must be a nonempty path")
                    member = Path(row[key]).expanduser()
                    member = member if member.is_absolute() else base / member
                    if not member.is_file():
                        raise ValueError(f"missing {key}: {member}")
                    row[key] = str(member.resolve())
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            seen.add(row["id"])
            yield row
    if not seen:
        raise ValueError(f"Empty manifest: {path}")


def transcribe(model, processor, rows, *, device, batch_size=1, max_new_tokens=1024):
    import torch

    rows = iter(rows)
    while batch := list(islice(rows, batch_size)):
        inputs = processor(audio=[r["audio"] for r in batch],
                           enrollment=[r["enrollment"] for r in batch],
                           return_tensors="pt").to(device)
        seconds = inputs["input_attention_mask"].sum(-1).max().item() / model.config.sample_rate
        budget = min(max_new_tokens, max(min(128, max_new_tokens), math.ceil(seconds * 8 + 64)))
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                       repetition_penalty=1.05, use_cache=True)
        suffix = generated[:, inputs["input_ids"].shape[1]:]
        for row, tokens in zip(batch, suffix):
            ids = tokens.cpu().tolist()
            end = next((i for i, token in enumerate(ids) if token in model.eos_token_ids), len(ids))
            yield {"id": row["id"],
                   "text": processor.decode(ids[:end], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False).strip(),
                   "generated_tokens": end, "stopped_on_eos": end < len(ids),
                   "token_budget": budget}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Downloaded HF model directory")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, help="One mixture recording")
    inputs.add_argument("--manifest", type=Path, help="JSONL test set: id, audio, enrollment")
    parser.add_argument("--data-root", type=Path, help="Root for relative manifest paths (default: manifest directory)")
    parser.add_argument("--enrollment", type=Path, help="Target-speaker reference for --audio")
    parser.add_argument("--output", type=Path, help="JSONL predictions; must not already exist")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--no-score", action="store_true", help="Skip automatic scoring of labeled manifests")
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must be a downloaded local model directory")
    if args.audio and not args.enrollment:
        parser.error("--audio requires --enrollment")
    if args.manifest and args.enrollment:
        parser.error("Put enrollment paths inside the manifest")
    if args.data_root is not None and not args.manifest:
        parser.error("--data-root requires --manifest")
    if args.data_root is not None and not args.data_root.expanduser().is_dir():
        parser.error("--data-root must be an existing dataset directory")
    if args.batch_size < 1 or not 1 <= args.max_new_tokens <= 1024:
        parser.error("Require batch-size > 0 and 1 <= max-new-tokens <= 1024")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    scorer = None
    metrics_path = details_path = None
    if args.manifest:
        # Validate the entire list before loading weights or creating output.
        for _ in read_manifest(args.manifest, args.data_root):
            pass
        rows = read_manifest(args.manifest, args.data_root)
        if not args.no_score:
            from score import optional_scorer, report_paths
            scorer = optional_scorer(args.manifest)
            if scorer is not None and args.output:
                metrics_path, details_path = report_paths(args.output)
                for path in (metrics_path, details_path):
                    if path.exists():
                        parser.error(f"Output already exists: {path}")
    else:
        for path in (args.audio, args.enrollment):
            if not path.is_file():
                parser.error(f"Audio file not found: {path}")
        rows = [{"id": args.audio.stem, "audio": str(args.audio), "enrollment": str(args.enrollment)}]

    from transformers import AutoModel, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    # Preserve FP32 encoder/projector and BF16 decoder on CUDA; CPU uses FP32.
    dtype = "float32" if args.device.startswith("cpu") else "auto"
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True,
                                      local_files_only=True, dtype=dtype).to(args.device).eval()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    destination = args.output.open("x", encoding="utf-8") if args.output else nullcontext(sys.stdout)
    scores = details_path.open("x", encoding="utf-8") if details_path else nullcontext(None)
    with destination as stream, scores as score_stream:
        for count, result in enumerate(transcribe(model, processor, rows, device=args.device,
                                      batch_size=args.batch_size, max_new_tokens=args.max_new_tokens), 1):
            if args.audio and not args.output:
                print(result["text"], file=stream, flush=True)
            else:
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            if scorer is not None:
                detail = scorer.add(result)
                if score_stream is not None:
                    print(json.dumps(detail, ensure_ascii=False), file=score_stream, flush=True)
            if not result["stopped_on_eos"]:
                print(f"Warning: {result['id']} reached the token limit; text may be truncated", file=sys.stderr)
            if args.manifest and count % args.batch_size == 0:
                print(f"Processed {count} queries", file=sys.stderr)
    if scorer is not None:
        from score import print_summary, write_summary
        summary = scorer.finish()
        if metrics_path:
            write_summary(metrics_path, summary)
            print(f"Scores: {metrics_path} · {details_path}", file=sys.stderr)
        print_summary(summary)


if __name__ == "__main__":
    main()
