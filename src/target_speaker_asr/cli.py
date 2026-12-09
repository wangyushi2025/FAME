"""Command line interface for single-file and JSONL batch inference."""
import argparse
import json
import logging
from pathlib import Path


def read_manifest(path):
    path = Path(path).resolve()
    rows, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row["id"], str) or not row["id"]:
                raise ValueError("id must be a nonempty string")
            if row["id"] in seen:
                raise ValueError(f"duplicate id {row['id']!r}")
            for key in ("audio", "enrollment"):
                if not isinstance(row[key], str) or not row[key]:
                    raise ValueError(f"{key} must be a nonempty path")
                member = Path(row[key]).expanduser()
                member = member if member.is_absolute() else path.parent / member
                if not member.is_file():
                    raise ValueError(f"missing {key}: {member}")
                row[key] = str(member.resolve())
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path.name}:{number}: {error}") from error
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Manifest contains no samples")
    return rows


def main():
    parser = argparse.ArgumentParser(description="FAME target-speaker ASR")
    parser.add_argument("--model", required=True, help="FAME bundle directory or Hugging Face model ID")
    parser.add_argument("--base-model", help="Optional local Qwen3-ASR-1.7B directory or alternate model ID")
    parser.add_argument("--revision", help="FAME Hub revision")
    parser.add_argument("--base-revision", help="Override Qwen Hub revision")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path)
    inputs.add_argument("--manifest", type=Path, help="JSONL rows: id, audio, enrollment")
    parser.add_argument("--enrollment", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSONL (must not already exist)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--language", default="English")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.audio and not args.enrollment:
        parser.error("--audio requires --enrollment")
    if args.manifest and args.enrollment:
        parser.error("Use enrollment paths inside the manifest")
    if args.batch_size <= 0 or not 1 <= args.max_new_tokens <= 1024 or args.max_length <= 0:
        parser.error("Require batch-size > 0, 1 <= max-new-tokens <= 1024, max-length > 0")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    rows = read_manifest(args.manifest) if args.manifest else [
        {"id": args.audio.stem, "audio": str(args.audio), "enrollment": str(args.enrollment)}]
    logging.basicConfig(level=logging.INFO)
    from .api import TargetSpeakerASR
    model = TargetSpeakerASR.from_pretrained(
        args.model, base_model=args.base_model, revision=args.revision, base_revision=args.base_revision,
        device=args.device, dtype=args.dtype, local_files_only=args.local_files_only)
    options = dict(batch_size=args.batch_size, language=args.language,
                   max_new_tokens=args.max_new_tokens, max_length=args.max_length,
                   repetition_penalty=args.repetition_penalty)
    results = model.transcribe_batch([(r["audio"], r["enrollment"]) for r in rows], **options)
    records = [{"id": row["id"], **result.to_dict()} for row, result in zip(rows, results)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    elif args.audio:
        print(results[0].text)
    else:
        for record in records:
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
