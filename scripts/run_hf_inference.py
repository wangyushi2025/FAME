#!/usr/bin/env python3
"""Run a complete Transformers-format FAME directory, including offline."""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModel, AutoProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(Path(__file__).resolve().parent))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--audio', type=Path)
    inputs.add_argument('--manifest', type=Path)
    parser.add_argument('--enrollment', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dtype', choices=['auto', 'bfloat16', 'float16', 'float32'], default='auto')
    parser.add_argument('--language', default='English')
    parser.add_argument('--max-length', type=int, default=8192)
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--repetition-penalty', type=float, default=1.05)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.max_new_tokens <= 1024 or args.max_length < 1:
        parser.error('Require positive batch-size/max-length and 1 <= max-new-tokens <= 1024')
    if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
        parser.error('repetition-penalty must be finite and positive')
    if args.audio and not args.enrollment:
        parser.error('--audio requires --enrollment')
    if args.manifest and args.enrollment:
        parser.error('Specify enrollment inside the manifest')
    if args.output and args.output.exists():
        parser.error('Output already exists; choose a new path')
    if args.device.startswith('cpu') and args.dtype != 'float32':
        parser.error('CPU inference requires --dtype float32')
    rows, seen = [], set()
    if args.manifest:
        for number, line in enumerate(args.manifest.read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get('id'), str) or not row['id'] or row['id'] in seen:
                parser.error(f'Manifest line {number}: missing or duplicate string ID')
            seen.add(row['id'])
            for name in ['audio', 'enrollment']:
                path = Path(row[name]).expanduser()
                row[name] = str(path if path.is_absolute() else args.manifest.resolve().parent / path)
            rows.append(row)
    else:
        rows = [{'id': args.audio.stem, 'audio': str(args.audio), 'enrollment': str(args.enrollment)}]
    if not rows:
        parser.error('Manifest is empty')
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True,
                                      local_files_only=True, dtype=args.dtype).to(args.device).eval()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    results = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        tensors = processor(audio=[r['audio'] for r in batch], enrollment=[r['enrollment'] for r in batch],
                            language=args.language, max_length=args.max_length, return_tensors='pt').to(args.device)
        seconds = tensors['input_attention_mask'].sum(-1).max().item() / model.config.sample_rate
        budget = min(args.max_new_tokens, max(min(128, args.max_new_tokens), math.ceil(seconds * 8 + 64)))
        with torch.inference_mode():
            generated = model.generate(**tensors, max_new_tokens=budget, do_sample=False,
                                       repetition_penalty=args.repetition_penalty, use_cache=True)
        suffix = generated[:, tensors['input_ids'].shape[1]:]
        for row, ids in zip(batch, suffix):
            ids = ids.cpu().tolist()
            end = next((i for i, token in enumerate(ids) if token in model.eos_token_ids), len(ids))
            results.append({'id': row['id'], 'text': processor.decode(ids[:end], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False).strip(), 'generated_tokens': end,
                            'stopped_on_eos': end < len(ids), 'token_budget': budget})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results))
    elif args.audio:
        print(results[0]['text'])
    else:
        for result in results:
            print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
