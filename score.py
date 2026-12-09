"""WER and speaker error rate using the original FAME scoring rules."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def _normalizer():
    from meeteval.wer.normalizer import normalizers

    return normalizers['chime8']


def normalize(text):
    return str(_normalizer()({'words': str(text)})['words']).lower()


def word_errors(reference, hypothesis):
    """Original kaldialign alignment and insertion/deletion/substitution counts."""
    import kaldialign

    insertions = deletions = substitutions = 0
    for ref, hyp in kaldialign.align(reference.split(), hypothesis.split(), '<eps>'):
        if ref == '<eps>':
            insertions += 1
        elif hyp == '<eps>':
            deletions += 1
        elif ref != hyp:
            substitutions += 1
    return insertions, deletions, substitutions


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{number}: expected a JSON object')
            yield row


class Scorer:
    def __init__(self, rows, dataset='test'):
        self.dataset = dataset
        self.references = {}
        self.groups = defaultdict(dict)
        self.seen = set()
        self.insertions = self.deletions = self.substitutions = self.words = 0
        self.speaker_errors = self.speaker_ties = self.ser_samples = 0
        for row in rows:
            sample_id = row.get('id')
            if not isinstance(sample_id, str) or not sample_id or sample_id in self.references:
                raise ValueError(f'Missing or duplicate manifest ID: {sample_id!r}')
            reference = row.get('reference')
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f'Missing reference for {sample_id}')
            normalized = normalize(reference)
            if not normalized.strip():
                raise ValueError(f'Empty normalized reference for {sample_id}')
            prefix, separator, suffix = sample_id.rpartition('__spk_')
            speaker = row.get('target_speaker')
            if speaker is None:
                speaker = suffix if separator else None
            if speaker is not None:
                speaker = str(speaker)
                if not speaker:
                    raise ValueError(f'Empty speaker ID for {sample_id}')
            mixture = str(row.get('mixture_id', prefix if separator else row.get('audio', sample_id)))
            self.references[sample_id] = (reference, normalized, mixture, speaker)
            if speaker is not None:
                old = self.groups[mixture].get(speaker)
                if old is not None and old != normalized:
                    raise ValueError(f'Conflicting references for {mixture}/{speaker}')
                self.groups[mixture][speaker] = normalized
        if not self.references:
            raise ValueError('Empty scoring manifest')
        expected = (2 if dataset.startswith('libri2mix') or dataset == 'librispeechmix_2' else
                    3 if dataset.startswith('libri3mix') or dataset == 'librispeechmix_3' else None)
        if expected is not None:
            for _, _, mixture, speaker in self.references.values():
                if speaker is None or len(self.groups[mixture]) != expected:
                    raise ValueError(f'{mixture}: SER requires references for all {expected} speakers')

    def add(self, prediction):
        sample_id = prediction.get('id')
        if sample_id not in self.references or sample_id in self.seen:
            raise ValueError(f'Unknown or duplicate prediction ID: {sample_id!r}')
        text = prediction.get('text', prediction.get('hypothesis'))
        if not isinstance(text, str):
            raise ValueError(f'Missing prediction text for {sample_id}')
        reference, normalized_reference, mixture, speaker = self.references[sample_id]
        hypothesis = normalize(text)
        ins, dele, sub = word_errors(normalized_reference, hypothesis)
        words = len(normalized_reference.split())
        errors = ins + dele + sub
        wer = errors / words
        detail = {'id': sample_id, 'reference': reference, 'prediction': text,
                  'normalized_reference': normalized_reference, 'normalized_prediction': hypothesis,
                  'insertions': ins, 'deletions': dele, 'substitutions': sub,
                  'word_errors': errors, 'reference_words': words, 'wer_percent': 100 * wer,
                  'target_speaker': speaker, 'speaker_error': None, 'predicted_speakers': []}
        group = self.groups.get(mixture, {})
        if speaker is not None and len(group) >= 2:
            scores = {speaker: wer}
            for other, ref in sorted(group.items()):
                if other != speaker:
                    scores[other] = sum(word_errors(ref, hypothesis)) / len(ref.split())
            best_interferer = min(value for key, value in scores.items() if key != speaker)
            predicted = [key for key, value in sorted(scores.items()) if value == min(scores.values())]
            error = not (wer < best_interferer)
            detail.update(speaker_error=error, predicted_speakers=predicted)
            self.speaker_errors += error
            self.speaker_ties += len(predicted) > 1
            self.ser_samples += 1
        self.insertions += ins
        self.deletions += dele
        self.substitutions += sub
        self.words += words
        self.seen.add(sample_id)
        return detail

    def finish(self):
        missing = self.references.keys() - self.seen
        if missing:
            raise ValueError(f'Missing predictions for {len(missing)} manifest queries')
        errors = self.insertions + self.deletions + self.substitutions
        return {'dataset': self.dataset, 'normalizer': 'chime8', 'samples': len(self.seen),
                'word_errors': errors, 'reference_words': self.words,
                'insertions': self.insertions, 'deletions': self.deletions,
                'substitutions': self.substitutions, 'wer_percent': 100 * errors / self.words,
                'ser_samples': self.ser_samples, 'speaker_errors': self.speaker_errors,
                'speaker_ties': self.speaker_ties,
                'ser_percent': 100 * self.speaker_errors / self.ser_samples if self.ser_samples else None}


def optional_scorer(manifest):
    rows = list(read_jsonl(manifest))
    if not any('reference' in row for row in rows):
        return None
    return Scorer(rows, dataset=Path(manifest).stem)


def report_paths(predictions):
    path = Path(predictions)
    return path.with_suffix('.metrics.json'), path.with_suffix('.scores.jsonl')


def print_summary(summary, stream=None):
    if stream is None:
        stream = sys.stderr
    ser = f"{summary['ser_percent']:.4f}%" if summary['ser_percent'] is not None else 'N/A (requires multiple speaker references per mixture)'
    print(f"{summary['dataset']}: WER={summary['wer_percent']:.4f}% "
          f"({summary['word_errors']}/{summary['reference_words']}), SER={ser}, "
          f"queries={summary['samples']}", file=stream)
    if 0 < summary['ser_samples'] < summary['samples']:
        print(f"SER covers {summary['ser_samples']}/{summary['samples']} queries with multiple speaker references", file=stream)


def write_summary(path, summary):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    args = parser.parse_args()
    metrics, details = report_paths(args.predictions)
    for path in (metrics, details):
        if path.exists():
            parser.error(f'Output already exists: {path}')
    scorer = Scorer(read_jsonl(args.manifest), dataset=args.manifest.stem)
    with details.open('x', encoding='utf-8') as stream:
        for prediction in read_jsonl(args.predictions):
            stream.write(json.dumps(scorer.add(prediction), ensure_ascii=False) + '\n')
    summary = scorer.finish()
    write_summary(metrics, summary)
    print_summary(summary)
    print(f'Scores: {metrics} · {details}', file=sys.stderr)


if __name__ == '__main__':
    main()
