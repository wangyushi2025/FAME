"""Runner checks without model downloads."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from infer import read_manifest, transcribe


class RunnerTests(unittest.TestCase):
    def test_manifest_paths_duplicates_and_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'audio.wav').touch()
            path = root / 'test.jsonl'
            row = {'id': 'query', 'audio': 'audio.wav', 'enrollment': 'audio.wav'}
            path.write_text(json.dumps(row) + '\n')
            actual = list(read_manifest(path))[0]
            self.assertEqual(actual['audio'], str(root / 'audio.wav'))
            path.write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaisesRegex(ValueError, 'duplicate id'):
                list(read_manifest(path))
            path.write_text('\n')
            with self.assertRaisesRegex(ValueError, 'Empty manifest'):
                list(read_manifest(path))
            row['audio'] = 'missing.wav'
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'missing audio'):
                list(read_manifest(path))

    def test_batches_prompt_removal_eos_and_budget(self):
        class Inputs(dict):
            def to(self, device):
                return self

        class Processor:
            def __call__(self, audio, enrollment, return_tensors):
                return Inputs(input_ids=torch.ones(len(audio), 3, dtype=torch.long),
                              input_attention_mask=torch.ones(len(audio), 16000))

            def decode(self, tokens, **kwargs):
                return ' '.join(map(str, tokens))

        class Model:
            config = SimpleNamespace(sample_rate=16000)
            eos_token_ids = [9]

            def __init__(self):
                self.calls = []

            def generate(self, input_ids, **kwargs):
                self.calls.append((len(input_ids), kwargs['max_new_tokens']))
                suffix = torch.tensor([[4, 9, 0]] * len(input_ids))
                return torch.cat([input_ids, suffix], dim=1)

        model = Model()
        rows = [{'id': str(i), 'audio': 'a', 'enrollment': 'e'} for i in range(3)]
        results = list(transcribe(model, Processor(), rows, device='cpu', batch_size=2))
        self.assertEqual(model.calls, [(2, 128), (1, 128)])
        self.assertEqual([r['id'] for r in results], ['0', '1', '2'])
        self.assertTrue(all(r['text'] == '4' and r['stopped_on_eos'] for r in results))
        model.eos_token_ids = [99]
        result = next(transcribe(model, Processor(), rows[:1], device='cpu', max_new_tokens=3))
        self.assertEqual(result['token_budget'], 3)
        self.assertFalse(result['stopped_on_eos'])
        self.assertEqual(result['text'], '4 9 0')


if __name__ == '__main__':
    unittest.main()
