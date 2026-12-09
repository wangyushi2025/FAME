"""Metric behavior, manifest coverage and standalone scoring."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from score import Scorer, main, optional_scorer, report_paths


class ScoringTests(unittest.TestCase):
    def test_correct_transcript_and_wrong_speaker(self):
        scorer = Scorer([
            {'id': 'mix__spk_a', 'reference': 'HELLO WORLD'},
            {'id': 'mix__spk_b', 'reference': 'GOOD BYE'},
        ])
        good = scorer.add({'id': 'mix__spk_a', 'text': 'Hello, world!'})
        wrong = scorer.add({'id': 'mix__spk_b', 'text': 'Hello world'})
        self.assertFalse(good['speaker_error'])
        self.assertTrue(wrong['speaker_error'])
        summary = scorer.finish()
        self.assertEqual(summary['wer_percent'], 50)
        self.assertEqual(summary['ser_percent'], 50)
        self.assertEqual(summary['word_errors'], 2)
        self.assertEqual(summary['reference_words'], 4)

    def test_ties_are_speaker_errors_even_at_zero_wer(self):
        scorer = Scorer([{'id': 'mix__spk_a', 'reference': 'Same words'},
                         {'id': 'mix__spk_b', 'reference': 'SAME WORDS'}])
        for speaker in ('a', 'b'):
            scorer.add({'id': 'mix__spk_' + speaker, 'hypothesis': 'Same words.'})
        summary = scorer.finish()
        self.assertEqual(summary['wer_percent'], 0)
        self.assertEqual(summary['ser_percent'], 100)
        self.assertEqual(summary['speaker_ties'], 2)

    def test_wer_is_weighted_by_words_and_ser_can_be_unavailable(self):
        scorer = Scorer([{'id': 'short', 'reference': 'ONE'},
                         {'id': 'long', 'reference': 'TWO THREE FOUR'}])
        scorer.add({'id': 'short', 'text': 'wrong'})
        scorer.add({'id': 'long', 'text': 'two three four'})
        summary = scorer.finish()
        self.assertEqual(summary['wer_percent'], 25)
        self.assertIsNone(summary['ser_percent'])
        self.assertEqual(summary['ser_samples'], 0)

    def test_missing_duplicate_unknown_and_incomplete_groups_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'all 3 speakers'):
            Scorer([{'id': 'mix__spk_a', 'reference': 'one'}], dataset='libri3mix_both')
        scorer = Scorer([{'id': 'query', 'reference': 'one'}])
        with self.assertRaisesRegex(ValueError, 'Missing predictions'):
            scorer.finish()
        with self.assertRaisesRegex(ValueError, 'Unknown or duplicate'):
            scorer.add({'id': 'unknown', 'text': 'one'})
        scorer.add({'id': 'query', 'text': 'one'})
        with self.assertRaisesRegex(ValueError, 'Unknown or duplicate'):
            scorer.add({'id': 'query', 'text': 'one'})

    def test_unlabeled_manifest_and_standalone_scoring_without_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'test.jsonl'
            manifest.write_text(json.dumps({'id': 'query', 'audio': 'unavailable.wav'}) + '\n')
            self.assertIsNone(optional_scorer(manifest))
            manifest.write_text(json.dumps({'id': 'query', 'reference': 'Hello world'}) + '\n')
            predictions = root / 'predictions.jsonl'
            predictions.write_text(json.dumps({'id': 'query', 'text': 'Hello, world!'}) + '\n')
            args = ['score.py', '--manifest', str(manifest), '--predictions', str(predictions)]
            with patch('sys.argv', args), contextlib.redirect_stderr(io.StringIO()):
                main()
            metrics, details = report_paths(predictions)
            self.assertEqual(json.loads(metrics.read_text())['wer_percent'], 0)
            self.assertEqual(json.loads(details.read_text())['reference_words'], 2)
            with patch('sys.argv', args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main()


if __name__ == '__main__':
    unittest.main()
