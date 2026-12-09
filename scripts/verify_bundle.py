#!/usr/bin/env python3
"""Verify every exported bundle file against checksums.json."""
import argparse
from target_speaker_asr.bundle import verify_bundle

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bundle")
args = parser.parse_args()
print(f"Verified {verify_bundle(args.bundle)} files")
