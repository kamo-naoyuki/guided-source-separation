#!/usr/bin/env python3
"""Merge per-group gss-asr outputs into one hypothesis SegLST.

Each GSS segment becomes one SegLST entry (session_id, speaker, start_time, end_time, words).
``audio_path`` is kept relative to the experiment directory, like gss-enhance writes it.
The script fails if the ASR outputs do not cover exactly the segments written by gss-enhance.
"""

import argparse
import json
from pathlib import Path

KEYS = ("session_id", "speaker", "start_time", "end_time", "words", "audio_path")


def _load(paths):
    entries = []
    for path in paths:
        entries.extend(json.loads(Path(path).read_text()))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", nargs="+", required=True, help="gss-asr output SegLST files")
    parser.add_argument("--gss", nargs="+", required=True, help="gss-enhance SegLST files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    asr = _load(args.asr)
    gss = _load(args.gss)
    asr_paths = [entry["audio_path"] for entry in asr]
    if len(asr_paths) != len(set(asr_paths)):
        raise SystemExit("Duplicate segments in the ASR outputs.")
    missing = {entry["audio_path"] for entry in gss} - set(asr_paths)
    extra = set(asr_paths) - {entry["audio_path"] for entry in gss}
    if missing or extra:
        raise SystemExit(
            f"ASR outputs do not match GSS segments: {len(missing)} missing, {len(extra)} extra."
        )

    hyp = [{key: entry[key] for key in KEYS} for entry in asr]
    hyp.sort(key=lambda e: (e["session_id"], float(e["start_time"]), e["speaker"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(hyp, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(hyp)} segments to {args.output}")


if __name__ == "__main__":
    main()
