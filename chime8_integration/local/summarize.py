#!/usr/bin/env python3
"""Summarize DER (meeteval) and WER (chime-utils or meeteval) outputs as a Markdown table."""

import argparse
import json
from pathlib import Path


def _der_row(name, path):
    s = json.loads(Path(path).read_text())
    scored = float(s["scored_speaker_time"])

    def pct(key):
        return 100.0 * float(s[key]) / scored if scored else float("nan")

    detail = (
        f"miss {pct('missed_speaker_time'):.2f}%, FA {pct('falarm_speaker_time'):.2f}%, "
        f"spk {pct('speaker_error_time'):.2f}% (scored {scored:.1f} s)"
    )
    return name, 100.0 * float(s["error_rate"]), detail


def _wer_row(name, path):
    s = json.loads(Path(path).read_text())
    if "error_rate" not in s:
        # chime-utils *_per_scenario.json: {split: {scenario: error rate}}
        (s,) = [rate for scenarios in s.values() for rate in scenarios.values()]
    detail = (
        f"{s['errors']}/{s['length']} words: sub {s['substitutions']}, del {s['deletions']}, "
        f"ins {s['insertions']}; speakers: missed {s.get('missed_speaker', 0)}, "
        f"falarm {s.get('falarm_speaker', 0)}"
    )
    return name, 100.0 * float(s["error_rate"]), detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--der", nargs="*", default=[], metavar="NAME=JSON")
    parser.add_argument("--wer", nargs="*", default=[], metavar="NAME=JSON")
    parser.add_argument("--hyp", type=Path, help="hypothesis SegLST, for segment statistics")
    args = parser.parse_args()

    rows = [_der_row(*item.split("=", 1)) for item in args.der]
    rows += [_wer_row(*item.split("=", 1)) for item in args.wer]
    lines = ["| Metric | Value | Details |", "| --- | ---: | --- |"]
    lines += [f"| {name} | {value:.2f}% | {detail} |" for name, value, detail in rows]
    if args.hyp is not None:
        hyp = json.loads(args.hyp.read_text())
        speakers = sorted({entry["speaker"] for entry in hyp})
        lines.append(
            f"| Hypothesis segments | {len(hyp)} | {len(speakers)} speakers: {', '.join(speakers)} |"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
