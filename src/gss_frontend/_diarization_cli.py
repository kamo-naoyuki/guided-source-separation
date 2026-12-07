"""Command-line tool for multi-channel speaker diarization using pyannote + DOVER-Lap."""

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from ._frontend import _load_uem_regions

logger = logging.getLogger(__name__)


class SpeakerTurn(NamedTuple):
    """A single speaker turn of a recording (sorts by session, then time)."""

    session_id: str
    start: float
    end: float
    speaker: str


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-channel speaker diarization using pyannote + DOVER-Lap merging.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Diarize pre-separated channel files and merge them with DOVER-Lap
  gss-diarize --audio ch0.wav ch1.wav ch2.wav --output meeting.rttm

  # Diarize selected channels of a single multi-channel file
  gss-diarize --audio meeting_4ch.wav --channels 0 2 --output meeting.rttm

  # Distributed: one job per channel, then merge (UEM-cropped, file id "S28")
  gss-diarize --audio S28_U01.CH1.wav --session-id S28 --uem all.uem --output ch1.rttm
  gss-diarize --merge-only --audio ch*.rttm --session-id S28 --uem all.uem --output S28.rttm
""",
    )
    parser.add_argument(
        "--audio",
        nargs="+",
        required=True,
        help="Audio file(s): one multi-channel file (channels are extracted) or several mono "
        "files (one per channel). With --merge-only, RTTM/SegLST files to merge.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output file (.rttm or .seglst/.json).",
    )
    parser.add_argument(
        "--output-format",
        choices=["rttm", "seglst"],
        default=None,
        help="Output format (default: inferred from the --output extension, otherwise rttm).",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Recording/file id written to the output and used to select UEM regions "
        "(default: stem of the first --audio file). In --merge-only mode, only this "
        "recording is merged.",
    )
    parser.add_argument(
        "--uem",
        default=None,
        help="UEM file; per-channel and merged outputs are cropped to its regions for "
        "--session-id.",
    )
    parser.add_argument(
        "--model",
        default="pyannote/speaker-diarization-3.1",
        help="pyannote diarization pipeline (default: pyannote/speaker-diarization-3.1).",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace access token for gated pyannote models (default: HF_TOKEN or the "
        "token stored by `huggingface-cli login`).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if _cuda_available() else "cpu",
        help="Device for pyannote (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        type=int,
        default=None,
        help="For a single multi-channel file: 0-based channel indices to use (default: all).",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Speaker count given to pyannote for every channel (see also "
        "--max-output-speakers).",
    )
    parser.add_argument("--min-speakers", type=int, default=None, help="Minimum speaker count.")
    parser.add_argument("--max-speakers", type=int, default=None, help="Maximum speaker count.")
    parser.add_argument(
        "--max-output-speakers",
        type=int,
        default=None,
        help="Keep only the N speakers with the most speech in the (merged) output and drop "
        "the turns of the others. This applies a known speaker count after DOVER-Lap, "
        "without forcing it on every channel.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Merge pre-computed RTTM/SegLST files given via --audio without running pyannote.",
    )
    parser.add_argument(
        "--label-mapping",
        choices=["hungarian", "greedy"],
        default="hungarian",
        help="DOVER-Lap label mapping (default: hungarian, pairwise and scales to many "
        "channels; greedy builds a cost tensor exponential in the number of inputs).",
    )
    parser.add_argument(
        "--gaussian-filter-std",
        type=float,
        default=0.5,
        help="DOVER-Lap Gaussian filter std applied before voting (default: 0.5).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed for pyannote and DOVER-Lap (default: 0).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for (multi-channel) diarization with DOVER-Lap merging."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.max_output_speakers is not None and args.max_output_speakers < 1:
        parser.error("--max-output-speakers must be at least 1")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    _set_seed(args.random_seed)
    output_file = Path(args.output)
    output_format = args.output_format or _infer_format(output_file)

    if args.merge_only:
        hypotheses = [_read_turns(Path(path)) for path in args.audio]
        merged = _merge_hypotheses(hypotheses, args)
    else:
        session_id = args.session_id or _stem(args.audio[0])
        channels = _load_channels(args.audio, args.channels)
        pipeline = _load_pipeline(args.model, args.hf_token, args.device)
        regions = _uem_regions(args.uem, session_id)
        speaker_kwargs = {
            key: value
            for key, value in (
                ("num_speakers", args.num_speakers),
                ("min_speakers", args.min_speakers),
                ("max_speakers", args.max_speakers),
            )
            if value is not None
        }
        hypotheses = []
        for name, audio, sample_rate in channels:
            logger.info("Diarizing %s (%.1f s)", name, len(audio) / sample_rate)
            turns = _diarize(pipeline, audio, sample_rate, session_id, speaker_kwargs)
            turns = _crop_to_regions(turns, regions)
            logger.info("  %d turns, %d speakers", len(turns), len({t.speaker for t in turns}))
            hypotheses.append({session_id: turns})
        if len(hypotheses) == 1:
            merged = hypotheses[0]
        else:
            args.session_id = session_id
            merged = _merge_hypotheses(hypotheses, args)

    if args.max_output_speakers is not None:
        merged = {
            session_id: _keep_top_speakers(turns, args.max_output_speakers)
            for session_id, turns in merged.items()
        }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    _write_turns(merged, output_file, output_format)
    for session_id, turns in merged.items():
        logger.info(
            "%s: %d turns, %d speakers -> %s",
            session_id,
            len(turns),
            len({t.speaker for t in turns}),
            output_file,
        )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def _infer_format(path: Path) -> str:
    return "seglst" if path.suffix.lower() in {".seglst", ".json"} else "rttm"


def _stem(path: str) -> str:
    name = Path(path).name
    for suffix in (".wav", ".flac", ".rttm", ".seglst", ".json"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def _load_channels(
    audio_files: Sequence[str], channels: Optional[Sequence[int]]
) -> List[Tuple[str, np.ndarray, int]]:
    """Return ``(name, mono_audio, sample_rate)`` for every channel to diarize."""
    if len(audio_files) > 1:
        if channels is not None:
            logger.warning("--channels is ignored when multiple audio files are given")
        loaded = []
        for path in audio_files:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            if audio.shape[1] != 1:
                raise SystemExit(f"Expected a mono file per channel, got {audio.shape[1]}: {path}")
            loaded.append((path, audio[:, 0], sample_rate))
        return loaded

    path = audio_files[0]
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    selected = list(range(audio.shape[1])) if channels is None else list(channels)
    for index in selected:
        if not 0 <= index < audio.shape[1]:
            raise SystemExit(f"Channel index {index} out of range [0, {audio.shape[1] - 1}]")
    return [(f"{path}[ch{index}]", audio[:, index], sample_rate) for index in selected]


def _load_pipeline(model: str, token: Optional[str], device: str) -> Any:
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError:
        raise SystemExit(
            "pyannote.audio is required. Install with: pip install 'gss-frontend[diarization]'"
        )
    logger.info("Loading pyannote pipeline %s on %s", model, device)
    try:
        pipeline = Pipeline.from_pretrained(model, use_auth_token=token)
    except TypeError:
        # pyannote.audio >= 4 renamed ``use_auth_token`` to ``token``.
        pipeline = Pipeline.from_pretrained(model, token=token)
    if pipeline is None:
        raise SystemExit(
            f"Could not load {model}. Accept the model's user conditions on "
            "huggingface.co and provide a token (--hf-token, HF_TOKEN or huggingface-cli login)."
        )
    pipeline.to(torch.device(device))
    return pipeline


def _diarize(
    pipeline: Any,
    audio: np.ndarray,
    sample_rate: int,
    session_id: str,
    speaker_kwargs: Dict[str, int],
) -> List[SpeakerTurn]:
    import torch

    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None]
    output = pipeline(
        {"waveform": waveform, "sample_rate": sample_rate, "uri": session_id}, **speaker_kwargs
    )
    # pyannote.audio >= 4 wraps the annotation in a DiarizeOutput object.
    annotation = getattr(output, "speaker_diarization", output)
    return sorted(
        SpeakerTurn(session_id, float(segment.start), float(segment.end), str(label))
        for segment, _, label in annotation.itertracks(yield_label=True)
        if segment.end > segment.start
    )


def _uem_regions(
    uem: Optional[str], session_id: Optional[str]
) -> Optional[List[Tuple[float, float]]]:
    if uem is None:
        return None
    return [(r["start"], r["end"]) for r in _load_uem_regions(uem, session_id=session_id)]


def _crop_to_regions(
    turns: List[SpeakerTurn], regions: Optional[List[Tuple[float, float]]]
) -> List[SpeakerTurn]:
    if regions is None:
        return turns
    cropped = []
    for turn in turns:
        for region_start, region_end in regions:
            start, end = max(turn.start, region_start), min(turn.end, region_end)
            if end > start:
                cropped.append(turn._replace(start=start, end=end))
    return cropped


def _read_turns(path: Path) -> Dict[str, List[SpeakerTurn]]:
    """Read an RTTM or SegLST file into ``{session_id: turns}``."""
    turns: Dict[str, List[SpeakerTurn]] = defaultdict(list)
    if _infer_format(path) == "seglst":
        for seg in json.loads(path.read_text()):
            turn = SpeakerTurn(
                str(seg["session_id"]),
                float(seg["start_time"]),
                float(seg["end_time"]),
                str(seg["speaker"]),
            )
            turns[turn.session_id].append(turn)
    else:
        for line in path.read_text().splitlines():
            fields = line.split()
            if not fields or fields[0] != "SPEAKER":
                continue
            start, duration = float(fields[3]), float(fields[4])
            turns[fields[1]].append(SpeakerTurn(fields[1], start, start + duration, fields[7]))
    return {
        session_id: sorted(t for t in items if t.end > t.start)
        for session_id, items in turns.items()
    }


def _merge_hypotheses(
    hypotheses: List[Dict[str, List[SpeakerTurn]]], args: argparse.Namespace
) -> Dict[str, List[SpeakerTurn]]:
    """Combine hypotheses per recording with DOVER-Lap, cropping to UEM regions first."""
    session_ids = sorted({sid for hyp in hypotheses for sid in hyp})
    if args.session_id is not None:
        if args.session_id not in session_ids:
            raise SystemExit(f"session_id '{args.session_id}' not found in inputs: {session_ids}")
        session_ids = [args.session_id]

    merged = {}
    for session_id in session_ids:
        regions = _uem_regions(args.uem, session_id)
        turns_list = [
            _crop_to_regions(hyp[session_id], regions) for hyp in hypotheses if session_id in hyp
        ]
        turns_list = [turns for turns in turns_list if turns]
        logger.info("Merging %d hypotheses for %s with DOVER-Lap", len(turns_list), session_id)
        merged[session_id] = _doverlap(turns_list, session_id, args)
    return merged


def _doverlap(
    turns_list: List[List[SpeakerTurn]], session_id: str, args: argparse.Namespace
) -> List[SpeakerTurn]:
    if not turns_list:
        return []
    if len(turns_list) == 1:
        # Nothing to vote on; hungarian label mapping would fail on a single hypothesis.
        return sorted(turns_list[0])
    try:
        from dover_lap.libs.turn import Turn, merge_turns
        from dover_lap.src.doverlap import DOVERLap
    except ImportError:
        raise SystemExit(
            "dover-lap is required for merging. Install with: pip install 'gss-frontend[diarization]'"
        )

    dover_turns = [
        merge_turns(
            [Turn(t.start, offset=t.end, speaker_id=t.speaker, file_id=session_id) for t in turns]
        )
        for turns in turns_list
    ]
    _set_seed(args.random_seed)
    random.shuffle(dover_turns)
    combined = DOVERLap.combine_turns_list(
        dover_turns,
        session_id,
        label_mapping=args.label_mapping,
        gaussian_filter_std=args.gaussian_filter_std,
    )
    return sorted(
        SpeakerTurn(session_id, turn.onset, turn.offset, _speaker_label(turn.speaker_id))
        for turn in combined
        if turn.offset > turn.onset
    )


def _keep_top_speakers(turns: List[SpeakerTurn], max_speakers: int) -> List[SpeakerTurn]:
    durations: Dict[str, float] = defaultdict(float)
    for turn in turns:
        durations[turn.speaker] += turn.end - turn.start
    if len(durations) <= max_speakers:
        return turns
    ranked = sorted(durations, key=lambda speaker: (-durations[speaker], speaker))
    kept = set(ranked[:max_speakers])
    logger.info(
        "Keeping %d of %d speakers; dropped (speech in s): %s",
        max_speakers,
        len(ranked),
        {speaker: round(durations[speaker], 2) for speaker in ranked[max_speakers:]},
    )
    return [turn for turn in turns if turn.speaker in kept]


def _speaker_label(speaker: Any) -> str:
    return f"SPEAKER_{speaker:02d}" if isinstance(speaker, (int, np.integer)) else str(speaker)


def _write_turns(turns: Dict[str, List[SpeakerTurn]], path: Path, output_format: str) -> None:
    # Drop turns that would get a zero duration at the millisecond output resolution.
    ordered = [
        turn
        for session_id in sorted(turns)
        for turn in turns[session_id]
        if round(turn.end - turn.start, 3) > 0
    ]
    if output_format == "seglst":
        seglst = [
            {
                "session_id": t.session_id,
                "speaker": t.speaker,
                "start_time": round(t.start, 3),
                "end_time": round(t.end, 3),
                "words": "",
            }
            for t in ordered
        ]
        path.write_text(json.dumps(seglst, indent=2) + "\n")
    else:
        path.write_text(
            "".join(
                f"SPEAKER {t.session_id} 1 {t.start:.3f} {t.end - t.start:.3f} "
                f"<NA> <NA> {t.speaker} <NA> <NA>\n"
                for t in ordered
            )
        )


if __name__ == "__main__":
    main()
