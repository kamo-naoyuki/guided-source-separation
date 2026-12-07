"""Command-line tool for Whisper ASR on segments enhanced by ``gss-enhance``.

Each SegLST entry written by ``gss-enhance`` points to its own audio file that contains
exactly that segment, so every segment is recognized independently and the output keeps
one SegLST entry (session, speaker, start/end time) per input segment.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from ._frontend import _partition_segments_by_duration

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16000


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Whisper ASR on enhanced segments (SegLST from gss-enhance).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  gss-asr --seglst enhanced/segments.seglst --output hyp.seglst.json --language en

  # Several groups written by `gss-enhance --num-groups N --output-seglst segments_{group_id}`
  gss-asr --seglst enhanced/segments_*.seglst --output hyp.seglst.json --model large-v3

  # Third of 100 duration-balanced ASR jobs over all those segments
  gss-asr --seglst enhanced/segments_*.seglst --num-groups 100 --group-id 2 \\
      --output asr/group_2.json
""",
    )
    parser.add_argument(
        "--seglst",
        nargs="+",
        required=True,
        help="Input SegLST file(s) written by gss-enhance (entries need 'audio_path').",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output SegLST (JSON) with the recognized text in the 'words' field.",
    )
    parser.add_argument(
        "--audio-root",
        default=None,
        help="Directory that relative 'audio_path' entries are resolved against (default: the "
        "parent of the SegLST file's directory, as written by gss-enhance, then the CWD).",
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model name or checkpoint path (default: large-v3).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory that Whisper models given by name are downloaded to and loaded from "
        "(default: Whisper's cache, ~/.cache/whisper). Every job reads the multi-GB checkpoint, "
        "so a fast file system helps when many jobs start at once.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language code such as 'en' (default: auto-detect per segment).",
    )
    parser.add_argument(
        "--task",
        choices=["transcribe", "translate"],
        default="transcribe",
        help="Whisper task (default: transcribe).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for Whisper (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--fp16",
        choices=["auto", "true", "false"],
        default="auto",
        help="Half-precision decoding; 'auto' enables it on CUDA GPUs with compute "
        "capability >= 7.0 (default: auto).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for temperature-0 decoding; 0 for greedy (default: 5).",
    )
    parser.add_argument(
        "--num-groups",
        type=int,
        default=1,
        help="Split all input segments into this many groups with balanced total duration for "
        "distributed processing; the split does not depend on the order of the --seglst files "
        "(default: 1 = no splitting).",
    )
    parser.add_argument(
        "--group-id",
        type=int,
        default=0,
        help="Zero-based group to recognize (default: 0). Must be 0 <= group_id < num_groups.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for ASR on enhanced segments."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.num_groups < 1:
        parser.error(f"--num-groups must be >= 1, got {args.num_groups}")
    if not 0 <= args.group_id < args.num_groups:
        parser.error(f"--group-id must be in [0, {args.num_groups}), got {args.group_id}")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        import torch
        import whisper
    except ImportError:
        raise SystemExit(
            "openai-whisper is required. Install with: pip install 'gss-frontend[asr]'"
        )

    segments = []
    for seglst_path in map(Path, args.seglst):
        loaded = json.loads(seglst_path.read_text())
        if isinstance(loaded, dict):
            loaded = [loaded]
        audio_root = Path(args.audio_root) if args.audio_root else None
        for seg in loaded:
            segments.append((seg, _resolve_audio_path(seg, seglst_path, audio_root)))
        logger.info("Loaded %d segments from %s", len(loaded), seglst_path)
    if args.num_groups > 1:
        num_loaded = len(segments)
        segments = _select_group(segments, args.num_groups, args.group_id)
        logger.info(
            "Group %d of %d: %d of %d segments",
            args.group_id,
            args.num_groups,
            len(segments),
            num_loaded,
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = _use_fp16(args.fp16, device)
    logger.info("Loading Whisper model %s on %s (fp16=%s)", args.model, device, fp16)
    # in_memory=True reads the checkpoint once (whisper otherwise reads it again after the
    # SHA256 check), which matters when many jobs load it from a shared file system.
    model = whisper.load_model(
        args.model, device=device, download_root=args.model_dir, in_memory=True
    )

    decode_options: Dict[str, Any] = {"language": args.language, "task": args.task, "fp16": fp16}
    if args.beam_size > 0:
        decode_options.update(beam_size=args.beam_size, best_of=args.beam_size)

    results = []
    for index, (seg, audio_path) in enumerate(segments, 1):
        audio = _load_segment_audio(audio_path)
        text = model.transcribe(audio, **decode_options)["text"].strip()
        logger.info(
            "[%d/%d] %s %s %.2f-%.2f: %s",
            index,
            len(segments),
            seg.get("session_id"),
            seg.get("speaker"),
            float(seg["start_time"]),
            float(seg["end_time"]),
            text,
        )
        results.append({**seg, "words": text})

    results.sort(
        key=lambda s: (str(s.get("session_id")), float(s["start_time"]), str(s["speaker"]))
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    logger.info("Wrote %d segments to %s", len(results), output)


def _select_group(
    segments: List[Tuple[Dict[str, Any], Path]], num_groups: int, group_id: int
) -> List[Tuple[Dict[str, Any], Path]]:
    """Return one of ``num_groups`` duration-balanced groups of ``segments``.

    The segments are sorted first, so every job computes the same split whatever the order of
    its input files.
    """
    ordered = sorted(
        segments,
        key=lambda item: (
            str(item[0].get("session_id")),
            float(item[0]["start_time"]),
            str(item[0]["speaker"]),
            str(item[0]["audio_path"]),
        ),
    )
    groups = _partition_segments_by_duration(
        [{"start": float(s["start_time"]), "end": float(s["end_time"])} for s, _ in ordered],
        num_groups,
    )
    return [ordered[index] for index in sorted(groups[group_id])]


def _resolve_audio_path(seg: Dict[str, Any], seglst_path: Path, audio_root: Optional[Path]) -> Path:
    if "audio_path" not in seg:
        raise SystemExit(f"Segment without 'audio_path' in {seglst_path}: {seg}")
    path = Path(seg["audio_path"])
    if path.is_absolute():
        return path
    if audio_root is not None:
        return audio_root / path
    for base in (seglst_path.resolve().parent.parent, Path.cwd()):
        if (base / path).exists():
            return base / path
    raise SystemExit(f"Cannot find {path} relative to {seglst_path.parent.parent} or the CWD")


def _use_fp16(option: str, device: str) -> bool:
    if option != "auto":
        return option == "true"
    if not device.startswith("cuda"):
        return False
    import torch

    return torch.cuda.get_device_capability(torch.device(device))[0] >= 7


def _load_segment_audio(path: Path) -> np.ndarray:
    """Load a segment as mono float32 at Whisper's 16 kHz sampling rate."""
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        logger.warning("%s has %d channels; using the first one", path, audio.shape[1])
    mono = np.ascontiguousarray(audio[:, 0])
    if sample_rate != WHISPER_SAMPLE_RATE:
        import torch
        import torchaudio

        mono = (
            torchaudio.functional.resample(torch.from_numpy(mono), sample_rate, WHISPER_SAMPLE_RATE)
            .numpy()
            .astype(np.float32)
        )
    return mono


if __name__ == "__main__":
    main()
