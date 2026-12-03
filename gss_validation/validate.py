"""Reproduce the two-speaker LibriSpeech GSS experiment on CPU."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from gss_frontend import GSS

SR = 16_000
FRAME = SR // 100
SAMPLES = 60 * SR
SPEAKERS = ("1272", "1462")
SEED = 42


def speech_frames(frames: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(frames**2, axis=1))
    threshold = np.percentile(rms, 95) * 10 ** (-35 / 20)
    # Keep 20 ms of context on each side so quiet consonants are not cut off.
    return np.convolve(rms > threshold, np.ones(5), mode="same") > 0


def utterances(root: Path, speaker: str) -> Iterator[tuple[Path, int, np.ndarray, np.ndarray]]:
    directory = root / "dev-clean" / speaker
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected {directory}; pass the root containing dev-clean/")
    for path in sorted(directory.glob("*/*.flac")):
        info = sf.info(path)
        if not 3 <= info.duration <= 7:
            continue
        if info.channels != 1 or info.samplerate != SR:
            raise ValueError(f"Expected mono {SR} Hz LibriSpeech audio: {path}")
        audio, _ = sf.read(path, dtype="float32")
        frames = np.pad(audio, (0, -len(audio) % FRAME)).reshape(-1, FRAME)
        active = speech_frames(frames)
        indices = np.flatnonzero(active)
        if not len(indices):
            continue
        span = slice(indices[0], indices[-1] + 1)
        yield path.relative_to(root), int(indices[0]) * FRAME, frames[span].ravel(), active[span]
    raise ValueError(f"Not enough 3-7 s utterances for speaker {speaker} in {directory}")


def simulate(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    rng = np.random.default_rng(SEED)
    sources = [utterances(root, speaker) for speaker in SPEAKERS]
    refs = np.zeros((2, SAMPLES), dtype=np.float32)
    activity = np.zeros((2, SAMPLES // FRAME), dtype=bool)
    turns: list[dict[str, object]] = []
    start = SR // 2
    while start < SAMPLES:
        i = len(turns) % 2
        path, offset, audio, active = next(sources[i])
        end = min(start + len(audio), SAMPLES)
        clip = audio[: end - start].copy()
        clip *= 0.06 / np.sqrt(np.mean(audio.reshape(-1, FRAME)[active] ** 2))
        fade = np.linspace(0, 1, min(80, len(clip) // 2), dtype=np.float32)
        clip[: len(fade)] *= fade
        clip[-len(fade) :] *= fade[::-1]
        refs[i, start:end] = clip
        activity[i, start // FRAME : end // FRAME] = active[: len(clip) // FRAME]
        turns.append(
            dict(
                speaker=SPEAKERS[i],
                source=str(path),
                source_start_sample=offset,
                start_sample=start,
                end_sample=end,
            )
        )
        if end == SAMPLES:
            break
        # Every third transition interrupts; the intervening gaps vary in length.
        shift = rng.integers(-180, -80) if len(turns) % 3 == 2 else rng.integers(15, 70)
        start = end + int(shift) * FRAME

    # Mic 0 defines the reference timeline. At mic 1 the two readers arrive
    # 3 samples later and 2 samples earlier respectively, with different gains.
    mix = np.zeros_like(refs)
    mix[0] = refs.sum(axis=0)
    mix[1, 3:] += 0.80 * refs[0, :-3]
    mix[1, :-2] += 1.15 * refs[1, 2:]
    noise_rms = np.sqrt(np.mean(mix**2)) * 10 ** (-35 / 20)
    mix += rng.normal(0, noise_rms, mix.shape).astype(np.float32)
    gain = 0.9 / max(np.abs(mix).max(), np.abs(refs).max())
    return mix * gain, refs * gain, activity, turns


def write_rttm(path: Path, activity: np.ndarray) -> None:
    with path.open("w") as f:
        for speaker, row in zip(SPEAKERS, activity):
            edges = np.flatnonzero(np.diff(row, prepend=False, append=False))
            for start, end in edges.reshape(-1, 2):
                f.write(
                    f"SPEAKER mixture 1 {start / 100:.2f} {(end - start) / 100:.2f} "
                    f"<NA> <NA> {speaker} <NA> <NA>\n"
                )


def sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    target = reference.astype(np.float64)
    error = target - estimate
    return float(10 * np.log10(np.sum(target**2) / np.sum(error**2)))


def separate(frontend: GSS, mix: np.ndarray, guide: np.ndarray, context: int) -> np.ndarray:
    if context:
        mix = np.pad(mix, ((0, 0), (context, context)))
        guide = np.pad(guide, ((0, 0), (context, context)))
    outputs = frontend.enhance(
        mix, guide, speaker_id=[0, 1], left_context=context, right_context=context, num_chunks=8
    )
    if not isinstance(outputs, list):
        raise TypeError("Expected one GSS waveform per requested speaker")
    enhanced: np.ndarray = np.stack(outputs)
    if enhanced.shape != (2, SAMPLES) or not np.isfinite(enhanced).all():
        raise ValueError(f"Invalid GSS output: expected two finite {SAMPLES}-sample waveforms")
    return enhanced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("librispeech", type=Path, help="LibriSpeech root containing dev-clean/")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    mix, refs, activity, turns = simulate(args.librispeech)
    overlap = activity.all(axis=0).repeat(FRAME)
    if not overlap.any() or not (activity.sum(axis=0) == 1).any():
        raise ValueError("The simulation must contain both overlapped and single-speaker speech")
    sf.write(out / "mixture.wav", mix.T, SR, subtype="FLOAT")
    write_rttm(out / "oracle.rttm", activity)
    (out / "turns.json").write_text(json.dumps(turns, indent=2) + "\n")
    for i, speaker in enumerate(SPEAKERS):
        sf.write(out / f"reference_{speaker}.wav", refs[i], SR, subtype="FLOAT")

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    frontend = GSS(
        device="cpu",
        enable_dereverb=False,
        mc_ref_channel=0,  # type: ignore[arg-type]  # Fixed reference mic, supported at runtime.
        mc_filter_postfilter=None,  # type: ignore[arg-type]  # Preserve mic-0 gain (no BAN).
    )
    guide = activity.repeat(FRAME, axis=1).astype(np.float32)
    conditions = {"enhanced": 0, "enhanced_padded": frontend.fft_length}
    estimates = {}
    for name, context in conditions.items():
        estimates[name] = separate(frontend, mix, guide, context)
        for speaker, audio in zip(SPEAKERS, estimates[name]):
            sf.write(out / f"{name}_{speaker}.wav", audio, SR, subtype="FLOAT")

    scores = {}
    for region, mask in (("full", slice(None)), ("overlap", overlap)):
        rows = {}
        for i, speaker in enumerate(SPEAKERS):
            ref = refs[i, mask]
            before = sdr(ref, mix[0, mask])
            row = {"mixture": before}
            for name, estimate in estimates.items():
                row[name] = sdr(ref, estimate[i, mask])
                row[name + "_improvement"] = row[name] - before
            rows[speaker] = row
        rows["mean"] = {
            key: float(np.mean([row[key] for row in rows.values()])) for key in rows[SPEAKERS[0]]
        }
        scores[region] = rows
    report = dict(
        seed=SEED,
        sample_rate=SR,
        duration_s=SAMPLES / SR,
        overlap_s=float(overlap.sum() / SR),
        turns=len(turns),
        context_samples_per_side=conditions,
        sdr_db=scores,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "scores.json").write_text(text + "\n")
    lines = [
        "# Two-speaker GSS results",
        "",
        f"Seed {SEED}; {len(turns)} turns in {SAMPLES / SR:.2f} s, "
        f"including {report['overlap_s']:.2f} s of overlap.",
        "",
        f"SDR in dB. Padded GSS uses {conditions['enhanced_padded']} samples of silent context "
        "per side. Improvements are relative to mic 0.",
        "",
        "| Region | Speaker | Mixture (mic 0) | GSS | Improvement | Padded GSS | Improvement |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for region, rows in scores.items():
        for speaker, row in rows.items():
            lines.append(
                f"| {region} | {speaker} | {row['mixture']:.2f} | {row['enhanced']:.2f} "
                f"| {row['enhanced_improvement']:+.2f} | {row['enhanced_padded']:.2f} "
                f"| {row['enhanced_padded_improvement']:+.2f} |"
            )
    (out / "scores.md").write_text("\n".join(lines) + "\n")
    print(text)


if __name__ == "__main__":
    main()
