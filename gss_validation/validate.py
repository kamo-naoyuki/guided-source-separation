"""Reproduce the two-speaker LibriSpeech GSS experiment on CPU."""

import argparse
import itertools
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
NUM_BSS_SOURCES = len(SPEAKERS) + 1
MUSAN_BACKGROUND = Path("noise/free-sound/noise-free-sound-0030.wav")
MUSAN_SNR_DB = 10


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


def add_musan_background(root: Path, mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    path = root / MUSAN_BACKGROUND
    with sf.SoundFile(path) as f:
        if f.samplerate != SR or f.channels != 1 or len(f) < mix.shape[1]:
            raise ValueError(
                f"Expected mono {SR} Hz noise with at least {mix.shape[1]} samples: {path}"
            )
        noise = f.read(mix.shape[1], dtype="float32")
    noise_rms = np.sqrt(np.mean(noise.astype(np.float64) ** 2))
    if not np.isfinite(noise_rms) or noise_rms == 0:
        raise ValueError(f"Nonfinite or silent MUSAN background: {path}")
    speech_rms = np.sqrt(np.mean(refs.sum(axis=0, dtype=np.float64) ** 2))
    noise *= speech_rms / noise_rms * 10 ** (-MUSAN_SNR_DB / 20)
    noisy = mix.copy()
    noisy[0] += noise
    noisy[1, 1:] += 0.95 * noise[:-1]
    return noisy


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


def separate_blind(frontend: GSS, mix: np.ndarray, context: int) -> np.ndarray:
    if context:
        mix = np.pad(mix, ((0, 0), (context, context)))
    result = frontend.enhance_unguided(
        mix,
        num_sources=NUM_BSS_SOURCES,
        left_context=context,
        right_context=context,
        random_seed=SEED,
    )
    outputs = result["audio"]
    if not isinstance(outputs, np.ndarray):
        raise TypeError("Expected NumPy outputs from blind BSS")
    if outputs.shape != (NUM_BSS_SOURCES, SAMPLES) or not np.isfinite(outputs).all():
        raise ValueError(f"Invalid blind-BSS output: expected {NUM_BSS_SOURCES} finite waveforms")
    return outputs


def match_blind_sources(references: np.ndarray, outputs: np.ndarray) -> tuple[int, ...]:
    if outputs.shape[0] < references.shape[0]:
        raise ValueError("Blind BSS must produce at least one output per reference speaker")
    return max(
        itertools.permutations(range(outputs.shape[0]), references.shape[0]),
        key=lambda assignment: sum(
            sdr(references[i], outputs[source]) for i, source in enumerate(assignment)
        ),
    )


def perturb_activity(activity: np.ndarray, max_shift_ms: int, seed: int) -> tuple[np.ndarray, int]:
    if max_shift_ms < 0 or max_shift_ms % 10:
        raise ValueError("Boundary jitter must be a nonnegative multiple of 10 ms")
    rng = np.random.default_rng(seed)
    limit = max_shift_ms // 10
    perturbed = np.zeros_like(activity)
    dropped = 0
    for speaker, row in enumerate(activity):
        edges = np.flatnonzero(np.diff(row, prepend=False, append=False)).reshape(-1, 2)
        shifted = np.clip(
            edges + rng.integers(-limit, limit + 1, size=edges.shape), 0, activity.shape[1]
        )
        for start, end in shifted:
            if end <= start:
                dropped += 1
            else:
                perturbed[speaker, start:end] = True
    return perturbed, dropped


def evaluate_perturbations(
    frontend: GSS,
    mix: np.ndarray,
    references: np.ndarray,
    activity: np.ndarray,
    oracle_estimate: np.ndarray,
    out: Path,
    noise_condition: str,
) -> None:
    # Evaluation regions always come from the original oracle, never the noisy guide.
    regions = {"full": np.ones(mix.shape[1], dtype=bool), "overlap": activity.all(0).repeat(FRAME)}
    baseline = {
        region: {
            speaker: sdr(references[i, mask], oracle_estimate[i, mask])
            for i, speaker in enumerate(SPEAKERS)
        }
        for region, mask in regions.items()
    }
    baseline_means = {
        region: float(np.mean(list(row.values()))) for region, row in baseline.items()
    }
    seeds = (42, 43, 44)
    trials = []
    summary = {}
    lines = [
        "# GSS robustness to diarization timing errors",
        "",
        noise_condition,
        "",
        f"Fixed {mix.shape[1] / SR:.2f} s mixture and original "
        f"{regions['overlap'].sum() / SR:.2f} s overlap evaluation region. "
        "Only the GSS activity guide changes; all runs use 64 ms of silent context per side.",
        "",
        "Independent uniform start/end jitter on the 10 ms grid; speaker labels are unchanged. "
        "Clip endpoints to the recording, drop end <= start intervals, and union same-speaker "
        "overlaps. Scores are speaker-mean SDR in dB, averaged over seeds 42, 43, 44. "
        "Std is population standard deviation over these three trials, not a confidence interval.",
        "",
        "| Maximum jitter | Activity labels changed | Full SDR (mean +/- std) | Change vs oracle | "
        "Original overlap SDR (mean +/- std) | Change vs oracle |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 0 ms (oracle) | 0.00% | {baseline_means['full']:.2f} | 0.00 | "
        f"{baseline_means['overlap']:.2f} | 0.00 |",
    ]
    for max_shift_ms in (50, 100, 200, 500, 1000, 2000, 5000):
        means: dict[str, list[float]] = {region: [] for region in regions}
        changed_fractions = []
        for seed in seeds:
            perturbed, dropped = perturb_activity(activity, max_shift_ms, seed)
            changed_fraction = float(np.mean(perturbed != activity))
            changed_fractions.append(changed_fraction)
            name = f"perturbed_{max_shift_ms}ms_seed{seed}"
            write_rttm(out / f"{name}.rttm", perturbed)
            estimates = separate(
                frontend,
                mix,
                perturbed.repeat(FRAME, axis=1).astype(np.float32),
                frontend.fft_length,
            )
            for speaker, audio in zip(SPEAKERS, estimates):
                sf.write(out / f"{name}_{speaker}.wav", audio, SR, subtype="FLOAT")
            scores = {}
            for region, mask in regions.items():
                row = {
                    speaker: sdr(references[i, mask], estimates[i, mask])
                    for i, speaker in enumerate(SPEAKERS)
                }
                mean = float(np.mean(list(row.values())))
                means[region].append(mean)
                scores[region] = dict(
                    speakers=row, mean=mean, delta_vs_oracle=mean - baseline_means[region]
                )
            trials.append(
                dict(
                    max_shift_ms=max_shift_ms,
                    seed=seed,
                    dropped_intervals=dropped,
                    changed_activity_fraction=changed_fraction,
                    sdr_db=scores,
                )
            )
        stats = {
            region: dict(
                mean=float(np.mean(values)),
                std=float(np.std(values)),
                delta_vs_oracle=float(np.mean(values)) - baseline_means[region],
            )
            for region, values in means.items()
        }
        summary[str(max_shift_ms)] = stats
        full, overlap = stats["full"], stats["overlap"]
        lines.append(
            f"| +/-{max_shift_ms} ms | {np.mean(changed_fractions):.2%} "
            f"| {full['mean']:.2f} +/- {full['std']:.2f} "
            f"| {full['delta_vs_oracle']:+.2f} | {overlap['mean']:.2f} +/- {overlap['std']:.2f} "
            f"| {overlap['delta_vs_oracle']:+.2f} |"
        )
    report = dict(
        data_seed=SEED,
        noise_condition=noise_condition,
        perturbation_seeds=seeds,
        context_samples_per_side=frontend.fft_length,
        overlap_s=float(regions["overlap"].sum() / SR),
        oracle_sdr_db=baseline,
        oracle_mean_sdr_db=baseline_means,
        summary_sdr_db=summary,
        trials=trials,
    )
    (out / "perturbation_scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    text = "\n".join(lines) + "\n"
    (out / "perturbation_scores.md").write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("librispeech", type=Path, help="LibriSpeech root containing dev-clean/")
    parser.add_argument("--out-dir", type=Path, help="Override the condition's output directory")
    parser.add_argument(
        "--musan", type=Path, help="MUSAN root: add a fixed +10 dB environmental noise condition"
    )
    parser.add_argument(
        "--perturb-diarization",
        action="store_true",
        help="Measure GSS robustness to oracle boundary jitter from +/-50 ms to +/-5 s (three seeds)",
    )
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    out = args.out_dir or (base / "musan_10db" if args.musan else base)
    out.mkdir(parents=True, exist_ok=True)

    mix, refs, activity, turns = simulate(args.librispeech)
    noise_condition = "Baseline: synthetic microphone noise only (nominal 35 dB SNR)."
    if args.musan:
        mix = add_musan_background(args.musan, mix, refs)
        noise_condition = (
            f"MUSAN {MUSAN_BACKGROUND} at +{MUSAN_SNR_DB} dB speech-to-added-noise ratio on mic 0; "
            "the baseline microphone noise is retained."
        )
    overlap = activity.all(axis=0).repeat(FRAME)
    if not overlap.any() or not (activity.sum(axis=0) == 1).any():
        raise ValueError("The simulation must contain both overlapped and single-speaker speech")
    overlap_s = float(overlap.sum() / SR)
    speech_union_s = float(activity.any(axis=0).sum() * FRAME / SR)
    duration_s = mix.shape[1] / SR
    speaker_activity = {
        speaker: {
            "speech_s": float(activity[i].sum() * FRAME / SR),
            "overlap_ratio": float(
                np.count_nonzero(activity[i] & activity.all(axis=0)) / np.count_nonzero(activity[i])
            ),
        }
        for i, speaker in enumerate(SPEAKERS)
    }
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

    blind_context = frontend.fft_length
    blind_outputs = separate_blind(frontend, mix, blind_context)
    blind_assignment = match_blind_sources(refs, blind_outputs)
    blind_estimates = blind_outputs[list(blind_assignment)]
    for source_id, audio in enumerate(blind_outputs):
        sf.write(out / f"blind_bss_{source_id}.wav", audio, SR, subtype="FLOAT")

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
            row["blind_bss"] = sdr(ref, blind_estimates[i, mask])
            row["blind_bss_improvement"] = row["blind_bss"] - before
            rows[speaker] = row
        rows["mean"] = {
            key: float(np.mean([row[key] for row in rows.values()])) for key in rows[SPEAKERS[0]]
        }
        scores[region] = rows
    report = dict(
        seed=SEED,
        noise_condition=noise_condition,
        sample_rate=SR,
        duration_s=duration_s,
        overlap_s=overlap_s,
        turns=len(turns),
        activity_summary=dict(
            speech_union_s=speech_union_s,
            neither_s=duration_s - speech_union_s,
            overlap_ratio_recording=overlap_s / duration_s,
            overlap_ratio_speech_union=overlap_s / speech_union_s,
            speakers=speaker_activity,
        ),
        context_samples_per_side=conditions,
        blind_bss=dict(
            num_sources=NUM_BSS_SOURCES,
            random_seed=SEED,
            context_samples_per_side=blind_context,
            speaker_output_indices={
                speaker: source_id for speaker, source_id in zip(SPEAKERS, blind_assignment)
            },
            unassigned_output_index=next(
                source_id
                for source_id in range(NUM_BSS_SOURCES)
                if source_id not in blind_assignment
            ),
            assignment_metric="maximum mean full-recording SDR; same mapping used for overlap",
        ),
        sdr_db=scores,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "scores.json").write_text(text + "\n")
    lines = [
        "# Two-speaker GSS results",
        "",
        noise_condition,
        "",
        f"Seed {SEED}; {len(turns)} turns in {SAMPLES / SR:.2f} s, "
        f"including {report['overlap_s']:.2f} s of overlap.",
        "",
        "## Activity and overlap",
        "",
        "Ratios use the original silence-aware oracle, not the perturbed guides.",
        "",
        "| Denominator | Duration (s) | Overlap (s) | Overlap ratio |",
        "|---|---:|---:|---:|",
        f"| Recording | {duration_s:.2f} | {overlap_s:.2f} | {overlap_s / duration_s:.2%} |",
        f"| Any speaker active (union) | {speech_union_s:.2f} | {overlap_s:.2f} "
        f"| {overlap_s / speech_union_s:.2%} |",
        *[
            f"| Speaker {speaker} active | {row['speech_s']:.2f} | {overlap_s:.2f} "
            f"| {row['overlap_ratio']:.2%} |"
            for speaker, row in speaker_activity.items()
        ],
        "",
        "## Separation SDR",
        "",
        f"SDR in dB. Padded GSS and blind BSS use {blind_context} samples of silent context "
        "per side. Improvements are relative to mic 0. Blind BSS output indices are matched "
        "to speakers by maximum mean full-recording SDR; that mapping is reused for overlap.",
        "",
        "| Region | Speaker | Mixture (mic 0) | GSS | Improvement | Padded GSS | Improvement "
        "| Blind BSS | Improvement |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for region, rows in scores.items():
        for speaker, row in rows.items():
            lines.append(
                f"| {region} | {speaker} | {row['mixture']:.2f} | {row['enhanced']:.2f} "
                f"| {row['enhanced_improvement']:+.2f} | {row['enhanced_padded']:.2f} "
                f"| {row['enhanced_padded_improvement']:+.2f} | {row['blind_bss']:.2f} "
                f"| {row['blind_bss_improvement']:+.2f} |"
            )
    (out / "scores.md").write_text("\n".join(lines) + "\n")
    print(text)
    if args.perturb_diarization:
        evaluate_perturbations(
            frontend, mix, refs, activity, estimates["enhanced_padded"], out, noise_condition
        )


if __name__ == "__main__":
    main()
