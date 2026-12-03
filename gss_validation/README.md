# Two-speaker GSS validation

From the repository root, with the project dependencies installed:

```bash
# Baseline: 35 dB synthetic microphone noise only
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech --perturb-diarization
# Same recording and guides with MUSAN noise added at +10 dB
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech \
    --musan /path/to/musan --perturb-diarization
```

Pass the **parent of `dev-clean/`** (e.g. `./LibriSpeech`). The script runs on CPU
without downloading data. Omit `--perturb-diarization` to skip the 15 jittered
GSS runs. Baseline results go beside the script, MUSAN results into `musan_10db/`;
`--out-dir DIR` overrides this. All WAVs, RTTMs and reports are generated locally.

## Results

Mean SDR (dB) of the two speakers at mic 0. **Full** is the whole 60 s recording;
**overlap** is the 4.30 s in which both speakers are active. **GSS** is ordinary
guided GSS with the oracle guide. In the **±X** rows every guide boundary is shifted
independently by up to X (mean of 3 seeds). **Guide error** is the share of 10 ms
speaker-frames whose label differs from the oracle.

| Method | Guide error | Baseline full | Baseline overlap | MUSAN +10 dB full | MUSAN +10 dB overlap |
|---|---:|---:|---:|---:|---:|
| Mixture (mic 0) | – | 0.00 | 0.00 | -0.81 | -0.37 |
| Blind BSS (no guide) | – | 11.47 | 11.78 | 7.33 | 8.75 |
| **GSS, oracle guide** | 0% | **27.79** | **31.09** | **14.84** | **17.52** |
| GSS, ±1 s | 17.52% | 26.53 | 29.31 | 14.23 | 16.90 |
| GSS, ±2 s | 25.30% | 26.32 | 29.08 | 13.99 | 16.69 |
| GSS, ±3 s | 32.07% | 26.31 | 29.05 | 12.58 | 16.07 |
| GSS, ±4 s | 39.24% | 20.85 | 22.93 | 9.22 | 11.77 |
| GSS, ±5 s | 44.22% | 16.74 | 18.49 | 7.28 | 9.56 |

- **Where GSS starts to degrade:** up to ±2 s every seed stays within 1.7 dB
  (baseline) and 1.3 dB (MUSAN) of the oracle guide in full-recording SDR. From
  ±3 s the loss depends on the seed: with MUSAN one seed loses 3.5 dB, and at ±4 s
  one baseline seed falls to 11.41 dB (-16.4 dB). At ±5 s, GSS with MUSAN is no
  better than blind BSS.
- For boundary-jitter augmentation on this data, ±2 s keeps GSS output close to
  the oracle; ±3 s starts to lose SDR with noise, and ±4 s or more can break it.
  The resolution is 1 s with 3 seeds.
- Per-speaker SDRs, improvements over the mixture, per-seed scores and standard
  deviations are in `scores.md`/`scores.json` and `perturbation_scores.md`/`.json`.
- This is one synthetic conversation and one noise excerpt, not a corpus benchmark.

### Speaker overlap ratios

All ratios use the original silence-aware oracle activity. The overlap is
the time when **both speakers are active**, not merely when their source
utterance files overlap. Denominators are shown explicitly:

| Denominator | Duration (s) | Overlap (s) | Overlap ratio |
|---|---:|---:|---:|
| Full recording | 60.00 | 4.30 | 7.17% |
| Any speaker active (union) | 52.88 | 4.30 | 8.13% |
| Speaker 1272 active | 31.27 | 4.30 | 13.75% |
| Speaker 1462 active | 25.91 | 4.30 | 16.60% |

The remaining 7.12 s have neither speaker active. `scores.json` stores ratios
as fractions in `activity_summary`; `scores.md` displays them as percentages.

## What is measured

- **Conversation:** 60 s at 16 kHz. Alternate real 3-7 s utterances from
  `dev-clean` readers 1272 and 1462 in sorted file order. A fixed seed (42)
  varies the gaps and introduces an interruption every third transition.
  The turn-taking is simulated; the spoken texts are unrelated.
- **Oracle guide:** measure RMS in 10 ms frames of each *isolated utterance*.
  Keep frames above -35 dB relative to that utterance's 95th-percentile RMS
  and extend them by 20 ms on each side. Trim outer silence and retain internal
  pauses in the audio, without marking those pauses as speech. Speaker identity
  is known; boundaries are energy-based estimates, not hand annotations.
  `oracle.rttm` exports the same activity used by GSS.
- **Mix:** mic 0 sums the two sources. Relative to mic 0, mic 1 delays reader
  1272 by 3 samples (gain 0.80) and advances reader 1462 by 2 samples (gain
  1.15). Add independent mic noise at nominal 35 dB SNR. There is no simulated
  reverberation. Each clean reference is the corresponding contribution at mic 0.
- **MUSAN +10 dB:** additionally mix the first 60 s of
  `noise/free-sound/noise-free-sound-0030.wav` from
  [MUSAN](https://www.openslr.org/17/) (Free Sound subset, marked public domain).
  At mic 0, the RMS of the two clean speakers' sum is 10 dB above the added noise;
  mic 1 gets the same noise delayed by one sample at gain 0.95. References and
  oracle activity are unchanged.
- **GSS:** `GSS.enhance()` called directly on the full 60 s mixture with both
  activity tracks, fixed reference mic 0, no WPE and no BAN gain normalization.
- **Blind BSS:** runs on the same mixture with no speaker-activity guide and
  three sources (two speakers plus an extra source), using seed 42. For scoring
  only, match two outputs to the references by maximizing mean SDR over the full
  recording; reuse that assignment for the overlap score. This is post-hoc
  permutation matching, not diarization or speaker identification by the blind model.
- **Guide jitter:** finds how much diarization-boundary jitter, e.g. as data
  augmentation, GSS tolerates before its output degrades. Each contiguous oracle
  activity interval, including its boundaries around internal pauses, gets
  independent start and end offsets drawn uniformly on the 10 ms grid within ±X
  (X = 1-5 s, seeds 42-44). Intervals are clipped to the recording, dropped if
  end <= start, and merged with the same speaker's overlapping intervals. Speaker
  labels are never swapped, and scoring regions stay at the original oracle
  overlap. Both noise conditions use the same jittered guides.
- **SDR:** `10 log10(sum(reference^2) / sum((estimate - reference)^2))`, in dB.
  No alignment, gain fitting or output gating. Guided GSS uses its known
  speaker IDs; blind BSS uses the post-hoc assignment described above. Score mic 0
  and each output both over the full recording (including leakage while
  the target is silent) and over samples where both oracle speakers are active.
  Improvement is relative to mic 0; the mean weights each speaker equally.

## Outputs

| File | Contents |
|---|---|
| `mixture.wav` | Two-channel input |
| `reference_<speaker>.wav` | Clean mono evaluation target |
| `enhanced_<speaker>.wav` | GSS with the oracle guide |
| `blind_bss_<index>.wav` | One of the three blind-BSS outputs; speaker mapping is recorded in `scores.json` |
| `turns.json` | Source FLACs, offsets, and placement in samples (end exclusive) |
| `oracle.rttm` | Silence-aware activity, including overlap |
| `scores.json`, `scores.md` | Measured overlap, per-speaker SDRs, averages and improvements |
| `perturbation_scores.json`, `perturbation_scores.md` | Optional boundary-jitter sweep: all trials and summary |
| `perturbed_<ms>ms_seed<seed>.rttm` | Optional perturbed GSS guide |
| `perturbed_<ms>ms_seed<seed>_<speaker>.wav` | Optional perturbed-guide separation, without output gating |

Source recordings: **LibriSpeech** (c) 2014 Vassil Panayotov,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The WAVs are
trimmed, level-adjusted, mixed and/or enhanced derivatives of the recordings
identified in `turns.json`.
