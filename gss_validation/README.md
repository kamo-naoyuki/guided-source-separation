# Two-speaker GSS validation

From the repository root, with the project dependencies installed:

```bash
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech
```

Pass the **parent of `dev-clean/`** (e.g. `./LibriSpeech`). The script runs on CPU
without downloading data. By default the baseline results go beside the script;
with `--musan /path/to/musan` they go into `musan_10db/` beside it instead.
Rerunning overwrites that condition's results; `--out-dir DIR` sets the exact
destination. WAVs, RTTMs, turn lists and score reports are generated locally.

## Results

The seed-42 run produced 14 turns in 60.00 s, with 4.30 s of overlapping
speech according to the oracle guide. All values below are SDR in dB.
Parentheses show improvement over the mic-0 mixture. Padded GSS uses
64 ms of silence on each side. Blind BSS uses three output sources; its two
speaker outputs are matched to references by maximizing mean full-recording SDR,
and that same assignment is used for the overlap scores.

| Region | Speaker | Mixture (mic 0) | GSS, no context | Padded GSS | Blind BSS |
|---|---|---:|---:|---:|---:|
| Full recording | 1272 | 0.80 | 2.90 (+2.10) | 27.75 (+26.95) | 8.13 (+7.33) |
| Full recording | 1462 | -0.80 | -1.10 (-0.30) | 27.79 (+28.59) | 21.30 (+22.10) |
| Full recording | Mean | 0.00 | 0.90 (+0.90) | 27.77 (+27.77) | 14.71 (+14.72) |
| Overlap only | 1272 | -1.56 | 0.25 (+1.81) | 29.94 (+31.50) | 7.25 (+8.81) |
| Overlap only | 1462 | 1.56 | 0.72 (-0.84) | 32.18 (+30.62) | 23.69 (+22.13) |
| Overlap only | Mean | 0.00 | 0.49 (+0.49) | 31.06 (+31.06) | 15.47 (+15.47) |

After running the command, open `scores.md` in the output directory for the
per-speaker and mean SDR table from your run, or `scores.json` for full precision.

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

### Oracle diarization perturbation

```bash
# Baseline: nominal 35 dB synthetic microphone noise
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech --perturb-diarization
# Same recording and guides with added MUSAN noise at +10 dB
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech \
    --musan /path/to/musan --perturb-diarization
```

The question is **how much separation quality is retained when the timing of
the activity guide is inaccurate**. This is an inference-time robustness test.
The sweep perturbs **each contiguous oracle activity interval**,
including the boundaries around internal pauses. Start and end offsets are
independent, uniformly sampled on the 10 ms grid within the stated bounds.
Clip endpoints to the recording, drop intervals with end <= start, and union
overlapping intervals of the same speaker. This is not a uniform shift of the
whole track or a speaker-label swap.

Both noise conditions use the **same** references, three sets of jittered
guides (seeds 42, 43, 44 at each magnitude), GSS settings, 64 ms of context
per side, and original 4.30 s overlap mask. A changed label is one speaker's
10 ms frame whose activity differs from its unperturbed value. The fraction
is over all 12,000 speaker-frames, not just speech. SDR in dB is averaged
over both speakers; `+/-` after a score is the population standard deviation
across the three seeds, not a confidence interval.

| Maximum boundary jitter | Labels changed | Baseline: full SDR | Baseline: overlap SDR | MUSAN: full SDR | MUSAN: overlap SDR |
|---|---:|---:|---:|---:|---:|
| 0 (oracle) | 0.00% | 27.77 | 31.06 | 14.83 | 17.52 |
| +/-50 ms | 1.86% | 27.63 +/- 0.04 | 30.86 +/- 0.06 | 14.83 +/- 0.00 | 17.51 +/- 0.01 |
| +/-100 ms | 3.24% | 27.39 +/- 0.02 | 30.45 +/- 0.04 | 14.82 +/- 0.00 | 17.49 +/- 0.00 |
| +/-200 ms | 5.73% | 27.20 +/- 0.04 | 30.18 +/- 0.06 | 14.81 +/- 0.01 | 17.48 +/- 0.01 |
| +/-500 ms | 11.28% | 26.83 +/- 0.16 | 29.64 +/- 0.22 | 14.45 +/- 0.26 | 17.11 +/- 0.26 |
| +/-1 s | 17.52% | 26.53 +/- 0.20 | 29.31 +/- 0.20 | 14.22 +/- 0.02 | 16.89 +/- 0.03 |
| +/-2 s | 25.30% | 26.32 +/- 0.14 | 29.08 +/- 0.10 | 13.98 +/- 0.33 | 16.68 +/- 0.31 |
| +/-5 s | 44.22% | 16.66 +/- 5.68 | 18.44 +/- 6.17 | 7.24 +/- 3.94 | 9.56 +/- 4.51 |

With MUSAN, the mean full-recording SDR loss relative to the **same noisy
mixture with oracle timing** was 0.85 dB at +/-2 s, versus 7.60 dB at +/-5 s.
At +/-5 s, the noisy full-recording SDR ranged from 4.12 to 12.80 dB across
seeds; the mean (7.24 dB) was below blind BSS on that mixture (9.28 dB).
These bounds are not universal tolerances: this is one conversation and one
noise excerpt. The JSON reports give the per-trial scores and dropped intervals.

### MUSAN noise condition

The second command above adds the first 60 s of **`noise/free-sound/noise-free-sound-0030.wav`**
from [MUSAN](https://www.openslr.org/17/), listed as background noise in the
Free Sound subset (marked public domain). Noise at mic 1 is the same waveform
delayed by one sample at gain 0.95. At mic 0 the RMS of the **sum of the two
clean speakers** divided by the RMS of the **added MUSAN component** is +10 dB
over the full recording. The baseline's microphone noise is retained, and
neither reference waveforms nor oracle activity are changed.

| Scored region | Mic 0 mixture | GSS, no context | Padded oracle GSS | Blind BSS |
|---|---:|---:|---:|---:|
| Full recording (60.00 s) | -0.81 dB | -0.06 dB | 14.83 dB | 9.28 dB |
| Original overlap (4.30 s) | -0.37 dB | 0.26 dB | 17.52 dB | 11.02 dB |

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
- **GSS:** processes the full mixture with both activity tracks, fixed reference
  mic 0, no WPE and no BAN gain normalization. Compare ordinary zero-context
  enhancement with one FFT window (1,024 samples / 64 ms) of silent context
  on each side. The latter is passed as explicit context and removed by GSS;
  both outputs cover exactly the same 60 s.
- **Blind BSS:** runs on the same mixture with no speaker-activity guide and
  three sources (two speakers plus an extra source), using seed 42 and 64 ms of
  silent context per side. For scoring only, match two outputs to the references
  by maximizing mean SDR over the full recording; reuse that assignment for the
  overlap score. This is post-hoc permutation matching, not diarization or
  speaker identification by the blind model.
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
| `enhanced_<speaker>.wav` | GSS with no added context |
| `enhanced_padded_<speaker>.wav` | GSS with explicit silent context, cropped back to 60 s |
| `blind_bss_<index>.wav` | One of the three blind-BSS outputs; speaker mapping is recorded in `scores.json` |
| `turns.json` | Source FLACs, offsets, and placement in samples (end exclusive) |
| `oracle.rttm` | Silence-aware activity, including overlap |
| `scores.json`, `scores.md` | Measured overlap, per-speaker SDRs, averages and improvements |
| `perturbation_scores.json`, `perturbation_scores.md` | Optional boundary-jitter sweep: all trials and summary |
| `perturbed_<ms>ms_seed<seed>.rttm` | Optional perturbed GSS guide |
| `perturbed_<ms>ms_seed<seed>_<speaker>.wav` | Optional perturbed-guide separation, without output gating |

**Why two context conditions?** In the checkout tested, with FFT 1024 and hop
256, zero context converts to **-3 frames**. The left-context mask slice then
zeros all but the last three frames before beamforming. Explicit silent context
is a control for this behavior, not additional information about the sources.
This is a single synthetic recording, not a corpus-wide benchmark.

Source recordings: **LibriSpeech** (c) 2014 Vassil Panayotov,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The WAVs are
trimmed, level-adjusted, mixed and/or enhanced derivatives of the recordings
identified in `turns.json`.
