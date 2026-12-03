# Two-speaker GSS validation

From the repository root, with the project dependencies installed:

```bash
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech
```

Pass the **parent of `dev-clean/`** (e.g. `./LibriSpeech`). The script runs on CPU,
does not download anything, and writes all results beside itself. Rerunning
overwrites the results; use `--out-dir DIR` to keep a separate run. Only the
corpus is needed as input. The WAVs, RTTM, turn list and score reports are
generated on each run and are ignored by Git in this directory.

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
PYTHONPATH=src python gss_validation/validate.py /path/to/LibriSpeech --perturb-diarization
```

This optional sweep perturbs **each contiguous oracle activity interval**,
including the boundaries around internal pauses. Start and end offsets are
independent, uniformly sampled on the 10 ms grid within the stated bounds.
Clip endpoints to the recording, drop intervals with end <= start, and union
overlapping intervals of the same speaker. Speaker labels are never swapped.
The JSON report records dropped intervals and the fraction of changed
speaker/activity frames for each trial.

The mixture, clean references, GSS parameters and 64 ms context per side stay
fixed. **Scoring always uses the original full recording and original 4.30 s
overlap mask**, not an easier subset selected by a perturbed guide.
Only the perturbation seed changes (42, 43, 44); the data seed stays 42.
Values below are speaker-mean SDR, then mean +/- population std over three
perturbation seeds. The standard deviation is not a confidence interval.

| Maximum boundary jitter | Full SDR (dB) | Change vs oracle (dB) | Original overlap SDR (dB) | Change vs oracle (dB) |
|---|---:|---:|---:|---:|
| 0 ms (oracle) | 27.77 | 0.00 | 31.06 | 0.00 |
| +/-50 ms | 27.63 +/- 0.04 | -0.13 | 30.86 +/- 0.06 | -0.20 |
| +/-100 ms | 27.39 +/- 0.02 | -0.38 | 30.45 +/- 0.04 | -0.61 |
| +/-200 ms | 27.20 +/- 0.04 | -0.56 | 30.18 +/- 0.06 | -0.88 |
| +/-500 ms | 26.83 +/- 0.16 | -0.94 | 29.64 +/- 0.22 | -1.42 |

For this recording, boundary noise **reduces**, rather than improves, SDR
relative to the oracle. Even at +/-500 ms, mean SDR remains about 12.12 dB
above blind BSS over the full recording (14.71 dB), and 14.17 dB above it on
overlap (15.47 dB). This measures boundary-timing errors only, not wrong
speaker labels, missing speakers, or robustness across recordings.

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
