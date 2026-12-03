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
64 ms of silence on each side.

| Region | Speaker | Mixture (mic 0) | GSS, no context | Padded GSS |
|---|---|---:|---:|---:|
| Full recording | 1272 | 0.80 | 2.90 (+2.10) | 27.75 (+26.95) |
| Full recording | 1462 | -0.80 | -1.10 (-0.30) | 27.79 (+28.59) |
| Full recording | Mean | 0.00 | 0.90 (+0.90) | 27.77 (+27.77) |
| Overlap only | 1272 | -1.56 | 0.25 (+1.81) | 29.94 (+31.50) |
| Overlap only | 1462 | 1.56 | 0.72 (-0.84) | 32.18 (+30.62) |
| Overlap only | Mean | 0.00 | 0.49 (+0.49) | 31.06 (+31.06) |

After running the command, open `scores.md` in the output directory for the
per-speaker and mean SDR table from your run, or `scores.json` for full precision.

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
- **SDR:** `10 log10(sum(reference^2) / sum((estimate - reference)^2))`, in dB.
  No alignment, gain fitting, speaker permutation or output gating. Score mic 0
  and each GSS output both over the full recording (including leakage while
  the target is silent) and over samples where both oracle speakers are active.
  Improvement is relative to mic 0; the mean weights each speaker equally.

## Outputs

| File | Contents |
|---|---|
| `mixture.wav` | Two-channel input |
| `reference_<speaker>.wav` | Clean mono evaluation target |
| `enhanced_<speaker>.wav` | GSS with no added context |
| `enhanced_padded_<speaker>.wav` | GSS with explicit silent context, cropped back to 60 s |
| `turns.json` | Source FLACs, offsets, and placement in samples (end exclusive) |
| `oracle.rttm` | Silence-aware activity, including overlap |
| `scores.json`, `scores.md` | Measured overlap, per-speaker SDRs, averages and improvements |

**Why two context conditions?** In the checkout tested, with FFT 1024 and hop
256, zero context converts to **-3 frames**. The left-context mask slice then
zeros all but the last three frames before beamforming. Explicit silent context
is a control for this behavior, not additional information about the sources.
This is a single synthetic recording, not a corpus-wide benchmark.

Source recordings: **LibriSpeech** (c) 2014 Vassil Panayotov,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The WAVs are
trimmed, level-adjusted, mixed and/or enhanced derivatives of the recordings
identified in `turns.json`.
