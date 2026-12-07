# CHiME-8 DASR integration test (DiPCo dev S28)

End-to-end test of `gss-frontend` on one CHiME-8 DASR session. By default this is DiPCo dev
S28: 35 far-field channels (5 arrays × 7 microphones), 46 minutes, 4 speakers.

```text
multi-channel diarization   pyannote on every channel -> DOVER-Lap            gss-diarize
GSS                         one enhanced wav per diarized segment (35 ch)     gss-enhance
ASR                         Whisper large-v3 on each enhanced segment         gss-asr
hypothesis SegLST           one entry per segment                             local/make_hyp.py
scoring                     tcpWER (collar 5), cpWER                          chime-utils score
                            DER (collar 0 and 0.25)                           meeteval
```

The UEM (`uem/dev/all.uem`) is applied at every step:
- diarization turns are cropped to it;
- GSS only enhances segments inside it and keeps its context windows within it;
- chime-utils and meeteval score only within it.

tcpWER and cpWER are computed with `chime-utils score`, the official CHiME-8 DASR scoring of
[chime-utils](https://github.com/chimechallenge/chime-utils): meeteval with the chime8 text
normalizer, collar 5 s for tcpWER, and the UEM. chime-utils scores every reference session of
a split, and fails when the hypothesis lacks more than 10 % of them. So stage 2 gives it a
dataset root that contains only the evaluated session (a symlink to its reference and its UEM
line) and the hypothesis in the submission layout `<split>/<dataset>.json`. chime-utils has no
DER command; DER is scored with meeteval's `md_eval_22`, which chime-utils also uses
internally.

The known number of speakers of the dataset (`NUM_SPEAKERS`: 4 for DiPCo and CHiME-6, 2 for
Mixer 6) is applied after DOVER-Lap: pyannote estimates the number on every channel, and
`gss-diarize --merge-only --max-output-speakers N` keeps the N merged speakers with the most
speech. Forcing the number on every channel instead (pyannote's `num_speakers`) merged two
speakers of S28 on most channels, and DOVER-Lap could not recover them (see
[Results](#results)). NOTSOFAR-1 sessions vary, so there all speakers are kept.

## Requirements

- **[rotari](https://github.com/rotari-dev/rotari)**: `run.sh` submits every Slurm job, tracks
  dependencies and limits concurrency with rotari. Install it first, following the
  [rotari README](https://github.com/rotari-dev/rotari#installation), e.g.

  ```sh
  curl -fsSL https://raw.githubusercontent.com/rotari-dev/rotari/main/scripts/install.sh | sh
  # or: go install github.com/rotari-dev/rotari/cmd/rotari@latest
  ```

  If `rotari` is not on `PATH`, set `ROTARI=/path/to/rotari`.
- A Slurm cluster with GPUs. Set the sbatch options for your cluster (`GPU_OPTS`, `CPU_OPTS`);
  see [Configuration](#configuration).
- [uv](https://docs.astral.sh/uv/) to create the environment.
- The CHiME-8 DASR data, prepared with chime-utils; set `CHIME8_ROOT` to the directory that
  contains `dipco/`, `chime6/`, ...
- Access to the gated pyannote models. Accept the user conditions of
  [pyannote/speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1) and
  [pyannote/segmentation-3.0](https://hf.co/pyannote/segmentation-3.0), then run
  `huggingface-cli login`. This is not needed for `DIARIZATION=oracle`. The legacy pyannote
  2.1 pipeline is selected with `DIAR_MODEL=pyannote/speaker-diarization`.

`run.sh` sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for the pyannote steps, because
pyannote.audio 3.3 checkpoints cannot be loaded with the `weights_only=True` default of
torch ≥ 2.6. `setup_env.sh` pins `speechbrain==1.0.3`, because speechbrain 1.1 rejects the
`use_auth_token` argument that pyannote.audio 3.3 passes to the embedding model of the 2.1
pipeline.

## Run

```sh
./setup_env.sh   # once: .venv with torch cu126, pyannote.audio, dover-lap, whisper, chime-utils
./run.sh         # stages 0-2
```

| Stage | Where | What |
| --- | --- | --- |
| 0 | here | Check the environment and data; cache the pyannote and Whisper models. This needs network access; the jobs run with `HF_HUB_OFFLINE=1`. |
| 1 | Slurm via rotari | Run `diarize-channel` (one GPU job per channel), then `diarize-merge` (DOVER-Lap, CPU), then `gss` (a rotari matrix of `NUM_GROUPS` GPU jobs), then `asr` (a rotari matrix of `ASR_NUM_GROUPS` GPU jobs over the segments of all GSS groups). |
| 2 | here | Write the hypothesis SegLST; score tcpWER and cpWER with `chime-utils score`, and DER with meeteval. |

Outputs already present are skipped, so after a failure fix the cause and run `./run.sh` again.
Inspect failed jobs with `rotari lineage -b .rotari -p <project>`; `run.sh` prints the
command when a job fails. Failed jobs are retried `RETRY` times automatically.

Each diarization setting gets its own experiment directory and rotari project, named by a
tag: `oracle`, or `pyannote-<model>[-<N>spk]` with non-alphanumeric characters in the model
name replaced by `-` (e.g. `exp/dipco_dev_S28_pyannote-speaker-diarization-3-1-4spk`).

`DIARIZATION=oracle ./run.sh` uses the reference segments as the diarization. This gives the
GSS + ASR upper bound in `exp/dipco_dev_S28_oracle`.

## Outputs

For `exp/dipco_dev_S28_<tag>/`:

| Path | Content |
| --- | --- |
| `diar/channels/U0?.CH?.rttm` | pyannote output for each channel, cropped to the UEM |
| `diar/S28.rttm` | DOVER-Lap combination of all channels (labels `SPEAKER_00`, ...), limited to `NUM_SPEAKERS` speakers |
| `gss/*.wav`, `gss/segments_<g>_of_<NUM_GROUPS>.seglst` | enhanced segments and their metadata, per GSS group |
| `asr/group_<g>_of_<ASR_NUM_GROUPS>.json` | `gss-asr` output per ASR group |
| `hyp/S28.json` | **hypothesis SegLST**: one entry per segment with `session_id`, `speaker`, `start_time`, `end_time`, `words`, `audio_path` (relative to the experiment directory) |
| `scores/chime_utils/` | chime-utils input (`submission/dev/dipco.json`, `dasr_root/`), console logs (`tcpwer.log`, `cpwer.log`) and outputs (`tcpwer/tcpWER_per_session.json`, `tcpwer/tcpWER_per_scenario.json`, normalized `hyp/` and `ref/`; the same for `cpwer/`) |
| `scores/der_collar*.json` | meeteval DER |
| `scores/summary.md` | tcpWER, cpWER, DER |

## Configuration

Environment variables. Set `CHIME8_ROOT` and the scheduler options for your cluster.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHIME8_ROOT` | required | CHiME-8 DASR data root |
| `DATASET` | `dipco` | dataset |
| `SPLIT` | `dev` | split |
| `SESSION` | `S28` | session |
| `DIARIZATION` | `pyannote` | `pyannote` or `oracle` |
| `DIAR_MODEL` | `pyannote/speaker-diarization-3.1` | pyannote pipeline (`pyannote/speaker-diarization` for 2.1) |
| `NUM_SPEAKERS` | `4` (DiPCo, CHiME-6), `2` (Mixer 6), empty (others) | known number of speakers: the DOVER-Lap output keeps the N speakers with the most speech (`--max-output-speakers`); pyannote still estimates the number per channel. Empty (`NUM_SPEAKERS=`) keeps every speaker |
| `ASR_MODEL` | `large-v3` | Whisper model |
| `WHISPER_CACHE` | `cache/whisper` | directory that stage 0 downloads the Whisper checkpoint to and every ASR job reads it from (`gss-asr --model-dir`); about 3 GB for `large-v3`, so put it on a fast file system that the ASR nodes see |
| `NUM_GROUPS` | `150` | GSS matrix size; each job loads the session audio and enhances a duration-balanced group of segments |
| `ASR_NUM_GROUPS` | `20` | ASR matrix size; the segments of all GSS groups are split again into duration-balanced groups. Every job first loads the Whisper checkpoint, which takes longer than decoding a few segments, so many small jobs waste GPU time |
| `SLURM_CONCURRENCY` | `25` | rotari's limit on concurrent Slurm jobs, including matrix jobs |
| `RETRY` | `1` | automatic retries of failed jobs |
| `GPU_OPTS` | `--gres=gpu:1 --cpus-per-task=4` | sbatch options for GPU jobs; set a partition as required by your cluster |
| `ASR_GPU_OPTS` | `GPU_OPTS` | sbatch options for the ASR jobs, e.g. partitions whose nodes see `WHISPER_CACHE` |
| `CPU_OPTS` | `--cpus-per-task=2` | sbatch options for CPU jobs; set a partition as required by your cluster |
| `EXCLUDE_NODES` | empty | comma-separated nodes to avoid, added to `GPU_OPTS` and `ASR_GPU_OPTS` as `--exclude` |
| `EXP_DIR` | `exp/<dataset>_<split>_<session>_<tag>` | output directory |
| `ROTARI`, `ROTARI_BASEDIR`, `ROTARI_PROJECT` | `rotari`, `.rotari`, `gss-<dataset>-<split>-<session>-<tag>` | rotari binary, state directory, project |

Resources per job:
- GSS: about 7 GB of host memory to hold the 35 channels (jobs request 16 GB). When a
  segment does not fit in GPU memory, it is retried with more frequency chunks automatically.
- Whisper large-v3: runs in fp16 on GPUs with compute capability ≥ 7.0 and in fp32 otherwise
  (`--fp16 auto`).

## Results

DiPCo dev S28 with the pyannote 2.1 pipeline (`DIAR_MODEL=pyannote/speaker-diarization`),
Whisper large-v3 (`--language en`, beam 5, fp16) and the default settings otherwise. DER is
scored within the UEM (3478 s of speech at collar 0, 2155 s at collar 0.25).

| Diarization | DER (collar 0) | DER (collar 0.25) | tcpWER (collar 5) | cpWER | Segments |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle (`DIARIZATION=oracle`) | 0.00% | 0.00% | 34.64% | 33.70% | 1105 |
| pyannote per channel → DOVER-Lap → 4 speakers with the most speech (default) | 55.28% | 48.20% | 86.66% | 75.21% | 2254 |
| pyannote per channel → DOVER-Lap, all speakers (`NUM_SPEAKERS=`, 5 found) | 55.39% | 48.30% | | | |
| pyannote with 4 speakers forced on each channel (`gss-diarize --num-speakers 4`) → DOVER-Lap | 62.21% | 56.26% | | | |

- **Diarization dominates the error.** The default DER at collar 0 is 49.22% missed speech,
  1.60% false alarm and 4.47% speaker confusion. Most of the gap between the default
  (tcpWER 86.66%) and the oracle (34.64%) is speech that pyannote misses on the far-field
  channels: tcpWER has 2634 deletions against 711 for the oracle.
- **Top-N after DOVER-Lap.** Keeping the 4 speakers with the most speech drops a fifth
  speaker with 8 s of speech and changes DER only slightly. Forcing 4 speakers on each channel
  merges two speakers on most channels, and DOVER-Lap cannot separate them again.
- **Precision.** Whisper runs in fp16 only on GPUs with compute capability ≥ 7.0
  (`--fp16 auto`), so the WER changes slightly with the GPU. In fp32, the default setting gave
  tcpWER 86.91% and cpWER 75.31%.
