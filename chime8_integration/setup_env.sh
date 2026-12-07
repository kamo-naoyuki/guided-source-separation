#!/usr/bin/env bash
# Create the recipe environment (.venv) for run.sh.
#
# torch cu126 is used for compatibility with the CUDA devices used by this recipe.
# speechbrain 1.1 rejects the use_auth_token argument pyannote.audio 3.3 passes to it (only the
# legacy pyannote/speaker-diarization 2.1 pipeline uses a speechbrain embedding).
# chime-utils provides the official CHiME-8 scoring (chime-utils score tcpwer/cpwer) and the
# chime8 text normalizer. It is installed without its heavy dependency set (azure-cli, pinned
# lhotse, ...), plus the two modules its imports need.
set -euo pipefail
cd "$(dirname "$0")"

uv=${UV:-uv}
python_version=${PYTHON_VERSION:-3.10}
torch_index=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
install=("${uv}" pip install --system-certs --python .venv/bin/python)

if [ ! -x .venv/bin/python ]; then
    "${uv}" venv --python "${python_version}" .venv
fi

"${install[@]}" --extra-index-url "${torch_index}" --index-strategy unsafe-best-match \
    "torch==2.7.0" "torchaudio==2.7.0"
"${install[@]}" -e "..[diarization,asr]"
"${install[@]}" \
    "pyannote.audio==3.3.2" \
    "speechbrain==1.0.3" \
    "dover-lap==1.3.1" \
    "meeteval==0.4.3" \
    "openai-whisper==20250625" \
    "huggingface_hub<1.0" \
    "numpy<2" \
    simplejson
"${install[@]}" --no-deps \
    "chime-utils @ git+https://github.com/chimechallenge/chime-utils@152882404f572d40769ef02bf91c5a9a9cfc9c78"
"${install[@]}" jiwer lhotse

.venv/bin/python -c "import torch, pyannote.audio, dover_lap, meeteval, whisper, gss_frontend"
.venv/bin/chime-utils score tcpwer --help >/dev/null
echo "Environment ready: $(pwd)/.venv"
