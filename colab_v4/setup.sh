#!/bin/bash
# Colab setup for IS-MLPH v4. The notebook updates the code first (git pull), then runs:
#   !bash /content/ismlph/colab_v4/setup.sh
# 1. installs the pinned packages, 2. copies each uploaded zip from Drive, checks its SHA-256 against
# SHA256SUMS.txt and unpacks it into the project (only once per Colab session).
# SHA256SUMS.txt may have Windows line endings (it is written on the PC), so carriage returns are removed.
set -euo pipefail
DRIVE=/content/drive/MyDrive/ismlph
REPO=/content/ismlph
pip install -q -r "$REPO/colab_v4/requirements_colab.txt"
SUMS=/content/SHA256SUMS.lf.txt
tr -d '\r' < "$DRIVE/upload/SHA256SUMS.txt" > "$SUMS"
for z in ismlph_smoke.zip ismlph_train.zip ismlph_newtest.zip; do
  if [ ! -f "$DRIVE/upload/$z" ]; then echo "not on Drive (skipped): $z"; continue; fi
  if [ -f "$REPO/.unzipped_$z" ]; then echo "already unpacked: $z"; continue; fi
  if ! grep -q "  $z\$" "$SUMS"; then echo "STOP: $z is not listed in SHA256SUMS.txt"; exit 1; fi
  echo "copying $z from Drive ..."
  cp "$DRIVE/upload/$z" "/content/$z"
  (cd /content && grep "  $z\$" "$SUMS" | sha256sum -c -) || { echo "STOP: $z is damaged, upload it again"; rm -f "/content/$z"; exit 1; }
  unzip -q -o "/content/$z" -d "$REPO"
  rm "/content/$z"
  touch "$REPO/.unzipped_$z"
done
python - <<'PY'
import torch, transformers, diffusers, PIL, numpy
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - choose an L4 runtime")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| diffusers", diffusers.__version__,
      "| Pillow", PIL.__version__, "| numpy", numpy.__version__)
PY
df -h /content | tail -1
echo "SETUP DONE"
