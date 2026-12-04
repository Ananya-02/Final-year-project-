#!/bin/bash
# Colab setup for IS-MLPH v4. Run from a notebook cell: !bash /content/ismlph/colab_v4/setup.sh
# 1. updates the code, 2. installs the pinned packages, 3. copies each uploaded zip from Drive,
# checks its SHA-256 against SHA256SUMS.txt and unpacks it into the project (only once per session).
set -euo pipefail
DRIVE=/content/drive/MyDrive/ismlph
REPO=/content/ismlph
git -C "$REPO" pull --ff-only
pip install -q -r "$REPO/colab_v4/requirements_colab.txt"
for z in ismlph_smoke.zip ismlph_train.zip ismlph_newtest.zip; do
  if [ ! -f "$DRIVE/upload/$z" ]; then echo "not on Drive (skipped): $z"; continue; fi
  if [ -f "$REPO/.unzipped_$z" ]; then echo "already unpacked: $z"; continue; fi
  echo "copying $z from Drive ..."
  cp "$DRIVE/upload/$z" "/content/$z"
  (cd /content && grep "  $z\$" "$DRIVE/upload/SHA256SUMS.txt" | sha256sum -c -)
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
