#!/usr/bin/env bash
set -euo pipefail
bundle=$(cd -- "$(dirname -- "$0")" && pwd)
mode="${1:?usage: prepare.sh feature|integration NEW_RLINF_DIR}"
repo="${2:?usage: prepare.sh feature|integration NEW_RLINF_DIR}"
case "$mode" in
  feature) patches=("$bundle/recipe.patch") ;;
  integration) patches=("$bundle/rlinf-wte.patch" "$bundle/rlinf-omni-worker.patch" "$bundle/recipe.patch") ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
(cd "$bundle" && sha256sum -c patches.sha256)
base=c554a1a7e8616b5070a3133a5823ea1713d607d9
mkdir -- "$repo"
git -C "$repo" init -q
git -C "$repo" remote add origin https://github.com/RLinf/RLinf.git
git -C "$repo" fetch --no-tags --depth 1 origin "$base"
git -C "$repo" switch --detach "$base"
git -C "$repo" apply "${patches[@]}"
git -C "$repo" diff --check
