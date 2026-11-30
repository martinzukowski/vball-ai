#!/usr/bin/env sh
# Regenerate the pinned worker requirements for the Modal image (run after uv.lock changes).
set -e
cd "$(dirname "$0")/../.."
uv export --package vball-worker --no-hashes --no-emit-workspace --no-dev --frozen \
  | grep -vE '^torch(vision)?==' > infra/modal/requirements-worker.txt   # CUDA builds are installed separately
