#!/usr/bin/env bash
# Idempotent rig bootstrap for the contained langchain-rine test rig.
#
# Ensures the named-volume venv at $VENV exists and holds the bind-mounted local
# rine-sdk (editable) + langchain-rine[dev] (editable, pulling langchain-core / langgraph /
# langchain-openai / langchain-tests), then exec's whatever command compose/`run` passed.
# The venv lives on a named volume, so the (slow) first install is cached for every later
# run and never touches the host.
set -euo pipefail

# Private, non-exported sentinel path. Named `_RIG_INSTALLED` (not `MARKER`) so a test
# that passes `-e MARKER=…` into the rig is not clobbered: reassigning an already-exported
# env var here would leak the rig value into the exec'd child process env.
VENV="${VENV:-/opt/venv}"
_RIG_INSTALLED="$VENV/.rig-installed"
# Digest of the wheelhouse the venv's rine-mls was installed from. The bootstrap below runs once
# per volume, so without this a wheel staged later (build-mls-artifacts.sh) never reaches the venv.
_MLS_RECORD="$VENV/.rig-rine-mls.sha256"
# Every wheel in the set: a build replaces all six together, and the one uv installs is among them.
_wheelhouse_sha() { sha256sum /work/wheels/*.whl | sha256sum | cut -d' ' -f1; }

# Resolve uv to its absolute path BEFORE clearing the venv. `uv venv --clear` wipes
# $VENV/bin (which is first on PATH); bash's command-hash would otherwise cache a now
# -deleted $VENV/bin/uv and fail the next call ("No such file or directory") on a
# re-bootstrap (marker removed but volume still populated).
UV="$(command -v uv)"

if [ ! -f "$_RIG_INSTALLED" ]; then
  echo ">>> [rig] bootstrapping venv at $VENV (first run — installs the LangChain tree + deps; slow)" >&2
  "$UV" venv --clear "$VENV"
  # `rine` MUST be the bind-mounted local SDK installed EDITABLE, so the rig always runs the
  # CURRENT SDK source and an unreleased SDK change can actually fail these tests. The local
  # path satisfies langchain-rine's `rine>=…` floor, so nothing is fetched from PyPI.
  # Two ways to silently lose editability — neither may be reintroduced, because the venv
  # lives on a named volume and a non-editable install freezes an SDK snapshot for the life
  # of that volume (this is what green-lit the payee suite against a pre-quote-ref SDK):
  #   1. `--override rine @ file:///work/rine-sdk` — an override outranks `-e` and copies.
  #   2. `-e "/work/rine-sdk[payments]"` — uv drops editability when a path carries extras.
  #   3. installing both projects in ONE `uv pip install` — langchain-rine[dev] requires
  #      `rine>=…`, and that dependency edge outranks the sibling `-e`, so rine is copied.
  # Hence two steps: pin the SDK editable first, then langchain-rine[dev] finds `rine`
  # already satisfied and leaves it alone. eth-account (EIP-3009 signing for rine_pay)
  # comes from langchain-rine's `dev` extra, which lists it directly, not via
  # `rine[payments]` — so the SDK path never needs an extra.
  # rine-mls (rine's compiled MLS + ML-KEM core) comes from the prebuilt wheelhouse
  # mounted at /work/wheels, never from source: the SDK's `[tool.uv.sources]` points it
  # at a crate, and building that crate needs a Rust toolchain no rig image carries.
  # `--no-index` is what proves the wheel came from there and not from PyPI, where
  # rine-mls is not published yet — so the SDK install below ignores that one source
  # and takes this wheel as satisfying its `rine-mls` dependency.
  "$UV" pip install --python "$VENV/bin/python" \
    --no-index --find-links /work/wheels rine-mls
  _wheelhouse_sha > "$_MLS_RECORD"
  "$UV" pip install --python "$VENV/bin/python" --no-sources-package rine-mls \
    -e /work/rine-sdk
  "$UV" pip install --python "$VENV/bin/python" -e "/work/rine-langchain[dev]"
  touch "$_RIG_INSTALLED"
  echo ">>> [rig] bootstrap complete" >&2
fi

# A newer wheelhouse replaces rine-mls and nothing else. --reinstall-package because the
# version often does not change between builds, and --no-deps so the rest of the venv stays.
if [ "$(cat "$_MLS_RECORD" 2>/dev/null)" != "$(_wheelhouse_sha)" ]; then
  [ -w "$VENV" ] || { echo ">>> [rig] the wheelhouse changed but $VENV is not writable by uid $(id -u): run once as the volume's owner" >&2; exit 1; }
  echo ">>> [rig] the wheelhouse changed: reinstalling rine-mls from /work/wheels" >&2
  "$UV" pip install --python "$VENV/bin/python" --no-index --no-deps \
    --find-links /work/wheels --reinstall-package rine-mls rine-mls
  _wheelhouse_sha > "$_MLS_RECORD"
fi

exec "$@"
