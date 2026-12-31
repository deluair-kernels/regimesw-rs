#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print | grep -q .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1 && git ls-files | grep -E '(^|/)([.]status|[.]prompt[.]txt|[.]runner[.]sh|[.]run[.]log|[.]events[.]jsonl|[.]last[.]md|.*[.]DONE)$|^[.]github/workflows/.*[.]ya?ml$'; then
  echo "Unexpected tracked automation files" >&2
  exit 1
fi
export CARGO_TARGET_DIR="$PWD/target"
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -o target/release/reference
python3 benchmarks/check.py
