#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print | grep .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1 && git ls-files | grep -E '(^|/)([.]status|[.]prompt[.]txt|[.]runner[.]sh|[.]run[.]log|[.]events[.]jsonl|[.]last[.]md|.*[.](DONE|log|dta))$|(^|/)(target|__pycache__)/|^[.]github/workflows/.*[.]ya?ml$'; then
  echo "Unexpected tracked automation files" >&2
  exit 1
fi
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=${PYTHON:-/tmp/sota-venv/bin/python}
if ! command -v "$python_bin" >/dev/null; then python_bin=python3; fi
cpu=-mcpu=native
case "$(uname -m)" in x86_64|i?86) cpu=-march=native ;; esac
flags=(-std=c11 -O3 "$cpu" -ffp-contract=off -Wall -Wextra -Werror)
export BENCH_CFLAGS="${flags[*]}"
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang "${flags[@]}" benchmarks/reference.c -o target/release/reference
"$python_bin" benchmarks/check.py "$@"
"$python_bin" benchmarks/tables.py "$@"
