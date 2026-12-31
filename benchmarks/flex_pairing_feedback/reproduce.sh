#!/bin/sh
# Run from this directory with the upstream wheel installed.
set -eu
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$#" -ne 1 ]; then
    echo 'Usage: sh reproduce.sh NEW_WORK_DIRECTORY' >&2
    exit 1
fi
mkdir "$1"
work=$(cd "$1" && pwd)
sc=$(cd ../../docs/tutorial/Hubbard/SC && pwd)
tail -n +2 cases.csv | while IFS=, read -r key rest; do
    python solve.py "$sc" "$work" "$key"
done
python static_runs.py "$sc" "$work"
python analyze.py "$work" "$work/data"
python figure.py "$work/data" "$work/cutoff.png"
python verify.py "$work/data"
