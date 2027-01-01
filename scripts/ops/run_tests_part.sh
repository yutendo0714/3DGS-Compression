#!/usr/bin/env bash
# run_tests_part.sh <name> <pytest -k expression>: one part of the tests on the CPU, with its output in logs/tests_<name>.log (ends with "rc="). Start it detached, since the first import takes minutes:
#   ( setsid bash scripts/ops/run_tests_part.sh <name> "<expression>" > /dev/null 2>&1 & )
# Never two runs under one name at a time, and no change of a source file while one runs
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ulimit -d 16000000     # a test that asks for more memory fails, instead of taking the lanes'
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src PYTHONWARNINGS=ignore .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gsclab.py -k "$2" > logs/tests_$1.log 2>&1
rc=$?
echo "rc=${rc}" >> logs/tests_$1.log
