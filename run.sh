#!/bin/bash
# run experiments for different problem sizes

set -e

echo "Running experiments..."

mkdir -p data
rm -f data/timings.csv

# problem sizes to test
SIZES="1024 4096 16384 65536 262144 1048576 4194304 16777216 67108864 268435456"
T=1000

for N in $SIZES; do
    echo ""
    echo "--- N=$N ---"
    
    echo "[serial]"
    ./heat1d_serial $N $T
    
    echo "[cuda]"
    ./heat1d_cuda $N $T
done

echo ""
echo "=== visualization run ==="
# smaller N with more timesteps for nice diffusion plot
./heat1d_serial 256 50000
./heat1d_cuda 256 50000

echo ""
echo "experiments done"
echo "run 'python analysis.py' for plots"
