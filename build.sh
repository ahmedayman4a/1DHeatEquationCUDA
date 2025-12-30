#!/bin/bash
# build script

set -e
echo "Building..."

mkdir -p data
rm -f heat1d_serial heat1d_cuda

echo "compiling serial..."
g++ -O3 -std=c++11 -o heat1d_serial src/heat1d_serial.cpp

echo "compiling cuda..."
nvcc -O3 -std=c++11 -arch=sm_75 -o heat1d_cuda src/heat1d_cuda.cu

echo "Finished building"
