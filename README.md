# 1D Heat Equation - CUDA Project

Parallel computing project - solving 1D heat equation with CUDA.

## Files

- `src/heat1d_serial.cpp` - serial CPU version
- `src/heat1d_cuda.cu` - parallel GPU version  
- `analysis.py` - generates plots
- `build.sh` - compiles everything
- `run.sh` - runs experiments

## How to run

```bash
./build.sh
./run.sh
python analysis.py
```

Or run individually:
```bash
./heat1d_serial 4096 10000
./heat1d_cuda 4096 10000
```

## Requirements

- CUDA toolkit
- g++
- Python with matplotlib, numpy
