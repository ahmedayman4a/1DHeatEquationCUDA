#!/usr/bin/env python3
import os
import csv
import matplotlib.pyplot as plt
import numpy as np

# files
TIMINGS_FILE = "data/timings.csv"
TEMP_SERIAL = "data/final_temperature_serial.csv"
TEMP_CUDA = "data/final_temperature_cuda.csv"
OUTPUT_DIR = "data"

def load_timings():
    if not os.path.exists(TIMINGS_FILE):
        print(f"no {TIMINGS_FILE} found, run experiments first")
        return None
    
    data = {}
    with open(TIMINGS_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            impl = row['implementation']
            N = int(row['N'])
            t = float(row['time_ms'])
            if impl not in data:
                data[impl] = {}
            data[impl][N] = t
    return data


def load_temp(fname):
    if not os.path.exists(fname):
        return None, None
    
    pos = []
    temp = []
    with open(fname, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pos.append(float(row['position']))
            temp.append(float(row['temperature']))
    return np.array(pos), np.array(temp)


def plot_times(data):
    plt.figure(figsize=(10, 6))
    
    if 'serial' in data:
        sizes = sorted(data['serial'].keys())
        times = [data['serial'][n] for n in sizes]
        plt.plot(sizes, times, 'o-', label='Serial', linewidth=2)
    
    if 'cuda' in data:
        sizes = sorted(data['cuda'].keys())
        times = [data['cuda'][n] for n in sizes]
        plt.plot(sizes, times, 's-', label='CUDA (kernel)', linewidth=2)
    
    if 'cuda_with_transfer' in data:
        sizes = sorted(data['cuda_with_transfer'].keys())
        times = [data['cuda_with_transfer'][n] for n in sizes]
        plt.plot(sizes, times, '^--', label='CUDA (w/ transfer)', linewidth=2)
    
    plt.xscale('log', base=2)
    plt.yscale('log')
    plt.xlabel('Problem Size N')
    plt.ylabel('Time (ms)')
    plt.title('Execution Time vs Problem Size')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/execution_time.png', dpi=150)
    print(f"saved execution_time.png")
    plt.show()


def plot_speedup(data):
    if 'serial' not in data or 'cuda' not in data:
        print("need both serial and cuda for speedup")
        return
    
    plt.figure(figsize=(10, 6))
    
    # find common sizes
    common = sorted(set(data['serial'].keys()) & set(data['cuda'].keys()))
    
    speedup = []
    for n in common:
        s = data['serial'][n] / data['cuda'][n]
        speedup.append(s)
    
    plt.plot(common, speedup, 'o-', color='red', linewidth=2, label='Speedup')
    plt.axhline(y=1, color='gray', linestyle=':', label='Break-even')
    
    plt.xscale('log', base=2)
    plt.xlabel('Problem Size N')
    plt.ylabel('Speedup (Serial/CUDA)')
    plt.title('GPU Speedup vs Problem Size')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/speedup.png', dpi=150)
    print(f"saved speedup.png")
    plt.show()


def plot_temperature():
    pos_s, temp_s = load_temp(TEMP_SERIAL)
    pos_c, temp_c = load_temp(TEMP_CUDA)
    
    if pos_s is None and pos_c is None:
        print("no temperature data")
        return
    
    plt.figure(figsize=(10, 5))
    
    if pos_s is not None:
        plt.fill_between(pos_s, 0, temp_s, alpha=0.3)
        plt.plot(pos_s, temp_s, label='Serial')
    
    if pos_c is not None:
        plt.plot(pos_c, temp_c, '--', label='CUDA')
    
    plt.xlabel('Position')
    plt.ylabel('Temperature')
    plt.title('Final Temperature Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/temperature_profile.png', dpi=150)
    print(f"saved temperature_profile.png")
    plt.show()


def print_table(data):
    if not data:
        return
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"{'N':>10} | {'Serial':>10} | {'CUDA':>10} | {'Speedup':>10}")
    print("-"*60)
    
    all_n = set()
    for d in data.values():
        all_n.update(d.keys())
    
    for n in sorted(all_n):
        ser = data.get('serial', {}).get(n, float('nan'))
        cuda = data.get('cuda', {}).get(n, float('nan'))
        if ser > 0 and cuda > 0:
            sp = ser / cuda
            print(f"{n:>10} | {ser:>10.2f} | {cuda:>10.2f} | {sp:>10.2f}x")
    print("="*60)


def main():
    print("Heat Equation Analysis")
    print("-" * 40)
    
    data = load_timings()
    
    if data:
        print_table(data)
        plot_times(data)
        plot_speedup(data)
    
    plot_temperature()
    
    print("\ndone")


if __name__ == "__main__":
    main()
