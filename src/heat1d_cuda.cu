#include <iostream>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <iomanip>
#include <cuda_runtime.h>

using namespace std;

#define BLOCK_SIZE 256

const double L = 1.0;
const double HEAT_SOURCE = 100.0;
const double R = 0.4;

// FTCS kernel with shared memory
__global__ void ftcs_kernel(const double* u_old, double* u_new, int N, double r) {
    __shared__ double tile[BLOCK_SIZE + 2];
    
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    if (gid >= N) return;
    
    // load data to shared mem
    tile[tid + 1] = u_old[gid];
    
    // Tile left edge
    if (tid == 0) {
        if (gid > 0)
            tile[0] = u_old[gid - 1];
        else
            tile[0] = 0.0;
    }
    
    // Tile right edge
    if (tid == blockDim.x - 1 || gid == N - 1) {
        if (gid < N - 1)
            tile[tid + 2] = u_old[gid + 1];
        else
            tile[tid + 2] = 0.0;
    }
    
    __syncthreads();
    
    // compute ftcs
    if (gid > 0 && gid < N - 1) {
        double left = tile[tid];
        double center = tile[tid + 1];
        double right = tile[tid + 2];
        u_new[gid] = center + r * (right - 2.0 * center + left);
    } else {
        // boundary condition
        u_new[gid] = 0.0;
    }
}

__global__ void init_kernel(double* u, int N, int center, double val) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= N) return;
    
    if (gid == center)
        u[gid] = val;
    else
        u[gid] = 0.0;
}

// save results to csv
void save_temp(const vector<double>& u, int N, const string& fname) {
    ofstream f(fname);
    f << fixed << setprecision(10);
    f << "index,position,temperature\n";
    
    double dx = L / (N - 1);
    for (int i = 0; i < N; i++) {
        f << i << "," << (i * dx) << "," << u[i] << "\n";
    }
    f.close();
    cout << "saved " << fname << endl;
}

void save_time(int N, int T, float kernel_ms, float total_ms, const string& fname) {
    ifstream check(fname);
    bool header = !check.good();
    check.close();
    
    ofstream f(fname, ios::app);
    if (header) {
        f << "implementation,N,T,time_ms\n";
    }
    f << "cuda," << N << "," << T << "," << fixed << setprecision(4) << kernel_ms << "\n";
    f << "cuda_with_transfer," << N << "," << T << "," << total_ms << "\n";
    f.close();
}

void print_gpu_info() {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    cout << "GPU: " << prop.name << endl;
}

int main(int argc, char* argv[]) {
    int N = (argc >= 2) ? atoi(argv[1]) : 1024;
    int T = (argc >= 3) ? atoi(argv[2]) : 10000;
    
    cout << "=== 1D Heat Equation (CUDA) ===" << endl;
    print_gpu_info();
    cout << "N=" << N << " T=" << T << endl;
    
    // alloc gpu memory
    double *d_u0, *d_u1;
    size_t sz = N * sizeof(double);
    cudaMalloc(&d_u0, sz);
    cudaMalloc(&d_u1, sz);
    
    // timing events
    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventCreate(&t2);
    cudaEventCreate(&t3);
    
    int nblocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // cout << "blocks: " << nblocks << endl;
    
    cudaEventRecord(t0);
    
    // init on gpu
    init_kernel<<<nblocks, BLOCK_SIZE>>>(d_u0, N, N/2, HEAT_SOURCE);
    init_kernel<<<nblocks, BLOCK_SIZE>>>(d_u1, N, N/2, HEAT_SOURCE);
    cudaDeviceSynchronize();
    
    double* d_old = d_u0;
    double* d_new = d_u1;
    
    cudaEventRecord(t1);
    
    // main loop
    for (int t = 0; t < T; t++) {
        ftcs_kernel<<<nblocks, BLOCK_SIZE>>>(d_old, d_new, N, R);
        swap(d_old, d_new);
    }
    
    cudaEventRecord(t2);
    cudaEventSynchronize(t2);
    
    // copy back
    vector<double> result(N);
    cudaMemcpy(result.data(), d_old, sz, cudaMemcpyDeviceToHost);
    
    cudaEventRecord(t3);
    cudaEventSynchronize(t3);
    
    float kernel_time, total_time;
    cudaEventElapsedTime(&kernel_time, t1, t2);
    cudaEventElapsedTime(&total_time, t0, t3);
    
    cout << "Kernel: " << kernel_time << " ms" << endl;
    cout << "Total: " << total_time << " ms" << endl;
    
    save_temp(result, N, "data/final_temperature_cuda.csv");
    save_time(N, T, kernel_time, total_time, "data/timings.csv");
    
    // cleanup
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaEventDestroy(t2);
    cudaEventDestroy(t3);
    cudaFree(d_u0);
    cudaFree(d_u1);
    
    cout << "Done." << endl;
    return 0;
}
