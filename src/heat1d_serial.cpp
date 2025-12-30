#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iomanip>

using namespace std;

// constants
const double ALPHA = 0.1; // thermal diffusivity 
const double L = 1.0; // Length of rod
const double HEAT_SOURCE = 100.0;
const double R = 0.4; // stability param, needs to be <= 0.5

void init(vector<double>& u, int N) {
    for (int i = 0; i < N; i++) {
        u[i] = 0.0;
    }
    u[N/2] = HEAT_SOURCE;  // heat source in middle
}

// one timestep of FTCS 
void ftcs_step(const vector<double>& u_old, vector<double>& u_new, int N, double r) {
    // boundary stays 0
    u_new[0] = 0.0;
    u_new[N-1] = 0.0;
    
    // interior points
    for (int i = 1; i < N-1; i++) {
        u_new[i] = u_old[i] + r * (u_old[i+1] - 2.0*u_old[i] + u_old[i-1]);
    }
}

double run_simulation(int N, int T, vector<double>& result) {
    double dx = L / (N - 1);
    double dt = R * dx * dx / ALPHA;
    
    // cout << "dx=" << dx << " dt=" << dt << endl;  // debug
    
    vector<double> u0(N), u1(N);
    init(u0, N);
    init(u1, N);
    
    vector<double>* old_ptr = &u0;
    vector<double>* new_ptr = &u1;
    
    auto t1 = chrono::high_resolution_clock::now();
    
    for (int t = 0; t < T; t++) {
        ftcs_step(*old_ptr, *new_ptr, N, R);
        swap(old_ptr, new_ptr);
    }
    
    auto t2 = chrono::high_resolution_clock::now();
    double ms = chrono::duration<double, milli>(t2 - t1).count();
    
    result = *old_ptr;
    return ms;
}

void save_temp(const vector<double>& u, int N, const string& fname) {
    ofstream f(fname);
    if (!f) {
        cerr << "cant open " << fname << endl;
        return;
    }
    
    f << fixed << setprecision(10);
    f << "index,position,temperature\n";
    
    double dx = L / (N-1);
    for (int i = 0; i < N; i++) {
        f << i << "," << i*dx << "," << u[i] << "\n";
    }
    f.close();
}

void save_time(int N, int T, double ms, const string& fname) {
    // check if file exists for header
    ifstream check(fname);
    bool need_header = !check.good();
    check.close();
    
    ofstream f(fname, ios::app);
    if (need_header) {
        f << "implementation,N,T,time_ms\n";
    }
    f << "serial," << N << "," << T << "," << fixed << setprecision(4) << ms << "\n";
    f.close();
}

int main(int argc, char* argv[]) {
    int N = 1024;
    int T = 10000;
    
    if (argc >= 2) N = atoi(argv[1]);
    if (argc >= 3) T = atoi(argv[2]);
    
    cout << "=== 1D Heat Equation (Serial) ===" << endl;
    cout << "N=" << N << " T=" << T << endl;
    
    vector<double> result;
    double time_ms = run_simulation(N, T, result);
    
    cout << "Time: " << time_ms << " ms" << endl;
    
    save_temp(result, N, "data/final_temperature_serial.csv");
    save_time(N, T, time_ms, "data/timings.csv");
    
    cout << "Done." << endl;
    
    return 0;
}
