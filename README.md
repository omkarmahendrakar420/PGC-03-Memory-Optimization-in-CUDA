# Experiment 6: Memory Optimization in CUDA

> **Coalesced vs Uncoalesced Memory Access, Shared Memory Tiling, and Naive Matrix Multiplication Execution-Time Comparison**

---

## 1. Aim
To study how global-memory access patterns in CUDA kernels affect overall execution performance on the GPU by:
1. Comparing an **uncoalesced (naive)** matrix transpose kernel against a **coalesced (shared-memory staged)** matrix transpose kernel.
2. Evaluating a **naive matrix multiplication** kernel to illustrate the performance penalty of un-tiled, memory-bound global accesses with zero data reuse.
3. Measuring precise GPU kernel execution times using **CUDA events**, deriving effective memory bandwidth ($\text{GB/s}$) and compute throughput ($\text{GFLOPS}$), and verifying numerical correctness against a CPU reference.

---

## 2. Experimental Environment & Hardware Specifications

| Parameter | Specification |
| :--- | :--- |
| **GPU Model** | NVIDIA Tesla T4 |
| **Architecture / Compute Capability** | Turing (sm_75 / Compute Capability 7.5) |
| **GPU Memory** | 15,360 MiB (16 GB GDDR6) |
| **Driver Version** | 580.82.07 |
| **CUDA Toolkit / Compiler** | CUDA 13.0 (nvcc release 13.0, V13.0.88) |
| **Host Runtime** | Google Colab GPU Environment (Linux x86_64) |
| **Test Matrix Dimensions** | Matrix Transpose: $N = 4096 \times 4096$ (`float`)<br>Matrix Multiplication: $N = 1024 \times 1024$ (`float`) |

---

## 3. Theoretical Background & Mathematical Formulations

### 3.1 Global Memory Coalescing
GPU threads execute in SIMT groups of 32 parallel threads known as **warps**.
* **Coalesced Access:** When consecutive threads within a warp access contiguous addresses in global memory (e.g., thread $i$ accesses $\text{base} + i$), hardware memory controllers merge the 32 requests into as few as 1 to 2 wide, 32-byte or 128-byte cache line transactions. This operates near theoretical peak global memory bandwidth.
* **Uncoalesced (Strided) Access:** When threads access addresses separated by large strides (e.g., column-wise writes where thread $i$ writes to index $\text{base} + i \times N$), each access falls into a different memory cache line. The hardware issues up to 32 separate transactions per warp, wasting most transferred bytes and causing effective memory bandwidth to drop drastically.

| Metric | Coalesced Access | Uncoalesced Access |
| :--- | :--- | :--- |
| **Memory Access Pattern** | Thread $i \rightarrow \text{base} + i$ | Thread $i \rightarrow \text{base} + i \times N$ (stride $N$) |
| **Transactions per Warp** | $1 - 4$ | Up to $32$ |
| **Bandwidth Efficiency** | Close to theoretical peak | Small fraction of theoretical peak |

### 3.2 Shared Memory Tiling & Bank Conflict Elimination
Shared memory is on-chip memory divided into 32 independent banks. In matrix transpose:
* A block loads a $32 \times 32$ tile from global memory into shared memory using **coalesced row-wise reads**.
* Block threads synchronize with `__syncthreads()`.
* Threads write the data out transposed to global memory with **coalesced row-wise writes** by swapping block coordinates.
* **Bank Conflicts:** Without padding, reading a column from a $32 \times 32$ tile causes all 32 threads in a warp to hit the exact same bank (a 32-way bank conflict), serializing requests. Declaring `__shared__ float tile[TILE][TILE + 1]` adds a 1-element pad per row, shifting each row's bank alignment by 1 and completely eliminating bank conflicts.

### 3.3 Naive Matrix Multiplication Limitations
For $C = A \times B$ where $N \times N$ matrices are used:
$$C[i][j] = \sum_{k=0}^{N-1} A[i][k] \cdot B[k][j]$$
Each thread computes one element of $C$ using $N$ loop iterations. Every iteration performs **2 global memory reads** and **1 multiply-add (2 FLOPs)**. Because elements of $A$ and $B$ are repeatedly fetched across neighboring threads without shared memory caching, the arithmetic intensity is only:
$$\frac{2 \text{ FLOPs}}{2 \times 4 \text{ bytes}} = 0.25 \text{ FLOP/byte}$$
This makes the kernel heavily memory-bandwidth bound.

### 3.4 Evaluation Metrics
1. **Effective Transpose Bandwidth ($\text{GB/s}$):**
   $$\text{Bandwidth} = \frac{2 \times N \times N \times 4 \text{ bytes}}{\text{Execution Time (seconds)} \times 10^9}$$
2. **Compute Throughput ($\text{GFLOPS}$):**
   $$\text{Throughput} = \frac{2 \times N^3 \text{ operations}}{\text{Execution Time (seconds)} \times 10^9}$$
3. **Speedup Factor:**
   $$\text{Speedup} = \frac{\text{Time}_{\text{uncoalesced}}}{\text{Time}_{\text{coalesced}}}$$

---

## 4. Complete CUDA Source Code (`exp6.cu`)

```cuda
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define TILE 32 // transpose block = 32 x 32 threads
#define BLK 16  // matmul block = 16 x 16 threads

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                cudaGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// ---------- Kernel 1: UNCOALESCED transpose (one element per thread) ----------
__global__ void transposeNaive(const float *in, float *out, int N)
{
    int x = blockIdx.x * TILE + threadIdx.x; // column index
    int y = blockIdx.y * TILE + threadIdx.y; // row index
    if (x < N && y < N)
        out[x * N + y] = in[y * N + x];      // read: row-wise (good)
                                             // write: column-wise, stride N (bad)
}

// ---------- Kernel 2: COALESCED transpose (shared-memory tile) ----------
__global__ void transposeCoalesced(const float *in, float *out, int N)
{
    __shared__ float tile[TILE][TILE + 1];   // +1 padding avoids bank conflicts

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < N && y < N)
        tile[threadIdx.y][threadIdx.x] = in[y * N + x]; // coalesced read

    __syncthreads();                         // wait until the tile is loaded

    x = blockIdx.y * TILE + threadIdx.x;     // swap block coordinates
    y = blockIdx.x * TILE + threadIdx.y;

    if (x < N && y < N)
        out[y * N + x] = tile[threadIdx.x][threadIdx.y]; // coalesced write
}

// ---------- Kernel 3: NAIVE matrix multiplication C = A x B ----------
__global__ void matMulNaive(const float *A, const float *B, float *C, int N)
{
    int row = blockIdx.y * BLK + threadIdx.y;
    int col = blockIdx.x * BLK + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) // 2 global reads + 1 multiply-add
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// ---------- Host helpers: timing with CUDA events, and result checking ----------
typedef void (*TKernel)(const float *, float *, int);

float timeTranspose(TKernel k, dim3 g, dim3 b, const float *in, float *out,
                    int N, int reps)
{
    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));

    CHECK(cudaMemset(out, 0, (size_t)N * N * sizeof(float)));
    k<<<g, b>>>(in, out, N); // warm-up launch (not timed)
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(s));
    for (int r = 0; r < reps; r++) k<<<g, b>>>(in, out, N);
    CHECK(cudaEventRecord(e));
    CHECK(cudaEventSynchronize(e));

    float ms; CHECK(cudaEventElapsedTime(&ms, s, e));
    CHECK(cudaEventDestroy(s)); CHECK(cudaEventDestroy(e));
    return ms / reps; // average time per launch
}

bool checkTranspose(const float *in, const float *out, int N)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if (out[j * N + i] != in[i * N + j]) return false;
    return true;
}

bool checkMatMul(const float *A, const float *B, const float *C, int N)
{
    for (int t = 0; t < 20; t++) { // spot-check 20 random elements
        int i = rand() % N, j = rand() % N;
        double ref = 0.0;
        for (int k = 0; k < N; k++) ref += (double)A[i * N + k] * B[k * N + j];
        if (fabs(ref - C[i * N + j]) > 1e-3 * fabs(ref) + 1e-3) return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    int NT = 4096; // transpose size (NT x NT)
    int NM = 1024; // matmul size (NM x NM)
    if (argc > 1) NT = atoi(argv[1]);
    if (argc > 2) NM = atoi(argv[2]);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);

    // ================= PART A : TRANSPOSE =================
    size_t bytesT = (size_t)NT * NT * sizeof(float);
    float *h_in  = (float *)malloc(bytesT);
    float *h_out = (float *)malloc(bytesT);
    for (size_t i = 0; i < (size_t)NT * NT; i++) h_in[i] = (float)(i % 1000);

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytesT));
    CHECK(cudaMalloc(&d_out, bytesT));
    CHECK(cudaMemcpy(d_in, h_in, bytesT, cudaMemcpyHostToDevice));

    dim3 blockT(TILE, TILE);
    dim3 gridT((NT + TILE - 1) / TILE, (NT + TILE - 1) / TILE);

    float tN = timeTranspose(transposeNaive, gridT, blockT, d_in, d_out, NT, 20);
    CHECK(cudaMemcpy(h_out, d_out, bytesT, cudaMemcpyDeviceToHost));
    bool okN = checkTranspose(h_in, h_out, NT);

    float tC = timeTranspose(transposeCoalesced, gridT, blockT, d_in, d_out, NT, 20);
    CHECK(cudaMemcpy(h_out, d_out, bytesT, cudaMemcpyDeviceToHost));
    bool okC = checkTranspose(h_in, h_out, NT);

    double gbN = 2.0 * bytesT / (tN * 1e6); // read + write, GB/s
    double gbC = 2.0 * bytesT / (tC * 1e6);

    printf("\n=== PART A: Matrix transpose (N = %d) ===\n", NT);
    printf("Uncoalesced : %8.3f ms | %7.1f GB/s | %s\n", tN, gbN, okN ? "PASS" : "FAIL");
    printf("Coalesced   : %8.3f ms | %7.1f GB/s | %s\n", tC, gbC, okC ? "PASS" : "FAIL");
    printf("Speedup (uncoalesced / coalesced) = %.2fx\n", tN / tC);

    // ================= PART B : NAIVE MATMUL =================
    size_t bytesM = (size_t)NM * NM * sizeof(float);
    float *hA = (float *)malloc(bytesM);
    float *hB = (float *)malloc(bytesM);
    float *hC = (float *)malloc(bytesM);
    for (size_t i = 0; i < (size_t)NM * NM; i++) {
        hA[i] = rand() / (float)RAND_MAX;
        hB[i] = rand() / (float)RAND_MAX;
    }

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytesM));
    CHECK(cudaMalloc(&dB, bytesM));
    CHECK(cudaMalloc(&dC, bytesM));
    CHECK(cudaMemcpy(dA, hA, bytesM, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, hB, bytesM, cudaMemcpyHostToDevice));

    dim3 block(BLK, BLK);
    dim3 grid((NM + BLK - 1) / BLK, (NM + BLK - 1) / BLK);

    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));
    matMulNaive<<<grid, block>>>(dA, dB, dC, NM); // warm-up
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());

    int reps = 5;
    CHECK(cudaEventRecord(s));
    for (int r = 0; r < reps; r++) matMulNaive<<<grid, block>>>(dA, dB, dC, NM);
    CHECK(cudaEventRecord(e));
    CHECK(cudaEventSynchronize(e));

    float ms; CHECK(cudaEventElapsedTime(&ms, s, e));
    float tM = ms / reps;

    CHECK(cudaMemcpy(hC, dC, bytesM, cudaMemcpyDeviceToHost));
    bool okM = checkMatMul(hA, hB, hC, NM);
    double gflops = 2.0 * NM * NM * (double)NM / (tM * 1e6);

    printf("\n=== PART B: Naive matrix multiplication (N = %d) ===\n", NM);
    printf("Naive matmul: %8.3f ms | %7.1f GFLOPS | %s\n", tM, gflops, okM ? "PASS" : "FAIL");

    // ================= SUMMARY =================
    printf("\n=== SUMMARY ===\n");
    printf("Transpose uncoalesced : %.3f ms\n", tN);
    printf("Transpose coalesced   : %.3f ms\n", tC);
    printf("Naive matmul          : %.3f ms\n", tM);

    cudaFree(d_in); cudaFree(d_out); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(h_in); free(h_out); free(hA); free(hB); free(hC);
    return 0;
}
```

---

## 5. Compilation & Execution Commands

### Linux / Google Colab:
```bash
# Compile with optimization level 2 and sm_75 architecture for NVIDIA T4
nvcc -O2 -arch=sm_75 -o exp6 exp6.cu

# Run with default dimensions (Transpose N=4096, MatMul N=1024)
./exp6

# Optional: Run with custom dimensions (e.g. Transpose N=2048, MatMul N=512)
./exp6 2048 512
```

### Windows (Visual Studio Developer Command Prompt):
```powershell
nvcc -O2 -o exp6.exe exp6.cu
exp6.exe
```

---

## 6. Lab Execution Screenshots

The following screenshots document the environment setup, compilation, and execution on the Tesla T4 GPU in Google Colab:

| Setup & GPU Verification | CUDA Compiler Verification |
| :---: | :---: |
| ![nvidia-smi](screenshots/Screenshot%202026-11-20%20100329.png) | ![nvcc version](screenshots/Screenshot%202026-11-20%20100350.png) |
| **GPU Detection:** NVIDIA Tesla T4, Driver 580.82.07, CUDA 13.0 | **Compiler:** nvcc release 13.0, V13.0.88 |

| Colab T4 Runtime Selection | Compilation Command |
| :---: | :---: |
| ![Colab Runtime](screenshots/Screenshot%202026-11-20%20100549.png) | ![Compilation](screenshots/Screenshot%202026-11-20%20101143.png) |
| **Hardware Accelerator:** T4 GPU Enabled | **Build:** `!nvcc -O2 -o exp6 exp6.cu` |

| Single Run Execution Output | 3-Run Performance Table |
| :---: | :---: |
| ![Single Run Output](screenshots/Screenshot%202026-11-20%20101226.png) | ![3-Run Table](screenshots/Screenshot%202026-11-20%20101728.png) |
| **Execution Output:** Coalesced Transpose: **0.825 ms** vs Uncoalesced: **2.427 ms** (**2.94x**) | **Complete Experimental Results:** Measured across 3 runs with averages |

---

## 7. Observation & Comparison Table

The experiment was executed three consecutive times to account for warm-up variations and clock stability. All runs were verified against CPU references.

### Experimental Measurements

| Kernel Operation | Matrix Size ($N$) | Run 1 | Run 2 | Run 3 | Average | Metric Unit | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncoalesced Transpose Time** | $4096$ | $2.427$ | $2.010$ | $2.882$ | **$2.440$** | $\text{ms}$ | **PASS** |
| **Uncoalesced Transpose Bandwidth** | $4096$ | $55.3$ | $66.8$ | $46.6$ | **$56.23$** | $\text{GB/s}$ | **PASS** |
| **Coalesced Transpose Time** | $4096$ | $0.825$ | $0.722$ | $0.825$ | **$0.791$** | $\text{ms}$ | **PASS** |
| **Coalesced Transpose Bandwidth** | $4096$ | $162.7$ | $185.9$ | $162.7$ | **$170.43$** | $\text{GB/s}$ | **PASS** |
| **Transpose Speedup ($\times$)** | $4096$ | **$2.94\times$** | **$2.78\times$** | **$3.49\times$** | **$3.07\times$** | Factor | **PASS** |
| **Naive Matrix Multiplication Time** | $1024$ | $9.204$ | $7.990$ | $9.210$ | **$8.801$** | $\text{ms}$ | **PASS** |
| **Naive MatMul Throughput** | $1024$ | $233.3$ | $268.8$ | $233.2$ | **$245.10$** | $\text{GFLOPS}$ | **PASS** |

### Summary Comparison

| Implementation | Memory Access Pattern | Avg Execution Time | Avg Effective Bandwidth | Speedup Factor |
| :--- | :--- | :---: | :---: | :---: |
| **Naive Transpose** | Uncoalesced global writes (stride $N$) | $2.440\text{ ms}$ | $56.23\text{ GB/s}$ | $1.00\times$ (Baseline) |
| **Coalesced Transpose** | Coalesced shared-memory tile staging | **$0.791\text{ ms}$** | **$170.43\text{ GB/s}$** | **$3.07\times$** |

---

## 8. Graphical Performance Analysis

![CUDA Memory Optimization Performance Graphs](assets/performance_graphs.png)

### Key Insights from Graphs:
1. **Execution Time (Top-Left):** Coalesced transpose consistently achieves sub-millisecond execution times ($\approx 0.79\text{ ms}$), compared to $2.44\text{ ms}$ for the naive version, demonstrating a $>67\%$ reduction in latency.
2. **Effective Bandwidth (Top-Right):** Coalesced transpose improves memory throughput by over **$300\%$**, jumping from $56.23\text{ GB/s}$ to $170.43\text{ GB/s}$ and reaching substantial saturation of the Tesla T4 GDDR6 bus bandwidth.
3. **Speedup Factor (Bottom-Left):** Demonstrates an average speedup of **$3.07\times$** (peaking at $3.49\times$ in Run 3) purely through shared-memory staging and coalescing without changing the compute operations.
4. **Naive Matrix Multiplication (Bottom-Right):** Delivers only $\approx 245.1\text{ GFLOPS}$, which is only a minor fraction of the T4's theoretical FP32 peak ($\approx 8.1\text{ TFLOPS}$), confirming the severe performance bottleneck caused by the absence of shared-memory reuse.

---

## 9. Performance Analysis & Discussion

### 9.1 Why Coalesced Transpose Wins
* In `transposeNaive`, threads read input rows sequentially: thread $i$ reads index $(y \times N + x)$, which is contiguous across thread index $x$. However, when writing the transposed element, thread $i$ writes to index $(x \times N + y)$. Consecutive threads have identical $y$ but consecutive $x$, causing consecutive threads to write to addresses $N$ elements apart ($4096 \times 4\text{ bytes} = 16,384\text{ bytes}$). This triggers up to 32 separate global memory store transactions per warp.
* In `transposeCoalesced`, threads read sequentially from global memory into on-chip shared memory `tile[threadIdx.y][threadIdx.x]`. Following a thread barrier `__syncthreads()`, threads read transposed coordinates from fast shared memory and write back to global memory using contiguous row indices `out[y * N + x]`. Consequently, both reads and writes to DRAM are fully coalesced.

### 9.2 Shared Memory Bank Conflict Elimination via Padding
* Shared memory on the Tesla T4 comprises 32 distinct 4-byte memory banks. When threads in a warp access the same bank simultaneously with different addresses, access is serialized.
* In a $32 \times 32$ 2D shared array (`float tile[32][32]`), elements of column $c$ in consecutive rows fall into:
  $$\text{Bank ID} = (row \times 32 + c) \pmod{32} = c$$
  When threads in a warp read column $c$ across rows $0 \dots 31$, all 32 threads address bank $c$, causing an extreme 32-way bank conflict.
* By allocating `tile[TILE][TILE + 1]` ($32 \times 33$), each row offsets the bank index by 1:
  $$\text{Bank ID} = (row \times 33 + c) \pmod{32} = (row + c) \pmod{32}$$
  Threads across rows now access unique banks ($0, 1, 2, \dots, 31$), allowing all 32 requests to execute concurrently in a single clock cycle.

### 9.3 Naive Matrix Multiplication Bottleneck
* Computing an $N \times N$ matrix product involves $2N^3$ floating-point operations ($1024^3 \times 2 \approx 2.15\text{ GFLOPs}$).
* In the naive implementation, every thread performs $N$ iterations, issuing 2 global reads per iteration. In total, the kernel issues $2N^3$ loads from global memory.
* Because every thread re-fetches matrix entries from DRAM rather than sharing them with neighboring threads in the same block, DRAM bandwidth saturates rapidly while the streaming multiprocessors (SMs) spend most cycles idling on memory stalls.

---

## 10. Conclusion

1. **Global Memory Coalescing is Paramount:** Memory access alignment and striding directly dictate GPU kernel performance. Aligning memory accesses into coalesced warp transactions boosted matrix transpose effective bandwidth from **$56.23\text{ GB/s}$** to **$170.43\text{ GB/s}$**, producing an average speedup of **$3.07\times$**.
2. **On-Chip Shared Memory as an Alignment Buffer:** Shared memory serves as an effective intermediate staging buffer to convert irregular or strided global writes into contiguous accesses. Adding $+1$ padding (`tile[32][33]`) effectively prevents shared memory bank conflicts.
3. **Data Reuse Dictates Compute Scaling:** The naive matrix multiplication test demonstrated that despite high arithmetic capability, kernels lacking shared memory tiling remain severely memory-bound, operating at only $245.1\text{ GFLOPS}$. Staging reusable tiles in shared memory is essential to approaching peak GPU computational throughput.
