#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cstddef>
#include <vector>
#include <array>
#include <concepts>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <type_traits>
#include <cstdlib>
#include <cstdio>
#include <utility>

// Assign A with entries of B as specified in M.
// A and M are of size n.
template<std::floating_point T>
__global__ void _mask_right(T* A, const T* B, const int* M, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        A[i] = B[M[i]];
    }
}

// Write each entry B[i] to the location M[i] in A.
// B and M are of size n.
template<std::floating_point T>
__global__ void _mask_left(T* A, const T* B, const int* M, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        A[M[i]] = B[i];
    }
}

// Compute C = AB
// A is m x k, B is k x n, C is m x n
template<std::floating_point T>
__global__ void _matmul(T* C, const T* A, const T* B, int m, int k, std::size_t n) {

    std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if ((row < static_cast<std::size_t>(m)) && (col < n)) {
        T s = 0;
        for (int kk = 0; kk < k; kk++) {
            s += A[row*k + kk] * B[kk*n + col];
        }
        C[row*n + col] = s;
    }
}

namespace {
void check_launch(const char* kernel) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Launch of ") + kernel + " failed: " +
                                 cudaGetErrorString(err));
    }
}
}

namespace dolfinx::CUDA {

/// Same-map interpolation kernel.
///
/// @param[out] u1 Pointer to device-side coefficient array that will be updated
/// by the interpolation.
/// @param[in] u0 Pointer to device-side coefficient array to be interpolated FROM
/// @param[in] n1 No. of DOF per element of Function to interpolate INTO
/// @param[in] n0 No. of DOF per element of Function to interpolate FROM
/// @param[in] C No. of cells in the mesh
/// @param[in] bs Element block size
/// @param[in] i_m Pointer to device-side interpolation matrix with dim n1 x n0
/// @param[in] M1 Pointer to device-side DOF map for u1
/// @param[in] M0 Pointer to device-side DOF map for u0
/// @param[in] X0 Device-side scratch array of size n0 x C x bs
/// @param[in] X1 Device-side scratch array of size n1 x C x bs
template<std::floating_point T>
void d_interpolate_same_map(T* u1,
                            T* u0,
                            int n1,
                            int n0, std::size_t C,
                            int bs,
                            T* i_m, int* M1, int* M0,
                            T* X0, T* X1) {

    const std::size_t ncols = C * bs;
    const std::size_t size0 = ncols * n0;
    const std::size_t size1 = ncols * n1;

    const int numThreads = 128;
    _mask_right<<<size0 / numThreads + 1, numThreads>>>(X0, u0, M0, size0);
    check_launch("_mask_right");

    const int matSize = 16;
    dim3 dimGrid(ncols / matSize + 1, n1 / matSize + 1, 1);
    dim3 dimBlock(matSize, matSize, 1);
    _matmul<<<dimGrid, dimBlock>>>(X1, i_m, X0, n1, n0, ncols);
    check_launch("_matmul");

    _mask_left<<<size1 / numThreads + 1, numThreads>>>(u1, X1, M1, size1);
    check_launch("_mask_left");
}

    template void d_interpolate_same_map<double>(double*, double*, int, int, std::size_t, int, double*, int*, int*, double*, double*);
    template void d_interpolate_same_map<float>(float*, float*, int, int, std::size_t, int, float*, int*, int*, float*, float*);
}

// Fused same-map interpolation kernels.
//
// A "column" is one (cell, block component) pair; there are ncols = num_cells x bs of them.
// The DOF maps are stored row-major as M[j * ncols + col] (local DOF j, column col), so
// consecutive columns are contiguous. W1 is the write map of the target: equal to M1, except
// that every target DOF appears in it once only (the other entries are -1). Writing through W1
// makes each DOF be written by exactly one column, so results are deterministic.

// One thread per column. The column's source values are kept in shared memory, laid out
// as xs[j * blockDim.x + threadIdx.x] (conflict-free). A is n1 x n0, row-major; at each
// step all threads of a warp read the same entry of A (a broadcast).
template<std::floating_point T>
__global__ void _interpolate_thread(T* __restrict__ u1, const T* __restrict__ u0,
                                    const T* __restrict__ A, const int* __restrict__ W1,
                                    const int* __restrict__ M0, int n1, int n0,
                                    std::size_t ncols) {
    extern __shared__ unsigned char _smem_thread[];
    T* xs = reinterpret_cast<T*>(_smem_thread);
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= ncols)
        return;

    for (int j = 0; j < n0; j++)
        xs[j * blockDim.x + threadIdx.x] = u0[M0[j * ncols + col]];

    for (int i = 0; i < n1; i++) {
        const int dof = W1[i * ncols + col];
        if (dof < 0)
            continue;
        T s = 0;
        for (int j = 0; j < n0; j++)
            s += A[i * n0 + j] * xs[j * blockDim.x + threadIdx.x];
        u1[dof] = s;
    }
}

// Load C consecutive entries of shared memory into registers, with 16-byte vector loads where
// possible. p must be 16-byte aligned.
template<std::floating_point T, int C>
__device__ inline void load_shared(T (&x)[C], const T* p) {
    if constexpr (std::is_same_v<T, double> && C % 2 == 0) {
#pragma unroll
        for (int c = 0; c < C / 2; c++) {
            const double2 v = reinterpret_cast<const double2*>(p)[c];
            x[2 * c] = v.x;
            x[2 * c + 1] = v.y;
        }
    } else if constexpr (std::is_same_v<T, float> && C % 4 == 0) {
#pragma unroll
        for (int c = 0; c < C / 4; c++) {
            const float4 v = reinterpret_cast<const float4*>(p)[c];
            x[4 * c] = v.x;
            x[4 * c + 1] = v.y;
            x[4 * c + 2] = v.z;
            x[4 * c + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int c = 0; c < C; c++)
            x[c] = p[c];
    }
}

// One block per tile of K consecutive columns.
//
// 1. The tile's source values are gathered into shared memory, xs[j * K + c].
// 2. Each thread computes an R x C register tile of the result: rows i = ib + rg + r * RG
//    (r < R) for columns cg * C + c (c < C), where RG = blockDim.x / (K / C), rg = threadIdx.x % RG
//    and cg = threadIdx.x / RG. RG is a multiple of 32, so all threads of a warp share cg and
//    their xs loads are broadcasts; each loaded xs value is used R times and each loaded entry of
//    At = A^T (n0 x n1, so that threads read consecutive entries) C times. Rows are processed in
//    passes of RG * R.
// 3. The results ys[i * (K + 1) + c] (padded to avoid bank conflicts) are scattered by all threads.
// Each entry of A is read once per tile instead of once per column.
template<std::floating_point T, int K, int R, int C>
__global__ void _interpolate_block(T* __restrict__ u1, const T* __restrict__ u0,
                                   const T* __restrict__ At, const int* __restrict__ W1,
                                   const int* __restrict__ M0, int n1, int n0,
                                   std::size_t ncols) {
    static_assert(K % C == 0);
    constexpr int YS = K + 1;
    extern __shared__ __align__(16) unsigned char _smem_block[];
    T* xs = reinterpret_cast<T*>(_smem_block);
    T* ys = xs + n0 * K;
    const std::size_t col0 = static_cast<std::size_t>(blockIdx.x) * K;
    const int kc = static_cast<int>(min(static_cast<std::size_t>(K), ncols - col0));

    for (int e = threadIdx.x; e < n0 * K; e += blockDim.x) {
        const int j = e / K;
        const int c = e % K;
        xs[e] = c < kc ? u0[M0[j * ncols + col0 + c]] : T(0);
    }
    __syncthreads();

    const int RG = blockDim.x / (K / C);
    const int rg = threadIdx.x % RG;
    const int cg = threadIdx.x / RG;
    for (int ib = 0; ib < n1; ib += RG * R) {
        int row[R];
        bool valid[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            row[r] = ib + rg + r * RG;
            valid[r] = row[r] < n1;
        }

        T acc[R][C];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int c = 0; c < C; c++)
                acc[r][c] = 0;

        for (int j = 0; j < n0; j++) {
            T x[C];
            load_shared<T, C>(x, xs + j * K + cg * C);
            T a[R];
#pragma unroll
            for (int r = 0; r < R; r++)
                a[r] = valid[r] ? At[j * n1 + row[r]] : T(0);
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int c = 0; c < C; c++)
                    acc[r][c] += a[r] * x[c];
        }

#pragma unroll
        for (int r = 0; r < R; r++)
            if (valid[r])
#pragma unroll
                for (int c = 0; c < C; c++)
                    ys[row[r] * YS + cg * C + c] = acc[r][c];
    }
    __syncthreads();

    for (int e = threadIdx.x; e < n1 * K; e += blockDim.x) {
        const int i = e / K;
        const int c = e % K;
        if (c < kc) {
            const int dof = W1[i * ncols + col0 + c];
            if (dof >= 0)
                u1[dof] = ys[i * YS + c];
        }
    }
}

namespace {
// Shared memory available to a block without opting in to more
constexpr std::size_t smem_limit = 48 * 1024;

// Largest shared memory per block the current device allows after opting in
std::size_t smem_optin_limit() {
    int device = 0, bytes = 0;
    if (cudaGetDevice(&device) != cudaSuccess
        || cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device)
               != cudaSuccess)
        return smem_limit;
    return std::max(static_cast<std::size_t>(bytes), smem_limit);
}

template<std::floating_point T>
std::size_t block_smem(int n1, int n0, int K) {
    return (static_cast<std::size_t>(n0) * K + static_cast<std::size_t>(n1) * (K + 1)) * sizeof(T);
}

template<std::floating_point T, int K, int R, int C>
void launch_block(T* u1, const T* u0, const T* At, const int* W1, const int* M0, int n1, int n0,
                  std::size_t ncols) {
    constexpr int groups = K / C;
    // Threads per column group: enough for all rows in one pass, a multiple of 32, at most 256
    // threads in the block
    const int rows = ((n1 + R - 1) / R + 31) / 32 * 32;
    const int RG = std::clamp(rows, 32, 256 / groups / 32 * 32);
    const int threads = RG * groups;
    const std::size_t blocks = (ncols + K - 1) / K;
    const std::size_t smem = block_smem<T>(n1, n0, K);
    auto kernel = _interpolate_block<T, K, R, C>;
    if (smem > smem_limit) {
        cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem));
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("Cannot set shared memory size of _interpolate_block: ")
                                     + cudaGetErrorString(err));
    }
    kernel<<<blocks, threads, smem>>>(u1, u0, At, W1, M0, n1, n0, ncols);
    check_launch("_interpolate_block");
}

// Register tile (R rows x C columns per thread) for the block kernel. The default (2, 4) was the
// fastest or close to it on an RTX 4060 (float32, hex Q5->Q4, tet P5->P4, hex Q3->Q3).
// TEMPORARY tuning hook, to be removed before upstreaming: CUDOLFINX_BLOCK_CFG="R,C" selects
// another tile, with R in {1, 2, 4} and C in {4, 8, 16} (C <= K).
std::pair<int, int> block_register_tile() {
    if (const char* cfg = std::getenv("CUDOLFINX_BLOCK_CFG")) {
        int R = 0, C = 0;
        if (std::sscanf(cfg, "%d,%d", &R, &C) == 2 && (R == 1 || R == 2 || R == 4)
            && (C == 4 || C == 8 || C == 16))
            return {R, C};
        throw std::runtime_error("CUDOLFINX_BLOCK_CFG must be \"R,C\" with R in {1, 2, 4} and C in "
                                 "{4, 8, 16}, got \"" + std::string(cfg) + "\"");
    }
    return {2, 4};
}

template<std::floating_point T, int K, int C>
void launch_block_rows(int R, T* u1, const T* u0, const T* At, const int* W1, const int* M0,
                       int n1, int n0, std::size_t ncols) {
    switch (R) {
    case 1: launch_block<T, K, 1, C>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    case 2: launch_block<T, K, 2, C>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    default: launch_block<T, K, 4, C>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    }
}

template<std::floating_point T, int K>
void launch_block(T* u1, const T* u0, const T* At, const int* W1, const int* M0, int n1, int n0,
                  std::size_t ncols) {
    auto [R, C] = block_register_tile();
    if constexpr (K >= 16)
        if (C == 16)
            return launch_block_rows<T, K, 16>(R, u1, u0, At, W1, M0, n1, n0, ncols);
    if constexpr (K >= 8)
        if (C >= 8)
            return launch_block_rows<T, K, 8>(R, u1, u0, At, W1, M0, n1, n0, ncols);
    launch_block_rows<T, K, 4>(R, u1, u0, At, W1, M0, n1, n0, ncols);
}
}


namespace dolfinx::CUDA {

/// Largest block size (128, 64 or 32) for which the thread kernel fits in shared memory,
/// or 0 if none does.
template<std::floating_point T>
int interpolate_thread_block_size(int n0) {
    for (int threads : {128, 64, 32})
        if (static_cast<std::size_t>(n0) * threads * sizeof(T) <= smem_limit)
            return threads;
    return 0;
}

/// Tile size K (16, 8 or 4 columns) for the block kernel: the largest that fits in the default
/// 48 KB of shared memory, otherwise the largest that fits in what the device allows after
/// opting in, or 0 if none does.
template<std::floating_point T>
int interpolate_block_tile(int n1, int n0) {
    for (std::size_t limit : {smem_limit, smem_optin_limit()})
        for (int K : {16, 8, 4})
            if (block_smem<T>(n1, n0, K) <= limit)
                return K;
    return 0;
}

template<std::floating_point T>
void d_interpolate_fused(T* u1, const T* u0, int n1, int n0, std::size_t ncols,
                         const T* A, const T* At, const int* W1, const int* M0,
                         bool block) {
    if (!block) {
        const int threads = interpolate_thread_block_size<T>(n0);
        if (threads == 0)
            throw std::runtime_error("Element too large for the thread interpolation kernel.");
        const std::size_t blocks = (ncols + threads - 1) / threads;
        const std::size_t smem = static_cast<std::size_t>(n0) * threads * sizeof(T);
        _interpolate_thread<T><<<blocks, threads, smem>>>(u1, u0, A, W1, M0, n1, n0, ncols);
        check_launch("_interpolate_thread");
        return;
    }

    switch (interpolate_block_tile<T>(n1, n0)) {
    case 16: launch_block<T, 16>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    case 8: launch_block<T, 8>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    case 4: launch_block<T, 4>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    default:
        throw std::runtime_error("Element too large for the block interpolation kernel.");
    }
}

    template int interpolate_thread_block_size<double>(int);
    template int interpolate_thread_block_size<float>(int);
    template int interpolate_block_tile<double>(int, int);
    template int interpolate_block_tile<float>(int, int);
    template void d_interpolate_fused<double>(double*, const double*, int, int, std::size_t, const double*, const double*, const int*, const int*, bool);
    template void d_interpolate_fused<float>(float*, const float*, int, int, std::size_t, const float*, const float*, const int*, const int*, bool);
}

// Same-map interpolation through cuBLAS.
//
// The scratch arrays are cell-major: X0[col * n0 + j] holds local DOF j of column col, so X0 is
// the column-major n0 x ncols matrix of source values and one GEMM gives X1 = A X0. The gather
// and scatter use cell-major DOF maps (M0c[col * n0 + j], W1c[col * n1 + i]), so neighbouring
// threads read neighbouring local DOFs of one cell, which DOLFINx numbers mostly contiguously.

// Write each entry B[i] to the location M[i] in A, skipping entries with M[i] < 0.
// B and M are of size n.
template<std::floating_point T>
__global__ void _mask_left_owned(T* A, const T* B, const int* M, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int dof = M[i];
        if (dof >= 0)
            A[dof] = B[i];
    }
}

namespace {
void check_cublas(cublasStatus_t status, const char* call) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(call) + " failed: " + cublasGetStatusString(status));
    }
}

// cuBLAS handle on the current device, created on first use. It is never destroyed: at exit,
// a static destructor could run after the CUDA context is gone.
cublasHandle_t cublas_handle() {
    static cublasHandle_t handle = [] {
        cublasHandle_t h;
        check_cublas(cublasCreate(&h), "cublasCreate");
        return h;
    }();
    return handle;
}

// C = A B for column-major A (m x k), B (k x n) and C (m x n)
cublasStatus_t gemm(int m, int n, int k, const double* A, const double* B, double* C) {
    const double one = 1, zero = 0;
    return cublasDgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k,
                       &zero, C, m);
}

cublasStatus_t gemm(int m, int n, int k, const float* A, const float* B, float* C) {
    const float one = 1, zero = 0;
    return cublasSgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k,
                       &zero, C, m);
}
}

namespace dolfinx::CUDA {

template<std::floating_point T>
void d_interpolate_gemm(T* u1, const T* u0, int n1, int n0, std::size_t ncols, const T* At,
                        const int* W1c, const int* M0c, T* X0, T* X1) {
    if (ncols > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("Too many cells for the gemm interpolation kernel.");

    const int numThreads = 256;
    const std::size_t size0 = ncols * n0;
    const std::size_t size1 = ncols * n1;

    _mask_right<<<(size0 + numThreads - 1) / numThreads, numThreads>>>(X0, u0, M0c, size0);
    check_launch("_mask_right");

    // At (n0 x n1, row-major) is A (n1 x n0) in column-major order
    check_cublas(gemm(n1, static_cast<int>(ncols), n0, At, X0, X1), "cuBLAS gemm");

    _mask_left_owned<<<(size1 + numThreads - 1) / numThreads, numThreads>>>(u1, X1, W1c, size1);
    check_launch("_mask_left_owned");
}

    template void d_interpolate_gemm<double>(double*, const double*, int, int, std::size_t, const double*, const int*, const int*, double*, double*);
    template void d_interpolate_gemm<float>(float*, const float*, int, int, std::size_t, const float*, const int*, const int*, float*, float*);
}
