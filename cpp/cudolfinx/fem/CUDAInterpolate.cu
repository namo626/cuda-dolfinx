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

// One block per tile of K consecutive columns. The tile's source values are gathered into
// shared memory xs[j * K + c], thread i computes row i of the result for all K columns, using
// At = A^T (n0 x n1, so that threads read consecutive entries), and the results ys[i * K + c]
// are scattered by all threads. Each entry of A is read once per tile instead of once per column.
template<std::floating_point T, int K>
__global__ void _interpolate_block(T* __restrict__ u1, const T* __restrict__ u0,
                                   const T* __restrict__ At, const int* __restrict__ W1,
                                   const int* __restrict__ M0, int n1, int n0,
                                   std::size_t ncols) {
    extern __shared__ unsigned char _smem_block[];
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

    for (int i = threadIdx.x; i < n1; i += blockDim.x) {
        T acc[K];
#pragma unroll
        for (int c = 0; c < K; c++)
            acc[c] = 0;
        for (int j = 0; j < n0; j++) {
            const T a = At[j * n1 + i];
#pragma unroll
            for (int c = 0; c < K; c++)
                acc[c] += a * xs[j * K + c];
        }
#pragma unroll
        for (int c = 0; c < K; c++)
            ys[i * K + c] = acc[c];
    }
    __syncthreads();

    for (int e = threadIdx.x; e < n1 * K; e += blockDim.x) {
        const int i = e / K;
        const int c = e % K;
        if (c < kc) {
            const int dof = W1[i * ncols + col0 + c];
            if (dof >= 0)
                u1[dof] = ys[e];
        }
    }
}

namespace {
// Shared memory available to a block without opting in to more
constexpr std::size_t smem_limit = 48 * 1024;

template<std::floating_point T, int K>
void launch_block(T* u1, const T* u0, const T* At, const int* W1, const int* M0, int n1, int n0,
                  std::size_t ncols) {
    const int threads = std::clamp((n1 + 31) / 32 * 32, 64, 256);
    const std::size_t blocks = (ncols + K - 1) / K;
    const std::size_t smem = static_cast<std::size_t>(n0 + n1) * K * sizeof(T);
    _interpolate_block<T, K><<<blocks, threads, smem>>>(u1, u0, At, W1, M0, n1, n0, ncols);
    check_launch("_interpolate_block");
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

/// Largest tile size K (16, 8, 4, 2 or 1) for which the block kernel fits in shared memory,
/// or 0 if none does.
template<std::floating_point T>
int interpolate_block_tile(int n1, int n0) {
    for (int K : {16, 8, 4, 2, 1})
        if (static_cast<std::size_t>(n0 + n1) * K * sizeof(T) <= smem_limit)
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
    case 2: launch_block<T, 2>(u1, u0, At, W1, M0, n1, n0, ncols); break;
    case 1: launch_block<T, 1>(u1, u0, At, W1, M0, n1, n0, ncols); break;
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
