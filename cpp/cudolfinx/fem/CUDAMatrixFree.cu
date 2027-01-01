// Copyright (C) 2026 Chayanon Wichitrnithed
//
// This file is part of cuDOLFINX
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "CUDAMatrixFree.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {

// Set to true once the kernel is written. Until then, applying the operator throws.
constexpr bool mass_implemented = true;
constexpr bool laplace_implemented = true;

// Atomic *address += value. atomicAdd for doubles needs sm_60, but all-major includes sm_50 before
// CUDA 13, so use compare-and-swap there.
__device__ __forceinline__ void atomic_add(double* address, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long expected = *bits;
    unsigned long long found;
    while ((found = atomicCAS(bits, expected,
                              static_cast<unsigned long long>(__double_as_longlong(
                                  __longlong_as_double(expected) + value)))) != expected)
        expected = found;
#else
    atomicAdd(address, value);
#endif
}

// 1D matrix (Q x N, row-major), passed to the kernels by value and so held in constant memory, with
// a pointer to a copy in global memory.
//
// The kernels are limited by the L1 load pipe, which constant memory does not use. But it is only
// fast if all threads of a warp read the same entry. That holds in direction 0, where the matrix
// index is i; in the others global memory is faster (4 to 19% in total on GH200, 2027-01).
template <std::floating_point T, int N, int Q>
struct Table {
    T values[Q * N];
    const T* global;

    template <int Dir>
    __device__ __forceinline__ T get(int index) const {
        if constexpr (Dir == 0)
            return values[index];
        else
            return global[index];
    }
};

// Without __grid_constant__ the compiler may copy a Table argument to local memory, which is slow.
// It needs sm_70, but all-major includes older architectures before CUDA 13.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define CUDOLFINX_GRID_CONSTANT
#else
#define CUDOLFINX_GRID_CONSTANT __grid_constant__
#endif

// Contract one direction of a tensor with a 1D matrix (Q x N, row-major), where N = P + 1.
//
// With s the index in direction Dir (0, 1, 2 for i, j, k), the other two being fixed:
//   Transpose = false (DOFs to points):  out[.., r, ..] = sum_{s < N} mat[r * N + s] in[.., s, ..]
//   Transpose = true  (points to DOFs):  out[.., r, ..] = sum_{s < Q} mat[s * N + r] in[.., s, ..]
//
// in and out are shared-memory buffers of Q^3 entries, always indexed [i * Q * Q + j * Q + k]:
// tensors with extents smaller than Q leave the rest of the buffer unused.
//
// Called by all Q^3 threads of a block, thread (i, j, k) computing out(i, j, k). Threads outside
// the extents of out must not write. If the passes run in the order Dir = 2, 1, 0 and then
// 0, 1, 2 for the transposes, the extents of out are
//   Transpose = false:  N in directions < Dir,   Q in directions >= Dir
//   Transpose = true:   N in directions <= Dir,  Q in directions > Dir
//
// This is the function to replace with a tensor-core (DMMA) version later, so keep it free of
// anything specific to one operator. It does not synchronize: the caller does.
template <std::floating_point T, int N, int Q, int Dir, bool Transpose>
__device__ __forceinline__ void contract(const Table<T, N, Q>& mat, const T* in, T* out, int i,
                                         int j, int k) {
    static_assert(0 <= Dir && Dir < 3);
    int ind = i*Q*Q + j*Q + k;
    const int r = Dir == 0 ? i : (Dir == 1 ? j : k);

    T dot = 0.;
    int I, J, K; // extents
    if constexpr (!Transpose) {
      if constexpr (Dir == 2) {
        I = N;
        J = N;
        K = Q;
      } else if constexpr (Dir == 1) {
        I = N;
        J = Q;
        K = Q;
      } else {
        I = Q;
        J = Q;
        K = Q;
      }
      // extent check
      if (i < I && j < J && k < K) {
        for (int s = 0; s < N; s++) {
          int ind_x;
          if constexpr (Dir == 2) {
            ind_x = i * Q * Q + j * Q + s;
          } else if constexpr (Dir == 1) {
            ind_x = i * Q * Q + s * Q + k;
          } else {
            ind_x = s * Q * Q + j * Q + k;
          }
          dot += mat.template get<Dir>(r*N + s) * in[ind_x];
        }
        out[ind] = dot;
      }
    } else { // if transpose
      if constexpr (Dir == 0) {
        I = N;
        J = Q;
        K = Q;
      } else if constexpr (Dir == 1) {
        I = N;
        J = N;
        K = Q;
      } else {
        I = N;
        J = N;
        K = N;
      }
      // extent check
      if (i < I && j < J && k < K) {
        for (int s = 0; s < Q; s++) {
            int ind_x;
          if constexpr (Dir == 2) {
            ind_x = i * Q * Q + j * Q + s;
          } else if constexpr (Dir == 1) {
            ind_x = i * Q * Q + s * Q + k;
          } else {
            ind_x = s * Q * Q + j * Q + k;
          }
          dot += mat.template get<Dir>(s*N + r) * in[ind_x];
        }
        out[ind] = dot;
      }
    }
}

// Q = N means GLL points, which coincide with the nodes (see dispatch): phi is then the identity
// and the kernels skip its contractions.

// Mass operator on one cell per block, with one thread per quadrature point.
// D has one value per point: w |det J|.
template <std::floating_point T, int P, int Q>
__global__ void _mass_operator(T* y, const T* x,
                               const CUDOLFINX_GRID_CONSTANT Table<T, P + 1, Q> phi, const T* D,
                               const int* dofmap, const signed char* bc) {
    constexpr int N = P + 1;
    static_assert(Q >= N);

    const int cell = blockIdx.x;
    const int i = threadIdx.z;
    const int j = threadIdx.y;
    const int k = threadIdx.x;
    const int ind_N = i*N*N + j*N + k;
    const int ind_Q = i*Q*Q + j*Q + k;

    __shared__ T u[Q * Q * Q];
    __shared__ T v[Q * Q * Q];

    //  load: u(i, j, k) = x[dof] for i, j, k < N, or 0 where bc[dof] is set.
    //            bc is nullptr if there are no constrained DOFs.
    const bool is_node = i < N && j < N && k < N;
    const int dof = is_node ? dofmap[cell*N*N*N + ind_N] : -1;

    if (is_node) {
      if (!bc) {
        u[ind_Q] = x[dof];
      } else {
        if (bc[dof]) {
          u[ind_Q] = 0;
        } else {
          u[ind_Q] = x[dof];
        }
      }
    }
    __syncthreads();

    if constexpr (Q == N) {
      // GLL points: phi is the identity, so the operator is diagonal
      v[ind_Q] = D[cell*Q*Q*Q + ind_Q]*u[ind_Q];
    } else {
      contract<T, N, Q, 2, false>(phi, u, v, i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, false>(phi, v, u, i, j, k);
      __syncthreads();
      contract<T, N, Q, 0, false>(phi, u, v, i, j, k);
      __syncthreads();
      // scale by D at the quadrature points
      u[ind_Q] = D[cell*Q*Q*Q + ind_Q]*v[ind_Q];
      __syncthreads();
      contract<T, N, Q, 0, true>(phi, u, v, i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, true>(phi, v, u, i, j, k);
      __syncthreads();
      contract<T, N, Q, 2, true>(phi, u, v, i, j, k);
    }

    if (is_node) {
        if (!bc) {
           atomic_add(&y[dof], v[ind_Q]); 
        } else {
            if (!bc[dof]) {
                atomic_add(&y[dof], v[ind_Q]);
            }
        }
    }
    
}

// Laplace operator on one cell per block, with one thread per quadrature point.
// D has six values per point, the upper triangle of G = w |det J| J^-1 J^-T, stored as
// D[(6 * cell + comp) * Q^3 + point] with comp = 00, 01, 02, 11, 12, 22.
template <std::floating_point T, int P, int Q>
__global__ void _laplace_operator(T* y, const T* x,
                                  const CUDOLFINX_GRID_CONSTANT Table<T, P + 1, Q> phi,
                                  const CUDOLFINX_GRID_CONSTANT Table<T, P + 1, Q> dphi,
                                  const T* D, const int* dofmap, const signed char* bc) {
    constexpr int N = P + 1;
    static_assert(Q >= N);

    const int cell = blockIdx.x;
    const int i = threadIdx.z;
    const int j = threadIdx.y;
    const int k = threadIdx.x;
    const int ind_N = i*N*N + j*N + k;
    const int ind_Q = i*Q*Q + j*Q + k;
    
    __shared__ T u[Q * Q * Q];
    __shared__ T v[Q * Q * Q];
    __shared__ T w[Q * Q * Q];
    __shared__ T g[3][Q*Q*Q];

    //  load, as in _mass_operator
    //  load: u(i, j, k) = x[dof] for i, j, k < N, or 0 where bc[dof] is set.
    //            bc is nullptr if there are no constrained DOFs.
    const bool is_node = i < N && j < N && k < N;
    const int dof = is_node ? dofmap[cell*N*N*N + ind_N] : -1;

    if (is_node) {
      if (!bc) {
        u[ind_Q] = x[dof];
      } else {
        if (bc[dof]) {
          u[ind_Q] = 0;
        } else {
          u[ind_Q] = x[dof];
        }
      }
    }
    __syncthreads();

    //  gradient at the points: dphi in one direction and phi in the two others.
    if constexpr (Q == N) {
      // GLL points: phi is the identity, so only the dphi passes remain
      contract<T, N, Q, 0, false>(dphi, u, &g[0][0], i, j, k);
      contract<T, N, Q, 1, false>(dphi, u, &g[1][0], i, j, k);
      contract<T, N, Q, 2, false>(dphi, u, &g[2][0], i, j, k);
      __syncthreads();
    } else {
      // 1st component
      contract<T, N, Q, 2, false>(phi, u, v, i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, false>(phi, v, w, i, j, k);
      __syncthreads();
      contract<T, N, Q, 0, false>(dphi, w, &g[0][0], i, j, k);
      __syncthreads();

      // 2nd component 
      contract<T, N, Q, 1, false>(dphi, v, w, i, j, k);
      __syncthreads();
      contract<T, N, Q, 0, false>(phi, w, &g[1][0], i, j, k);
      __syncthreads();

      // 3rd component
      contract<T, N, Q, 2, false>(dphi, u, v, i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, false>(phi, v, w, i, j, k);
      __syncthreads();
      contract<T, N, Q, 0, false>(phi, w, &g[2][0], i, j, k);
      __syncthreads();
    }

    // multiply by G at the points
    int comps[3];
    T g1 = 0;
    T g2 = 0;
    T g3 = 0;
    // 3 gradient components at this q point: U1,U2,U3
    comps[0] = 0; comps[1] = 1; comps[2] = 2;
    for (int l = 0; l < 3; l++) 
        g1 += D[cell*6*Q*Q*Q + comps[l]*Q*Q*Q + ind_Q]*g[l][ind_Q];
    comps[0] = 1; comps[1] = 3; comps[2] = 4;
    for (int l = 0; l < 3; l++) 
        g2 += D[cell*6*Q*Q*Q + comps[l]*Q*Q*Q + ind_Q]*g[l][ind_Q];
    comps[0] = 2; comps[1] = 4; comps[2] = 5;
    for (int l = 0; l < 3; l++) 
        g3 += D[cell*6*Q*Q*Q + comps[l]*Q*Q*Q + ind_Q]*g[l][ind_Q];
    u[ind_Q] = g1;
    v[ind_Q] = g2;
    w[ind_Q] = g3;

    __syncthreads();

    // transposed passes, summed over the three components
    T output;
    if constexpr (Q == N) {
      contract<T, N, Q, 0, true>(dphi, u, &g[0][0], i, j, k);
      contract<T, N, Q, 1, true>(dphi, v, &g[1][0], i, j, k);
      contract<T, N, Q, 2, true>(dphi, w, &g[2][0], i, j, k);
      // each thread reads back only the entries it wrote, so no barrier is needed
      output = g[0][ind_Q] + g[1][ind_Q] + g[2][ind_Q];
    } else {
      contract<T, N, Q, 0, true>(dphi, u, &g[0][0], i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, true>(phi, &g[0][0], u, i, j, k); // u is now S^(2) in doc
      __syncthreads();
      contract<T, N, Q, 0, true>(phi, v, &g[0][0], i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, true>(dphi, &g[0][0], v, i, j, k); // v is now S^(4)
      __syncthreads();
      v[ind_Q] += u[ind_Q]; // v is now S^(2) + S^(4)
      __syncthreads();
      contract<T, N, Q, 2, true>(phi, v, u, i, j, k); // u is now H^(1)
      __syncthreads();

      // second part
      contract<T, N, Q, 0, true>(phi, w, v, i, j, k);
      __syncthreads();
      contract<T, N, Q, 1, true>(phi, v, w, i, j, k);
      __syncthreads();
      contract<T, N, Q, 2, true>(dphi, w, v, i, j, k); // v is now H^(2)
      __syncthreads();
      output = v[ind_Q] + u[ind_Q]; // store H^(1) + H^(2) in register
    }

    // store, as in _mass_operator
    if (is_node) {
        if (!bc) {
           atomic_add(&y[dof], output); 
        } else {
            if (!bc[dof]) {
                atomic_add(&y[dof], output);
            }
        }
    }
}

// Set y[dofs[i]] = x[dofs[i]]
template <std::floating_point T>
__global__ void _copy_entries(T* y, const T* x, const int* dofs, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[dofs[i]] = x[dofs[i]];
}

void check_launch(const char* kernel) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Launch of ") + kernel + " failed: " +
                                 cudaGetErrorString(err));
    }
}

template <std::floating_point T, int P, int Q>
void launch(dolfinx::CUDA::MatrixFreeKind kind, T* y, const T* x,
            const dolfinx::CUDA::MatrixFreeData<T>& data) {
    using dolfinx::CUDA::MatrixFreeKind;
    // Q = 10 is the most that fits in a block (1024 threads)
    static_assert(Q * Q * Q <= 1024);
    const dim3 block(Q, Q, Q);

    Table<T, P + 1, Q> phi, dphi;
    std::copy_n(data.host_phi, Q * (P + 1), phi.values);
    std::copy_n(data.host_dphi, Q * (P + 1), dphi.values);
    phi.global = data.phi;
    dphi.global = data.dphi;

    switch (kind) {
    case MatrixFreeKind::mass:
        if (!mass_implemented)
            throw std::runtime_error("The matrix-free mass kernel is not implemented yet.");
        _mass_operator<T, P, Q><<<data.num_cells, block>>>(y, x, phi, data.D, data.dofmap,
                                                           data.bc_markers);
        check_launch("_mass_operator");
        break;
    case MatrixFreeKind::laplace:
        if (!laplace_implemented)
            throw std::runtime_error("The matrix-free Laplace kernel is not implemented yet.");
        _laplace_operator<T, P, Q><<<data.num_cells, block>>>(y, x, phi, dphi, data.D, data.dofmap,
                                                              data.bc_markers);
        check_launch("_laplace_operator");
        break;
    }
}

// Pick the kernel for the number of quadrature points: GLL (P + 1) or Gauss (P + 2). The kernels
// for P + 1 points are only valid for GLL, because they do not use phi.
template <std::floating_point T, int P>
void dispatch(dolfinx::CUDA::MatrixFreeKind kind, T* y, const T* x,
              const dolfinx::CUDA::MatrixFreeData<T>& data) {
    if (data.Q == P + 1)
        launch<T, P, P + 1>(kind, y, x, data);
    else if (data.Q == P + 2)
        launch<T, P, P + 2>(kind, y, x, data);
    else
        throw std::runtime_error("No matrix-free kernel for degree " + std::to_string(P) +
                                 " with " + std::to_string(data.Q) + " points per direction.");
}

} // namespace

namespace dolfinx::CUDA {

template <std::floating_point T>
void d_apply_matrix_free(MatrixFreeKind kind, T* y, const T* x, const MatrixFreeData<T>& data) {
    if (data.num_cells == 0)
        return;

    switch (data.P) {
    case 1: return dispatch<T, 1>(kind, y, x, data);
    case 2: return dispatch<T, 2>(kind, y, x, data);
    case 3: return dispatch<T, 3>(kind, y, x, data);
    case 4: return dispatch<T, 4>(kind, y, x, data);
    case 5: return dispatch<T, 5>(kind, y, x, data);
    case 6: return dispatch<T, 6>(kind, y, x, data);
    case 7: return dispatch<T, 7>(kind, y, x, data);
    case 8: return dispatch<T, 8>(kind, y, x, data);
    default: throw std::runtime_error("Matrix-free operators support degrees 1 to 8.");
    }
}

template <std::floating_point T>
void d_copy_entries(T* y, const T* x, const std::int32_t* dofs, std::int32_t n) {
    if (n == 0)
        return;
    const int num_threads = 256;
    _copy_entries<<<(n + num_threads - 1) / num_threads, num_threads>>>(y, x, dofs, n);
    check_launch("_copy_entries");
}

template void d_apply_matrix_free<double>(MatrixFreeKind, double*, const double*,
                                          const MatrixFreeData<double>&);
template void d_copy_entries<double>(double*, const double*, const std::int32_t*, std::int32_t);

} // namespace dolfinx::CUDA
