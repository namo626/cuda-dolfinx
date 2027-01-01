// Copyright (C) 2026 Chayanon Wichitrnithed
//
// This file is part of cuDOLFINX
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <concepts>
#include <cstdint>

namespace dolfinx::CUDA {

/// Operator applied by the matrix-free kernels.
enum class MatrixFreeKind {
  mass,      ///< (u, v)
  laplace    ///< (grad u, grad v)
};

/// Input of the matrix-free kernels. All pointers are device pointers, except host_phi and
/// host_dphi.
///
/// Tensor indices are flattened with the first reference direction slowest: DOF (a, b, c) is
/// a * n * n + b * n + c with n = P + 1, and quadrature point (i, j, k) is i * Q * Q + j * Q + k.
template <std::floating_point T>
struct MatrixFreeData {
  /// Polynomial degree
  int P;
  /// Number of quadrature points per direction: P + 1 (GLL, the same as the nodes) or P + 2
  int Q;
  /// Number of cells to loop over (owned cells only)
  std::int32_t num_cells;
  /// 1D basis values, Q x n, row-major: phi[k * n + a] is basis function a at point k.
  /// Not used if Q = P + 1, where it is the identity.
  const T* phi;
  /// 1D basis derivatives, same layout as phi
  const T* dphi;
  /// Copies of phi and dphi on the host, passed to the kernels by value
  const T* host_phi;
  const T* host_dphi;
  /// Quadrature-point data, num_cells x ncomp x Q^3 (ncomp is 1 for mass and 6 for Laplace)
  const T* D;
  /// DOF map in tensor order, num_cells x n^3
  const std::int32_t* dofmap;
  /// Markers of constrained DOFs, or nullptr if there are none
  const signed char* bc_markers;
};

/// Add the action of a matrix-free operator to y, without any communication:
/// y += (I - Z) A (I - Z) x, where Z selects the constrained DOFs.
///
/// @param[in] kind Operator to apply
/// @param[in,out] y Device-side vector, including ghosts
/// @param[in] x Device-side vector, with up-to-date ghosts
/// @param[in] data Kernel input
template <std::floating_point T>
void d_apply_matrix_free(MatrixFreeKind kind, T* y, const T* x, const MatrixFreeData<T>& data);

/// Set y[dofs[i]] = x[dofs[i]] for i < n.
template <std::floating_point T>
void d_copy_entries(T* y, const T* x, const std::int32_t* dofs, std::int32_t n);

} // namespace dolfinx::CUDA
