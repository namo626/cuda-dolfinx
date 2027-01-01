// Copyright (C) 2026 Chayanon Wichitrnithed
//
// This file is part of cuDOLFINX
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <array>
#include <basix/finite-element.h>
#include <basix/quadrature.h>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cudolfinx/common/CUDA.h>
#include <cudolfinx/fem/CUDADirichletBC.h>
#include <cudolfinx/fem/CUDAMatrixFree.h>
#include <cudolfinx/la/CUDAVector.h>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/fem/DofMap.h>
#include <dolfinx/fem/FiniteElement.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/mesh/Mesh.h>
#include <memory>
#include <petscsys.h>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::fem
{
/// @brief Sum-factorized matrix-free operator on hexahedra.
///
/// Applies the mass or Laplace operator for a scalar Lagrange space with GLL nodes, without
/// assembling a matrix. The result is that of the matrix assembled with the same quadrature rule
/// and boundary conditions (zeroed rows and columns, ones on the diagonal).
///
/// The basis tables, the DOF map in tensor order and the geometry at the quadrature points are
/// computed on the host by the constructor and kept on the device. Changes to the mesh geometry
/// after construction are not seen.
template <std::floating_point T>
class CUDAMatrixFreeOperator
{
  static_assert(std::is_same_v<T, PetscScalar>, "CUDAVector holds PetscScalar values");

public:
  /// @brief Create the operator
  ///
  /// @param[in] V Function space: scalar Lagrange, `gll_warped` variant, on trilinear hexahedra
  /// @param[in] kind Operator to apply
  /// @param[in] rule 1D quadrature rule, `gauss_jacobi` (degree + 2 points) or `gll` (degree + 1
  /// points, the same as the nodes)
  /// @param[in] bc Boundary conditions
  CUDAMatrixFreeOperator(std::shared_ptr<const FunctionSpace<T>> V, CUDA::MatrixFreeKind kind,
                         basix::quadrature::type rule,
                         std::shared_ptr<const CUDADirichletBC<T>> bc)
      : _V(V), _bc(bc), _kind(kind)
  {
    check_space();
    _P = V->element()->basix_element().degree();

    // Basix picks the number of points from the degree of exactness
    std::array<std::vector<T>, 2> quadrature;
    switch (rule) {
    case basix::quadrature::type::gauss_jacobi:
      _Q = _P + 2;
      quadrature = make_quadrature(rule, 2 * _Q - 2);
      break;
    case basix::quadrature::type::gll:
      _Q = _P + 1;
      quadrature = make_quadrature(rule, 2 * _Q - 4);
      break;
    default:
      throw std::runtime_error("Matrix-free operators need a Gauss-Jacobi or GLL rule.");
    }
    const auto& [points, weights] = quadrature;
    if (weights.size() != static_cast<std::size_t>(_Q))
      throw std::runtime_error("Unexpected number of quadrature points.");

    auto topology = V->mesh()->topology();
    _num_cells = topology->index_map(topology->dim())->size_local();

    // Compute everything before allocating, so that nothing leaks if one of these throws
    auto [phi, dphi] = tabulate_1d(points);
    const std::vector<std::int32_t> dofmap = tensor_dofmap();
    const std::vector<T> D = quadrature_data(points, weights);

    copy_to_device(_dbasis, phi);
    copy_to_device(_dbasis_deriv, dphi);
    _basis = std::move(phi);
    _basis_deriv = std::move(dphi);
    copy_to_device(_ddofmap, dofmap);
    copy_to_device(_dD, D);
  }

  // Owns device memory, so copying would double free it
  CUDAMatrixFreeOperator(const CUDAMatrixFreeOperator&) = delete;
  CUDAMatrixFreeOperator& operator=(const CUDAMatrixFreeOperator&) = delete;

  ~CUDAMatrixFreeOperator()
  {
    for (CUdeviceptr ptr : {_dbasis, _dbasis_deriv, _ddofmap, _dD})
      if (ptr)
        cuMemFree(ptr);
  }

  /// @brief Compute y = A x on the device
  ///
  /// In parallel both vectors must have ghosts. The ghosts of x are updated, and those of y are
  /// not meaningful afterwards.
  ///
  /// @param[in] cuda_context A context for a CUDA device
  /// @param[in,out] x Vector to apply the operator to
  /// @param[out] y Result
  void apply(const CUDA::Context& cuda_context, la::CUDAVector& x, la::CUDAVector& y) const
  {
    auto index_map = _V->dofmap()->index_map;
    const std::int32_t num_owned = index_map->size_local();
    const std::int32_t num_dofs = num_owned + index_map->num_ghosts();
    const bool parallel = index_map->size_global() != num_owned;

    if (x.vector() == y.vector())
      throw std::runtime_error("x and y must be different vectors.");
    if (x.num_local_values() != num_owned || y.num_local_values() != num_owned)
      throw std::runtime_error("Vector sizes do not match the function space.");
    if (parallel && (!x.ghosted() || !y.ghosted()))
      throw std::runtime_error("Matrix-free operators need ghosted vectors in parallel.");

    // CUDAVector::update_ghosts and apply_ghosts exchange the host values and copy only ghosts,
    // so owned values have to be copied here as well.
    // TODO: exchange ghosts on the device
    if (parallel) {
      x.copy_vector_values_to_host(cuda_context);
      x.update_ghosts(cuda_context);
    }

    const T* dx = reinterpret_cast<const T*>(x.values());
    const CUdeviceptr dy_ptr = y.values_write();
    T* dy = reinterpret_cast<T*>(dy_ptr);
    if (num_dofs > 0 && cuMemsetD8(dy_ptr, 0, num_dofs * sizeof(T)) != CUDA_SUCCESS)
      throw std::runtime_error("cuMemsetD8() failed.");

    CUDA::MatrixFreeData<T> data;
    data.P = _P;
    data.Q = _Q;
    data.num_cells = _num_cells;
    data.phi = reinterpret_cast<const T*>(_dbasis);
    data.dphi = reinterpret_cast<const T*>(_dbasis_deriv);
    data.host_phi = _basis.data();
    data.host_dphi = _basis_deriv.data();
    data.D = reinterpret_cast<const T*>(_dD);
    data.dofmap = reinterpret_cast<const std::int32_t*>(_ddofmap);
    data.bc_markers = _bc ? reinterpret_cast<const signed char*>(_bc->dof_markers()) : nullptr;
    CUDA::d_apply_matrix_free<T>(_kind, dy, dx, data);

    // Ones on the diagonal. The kernel skips constrained DOFs, so no rank adds to these entries.
    if (_bc)
      CUDA::d_copy_entries<T>(dy, dx, reinterpret_cast<const std::int32_t*>(_bc->dof_indices()),
                              _bc->num_owned_boundary_dofs());

    x.restore_values();
    y.restore_values_write();

    if (parallel) {
      y.copy_vector_values_to_host(cuda_context);
      y.apply_ghosts(cuda_context);
      y.copy_vector_values_to_device(cuda_context);
    }
  }

private:
  // Check that the space is one the kernels support
  void check_space() const
  {
    auto element = _V->element();
    if (_V->dofmap()->bs() != 1 || element->is_mixed())
      throw std::runtime_error("Matrix-free operators need a scalar function space.");
    const auto& e = element->basix_element();
    if (e.cell_type() != basix::cell::type::hexahedron
        || e.family() != basix::element::family::P || e.discontinuous()
        || e.lagrange_variant() != basix::element::lagrange_variant::gll_warped)
      throw std::runtime_error("Matrix-free operators need a continuous Lagrange element with "
                               "the gll_warped variant on hexahedra.");
    if (e.degree() < 1 || e.degree() > 8)
      throw std::runtime_error("Matrix-free operators support degrees 1 to 8.");
    if (_V->mesh()->geometry().cmap().degree() != 1)
      throw std::runtime_error("Matrix-free operators need a mesh with degree 1 geometry.");
  }

  static std::array<std::vector<T>, 2> make_quadrature(basix::quadrature::type rule, int degree)
  {
    return basix::quadrature::make_quadrature<T>(rule, basix::cell::type::interval,
                                                 basix::polyset::type::standard, degree);
  }

  // Values and derivatives of the 1D basis functions at the points, each Q x n (row-major)
  std::array<std::vector<T>, 2> tabulate_1d(const std::vector<T>& points) const
  {
    const auto element = basix::create_element<T>(
        basix::element::family::P, basix::cell::type::interval, _P,
        basix::element::lagrange_variant::gll_warped, basix::element::dpc_variant::unset, false);
    const auto [table, shape] = element.tabulate(1, points, {points.size(), 1});
    const auto middle = table.begin() + shape[1] * shape[2];
    return {std::vector<T>(table.begin(), middle), std::vector<T>(middle, table.end())};
  }

  // DOF map of the owned cells with the DOFs of each cell in tensor order
  std::vector<std::int32_t> tensor_dofmap() const
  {
    // perm maps a reference index to a tensor index. The kernel needs the inverse, and the two
    // differ for degree 2 and up.
    const std::vector<int> perm = basix::tp_dof_ordering(
        basix::element::family::P, basix::cell::type::hexahedron, _P,
        basix::element::lagrange_variant::gll_warped, basix::element::dpc_variant::unset, false);
    const std::size_t ndofs = perm.size();
    std::vector<std::int32_t> dofmap(_num_cells * ndofs);
    for (std::size_t c = 0; c < static_cast<std::size_t>(_num_cells); c++) {
      std::span<const std::int32_t> dofs = _V->dofmap()->cell_dofs(c);
      for (std::size_t r = 0; r < ndofs; r++)
        dofmap[c * ndofs + perm[r]] = dofs[r];
    }
    return dofmap;
  }

  // Geometry and weights at the quadrature points (see CUDA::MatrixFreeData::D)
  std::vector<T> quadrature_data(const std::vector<T>& points, const std::vector<T>& weights) const
  {
    const std::size_t nq = _Q * _Q * _Q;
    std::vector<T> X(3 * nq);
    std::vector<T> W(nq);
    for (int i = 0; i < _Q; i++)
      for (int j = 0; j < _Q; j++)
        for (int k = 0; k < _Q; k++) {
          const std::size_t q = (i * _Q + j) * _Q + k;
          X[3 * q] = points[i];
          X[3 * q + 1] = points[j];
          X[3 * q + 2] = points[k];
          W[q] = weights[i] * weights[j] * weights[k];
        }

    // Derivatives of the coordinate element: table[(d + 1, q, v)] for reference direction d
    const auto& geometry = _V->mesh()->geometry();
    const auto& cmap = geometry.cmap();
    const std::array<std::size_t, 4> shape = cmap.tabulate_shape(1, nq);
    std::vector<T> table(shape[0] * shape[1] * shape[2] * shape[3]);
    cmap.tabulate(1, X, {nq, 3}, table);
    const std::size_t nv = shape[2];

    const std::size_t ncomp = _kind == CUDA::MatrixFreeKind::mass ? 1 : 6;
    std::span<const T> x = geometry.x();
    auto x_dofmap = geometry.dofmap();
    std::vector<T> D(_num_cells * ncomp * nq);
    for (std::size_t c = 0; c < static_cast<std::size_t>(_num_cells); c++) {
      T* Dc = D.data() + c * ncomp * nq;
      for (std::size_t q = 0; q < nq; q++) {
        // J[g][d] = dx_g / dX_d
        T J[3][3] = {};
        for (std::size_t v = 0; v < nv; v++)
          for (int g = 0; g < 3; g++)
            for (int d = 0; d < 3; d++)
              J[g][d] += x[3 * x_dofmap(c, v) + g] * table[((d + 1) * nq + q) * nv + v];
        const T detJ = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
                       - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
                       + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);

        switch (_kind) {
        case CUDA::MatrixFreeKind::mass:
          Dc[q] = W[q] * std::abs(detJ);
          break;
        case CUDA::MatrixFreeKind::laplace:
          std::array<std::array<T, 3>, 3> R;
          R[0] = crossProduct({J[0][1], J[1][1], J[2][1]},
                                 {J[0][2], J[1][2], J[2][2]});
          R[1] = crossProduct({J[0][2], J[1][2], J[2][2]},
                                 {J[0][0], J[1][0], J[2][0]});
          R[2] = crossProduct({J[0][0], J[1][0], J[2][0]},
                                 {J[0][1], J[1][1], J[2][1]});
          const T s = W[q] / std::abs(detJ);
          int comp = 0;
          for (int a = 0; a < 3; a++) {
            for (int b = a; b < 3; b++, comp++) {
              Dc[comp*nq + q] = s * (R[a][0]*R[b][0] + R[a][1]*R[b][1] +
                                     R[a][2]*R[b][2]);
            }
          }
          break;
        }
      }
    }
    return D;
  }

  static std::array<T, 3> crossProduct(const std::array<T,3>& a, const std::array<T,3>& b) {
    return {
      a[1]*b[2] - a[2]*b[1],
      a[2]*b[0] - a[0]*b[2],
      a[0]*b[1] - a[1]*b[0]
    };
  }

  template <typename S>
  static void copy_to_device(CUdeviceptr& ptr, const std::vector<S>& values)
  {
    if (!values.empty())
      CUDA::safeVectorCreate(&ptr, values);
  }

  std::shared_ptr<const FunctionSpace<T>> _V;
  std::shared_ptr<const CUDADirichletBC<T>> _bc;
  CUDA::MatrixFreeKind _kind;

  // Polynomial degree and number of quadrature points per direction
  int _P;
  int _Q;
  // Number of owned cells
  std::int32_t _num_cells;

  // Host copies of the 1D tables (see CUDA::MatrixFreeData)
  std::vector<T> _basis;
  std::vector<T> _basis_deriv;

  // Device-side kernel input (see CUDA::MatrixFreeData)
  CUdeviceptr _dbasis = 0;
  CUdeviceptr _dbasis_deriv = 0;
  CUdeviceptr _ddofmap = 0;
  CUdeviceptr _dD = 0;
};
} // namespace dolfinx::fem
