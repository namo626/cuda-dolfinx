// Copyright (C) 2026 Chayanon Wichitrnithed
//
// This file is part of cuDOLFINX
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <cudolfinx/common/CUDA.h>
#include <cudolfinx/fem/CUDADirichletBC.h>
#include <cudolfinx/fem/CUDAMatrixFreeOperator.h>
#include <cudolfinx/la/CUDAVector.h>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace
{
dolfinx::CUDA::MatrixFreeKind to_kind(const std::string& kind)
{
  if (kind == "mass")
    return dolfinx::CUDA::MatrixFreeKind::mass;
  if (kind == "laplace")
    return dolfinx::CUDA::MatrixFreeKind::laplace;
  throw std::invalid_argument("Unknown operator '" + kind + "'; use 'mass' or 'laplace'.");
}

basix::quadrature::type to_rule(const std::string& rule)
{
  if (rule == "gauss")
    return basix::quadrature::type::gauss_jacobi;
  if (rule == "gll")
    return basix::quadrature::type::gll;
  throw std::invalid_argument("Unknown quadrature rule '" + rule + "'; use 'gauss' or 'gll'.");
}

template <typename T>
void declare_matrix_free_operator(nb::module_& m, const std::string& type)
{
  using Operator = dolfinx::fem::CUDAMatrixFreeOperator<T>;
  const std::string pyclass_name = "CUDAMatrixFreeOperator_" + type;
  nb::class_<Operator>(m, pyclass_name.c_str(), "Matrix-free operator on GPU")
      .def(
          "__init__",
          [](Operator* op, std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
             const std::string& kind, const std::string& rule,
             std::shared_ptr<const dolfinx::fem::CUDADirichletBC<T>> bc)
          { new (op) Operator(V, to_kind(kind), to_rule(rule), bc); },
          nb::arg("V"), nb::arg("kind"), nb::arg("rule"), nb::arg("bc").none())
      .def("apply", &Operator::apply, nb::arg("context"), nb::arg("x"), nb::arg("y"),
           "Compute y = A x on the device.");
}
} // namespace

namespace cudolfinx_wrappers
{
void matrix_free(nb::module_& m)
{
  declare_matrix_free_operator<double>(m, "float64");
}
} // namespace cudolfinx_wrappers
