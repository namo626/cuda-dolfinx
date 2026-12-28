# Copyright (C) 2026 Chayanon Wichitrnithed
#
# This file is part of cuDOLFINX
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Matrix-free operators."""

from __future__ import annotations

import numpy as np

from cudolfinx import cpp as _cucpp
from cudolfinx.bcs import CUDADirichletBC
from cudolfinx.context import get_cuda_context
from cudolfinx.la import CUDAVector
from dolfinx.fem import FunctionSpace
from dolfinx.fem.bcs import DirichletBC
from dolfinx.fem.petsc import create_vector


class MatrixFreeOperator:
    """Sum-factorized matrix-free operator on hexahedra.

    Gives the same result as the matrix assembled with the same quadrature rule and boundary
    conditions, up to rounding.
    """

    def __init__(
        self,
        V: FunctionSpace,
        kind: str = "laplace",
        bcs: list[DirichletBC] | None = None,
        quadrature: str = "gauss",
    ):
        """Initialize the operator.

        Args:
            V: Scalar Lagrange space of degree 1 to 8 with the ``gll_warped`` variant, on a
                hexahedral mesh with degree 1 geometry, in double precision.
            kind: ``"laplace"`` or ``"mass"``
            bcs: Dirichlet boundary conditions. Constrained rows and columns are zeroed, with
                ones on the diagonal.
            quadrature: ``"gauss"`` (Gauss-Jacobi with degree + 2 points per direction) or
                ``"gll"`` (GLL with degree + 1 points, which coincide with the nodes)
        """
        if not np.issubdtype(V.mesh.geometry.x.dtype, np.float64):
            raise NotImplementedError("Matrix-free operators need a mesh in double precision.")

        self._ctx = get_cuda_context()
        self._V = V
        self._bcs = CUDADirichletBC(self._ctx, bcs) if bcs else None
        cpp_bc = self._bcs._get_cpp_bcs(V._cpp_object) if self._bcs else None
        self._cpp_object = _cucpp.fem.CUDAMatrixFreeOperator_float64(
            V._cpp_object, kind, quadrature, cpp_bc
        )

    def create_vector(self) -> CUDAVector:
        """Create a vector, including ghosts, that the operator can be applied to."""
        return CUDAVector(self._ctx, create_vector(self._V), include_ghosts=True)

    def apply(self, x: CUDAVector, y: CUDAVector):
        """Compute ``y = A x`` on the device.

        In parallel both vectors need ghosts (see ``create_vector``). Call ``y.to_host()`` to
        copy the result to the underlying PETSc vector.
        """
        self._cpp_object.apply(self._ctx, x._cpp_object, y._cpp_object)
