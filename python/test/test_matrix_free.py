# Copyright (C) 2026 Chayanon Wichitrnithed
#
# This file is part of cuDOLFINX
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import basix
import basix.ufl
import cudolfinx as cufem
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fe_petsc


def make_space(
    degree, cell_type=mesh.CellType.hexahedron, variant=basix.LagrangeVariant.gll_warped
):
    """Create a Lagrange space on a box with non-affine cells of different volumes."""
    domain = mesh.create_box(MPI.COMM_WORLD, [[0, 0, 0], [1, 1, 1]], [3, 2, 2], cell_type)
    x = domain.geometry.x
    # The first term makes det J vary within and between cells: a shear alone keeps it constant
    x[:, 0] += 0.3 * x[:, 0] * (x[:, 0] + x[:, 1])
    x[:, 0] += 0.05 * np.sin(3 * x[:, 1]) * np.cos(2 * x[:, 2])
    element = basix.ufl.element("Lagrange", domain.basix_cell(), degree, variant)
    return fem.functionspace(domain, element)


def make_bcs(V):
    """Constrain the DOFs at z = 0. The value must not affect the operator."""
    fdim = V.mesh.topology.dim - 1
    facets = mesh.locate_entities_boundary(V.mesh, fdim, lambda x: np.isclose(x[2], 0))
    dofs = fem.locate_dofs_topological(V, fdim, facets)
    return [fem.dirichletbc(3.0, dofs, V)]


def assemble_reference(V, kind, quadrature, bcs):
    """Assemble the matrix on the host with the quadrature rule used by the operator."""
    p = V.element.basix_element.degree
    # Basix uses (m + 2) // 2 Gauss points or (m + 4) // 2 GLL points for degree m
    metadata = {
        "gauss": {"quadrature_rule": "default", "quadrature_degree": 2 * p + 2},
        "gll": {"quadrature_rule": "GLL", "quadrature_degree": 2 * p - 2},
    }[quadrature]
    dx = ufl.dx(metadata=metadata)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = {"mass": ufl.inner(u, v) * dx, "laplace": ufl.inner(ufl.grad(u), ufl.grad(v)) * dx}[kind]
    # By default FFCx rounds basis values below 1e-9 to zero, which shows at degree 8
    options = {"table_atol": 1e-14, "table_rtol": 1e-14}
    A = fe_petsc.assemble_matrix(fem.form(a, form_compiler_options=options), bcs=bcs)
    A.assemble()
    return A


@pytest.mark.parametrize("with_bcs", [False, True])
@pytest.mark.parametrize("quadrature", ["gll", "gauss"])
@pytest.mark.parametrize("degree", range(1, 9))
@pytest.mark.parametrize("kind", ["mass", "laplace"])
def test_apply(kind, degree, quadrature, with_bcs):
    """Compare the operator with the assembled matrix."""
    V = make_space(degree)
    bcs = make_bcs(V) if with_bcs else []
    op = cufem.MatrixFreeOperator(V, kind, bcs=bcs, quadrature=quadrature)
    A = assemble_reference(V, kind, quadrature, bcs)

    x, y = op.create_vector(), op.create_vector()
    rng = np.random.default_rng(MPI.COMM_WORLD.rank)
    x.vector.array[:] = rng.standard_normal(x.vector.getLocalSize())
    x.to_device()

    y_ref = A.createVecLeft()
    A.mult(x.vector, y_ref)

    constrained = np.zeros(x.vector.getLocalSize(), dtype=bool)
    for bc in bcs:
        dofs, num_owned = bc.dof_indices()
        constrained[dofs[:num_owned]] = True

    def free_norm(values):
        """Norm over the free DOFs. Constrained ones are O(1) and would hide errors."""
        return np.sqrt(V.mesh.comm.allreduce(np.sum(values[~constrained] ** 2)))

    # The second call checks that nothing is left over from the first
    for _ in range(2):
        op.apply(x, y)
        y.to_host()
        error = free_norm(y.vector.array - y_ref.array) / free_norm(y_ref.array)
        assert error < 1e-13
        assert np.array_equal(y.vector.array[constrained], x.vector.array[constrained])


def test_unsupported():
    with pytest.raises(RuntimeError, match="hexahedra"):
        cufem.MatrixFreeOperator(make_space(2, mesh.CellType.tetrahedron), "mass")
    with pytest.raises(RuntimeError, match="gll_warped"):
        cufem.MatrixFreeOperator(make_space(3, variant=basix.LagrangeVariant.equispaced), "mass")
    with pytest.raises(ValueError, match="Unknown operator"):
        cufem.MatrixFreeOperator(make_space(1), "stokes")
    with pytest.raises(ValueError, match="Unknown quadrature"):
        cufem.MatrixFreeOperator(make_space(1), "mass", quadrature="simpson")
