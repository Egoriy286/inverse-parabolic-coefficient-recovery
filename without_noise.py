import os; import numpy as np; import matplotlib.pyplot as plt
from scipy.signal import savgol_filter; from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from mpi4py import MPI; from petsc4py import PETSc
from dolfinx import mesh, fem
from dolfinx.fem import functionspace, Function, form, assemble_scalar
from dolfinx.fem.petsc import LinearProblem, assemble_vector, set_bc
import ufl; from ufl import TrialFunction, TestFunction, inner, grad
import pandas as pd
RES_DIR="results/"; os.makedirs(RES_DIR, exist_ok=True)
rows = []
for M in [32, 64, 128, 256]:
    T = 0.1; N = M; DELTA = 0.00; tau = T / M; SIGMA = T / 5
    print(f"tau: {tau}, \t h: {1/N}")


    def P(t):
        return 1000.0 * t * expit(-100.0 * (t - T / 2))

    # ========================= MESH & SPACE =========================
    domain = mesh.create_unit_square(MPI.COMM_WORLD, N, N, mesh.CellType.triangle)
    V = functionspace(domain, ("Lagrange", 1))
    dx = ufl.dx

    # ========================= BOUNDARY CONDITIONS =========================
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    facets = mesh.exterior_facet_indices(domain.topology)
    dofs = fem.locate_dofs_topological(V, domain.topology.dim - 1, facets)
    bc = fem.dirichletbc(PETSc.ScalarType(0.0), dofs, V)

    # ========================= INITIAL CONDITION =========================
    u0 = Function(V)
    u0.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))

    # === ИНИЦИАЛИЗАЦИЯ МАТРИЦЫ МАСС (ДЕЛАТЬ СТРОГО ДО ЦИКЛОВ) ===
    u, v = TrialFunction(V), TestFunction(V)
    mass_form = form(inner(u, v) * dx)
    M_mat = fem.petsc.assemble_matrix(mass_form)
    M_mat.assemble()

    # ========================= FORWARD PROBLEM =========================
    # Матрица системы для прямой задачи: A = (1/tau)*M + K
    a_fwd = (1/tau) * inner(u, v) * dx + inner(grad(u), grad(v)) * dx
    A_fwd = fem.petsc.assemble_matrix(form(a_fwd), bcs=[bc])
    A_fwd.assemble()

    solver_fwd = PETSc.KSP().create(domain.comm)
    solver_fwd.setOperators(A_fwd)
    solver_fwd.setType("preonly")
    solver_fwd.getPC().setType("lu")

    # Заранее выделяем буферные векторы PETSc, чтобы не выделять память в цикле
    fwd_rhs = M_mat.createVecRight()
    tmp_vec = M_mat.createVecRight()

    ut = [u0.x.array.copy()]
    for n in range(M):
        t = (n + 1) * tau
        # Вместо сборки формы считаем: RHS = (1/tau - P(t)) * M * u0
        M_mat.mult(u0.x.petsc_vec, tmp_vec)
        fwd_rhs.array[:] = (1.0/tau - P(t)) * tmp_vec.array[:]
        set_bc(fwd_rhs, [bc])

        solver_fwd.solve(fwd_rhs, u0.x.petsc_vec)
        u0.x.scatter_forward()
        ut.append(u0.x.array.copy())

    ut = np.array(ut); tt = np.linspace(0, T, M + 1)

    # ========================= OBSERVATIONS =========================
    eta = Function(V)
    eta.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))

    # Вектор для быстрого подсчета интегралов наблюдения: M_eta = M * eta
    M_eta = M_mat.createVecRight()
    M_mat.mult(eta.x.petsc_vec, M_eta)

    phi = np.zeros(M + 1)
    uf = Function(V)
    for k, vec in enumerate(ut):
        uf.x.array[:] = vec
        # Интеграл (eta, uf) равен скалярному произведению векторов (M_eta, uf)
        phi[k] = M_eta.dot(uf.x.petsc_vec)

    # ========================= INVERSE PROBLEM =========================
    y0 = Function(V)
    y0.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))
    y_hist = [y0.x.array.copy()] # Исправлено: сохраняем историю шагов

    a_inv = inner(u, v) * dx + tau * inner(grad(u), grad(v)) * dx
    A_inv = fem.petsc.assemble_matrix(form(a_inv), bcs=[bc])
    A_inv.assemble()

    solver_inv = PETSc.KSP().create(domain.comm)
    solver_inv.setOperators(A_inv)
    solver_inv.setType("preonly")
    solver_inv.getPC().setType("lu")

    z, w_func, y = Function(V), Function(V), Function(V)
    pr = []

    # Создаем векторы под правые части заранее
    bz = M_mat.createVecRight()
    bw = M_mat.createVecRight()

    for n in range(M):
        # Вместо assemble_vector(form(y0 * v * dx)) делаем mult: bz = M * y0
        M_mat.mult(y0.x.petsc_vec, bz)
        set_bc(bz, [bc])
        solver_inv.solve(bz, z.x.petsc_vec)
        z.x.scatter_forward()

        # bw = -tau * M * y0 (просто масштабируем массив bz)
        bw.array[:] = -tau * bz.array[:]
        set_bc(bw, [bc])
        solver_inv.solve(bw, w_func.x.petsc_vec)
        w_func.x.scatter_forward()

        # Считаем интегралы через готовый вектор наблюдения M_eta
        zeta = M_eta.dot(z.x.petsc_vec)
        weta = M_eta.dot(w_func.x.petsc_vec)

        pnew = (phi[n + 1] - zeta) / weta
        y.x.array[:] = z.x.array + pnew * w_func.x.array
        y0.x.array[:] = y.x.array

        y_hist.append(y.x.array.copy())
        pr.append(float(pnew))

    pr = np.array(pr)
    # ========================= ERRORS =========================
    u_ex = Function(V); u_rec = Function(V)
    err_L2 = form(inner(u_ex - u_rec, u_ex - u_rec) * dx)
    err_H1 = form(inner(u_ex - u_rec, u_ex - u_rec) * dx +inner(grad(u_ex - u_rec), grad(u_ex - u_rec)) * dx)

    L2 = []
    H1 = []

    for k in range(M + 1):
        u_ex.x.array[:] = ut[k]
        u_rec.x.array[:] = y_hist[k] if 'y_hist' in locals() else y0.x.array  # fix if needed

        L2.append(np.sqrt(domain.comm.allreduce(assemble_scalar(err_L2), MPI.SUM)))
        H1.append(np.sqrt(domain.comm.allreduce(assemble_scalar(err_H1), MPI.SUM)))

    print(f"max L2 = {np.max(L2):.2e}")
    print(f"max H1 = {np.max(H1):.2e}")

    p_true = P(tt)
    p_true_inner = p_true[1:]
    L2_p_raw = np.sqrt(np.sum((p_true_inner - pr)**2) /np.sum(p_true_inner**2))

    # ---------- вывод ----------
    print(f"L2 ошибка  = {L2_p_raw:.2e}")

    rows.append((M, tau, np.max(L2), np.mean(L2), L2_p_raw))
print(f"\n{'M':>6} {'tau':>10} {'max L2_u':>12} {'mean L2_u':>12} {'L2_p':>12} {'ord_u':>8} {'ord_p':>8}")
data = []
for i, (M, tau, mu, au, lp) in enumerate(rows):
    if i == 0:
        ou = op = "—"
    else:
        r = np.log(rows[i-1][0] / M)  # log(M_prev/M_curr) < 0, ratio of tau
        ou = f"{np.log(rows[i-1][2] / mu) / np.log(rows[i][0] / rows[i-1][0]):.2f}"
        op = f"{np.log(rows[i-1][4] / lp) / np.log(rows[i][0] / rows[i-1][0]):.2f}"
    data.append(
        {
            "M": M, "tau": tau, "max L2_u": mu, "mean L2_u": au, "L2_p": lp, "ord_u": ou, "ord_p": op
        }
    )
    print(f"{M:>6} {tau:>10.2e} {mu:>12.4e} {au:>12.4e} {lp:>12.4e} {ou:>8} {op:>8}")
dataFrame = pd.DataFrame(data)
print(dataFrame)