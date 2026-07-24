# @title Фильтр Совицкого Голея
"""
Восстановление нестационарного коэффициента p(t) параболического уравнения.
Метод декомпозиции + МКЭ (FEniCSx/dolfinx).

Четыре случая:
  Case 1 – без шума (delta=0)
  Case 2 – шум delta=5%, без фильтрации
  Case 3 – шум delta=5%, фиксированный фильтр (W=35, sigma_g=2.5)
  Case 4 – шум delta=5%, Совицкий-Голей фильтр (W≈0.35*M)
"""

import os
import numpy as np
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import mesh, fem
from dolfinx.fem import functionspace, Function, form, assemble_scalar
from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
import ufl
from ufl import TrialFunction, TestFunction, inner, grad

import pandas as pd

RES_DIR = "results/"
os.makedirs(RES_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Параметры задачи (ФИКСИРОВАНЫ для всех экспериментов)
# ──────────────────────────────────────────────────────────────────────────────
T        = 0.1
N_SPACE  = 100          # пространственная сетка ФИКСИРОВАНА (не меняется с M!)
DELTA    = 0.05         # уровень шума
M_LIST   = [64, 96, 144, 256, 384, 512]   # только временные шаги варьируются
POLY_SG  = 3            # степень полинома СГ
RNG_SEED = 42

T_HALF = T / 2.0


def P_exact(t):
    """Точный коэффициент."""
    return 1000.0 * t * expit(-100.0 * (t - T_HALF))


# ──────────────────────────────────────────────────────────────────────────────
# Фильтрация данных (гибридная: СГ)
# ──────────────────────────────────────────────────────────────────────────────
def apply_filter(phi_noisy, M, window_sg, sigma_g, tt):
    """
    фильтр Савицкого–Голея (хорошо работает на краях)
    """
    # Ширина окна СГ должна быть нечётной и >= polyorder+2
    W = max(POLY_SG + 2, window_sg)
    if W % 2 == 0:
        W += 1

    phi_sg = savgol_filter(phi_noisy, window_length=W, polyorder=POLY_SG, mode="interp")
    # phi_g  = gaussian_filter1d(phi_noisy, sigma=sigma_g, mode="reflect")

    # Весовое окно: 0 на краях, 1 в центре
    #sigma_env = T / 5.0
    #env = np.exp(-(tt - T_HALF)**2 / (2.0 * sigma_env**2))

    phi_filtered = phi_sg #+ env * phi_g
    return phi_filtered


# ──────────────────────────────────────────────────────────────────────────────
# Прямая задача: генерация «точных» наблюдений
# ──────────────────────────────────────────────────────────────────────────────
def run_forward(domain, V, M, tau):
    """Решение прямой задачи; возвращает ut (M+1 снимков) и phi (наблюдения)."""
    dx = ufl.dx
    u, v = TrialFunction(V), TestFunction(V)

    # Граничные условия
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    facets = mesh.exterior_facet_indices(domain.topology)
    dofs = fem.locate_dofs_topological(V, tdim - 1, facets)
    bc = fem.dirichletbc(PETSc.ScalarType(0.0), dofs, V)

    # Матрица масс
    mass_form = form(inner(u, v) * dx)
    M_mat = petsc_assemble_matrix(mass_form)
    M_mat.assemble()

    # Матрица системы прямой задачи: (1/tau)*M + K
    a_fwd = form((1.0/tau) * inner(u, v) * dx + inner(grad(u), grad(v)) * dx)
    A_fwd = petsc_assemble_matrix(a_fwd, bcs=[bc])
    A_fwd.assemble()

    solver_fwd = PETSc.KSP().create(domain.comm)
    solver_fwd.setOperators(A_fwd)
    solver_fwd.setType("preonly")
    solver_fwd.getPC().setType("lu")

    # Начальное условие
    u0 = Function(V)
    u0.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))

    ut = [u0.x.array.copy()]
    tmp = M_mat.createVecRight()
    rhs = M_mat.createVecRight()

    for n in range(M):
        t = (n + 1) * tau
        M_mat.mult(u0.x.petsc_vec, tmp)
        rhs.array[:] = (1.0/tau - P_exact(t)) * tmp.array[:]
        from dolfinx.fem.petsc import set_bc
        set_bc(rhs, [bc])
        solver_fwd.solve(rhs, u0.x.petsc_vec)
        u0.x.scatter_forward()
        ut.append(u0.x.array.copy())

    ut = np.array(ut)

    # Наблюдение phi_k = (eta, u_k)
    eta = Function(V)
    eta.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))
    M_eta = M_mat.createVecRight()
    M_mat.mult(eta.x.petsc_vec, M_eta)

    uf = Function(V)
    phi = np.zeros(M + 1)
    for k, vec in enumerate(ut):
        uf.x.array[:] = vec
        phi[k] = M_eta.dot(uf.x.petsc_vec)

    return ut, phi, M_mat, M_eta, bc


# ──────────────────────────────────────────────────────────────────────────────
# Обратная задача: восстановление p(t)
# ──────────────────────────────────────────────────────────────────────────────
def run_inverse(domain, V, M, tau, phi_data, M_mat, M_eta, bc, ut_exact):
    """
    Метод декомпозиции: y^j = z^j + p^j * omega^j.
    Возвращает массивы p_rec (восстановленный коэффициент) и err_L2.
    """
    from dolfinx.fem.petsc import set_bc
    dx = ufl.dx
    u, v = TrialFunction(V), TestFunction(V)

    # Матрица обратной задачи: M + tau*K (умножено на tau относительно прямой)
    a_inv = form(inner(u, v) * dx + tau * inner(grad(u), grad(v)) * dx)
    A_inv = petsc_assemble_matrix(a_inv, bcs=[bc])
    A_inv.assemble()

    solver_inv = PETSc.KSP().create(domain.comm)
    solver_inv.setOperators(A_inv)
    solver_inv.setType("preonly")
    solver_inv.getPC().setType("lu")

    # Начальное условие
    y0 = Function(V)
    y0.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))

    z    = Function(V)
    w_fn = Function(V)
    y    = Function(V)

    bz = M_mat.createVecRight()
    bw = M_mat.createVecRight()

    # Для ошибок
    u_ex  = Function(V)
    u_rec = Function(V)
    err_form = form(inner(u_ex - u_rec, u_ex - u_rec) * dx)

    p_rec   = []
    err_L2  = []

    # k=0: начальное условие
    u_ex.x.array[:]  = ut_exact[0]
    u_rec.x.array[:] = y0.x.array[:]
    e0 = np.sqrt(domain.comm.allreduce(assemble_scalar(err_form), MPI.SUM))
    err_L2.append(e0)

    for n in range(M):
        # Задача для z: (I + tau*L) z = M * y_{n-1}
        M_mat.mult(y0.x.petsc_vec, bz)
        set_bc(bz, [bc])
        solver_inv.solve(bz, z.x.petsc_vec)
        z.x.scatter_forward()

        # Задача для omega: (I + tau*L) omega = -tau * M * y_{n-1}
        bw.array[:] = -tau * bz.array[:]
        set_bc(bw, [bc])
        solver_inv.solve(bw, w_fn.x.petsc_vec)
        w_fn.x.scatter_forward()

        # Явная формула для p^j
        zeta = M_eta.dot(z.x.petsc_vec)
        weta = M_eta.dot(w_fn.x.petsc_vec)
        pj   = (phi_data[n + 1] - zeta) / weta

        # Решение
        y.x.array[:] = z.x.array + pj * w_fn.x.array
        y0.x.array[:] = y.x.array
        p_rec.append(float(pj))

        # Ошибка L2(Omega) на шаге n+1
        u_ex.x.array[:]  = ut_exact[n + 1]
        u_rec.x.array[:] = y.x.array
        ei = np.sqrt(domain.comm.allreduce(assemble_scalar(err_form), MPI.SUM))
        err_L2.append(ei)

    return np.array(p_rec), np.array(err_L2)


# ──────────────────────────────────────────────────────────────────────────────
# Вычисление относительной ошибки для p
# ──────────────────────────────────────────────────────────────────────────────
def rel_err_p(p_rec, tt):
    """Относительная L2-ошибка по p (по внутренним узлам)."""
    tt_inner = tt[1:]
    p_true   = P_exact(tt_inner)
    return np.sqrt(np.sum((p_true - p_rec)**2) / np.sum(p_true**2))


# ──────────────────────────────────────────────────────────────────────────────
# Графики для одного случая
# ──────────────────────────────────────────────────────────────────────────────
def save_plots(case_id, M, tau, tt, phi, phi_noisy, phi_smooth,
               p_rec, err_L2, ut_exact):
    """Сохраняет 4 графика: phi, p(t), |Y-y|, |P-p|."""
    tt_inner  = tt[1:]
    p_true    = P_exact(tt_inner)

    # ── phi(t)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tt, phi, label=r"$\phi(t)$")
    if phi_noisy is not None:
        ax.plot(tt, phi_noisy, label=r"$\phi^\delta$ шум")
    if phi_smooth is not None:
        ax.plot(tt, phi_smooth, "b--", label=r"$\tilde\phi$ сглаж.")
    ax.set_xlabel("$t$", fontsize=16); ax.set_ylabel(r"$\phi(t)$", fontsize=16)
    ax.legend(fontsize=16)#; ax.set_title(f"Case {case_id}, M={M}")
    plt.tight_layout(); plt.grid()
    plt.savefig(f"{RES_DIR}{M}_case{case_id}_phi.png", dpi=250)
    plt.close()

    # ── p(t)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tt_inner, p_true, label="$P(t)$")
    ax.plot(tt_inner, p_rec,  label="$p^j$")
    ax.set_xlabel("$t$", fontsize=16); ax.set_ylabel("$p$", fontsize=16)
    ax.legend(fontsize=16)#; ax.set_title(f"Case {case_id}, M={M}")
    plt.tight_layout(); plt.grid()
    plt.savefig(f"{RES_DIR}{M}_case{case_id}_p.png", dpi=250)
    plt.close()

    # ── |P-p|
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tt_inner, np.abs(p_true - p_rec), label="$|P(t)-p^j|$")
    ax.set_xlabel("$t$", fontsize=16); ax.set_ylabel("$|P(t)-p^j|$", fontsize=16)
    ax.legend(fontsize=16)#; ax.set_title(f"Case {case_id}, M={M}")
    plt.tight_layout(); plt.grid()
    plt.savefig(f"{RES_DIR}{M}_case{case_id}_P_p.png", dpi=250)
    plt.close()

    # ── ||Y-y||_L2 по времени
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tt, err_L2, label=r"$\|Y-y^j\|_{L_2}$")
    ax.set_xlabel("$t$", fontsize=16); ax.set_ylabel(r"$\|Y-y^j\|_{L_2}$", fontsize=16)
    ax.legend(fontsize=16)#; ax.set_title(f"Case {case_id}, M={M}")
    plt.tight_layout(); plt.grid()
    plt.savefig(f"{RES_DIR}{M}_case{case_id}_Y_y.png", dpi=250)
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# Главный цикл
# ──────────────────────────────────────────────────────────────────────────────
# Структура: rows[case_id] = список словарей (по M)
all_rows = {1: [], 2: [], 3: [], 4: []}

# Пространственная сетка одна на всё (N_SPACE × N_SPACE)
domain = mesh.create_unit_square(MPI.COMM_WORLD, N_SPACE, N_SPACE,
                                  mesh.CellType.triangle)
V  = functionspace(domain, ("Lagrange", 1))
dx = ufl.dx

rng = np.random.default_rng(RNG_SEED)

for M in M_LIST:
    tau = T / M
    tt  = np.linspace(0, T, M + 1)

    print(f"\n{'='*60}")
    print(f"M = {M},  tau = {tau:.2e},  N_space = {N_SPACE}")
    print(f"{'='*60}")

    # ── Прямая задача (одна для всех случаев при данном M)
    ut_exact, phi, M_mat, M_eta, bc = run_forward(domain, V, M, tau)

    # ── Шум (один и тот же seed)
    rng_local = np.random.default_rng(RNG_SEED + M)  # воспроизводимость
    noise = DELTA * phi * rng_local.uniform(-0.5, 0.5, size=M+1)
    phi_noisy = phi + noise

    # ═══════════════════════════════════════════════════════════════
    # Случай 1: без шума
    # ═══════════════════════════════════════════════════════════════
    p_rec, err_L2 = run_inverse(domain, V, M, tau, phi, M_mat, M_eta, bc, ut_exact)
    ep = rel_err_p(p_rec, tt)
    save_plots(1, M, tau, tt, phi, None, None, p_rec, err_L2, ut_exact)
    all_rows[1].append({
        "M": M, "tau": tau,
        "max_L2": np.max(err_L2), "mean_L2": np.mean(err_L2), "eps_p": ep
    })
    print(f"Case1: max_L2={np.max(err_L2):.2e}, eps_p={100*ep:.2f}%")

    # ═══════════════════════════════════════════════════════════════
    # Случай 2: шум, без фильтрации
    # ═══════════════════════════════════════════════════════════════
    p_rec, err_L2 = run_inverse(domain, V, M, tau, phi_noisy, M_mat, M_eta, bc, ut_exact)
    ep = rel_err_p(p_rec, tt)
    save_plots(2, M, tau, tt, phi, phi_noisy, None, p_rec, err_L2, ut_exact)
    all_rows[2].append({
        "M": M, "tau": tau,
        "max_L2": np.max(err_L2), "mean_L2": np.mean(err_L2), "eps_p": ep
    })
    print(f"Case2: max_L2={np.max(err_L2):.2e}, eps_p={100*ep:.2f}%")

    # ═══════════════════════════════════════════════════════════════
    # Случай 3: шум + фиксированный фильтр (W=35, sigma_g=2.5)
    # ═══════════════════════════════════════════════════════════════
    W3, sg3 = 35, 2.5
    phi_s3  = apply_filter(phi_noisy, M, W3, sg3, tt)
    p_rec, err_L2 = run_inverse(domain, V, M, tau, phi_s3, M_mat, M_eta, bc, ut_exact)
    p_rec_ = apply_filter(p_rec, M, W3, sg3, tt[1:])
    ep = rel_err_p(p_rec_, tt)
    save_plots(3, M, tau, tt, phi, phi_noisy, phi_s3, p_rec_, err_L2, ut_exact)
    all_rows[3].append({
        "M": M, "tau": tau,
        "max_L2": np.max(err_L2), "mean_L2": np.mean(err_L2), "eps_p": ep
    })
    print(f"Case3: max_L2={np.max(err_L2):.2e}, eps_p={100*ep:.2f}%")

    # ═══════════════════════════════════════════════════════════════
    # Случай 4: шум + адаптивный фильтр (масштабируемые параметры)
    # ═══════════════════════════════════════════════════════════════
    W4  = max(5, int(0.35 * M))     # ~35% от числа шагов
    sg4 = 0.025 * M                 # ~2.5% от числа шагов
    phi_s4 = apply_filter(phi_noisy, M, W4, sg4, tt)
    p_rec, err_L2 = run_inverse(domain, V, M, tau, phi_s4, M_mat, M_eta, bc, ut_exact)
    p_rec_ = apply_filter(p_rec, M, W4, sg4, tt[1:])
    ep = rel_err_p(p_rec_, tt)
    save_plots(4, M, tau, tt, phi, phi_noisy, phi_s4, p_rec_, err_L2, ut_exact)
    all_rows[4].append({
        "M": M, "tau": tau,
        "max_L2": np.max(err_L2), "mean_L2": np.mean(err_L2), "eps_p": ep
    })
    print(f"Case4: max_L2={np.max(err_L2):.2e}, eps_p={100*ep:.2f}%")


# ──────────────────────────────────────────────────────────────────────────────
# Формирование таблиц и вывод
# ──────────────────────────────────────────────────────────────────────────────
def compute_orders(rows_list):
    """Добавляет колонки 'ord_u' и 'ord_p' к списку словарей."""
    result = []
    for i, row in enumerate(rows_list):
        r = dict(row)
        if i == 0:
            r["ord_u"] = "—"
            r["ord_p"] = "—"
        else:
            prev = rows_list[i - 1]
            # Порядок: log(err_prev / err_curr) / log(tau_prev / tau_curr)
            # tau ~ 1/M, значит log(tau_prev/tau_curr) = log(M_curr/M_prev)
            ratio_tau = np.log(row["M"] / prev["M"])   # > 0
            if prev["max_L2"] > 0 and row["max_L2"] > 0:
                r["ord_u"] = f"{np.log(prev['max_L2'] / row['max_L2']) / ratio_tau:.2f}"
            else:
                r["ord_u"] = "—"
            if prev["eps_p"] > 0 and row["eps_p"] > 0:
                r["ord_p"] = f"{np.log(prev['eps_p'] / row['eps_p']) / ratio_tau:.2f}"
            else:
                r["ord_p"] = "—"
        result.append(r)
    return result


for case_id in [1, 2, 3, 4]:
    rows_with_orders = compute_orders(all_rows[case_id])
    df = pd.DataFrame(rows_with_orders)
    df["eps_p_%"] = df["eps_p"].apply(lambda x: f"{x:.2e}")
    print(f"\n{'='*70}")
    print(f"Таблица — Случай {case_id}")
    print(f"{'='*70}")
    print(df[["M", "tau", "max_L2", "mean_L2", "eps_p_%", "ord_u", "ord_p"]].to_string(index=False))

print("\nГотово. Графики сохранены в", RES_DIR)