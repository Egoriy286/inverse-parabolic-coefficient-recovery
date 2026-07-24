from matplotlib import pyplot as plt; import os
import numpy as np; from scipy.signal import savgol_filter; from scipy.ndimage import gaussian_filter1d; from dolfin import *
RES_DIR = "results/"; os.makedirs(RES_DIR, exist_ok=True)
set_log_level(LogLevel.WARNING)

rows = []  

for M in [32, 64, 128, 256]:
    # ========================= ПАРАМЕТРЫ =========================
    T = 0.1; L = 1.0; N = M#;  M = 100
    tau = T / M; h = L / N

    mesh = UnitSquareMesh(N, N)
    V = FunctionSpace(mesh, "CG", 1)

    DELTA = 0.05; SIGMA = T / 5; POLY = 3
    #WINDOW = 25; POLY = 3; SIGMA_G = 2.0
    WINDOW = max(5, int(35 * M / 100) | 1)  # нечётное
    SIGMA_G = 2.5 * M / 100
    def P(t):
        return 1000 * t / (1 + np.exp(100 * (t - 0.5 * T)))
    def boundary(x, on_boundary):
        return (on_boundary and (x[0] < DOLFIN_EPS or x[1] < DOLFIN_EPS or x[0] > 1.0 - DOLFIN_EPS or x[1] > 1.0 - DOLFIN_EPS))

    bc = DirichletBC(V, Constant(0.0), boundary)

    # ====================== ПРЯМАЯ ЗАДАЧА ======================
    ic = Expression("sin(pi*x[0])*sin(pi*x[1])", degree=2)
    u0 = interpolate(ic, V);p = interpolate(Constant(P(0)), V)
    u = TrialFunction(V);v = TestFunction(V)
    a = (1/tau)*inner(u, v)*dx + inner(grad(u), grad(v))*dx
    L = (1/tau)*inner(u0, v)*dx - p*inner(u0, v)*dx

    t = 0.0; us = Function(V)
    ut = [u0.vector().get_local().copy()]
    for n in range(M):
        t += tau
        p.assign(Constant(P(t)))
        solve(a == L, us, bc)
        u0.assign(us)
        ut.append(us.vector().get_local().copy())

    ut = np.array(ut); tt = np.linspace(0, T, M + 1)
    # ====================== ИНТЕГРАЛЬНОЕ ПЕРЕОПРЕДЕЛЕНИЕ ======================
    eta = interpolate(Expression("sin(pi*x[0])*sin(pi*x[1])", pi=np.pi, degree=2),V)
    phi = np.zeros(len(ut));ufn = Function(V)

    for i, vec in enumerate(ut):
        ufn.vector()[:] = vec
        phi[i] = assemble(eta * ufn * dx)

    # ====================== ШУМ ======================
    rng = np.random.default_rng(42)
    noise = DELTA * phi * rng.uniform(-0.5, 0.5, size=M+1)
    phi_n = phi + noise

    # ====================== СГЛАЖИВАНИЕ phi ======================
    savgol = savgol_filter(phi_n,window_length=WINDOW,polyorder=POLY,mode='interp')
    gauss = gaussian_filter1d(savgol,sigma=SIGMA_G,mode='reflect')
    env = np.exp(-(tt - T/2)**2 / (2 * SIGMA**2))
    w = np.clip(env, 0.0, 1.0)
    phi_s = (1 - w) * savgol + w * gauss

    # ====================== ОБРАТНАЯ ЗАДАЧА ======================
    y0 = interpolate(ic, V)
    u = TrialFunction(V);v = TestFunction(V)
    a = inner(u, v)*dx + tau*inner(grad(u), grad(v))*dx
    Lz = inner(y0, v)*dx; Lw = -tau*inner(y0, v)*dx
    pr = []; y_hist = [y0.vector().get_local().copy()]
    z = Function(V); w_fun = Function(V); y_new = Function(V)
    for n in range(M):
        solve(a == Lz, z, bc); solve(a == Lw, w_fun, bc)
        z_eta = assemble(eta * z * dx); w_eta = assemble(eta * w_fun * dx)
        p_new = (phi_s[n + 1] - z_eta) / w_eta
        y_new.vector()[:] = (z.vector()[:] + p_new * w_fun.vector()[:])
        y0.assign(y_new); pr.append(float(p_new))
        y_hist.append(y_new.vector().get_local().copy())

    pr = np.array(pr)

    # ====================== СГЛАЖИВАНИЕ p(t) ======================
    pr_smooth_g = gaussian_filter1d(pr,sigma=SIGMA_G,mode='reflect')
    pr_smooth_sg = savgol_filter(pr,window_length=WINDOW,polyorder=POLY)
    pr_smooth = gaussian_filter1d(pr_smooth_sg,sigma=SIGMA_G,mode='reflect')

    # ====================== ОШИБКИ ДЛЯ u ======================
    L2_errors = []
    u_exact = Function(V);u_rec = Function(V);e = Function(V)
    for n in range(M + 1):
        u_exact.vector()[:] = ut[n]
        u_rec.vector()[:] = y_hist[n]
        e.vector()[:] = (u_exact.vector()[:] - u_rec.vector()[:])
        L2_errors.append(norm(e, 'L2'))
    L2_errors = np.array(L2_errors)
    print("Схема: неявная")
    print(f"Шум = {100*DELTA:.1f}%")
    print(f"Максимальная L2 ошибка u = {np.max(L2_errors):.6e}")
    print(f"Средняя L2 ошибка u      = {np.mean(L2_errors):.6e}")

    # ====================== ОШИБКИ ДЛЯ p ======================
    p_true = P(tt)
    p_true_inner = p_true[1:]
    L2_p_raw = np.sqrt(np.sum((p_true_inner - pr)**2) /np.sum(p_true_inner**2))
    L2_p_sg = np.sqrt(np.sum((p_true_inner - pr_smooth_sg)**2) /np.sum(p_true_inner**2))
    L2_p_g = np.sqrt(np.sum((p_true_inner - pr_smooth_g)**2) /np.sum(p_true_inner**2))
    L2_p_mix = np.sqrt(np.sum((p_true_inner - pr_smooth)**2) /np.sum(p_true_inner**2))

    print("\n===== Ошибки для p(t) =====")
    print(f"SG окно = {WINDOW}, порядок = {POLY}")
    print(f"Gaussian sigma = {SIGMA_G}")

    print(f"Без фильтра : {100*L2_p_raw:.3f}%")
    print(f"SG          : {100*L2_p_sg:.3f}%")
    print(f"Gaussian    : {100*L2_p_g:.3f}%")
    print(f"SG+Gaussian : {100*L2_p_mix:.3f}%")
    rows.append((M, tau, np.max(L2_errors), np.mean(L2_errors), L2_p_mix))
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(tt, phi_n,  label=r'$\phi(t)$')
    ax.set_xlabel('t' , fontsize=16); ax.set_ylabel(r'$\phi$' , fontsize=16)
    ax.tick_params(labelsize=14); ax.legend(fontsize=16); ax.grid(); fig.tight_layout()
    fig.savefig(RES_DIR + 'delta_'+str(int(DELTA*100)) + '_' + str(M) + '_' +'phi'+'.png', dpi=300)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(tt[1:], p_true[1:],   label=r'$P(t)$')
    ax.plot(tt[1:], pr_smooth,   label=r'$p^j$')
    ax.set_xlabel('t' , fontsize=16); ax.set_ylabel(r'$p$' , fontsize=16); 
    ax.tick_params(labelsize=14); ax.legend(fontsize=16); ax.grid(); fig.tight_layout()
    fig.savefig(RES_DIR + 'delta_'+str(int(DELTA*100)) + '_' + str(M) + '_' + 'p' +'.png', dpi=300)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(tt[1:], (p_true_inner  - pr_smooth)**2 / p_true_inner**2, label=r'$P(t)-p^j$')
    ax.set_xlabel('t', fontsize=16); ax.set_ylabel(r'$P - p^j$', fontsize=16)
    ax.tick_params(labelsize=14); ax.legend(fontsize=16); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(RES_DIR + 'delta_'+str(int(DELTA*100)) + '_' + str(M) + '_' + 'P_p'+'.png', dpi=300)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(tt, L2_errors, label=r'$Y - y^j$')
    ax.set_xlabel('t', fontsize=16); ax.set_ylabel(r'$Y - y^j$', fontsize=16)
    ax.tick_params(labelsize=14); ax.legend(fontsize=16); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(RES_DIR + 'delta_'+str(int(DELTA*100)) + '_' + str(M) + '_' + 'Y_y' +'.png', dpi=300)
    
    
print(f"\n{'M':>6} {'tau':>10} {'max L2_u':>12} {'mean L2_u':>12} {'L2_p':>12} {'ord_u':>8} {'ord_p':>8}")
for i, (M, tau, mu, au, lp) in enumerate(rows):
    if i == 0:
        ou = op = "—"
    else:
        r = np.log(rows[i-1][0] / M)  # log(M_prev/M_curr) < 0, ratio of tau
        ou = f"{np.log(rows[i-1][2] / mu) / np.log(rows[i][0] / rows[i-1][0]):.2f}"
        op = f"{np.log(rows[i-1][4] / lp) / np.log(rows[i][0] / rows[i-1][0]):.2f}"
    print(f"{M:>6} {tau:>10.2e} {mu:>12.4e} {au:>12.4e} {lp:>12.4e} {ou:>8} {op:>8}")