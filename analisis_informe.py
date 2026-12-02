"""
Análisis de los ensayos de enfriamiento de la barra de cobre (2ahora, 3ahora).
Genera todas las figuras y los números del informe a partir de los datos
originales (datos/*.csv), sin modificarlos.

Uso:  python3 analisis_informe.py        (escribe figuras/ y resultados.json)
"""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- parámetros
# Parámetros de la barra: se leen de config.py (el mismo que usan adquirir.py y analisis.py)
import config as CFG
C = CFG.BARRA["masa_kg"] * CFG.CP                  # J/K  (0.2240 kg x 385 J/(kg K) = 86.24 J/K)
U_C_REL = float(np.hypot(CFG.BARRA["u_masa_kg"] / CFG.BARRA["masa_kg"], CFG.U_CP_RELATIVA))
RHO, CP, K = CFG.RHO, CFG.CP, CFG.K
ALPHA = K / (RHO * CP)              # m^2/s
L = CFG.BARRA["largo_m"]            # m
XS = np.array(CFG.POSICIONES_CM) / 100
A_MET = CFG.BARRA["masa_kg"] / (RHO * L)                     # área de metal (de la masa), como modelos.py
A_S = np.pi * CFG.BARRA["diametro_m"] * L + 2 * A_MET        # superficie expuesta (lateral + 2 caras)
U_SENSOR = 0.5                      # K, exactitud del LM35 a 25 °C (hoja de datos)
U_DHT = 2.0                         # K, exactitud del DHT11 (hoja de datos)
U_MEDIA = U_SENSOR / np.sqrt(5)     # K, promedio de 5 sensores con errores de calibración independientes
NREPOSO = {"2ahora": 12, "3ahora": 26}   # muestras iniciales con la barra en reposo
T_CORTE = {"2ahora": 1864.0, "3ahora": None}  # salto eléctrico en A a t=1865 s
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GRIS = "#666666"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.bbox": "tight"})
R = {}

# ---------------------------------------------------------------- utilidades
def carga(ruta):
    filas, marcas = [], []
    for l in open(ruta, encoding="utf-8"):
        if l.startswith("# MARCA"):
            d = dict(kv.split("=") for kv in l.strip().split(",")[1:])
            marcas.append(int(d["id"]))
        elif l[:1].isdigit():
            p = l.strip().split(",")
            filas.append([float(x) for x in p[:15]])
    a = np.array(filas)
    return dict(t=a[:, 2] / 1000, T=a[:, 9:14], Ta=a[:, 14], marcas=marcas)

def suav(x, n):
    xp = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(xp, np.ones(n) / n, "valid")

def concentrado(t, Tinf, T0, tau):
    """C dT/dt = -H (T - Tinf), Tinf lineal entre muestras; solución exacta por paso."""
    h = t[1] - t[0]; e = np.exp(-h / tau)
    a = Tinf[:-1]; b = np.diff(Tinf) / h
    u = a * (1 - e) + b * h - b * tau * (1 - e)
    T, _ = lfilter([1.0], [1.0, -e], u, zi=[e * T0])
    return np.concatenate([[T0], T])

def retardo(Tv, tau_s, Ts0, h=1.0):
    """sensor de primer orden tau_s dTs/dt = T - Ts (Euler implícito)."""
    if tau_s <= 0: return Tv
    a = h / (tau_s + h)
    y, _ = lfilter([a], [1, -(1 - a)], Tv[1:], zi=[(1 - a) * Ts0])
    return np.concatenate([[Ts0], y])

def extension(t, Tinf, T0, H0, beta):
    """C dT/dt = -H0 (1 + beta*theta) theta, RK4 con paso de muestreo."""
    T = np.empty_like(t); T[0] = T0; h = t[1] - t[0]
    f = lambda T, Ti: -(H0 / C) * (1 + beta * (T - Ti)) * (T - Ti)
    for i in range(len(t) - 1):
        Ti0, Ti1 = Tinf[i], Tinf[i + 1]; Tm = 0.5 * (Ti0 + Ti1); y = T[i]
        k1 = f(y, Ti0); k2 = f(y + h / 2 * k1, Tm); k3 = f(y + h / 2 * k2, Tm); k4 = f(y + h * k3, Ti1)
        T[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return T

# ---------------------------------------------------------------- modelo 1D
def matriz_cn(N, dx, dt, beta, th=0.5):
    """bandas de M = I - th*dt*Lh (Neumann con nodo fantasma)."""
    r = ALPHA * dt / dx**2
    ab = np.zeros((3, N))
    ab[1, :] = 1 + th * (2 * r + beta * dt)
    ab[0, 1:] = -th * r; ab[2, :-1] = -th * r
    ab[0, 1] = -2 * th * r; ab[2, -2] = -2 * th * r
    return ab, r

def aplicar_L(T, r):
    LT = np.empty_like(T)
    LT[1:-1] = r * (T[:-2] - 2 * T[1:-1] + T[2:])
    LT[0] = 2 * r * (T[1] - T[0]); LT[-1] = 2 * r * (T[-2] - T[-1])
    return LT

def modelo_1d(Tinit, Tinf_fun, beta, t_fin, dt, N, guardar=None, th=0.5):
    """Crank-Nicolson (th=1/2). Tinit: valores en los N nodos. Devuelve tiempos y T(x,t)."""
    dx = L / (N - 1); ab, r = matriz_cn(N, dx, dt, beta, th)
    T = Tinit.copy(); n = int(round(t_fin / dt)); out_t = [0.0]; out = [T.copy()]
    for k in range(n):
        t0, t1 = k * dt, (k + 1) * dt
        Ti = th * Tinf_fun(t1) + (1 - th) * Tinf_fun(t0)
        b = T + (1 - th) * (aplicar_L(T, r) - beta * dt * T) + beta * dt * Ti
        T = solve_banded((1, 1), ab, b)
        if guardar is None or (k + 1) % guardar == 0:
            out_t.append(t1); out.append(T.copy())
    return np.array(out_t), np.array(out)

# ---------------------------------------------------------------- datos
E = {}
for n in ["2ahora", "3ahora"]:
    ruta = f"datos/{n}.csv" if os.path.exists(f"datos/{n}.csv") else f"{n}.csv"   # datos/ o raíz
    d = carga(ruta); i0 = d["marcas"][0]
    t = d["t"][i0:] - d["t"][i0]; T = d["T"][i0:]; Ta = d["Ta"][i0:]
    if T_CORTE[n]:
        m = t < T_CORTE[n]; t, T, Ta = t[m], T[m], Ta[m]
    nr = NREPOSO[n]
    E[n] = dict(full=d, t=t, T=T, Ta=Ta, Tm=T.mean(1), rep=d["T"][:nr], Ta_rep=d["Ta"][:nr],
                t_marca=float(d["t"][i0]), marcas=[float(d["t"][j]) for j in d["marcas"]])
    R[n] = dict(muestras=len(d["t"]), duracion_min=float(d["t"][-1] / 60), t_marca_s=E[n]["t_marca"],
                marcas_s=E[n]["marcas"], dur_enfr_s=float(t[-1]),
                theta0=float(E[n]["Tm"][0] - Ta[0]), Ta_min=float(Ta.min()), Ta_max=float(Ta.max()))

# ---------------------------------------------------------------- reposo: corrimiento y ruido
dl = []
for n in E:
    rep, tar = E[n]["rep"], E[n]["Ta_rep"]
    delta = rep.mean(1) - tar
    R[n]["reposo"] = dict(n=len(rep), Ti=rep.mean(0).round(3).tolist(), sd=rep.std(0, ddof=1).round(3).tolist(),
                          Tmedia=float(rep.mean()), Ta=float(tar.mean()), delta=float(delta.mean()),
                          sd_delta=float(delta.std(ddof=1)), dev_media=(rep.mean(0) - rep.mean()).round(3).tolist())
    dl.append(delta.mean())
    # ruido de alta frecuencia en el enfriamiento (residuo a media móvil de 61 s)
    t, T = E[n]["t"], E[n]["T"]; m = (t > 300) & (t < 900)
    R[n]["ruido_canal"] = [float((T[m, i] - suav(T[:, i], 61)[m]).std()) for i in range(5)]
    R[n]["ruido_media"] = float((E[n]["Tm"][m] - suav(E[n]["Tm"], 61)[m]).std())
DELTA = float(np.mean(dl)); U_DELTA = float(abs(dl[0] - dl[1]) / 2 + 0.1)
R["delta"] = DELTA; R["u_delta"] = U_DELTA

# ---------------------------------------------------------------- ajustes concentrados
def ajuste_conc(n, delta=0.0, t_ini=0.0, tau_s=0.0):
    e = E[n]; m = e["t"] >= t_ini; t = e["t"][m] - t_ini; y = e["Tm"][m]; Ti = e["Ta"][m] + delta
    def mod(p): return retardo(concentrado(t, Ti, p[0], p[1]), tau_s, y[0])
    r = least_squares(lambda p: mod(p) - y, [y[0], 800.0], bounds=([0, 50], [200, 1e5]))
    return dict(T0=r.x[0], tau=r.x[1], H=C / r.x[1], res=r.fun, mod=mod(r.x), t=t, y=y, Ti=Ti, m=m)

def bootstrap_H(fit, nb=300, bl=500, seed=1):
    rng = np.random.default_rng(seed); res = fit["res"]; n = len(res); Hs = []
    for _ in range(nb):
        idx = np.concatenate([np.arange(s, s + bl) for s in rng.integers(0, n - bl, n // bl + 1)])[:n]
        y = fit["mod"] + res[idx]
        r = least_squares(lambda p: concentrado(fit["t"], fit["Ti"], p[0], p[1]) - y,
                          [fit["T0"], fit["tau"]], bounds=([0, 50], [200, 1e5]))
        Hs.append(C / r.x[1])
    return float(np.std(Hs, ddof=1))

def prediccion(n, H, T0, delta=0.0, t_ini=0.0):
    e = E[n]; m = e["t"] >= t_ini; t = e["t"][m] - t_ini
    p = concentrado(t, e["Ta"][m] + delta, T0, C / H); err = p - e["Tm"][m]
    return dict(t=t, p=p, err=err, rmse=float(np.sqrt(np.mean(err**2))), sesgo=float(err.mean()),
                maxabs=float(np.abs(err).max()))

AJ = {}
for lab, dlt in [("sin", 0.0), ("con", DELTA)]:
    fa = ajuste_conc("2ahora", dlt); fb = ajuste_conc("3ahora", dlt); fb5 = ajuste_conc("3ahora", dlt, 300)
    ub = bootstrap_H(fa); ubb = bootstrap_H(fb)
    pr = prediccion("3ahora", fa["H"], E["3ahora"]["Tm"][0], dlt)
    pr5 = prediccion("3ahora", fa["H"], E["3ahora"]["Tm"][E["3ahora"]["t"] >= 300][0], dlt, 300)
    AJ[lab] = dict(A=fa, B=fb, pred=pr, pred5=pr5)
    R[f"conc_{lab}"] = dict(H_A=fa["H"], tau_A=fa["tau"], uH_A_boot=ub, rms_A=float(np.sqrt(np.mean(fa["res"]**2))),
                           H_B=fb["H"], tau_B=fb["tau"], uH_B_boot=ubb, rms_B=float(np.sqrt(np.mean(fb["res"]**2))),
                           H_B300=fb5["H"], pred_rmse=pr["rmse"], pred_sesgo=pr["sesgo"], pred_max=pr["maxabs"],
                           pred300_rmse=pr5["rmse"], pred300_sesgo=pr5["sesgo"])
# corrimiento libre (para ver si los datos lo piden)
for n in E:
    e = E[n]; t = e["t"]; y = e["Tm"]; Ti = e["Ta"]
    r = least_squares(lambda p: concentrado(t, Ti + p[2], p[0], p[1]) - y, [y[0], 800, 1.0])
    J = r.jac; s2 = np.sum(r.fun**2) / (len(y) - 3); cov = np.linalg.inv(J.T @ J) * s2
    R[n]["delta_libre"] = dict(T0=r.x[0], H=C / r.x[1], delta=r.x[2], corr_tau_delta=float(cov[1, 2] / np.sqrt(cov[1, 1] * cov[2, 2])))
# sensibilidad a la elección de ventana inicial
R["H_A_tini"] = {str(ti): ajuste_conc("2ahora", 0.0, ti)["H"] for ti in [0, 120, 300, 600]}
R["H_A_tini_con"] = {str(ti): ajuste_conc("2ahora", DELTA, ti)["H"] for ti in [0, 120, 300, 600]}
# T_amb constante en vez de la serie
fA_c = least_squares(lambda p: concentrado(E["2ahora"]["t"], np.full(len(E["2ahora"]["t"]), E["2ahora"]["Ta"].mean()), p[0], p[1]) - E["2ahora"]["Tm"], [36, 800])
R["H_A_Tamb_const"] = C / fA_c.x[1]
# condición inicial fija en el exceso de resumen.txt (15.3 K): reproduce H = 0.110
e = E["2ahora"]; T0r = e["Ta"][0] + 15.3
r = least_squares(lambda p: concentrado(e["t"], e["Ta"], T0r, p[0]) - e["Tm"], [800])
R["H_A_T0_153"] = C / r.x[0]
# ajuste conjunto A+B (H común, T0 propios)
def conjunto(dlt, t_iniB=0.0):
    a, b = E["2ahora"], E["3ahora"]; mb = b["t"] >= t_iniB
    def f(p):
        return np.concatenate([concentrado(a["t"], a["Ta"] + dlt, p[0], p[2]) - a["Tm"],
                               concentrado(b["t"][mb] - t_iniB, b["Ta"][mb] + dlt, p[1], p[2]) - b["Tm"][mb]])
    r = least_squares(f, [36, 55, 800]); return C / r.x[2], float(np.sqrt(np.mean(r.fun**2)))
R["conjunto_sin"] = conjunto(0.0); R["conjunto_con"] = conjunto(DELTA); R["conjunto_con_B300"] = conjunto(DELTA, 300)

# ---------------------------------------------------------------- ventanas
VENT = [(0, 600), (600, 1200), (1200, 1800)]
R["ventanas"] = {}
for n in E:
    for lab, dlt in [("sin", 0.0), ("con", DELTA)]:
        lst = []
        for a, b in VENT:
            e = E[n]; m = (e["t"] >= a) & (e["t"] < b); t = e["t"][m] - a; y = e["Tm"][m]; Ti = e["Ta"][m] + dlt
            r = least_squares(lambda p: concentrado(t, Ti, p[0], p[1]) - y, [y[0], 800])
            J = r.jac; s2 = np.sum(r.fun**2) / (len(y) - 2); cov = np.linalg.inv(J.T @ J) * s2
            # corrección por autocorrelación de residuos: factor sqrt(n/n_ef)
            res = r.fun - r.fun.mean(); ac = np.correlate(res, res, "full")[len(res) - 1:] / np.sum(res**2)
            kmax = np.argmax(ac < 0) if np.any(ac < 0) else len(ac); fac = 1 + 2 * ac[1:kmax].sum()
            uH = C / r.x[1]**2 * np.sqrt(cov[1, 1] * fac)
            lst.append([a + 300, float((y - Ti).mean()), float(C / r.x[1]), float(uH)])
        R["ventanas"][f"{n}_{lab}"] = lst

# ---------------------------------------------------------------- extensión H = H0 (1 + beta theta)
def ajuste_ext(ns, dlt):
    def f(p):
        out = []
        for j, n in enumerate(ns):
            e = E[n]; out.append(extension(e["t"], e["Ta"] + dlt, p[2 + j], p[0], p[1]) - e["Tm"])
        return np.concatenate(out)
    p0 = [0.09, 0.01] + [E[n]["Tm"][0] for n in ns]
    r = least_squares(f, p0, bounds=([0, -0.2] + [0] * len(ns), [1, 1] + [200] * len(ns)))
    J = r.jac; s2 = np.sum(r.fun**2) / (len(r.fun) - len(p0)); cov = np.linalg.inv(J.T @ J) * s2
    return dict(H0=r.x[0], beta=r.x[1], uH0=np.sqrt(cov[0, 0]), ubeta=np.sqrt(cov[1, 1]),
                corr=cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), T0=r.x[2:], rms=float(np.sqrt(np.mean(r.fun**2))))
EXT = {}
for lab, dlt in [("sin", 0.0), ("con", DELTA)]:
    xa = ajuste_ext(["2ahora"], dlt); xab = ajuste_ext(["2ahora", "3ahora"], dlt)
    b = E["3ahora"]; pb = extension(b["t"], b["Ta"] + dlt, b["Tm"][0], xa["H0"], xa["beta"]); err = pb - b["Tm"]
    EXT[lab] = dict(A=xa, AB=xab, predB=pb)
    R[f"ext_{lab}"] = dict(A={k: (v.tolist() if hasattr(v, "tolist") else float(v)) for k, v in xa.items()},
                          AB={k: (v.tolist() if hasattr(v, "tolist") else float(v)) for k, v in xab.items()},
                          pred_rmse=float(np.sqrt(np.mean(err**2))), pred_sesgo=float(err.mean()))
    # efecto del factor (1+beta*theta) en el rango medido
    R[f"ext_{lab}"]["factor_15K"] = float(1 + xa["beta"] * 15)

# ---------------------------------------------------------------- retardo de los sensores
R["retardo"] = {}
for ts in [0, 5, 10, 20, 30, 60]:
    R["retardo"][str(ts)] = ajuste_conc("2ahora", 0.0, 0.0, ts)["H"]
e = E["2ahora"]
def f_ts(p): return retardo(concentrado(e["t"], e["Ta"], p[0], p[1]), p[2], e["Tm"][0]) - e["Tm"]
r = least_squares(f_ts, [36, 800, 10], bounds=([0, 50, 0], [200, 1e5, 300]))
R["retardo_libre"] = dict(tau_s=float(r.x[2]), H=float(C / r.x[1]))

# ---------------------------------------------------------------- ganancias aparentes de cada sensor
R["ganancias"] = {}
for n in E:
    e = E[n]; m = e["t"] >= 600; th = e["Tm"][m] - e["Ta"][m] - DELTA; g = []   # desde 10 min
    for i in range(5):
        yi = e["T"][m, i] - e["Ta"][m] - DELTA; A_ = np.vstack([th, np.ones_like(th)]).T
        s, c0 = np.linalg.lstsq(A_, yi, rcond=None)[0]; g.append([float(s), float(c0)])
    R["ganancias"][n] = g

# ---------------------------------------------------------------- verificación numérica
H_ref = R["conc_sin"]["H_A"]; beta_ref = H_ref / C; dT0 = 10.0; tfin = 800.0
def exacta(x, t, n=1): return dT0 * np.cos(n * np.pi * x / L) * np.exp(-(ALPHA * (n * np.pi / L)**2 + beta_ref) * t)
ref_dx = []
for N in [11, 21, 41, 81]:
    x = np.linspace(0, L, N); _, TT = modelo_1d(dT0 * np.cos(np.pi * x / L), lambda s: 0.0, beta_ref, tfin, 0.05, N, guardar=16000)
    ref_dx.append([N, L / (N - 1), 0.05, float(np.abs(TT[-1] - exacta(x, tfin)).max())])
ref_dt = []
N = 41; x = np.linspace(0, L, N); dx = L / (N - 1)
lam_h = -(2 * ALPHA / dx**2) * (1 - np.cos(np.pi * dx / L)) - beta_ref    # autovalor discreto exacto
for dt in [40.0, 20.0, 10.0, 5.0]:
    _, TT = modelo_1d(dT0 * np.cos(np.pi * x / L), lambda s: 0.0, beta_ref, tfin, dt, N, guardar=int(tfin / dt))
    ex_sd = dT0 * np.cos(np.pi * x / L) * np.exp(lam_h * tfin)
    ref_dt.append([N, dx, dt, float(np.abs(TT[-1] - ex_sd).max())])
for tab in (ref_dx, ref_dt):
    for i in range(1, len(tab)): tab[i].append(float(np.log2(tab[i - 1][3] / tab[i][3])))
    tab[0].append(None)
R["ref_dx"] = ref_dx; R["ref_dt"] = ref_dt
# modo n=0 (uniforme) frente al concentrado, con el T_amb real del ensayo A
e = E["2ahora"]; Tinf_f = lambda s: np.interp(s, e["t"], e["Ta"])
N = 41; tt1, TT = modelo_1d(np.full(N, e["Tm"][0]), Tinf_f, beta_ref, float(e["t"][-1]), 1.0, N)
Tc = concentrado(e["t"], e["Ta"], e["Tm"][0], C / H_ref)
R["dif_1d_conc_uniforme"] = float(np.abs(TT[:len(Tc)] - Tc[:, None]).max())

# ---------------------------------------------------------------- modelo 1D con el perfil medido
def ic_1d(n, N):
    e = E[n]; x = np.linspace(0, L, N); return x, np.interp(x, XS, e["T"][0])
def mod_1d(n, H, shift, N=41, dt=1.0, kfac=1.0):
    global ALPHA
    a0 = ALPHA; ALPHA = a0 * kfac
    e = E[n]; x, T0 = ic_1d(n, N)
    tt, TT = modelo_1d(T0 + shift, lambda s: np.interp(s, e["t"], e["Ta"]), H / C, float(e["t"][-1]), dt, N)
    ALPHA = a0
    js = [int(round(xx / (L / (N - 1)))) for xx in XS]
    return tt, TT[:, js]
def f1d(p):
    tt, Ts = mod_1d("2ahora", p[0], p[1]); return Ts.mean(1)[:len(E["2ahora"]["t"])] - E["2ahora"]["Tm"]
r = least_squares(f1d, [0.097, 0.0]); H1d = float(r.x[0]); sh1d = float(r.x[1])
ttB, TsB = mod_1d("3ahora", H1d, 0.0)
errB1 = TsB.mean(1)[:len(E["3ahora"]["t"])] - E["3ahora"]["Tm"]
R["oned"] = dict(H=H1d, shift=sh1d, rms=float(np.sqrt(np.mean(r.fun**2))),
                 pred_rmse=float(np.sqrt(np.mean(errB1**2))), pred_sesgo=float(errB1.mean()))
# sensibilidad a k: k x 0.5 y x 2
ttA, TsA = mod_1d("2ahora", H1d, sh1d)
sens = {}
for kf in [0.5, 2.0]:
    _, Tk = mod_1d("2ahora", H1d, sh1d, kfac=kf); sens[str(kf)] = float(np.abs(Tk.mean(1) - TsA.mean(1)).max())
    sens[str(kf) + "_t>300"] = float(np.abs((Tk - TsA)[300:]).max())
R["sens_k"] = sens
# tiempo para que la diferencia máxima entre sensores del modelo baje a 0.1 K
difm = TsA.max(1) - TsA.min(1); R["t_unif_1d"] = float(ttA[np.argmax(difm < 0.1)])
R["dif_1d_t"] = {str(tq): float(difm[int(tq)]) for tq in [120, 300, 600]}
R["tau_modo1"] = float(1 / (ALPHA * (np.pi / L)**2))
R["Bi_transversal_impl"] = None  # requiere D medido; se informa en el texto con D implícito

# ---------------------------------------------------------------- local H y aire acondicionado
for n in E:
    e = E[n]; Tm = suav(e["Tm"], 241); Ta = suav(e["Ta"], 241)
    e["Hloc"] = -C * np.gradient(Tm, e["t"]) / (Tm - Ta - DELTA); e["Tas"] = Ta
    m = (e["t"] > 300) & (e["t"] < e["t"][-1] - 150)
    R[n]["Hloc_p"] = np.percentile(e["Hloc"][m], [10, 50, 90]).tolist()


# ================================================================ FIGURAS
os.makedirs("figuras", exist_ok=True)
def guarda(fig, nombre): fig.savefig(f"figuras/{nombre}.pdf"); plt.close(fig)

# --- F1: registros completos
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, n, tit in zip(axs, E, ["Ensayo A", "Ensayo B"]):
    d = E[n]["full"]; tm = E[n]["t_marca"]; tx = (d["t"] - tm) / 60
    for i in range(5):
        ax.plot(tx, d["T"][:, i], color=COL[i], lw=0.7, label=f"T{i+1} (x={XS[i]*100:g} cm)")
        k = slice(30 * i, None, 240)          # barras de error cada 4 min, desfasadas entre sensores
        ax.errorbar(tx[k], d["T"][k, i], yerr=U_SENSOR, fmt="none", ecolor=COL[i], elinewidth=0.6, capsize=1.5)
    ax.plot(tx, d["Ta"], color="k", ls="--", lw=0.8, label="ambiente (DHT11)")
    k = slice(0, None, 240)
    ax.errorbar(tx[k], d["Ta"][k], yerr=U_DHT, fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
    ax.axvline(0, color=GRIS, lw=0.6); ax.set_title(tit, fontsize=8); ax.set_xlabel("t desde la marca [min]")
    if T_CORTE[n]: ax.axvline(T_CORTE[n] / 60, color=GRIS, lw=0.6, ls=":")
axs[0].set_ylabel("T [°C]")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=6, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1)); guarda(fig, "f1_registros")

# --- F2: verificación
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
a = np.array([r_[:4] for r_ in ref_dx], float); axs[0].loglog(a[:, 1] * 100, a[:, 3], "o-", color=COL[0], ms=4)
axs[0].loglog(a[:, 1] * 100, a[0, 3] * (a[:, 1] / a[0, 1])**2, ":", color=GRIS, label="pendiente 2")
axs[0].set_xlabel("Δx [cm]"); axs[0].set_ylabel("error máximo [K]"); axs[0].legend(fontsize=6)
b = np.array([r_[:4] for r_ in ref_dt], float); axs[1].loglog(b[:, 2], b[:, 3], "o-", color=COL[0], ms=4)
axs[1].loglog(b[:, 2], b[0, 3] * (b[:, 2] / b[0, 2])**2, ":", color=GRIS, label="pendiente 2")
axs[1].set_xlabel("Δt [s]"); axs[1].legend(fontsize=6)
axs[2].plot(tt1[:len(Tc)] / 60, (TT[:len(Tc)].mean(1) - Tc) * 1e6, color=COL[1])
axs[2].set_xlabel("t [min]"); axs[2].set_ylabel("1D − concentrado [µK]")
axs[2].set_title("condición inicial uniforme", fontsize=7)
fig.tight_layout(); guarda(fig, "f2_verificacion")

# --- F3: ajuste A y predicción B (sin y con corrimiento)
U_RES = float(np.hypot(U_MEDIA, U_DELTA)); R["U_RES"] = U_RES; R["U_MEDIA"] = float(U_MEDIA)
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col")
for j, n in enumerate(E):
    e = E[n]
    k = slice(0, None, 60)
    axs[0, j].errorbar(e["t"][k] / 60, e["Tm"][k], yerr=U_MEDIA, fmt="o", color="#888888", ms=1.8, elinewidth=0.6,
                       capsize=0, label="medido (media de 5 sensores, cada 60 s)", zorder=1)
    for lab, c, ls in [("sin", COL[0], "-"), ("con", COL[2], "--")]:
        aj = AJ[lab]; nom = "sin corrimiento" if lab == "sin" else f"con corrimiento δ={DELTA:.2f} K"
        y = aj["A"]["mod"] if n == "2ahora" else aj["pred"]["p"]
        axs[0, j].plot(e["t"] / 60, y, color=c, ls=ls, label=nom)
        th = e["Tm"] - e["Ta"]
        axs[1, j].plot(e["t"] / 60, y - e["Tm"], color=c, ls=ls, lw=0.8)
    pe = EXT["sin"]["predB"] if n == "3ahora" else extension(e["t"], e["Ta"], EXT["sin"]["A"]["T0"][0], EXT["sin"]["A"]["H0"], EXT["sin"]["A"]["beta"])
    axs[0, j].plot(e["t"] / 60, pe, color=COL[1], ls="-.", label="extensión H0(1+βθ)")
    axs[1, j].plot(e["t"] / 60, pe - e["Tm"], color=COL[1], ls="-.", lw=0.8)
    axs[1, j].axhline(0, color="k", lw=0.5); axs[1, j].set_xlabel("t desde la marca [min]")
    if n == "3ahora":   # predicción reiniciada en t = 300 s con la T medida en ese instante
        p5 = AJ["con"]["pred5"]
        axs[0, j].plot((p5["t"] + 300) / 60, p5["p"], color=COL[3], ls=":", lw=1.4, label="con δ, reiniciada en t = 300 s")
        axs[1, j].plot((p5["t"] + 300) / 60, p5["err"], color=COL[3], ls=":", lw=1.0)
    axs[1, j].axhspan(-2 * U_RES, 2 * U_RES, color="#eeeeee", zorder=0)
axs[0, 0].set_title("A: ajuste", fontsize=8); axs[0, 1].set_title("B: predicción con el H de A (sin reajustar)", fontsize=8)
axs[0, 0].set_ylabel("T [°C]"); axs[1, 0].set_ylabel("modelo − medido [K]"); axs[0, 0].legend(fontsize=6)
axs[0, 1].legend(fontsize=6)
fig.tight_layout(); guarda(fig, "f3_ajuste_prediccion")

# --- F4: ventanas + H local y ambiente
fig = plt.figure(figsize=(7.2, 4.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
ax = fig.add_subplot(gs[0, 0])
for n, c, nom in [("2ahora", COL[0], "A"), ("3ahora", COL[1], "B")]:
    for lab, mk, fc in [("sin", "o", c), ("con", "s", "white")]:
        v = np.array(R["ventanas"][f"{n}_{lab}"])
        ax.errorbar(v[:, 1] - (DELTA if lab == "con" else 0), v[:, 2], yerr=v[:, 3], fmt=mk, color=c, mfc=fc, ms=5, capsize=2,
                    label=f"{nom}, " + ("θ con T_amb del DHT11" if lab == "sin" else f"θ corregido (δ={DELTA:.2f} K)"))
ax.set_xlabel("exceso medio de la ventana [K]"); ax.set_ylabel("H [W/K]"); ax.legend(fontsize=5.5)
ax.set_title("H por ventanas de 10 min", fontsize=8)
ax = fig.add_subplot(gs[0, 1])
for n, c in [("2ahora", COL[0]), ("3ahora", COL[1])]:
    e = E[n]; m = (e["t"] > 120) & (e["t"] < e["t"][-1] - 120) & (suav(e["Tm"], 241) - e["Tas"] - DELTA > 2)
    ax.plot(e["t"][m] / 60, e["Hloc"][m], color=c, label="A" if n == "2ahora" else "B")
ax.set_ylabel("H local (4 min, θ corregido) [W/K]"); ax.legend(fontsize=6); ax.set_title("H instantáneo", fontsize=8)
ax2 = fig.add_subplot(gs[1, 1], sharex=ax)
for n, c in [("2ahora", COL[0]), ("3ahora", COL[1])]:
    e = E[n]; ax2.plot(e["t"] / 60, e["Ta"], color=c, lw=0.5, alpha=0.5); ax2.plot(e["t"] / 60, e["Tas"], color=c)
ax2.set_ylabel("T_amb DHT11 [°C]"); ax2.set_xlabel("t desde la marca [min]")
ax3 = fig.add_subplot(gs[1, 0])
for lab, c in [("sin", COL[0]), ("con", COL[2])]:
    ax3.plot([0, 5, 10, 20, 30, 60], [R["retardo"][str(s)] for s in [0, 5, 10, 20, 30, 60]], "o-", color=COL[4], ms=3) if lab == "sin" else None
ax3.set_xlabel("τ_s supuesto [s]"); ax3.set_ylabel("H ajustado en A [W/K]"); ax3.set_title("efecto del retardo del sensor", fontsize=8)
fig.tight_layout(); guarda(fig, "f4_ventanas_ambiente")

# --- F5: sensores: cocientes y diferencias frente al 1D
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True)
for j, n in enumerate(E):
    e = E[n]; th = e["Tm"] - e["Ta"] - DELTA
    tt, Ts = (ttA, TsA) if n == "2ahora" else (ttB, TsB)
    Ts = Ts[:len(e["t"])]
    for i in range(5):
        rr = (e["T"][:, i] - e["Ta"] - DELTA) / th
        axs[0, j].plot(e["t"] / 60, suav(rr, 31), color=COL[i], label=f"T{i+1}")
        axs[0, j].plot(e["t"] / 60, (Ts[:, i] - e["Ta"] - DELTA) / (Ts.mean(1) - e["Ta"] - DELTA), color=COL[i], ls=":", lw=0.8)
    axs[1, j].axhspan(-2 * np.sqrt(2) * U_SENSOR, 2 * np.sqrt(2) * U_SENSOR, color="#eeeeee", zorder=0)
    for i, (p, q) in enumerate([(0, 1), (1, 2), (2, 3), (3, 4)]):
        axs[1, j].plot(e["t"] / 60, suav(e["T"][:, p] - e["T"][:, q], 31), color=COL[i], label=f"T{p+1}−T{q+1}")
        axs[1, j].plot(e["t"] / 60, Ts[:, p] - Ts[:, q], color=COL[i], ls=":", lw=0.8)
    axs[1, j].set_xlabel("t desde la marca [min]"); axs[0, j].set_ylim(0.4, 1.5)
    axs[0, j].set_title(("A" if n == "2ahora" else "B") + ": sólido = medido, punteado = modelo 1D", fontsize=7)
axs[0, 0].set_ylabel("(T_i − T_∞)/θ"); axs[1, 0].set_ylabel("diferencia entre vecinos [K]")
axs[0, 1].legend(fontsize=6, ncol=5); axs[1, 1].legend(fontsize=6, ncol=2)
fig.tight_layout(); guarda(fig, "f5_sensores")
json.dump(R, open("resultados.json", "w"), indent=1, default=float)
