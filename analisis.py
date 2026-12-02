"""
analisis.py  -  De los archivos medidos al coeficiente de pérdidas H.

    python analisis.py          analiza los archivos indicados en config.py
    python analisis.py --demo   genera datos de PRUEBA (inventados) y los analiza

El programa avanza por pasos e imprime qué hace en cada uno:
   1. leer los archivos de los ensayos
   2. calibración entre sensores (mesetas)           -> T_corregida = a T + b
   3. retardo de cada sensor (escalones)             -> tau
   4. preparar los ensayos: t = 0 en la marca, exceso theta = T_media - T_amb
   5. estimación rápida: pendiente de ln(theta)      -> H aproximado
   6. AJUSTE de H con el ensayo A (concentrado y 1D, con y sin retardo)
   7. PREDICCIÓN del ensayo B con el H de A (sin reajustar)
   8. ¿un solo H alcanza? ventanas temporales y extensión H = H0 (1 + beta theta)
   9. gradientes entre sensores y ¿cuándo aporta algo el modelo 1D?
  10. figuras y resumen (carpetas figuras/ y resultados/)
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import modelos as M

SALIDA = {"res": "resultados", "fig": "figuras"}
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]


def titulo(n, texto):
    print(f"\n=== PASO {n}: {texto} ===")


# ===========================================================================
# Herramientas
# ===========================================================================
def leer(ruta):
    """Lee un archivo de adquirir.py. Devuelve t [s], T [n, sensores], Tamb,
    las marcas y las muestras perdidas."""
    if not os.path.exists(ruta) and os.path.exists(os.path.basename(ruta)):
        ruta = os.path.basename(ruta)          # CAMBIO: acepta los datos en la raíz del repositorio
    if not os.path.exists(ruta):
        sys.exit(f"No existe el archivo {ruta}. Revisar los nombres en config.py.")
    cols, filas, marcas, meta = None, [], [], {}
    with open(ruta, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith("# MARCA,"):
                d = dict(p.split("=", 1) for p in ln[8:].split(",") if "=" in p)
                marcas.append(int(d["t_ms"]) / 1000)
            elif ln.startswith("#"):
                if ":" in ln:
                    k, v = ln[1:].split(":", 1)
                    meta[k.strip()] = v.strip()
            elif cols is None:
                cols = ln.split(",")
            else:
                p = ln.split(",")
                if len(p) == len(cols):
                    filas.append([float(v) for v in p[:-1]])     # 'nan' = dato inválido
    m = np.array(filas)
    col = {c: m[:, j] for j, c in enumerate(cols[:-1])}
    faltan = [ch for ch in C.CANALES if ch not in col]
    if faltan:
        sys.exit(f"{ruta}: no tiene las columnas {faltan}. ¿Coincide CANALES con el sketch?")
    return {"t": col["t_ms"] / 1000, "T": np.column_stack([col[ch] for ch in C.CANALES]),
            "Tamb": col["Tamb"], "marcas": marcas, "meta": meta, "ruta": ruta,
            "perdidas": int(np.sum(np.diff(col["id"]) - 1)),
            "invalidos": int(np.sum(~np.isfinite(col["T1"])))}


def n_efectivo(r):
    """Cuántos datos independientes 'valen' N residuos correlacionados:
    N_ef = N (1 - rho) / (1 + rho), rho = correlación entre residuos vecinos."""
    r = r[np.isfinite(r)] - np.nanmean(r)
    if len(r) < 3 or r @ r == 0:
        return max(len(r), 1)
    rho = min(max((r[:-1] @ r[1:]) / (r @ r), 0.0), 0.995)
    return max(len(r) * (1 - rho) / (1 + rho), 1.0)


def minimos_cuadrados(residuos, p0, escala):
    """Busca los parámetros p que minimizan sum(residuos(p)^2)
    (Levenberg-Marquardt, derivadas numéricas). Devuelve p, covarianza, residuos."""
    p = np.array(p0, float)
    r = residuos(p)
    S, lam = r @ r, 1e-3
    for _ in range(60):
        J = np.column_stack([(residuos(p + dp) - r) / dp[j] for j, dp in
                             enumerate(np.diag(1e-6 * np.maximum(np.abs(p), escala)))])
        A, g = J.T @ J, J.T @ r
        mejoro = False
        while lam < 1e12:
            paso = np.linalg.solve(A + lam * np.diag(np.diag(A)), -g)
            r2 = residuos(p + paso)
            if r2 @ r2 < S:
                p, r, S, lam, mejoro = p + paso, r2, r2 @ r2, lam / 10, True
                break
            lam *= 10
        if not mejoro or np.all(np.abs(paso) < 1e-9 * (np.abs(p) + escala)):
            break
    cov = S / max(len(r) - len(p), 1) * np.linalg.inv(J.T @ J)
    return p, cov, r


def media_volumen(T, x):
    """Media de T sobre toda la barra: integral del perfil (lineal entre
    sensores, constante hacia las puntas) dividida por L."""
    L = C.BARRA["largo_m"]
    xs = np.linspace(0, L, 2001)
    return float(np.mean(np.interp(xs, x, T)))


# ===========================================================================
# PASO 2: calibración entre sensores
# ===========================================================================
def calibracion():
    titulo(2, "calibración entre sensores")
    canales = C.CANALES + ["Tamb"]
    if not C.MESETAS:
        print("  No hay mesetas en config.MESETAS: NO se corrige nada.")
        print("  (los LM35 pueden diferir hasta ~1 °C entre sí; la incertidumbre usada es 0,5 °C)")
        return {ch: (1.0, 0.0) for ch in canales}, {ch: 0.5 for ch in canales}, None
    medias, ruidos = [], []
    for ruta in C.MESETAS:
        d = leer(ruta)
        ult = d["t"] >= d["t"][-1] - 300                  # últimos 5 minutos de la meseta
        v = np.column_stack([d["T"], d["Tamb"]])[ult]
        medias.append(np.nanmean(v, axis=0))
        ruidos.append(np.nanstd(v, axis=0))
    Mm, R = np.array(medias), np.array(ruidos)
    ref = Mm.mean(axis=1)              # referencia = promedio de todos los sensores
    cal, u = {}, {}
    print("  canal   a (ganancia)   b [K]    u [K]   (T_corregida = a T + b)")
    for j, ch in enumerate(canales):
        if len(C.MESETAS) >= 2 and np.ptp(Mm[:, j]) > 2:
            a, b = np.polyfit(Mm[:, j], ref, 1)
        else:
            a, b = 1.0, float(np.mean(ref - Mm[:, j]))
        resto = ref - (a * Mm[:, j] + b)
        u[ch] = float(np.sqrt(np.mean(R[:, j] ** 2) + np.mean(resto ** 2) + 0.01 ** 2))
        cal[ch] = (float(a), float(b))
        print(f"  {ch:5s}   {a:9.5f}    {b:+7.3f}   {u[ch]:.3f}")
    print("  Calibración RELATIVA: iguala los sensores entre sí (no da la exactitud absoluta).")
    return cal, u, (Mm, ref)


def corregir(T, cal, ch):
    a, b = cal[ch]
    return a * T + b


# ===========================================================================
# PASO 3: retardo de cada sensor
# ===========================================================================
def ajustar_tau(ruta, ch, cal):
    """Escalón: el sensor (a temperatura ambiente) se pega a la barra caliente.
    Desde el contacto:  T(t) = a + b t + c exp(-t/tau). Para cada tau probado
    a, b, c salen de un ajuste lineal; se queda el tau con menor error."""
    d = leer(ruta)
    j = C.CANALES.index(ch)
    T = corregir(d["T"][:, j], cal, ch)
    t = d["t"]
    base = np.nanmedian(T[:10])
    i = int(np.nonzero(np.abs(T - base) > 1.0)[0][0])            # primer punto del salto
    sel = (t >= t[i]) & (t <= t[i] + 180) & np.isfinite(T)
    tt, yy = t[sel] - t[i - 1], T[sel]
    taus = np.geomspace(0.5, 120, 400)
    S = []
    for tau in taus:
        A = np.column_stack([np.ones_like(tt), tt, np.exp(-tt / tau)])
        c, *_ = np.linalg.lstsq(A, yy, rcond=None)
        S.append(np.sum((yy - A @ c) ** 2))
    S = np.array(S)
    k = int(np.argmin(S))
    s2 = S[k] / (len(yy) - 4)
    dentro = taus[S <= S[k] + s2]                               # criterio delta chi2 = 1
    A = np.column_stack([np.ones_like(tt), tt, np.exp(-tt / taus[k])])
    c, *_ = np.linalg.lstsq(A, yy, rcond=None)
    r = yy - A @ c
    u = 0.5 * (dentro.max() - dentro.min()) * math.sqrt(len(r) / n_efectivo(r))
    return taus[k], max(u, 0.05), (tt, yy, A @ c)


def retardos(cal):
    titulo(3, "retardo (tau) de cada sensor")
    tau, u_tau, curvas = {}, {}, {}
    for ch in C.CANALES:
        if ch in C.ESCALONES:
            tau[ch], u_tau[ch], curvas[ch] = ajustar_tau(C.ESCALONES[ch], ch, cal)
            print(f"  {ch}: tau = {tau[ch]:.1f} ± {u_tau[ch]:.1f} s  (escalón)")
        elif C.TAU_S and ch in C.TAU_S:
            tau[ch], u_tau[ch] = float(C.TAU_S[ch]), 1.0
            print(f"  {ch}: tau = {tau[ch]:.1f} s  (escrito en config.TAU_S)")
        else:
            tau[ch], u_tau[ch] = 0.0, 0.0
    if all(v == 0 for v in tau.values()):
        print("  Sin escalones ni TAU_S: se analiza SIN corrección por retardo.")
    return tau, u_tau, curvas


# ===========================================================================
# PASO 4: preparar un ensayo
# ===========================================================================
def preparar(ruta, cal, u, tau, u_tau):
    d = leer(ruta)
    Tb = np.column_stack([corregir(d["T"][:, j], cal, ch) for j, ch in enumerate(C.CANALES)])
    Tamb = corregir(d["Tamb"], cal, "Tamb")
    media = np.nanmean(Tb, axis=1)
    if d["marcas"]:
        t0, como = d["marcas"][0], "marca (tecla m)"
    elif ruta in C.T_INICIO_S:
        t0, como = float(C.T_INICIO_S[ruta]), "config.T_INICIO_S"
    else:
        suave = np.convolve(media, np.ones(30) / 30, mode="same")
        t0, como = float(d["t"][np.nanargmax(suave[15:-15]) + 15]), "AUTOMÁTICO (máximo); mejor marcarlo"
    t = d["t"] - t0
    # CAMBIO: corte opcional por archivo (p. ej. el salto eléctrico de 2ahora a t = 1865 s)
    t_fin = getattr(C, "T_FIN_S", {}).get(ruta, C.DURACION_S)
    s = (t >= -120) & (t <= min(t_fin, C.DURACION_S))
    t, Tb, Tamb, media = t[s], Tb[s], Tamb[s], media[s]
    ok = np.isfinite(Tamb)
    Tamb = np.interp(t, t[ok], Tamb[ok])                       # rellena huecos del ambiente
    # CAMBIO: corrimiento entre los LM35 y el DHT11 medido con la barra en reposo
    Tamb = Tamb + getattr(C, "CORRIMIENTO_AMB_K", 0.0)
    # CAMBIO: lecturas en t = 0 (primeros 5 s después de la marca), no el minuto anterior
    inicio = (t >= 0) & (t < 5)
    T_ini = np.nanmean(Tb[inicio], axis=0) if inicio.any() else Tb[np.argmin(np.abs(t))]
    x = np.array(C.POSICIONES_CM) / 100
    ens = {"nombre": os.path.basename(ruta), "t": t, "Tb": Tb, "Tamb": Tamb,
           "theta": media - Tamb, "T_ini": T_ini, "x": x,
           "u": np.array([u[ch] for ch in C.CANALES]),
           "tau": np.array([tau[ch] for ch in C.CANALES]),
           "u_tau": np.array([u_tau[ch] for ch in C.CANALES]),
           "t0": t0, "como_t0": como, "perdidas": d["perdidas"], "invalidos": d["invalidos"]}
    ens["exceso0"] = float(np.mean(T_ini)) - np.interp(0, t, Tamb)
    ens["dispersion0"] = float(np.ptp(T_ini))
    print(f"  {ens['nombre']}: t = 0 por {como} (t0 = {t0:.1f} s); exceso inicial "
          f"{ens['exceso0']:.1f} K; diferencia inicial entre sensores {ens['dispersion0']:.2f} K "
          f"(incertidumbre de una diferencia ≈ {2 * math.sqrt(2) * ens['u'].max():.2f} K); "
          f"muestras perdidas {d['perdidas']}, valores inválidos {d['invalidos']}")
    return ens


# ===========================================================================
# PASO 6: predicción de las lecturas y ajuste de H
# ===========================================================================
def predecir(ens, modelo, H, beta=0.0, tau=None, k=None, T_ini=None):
    """Lo que DEBERÍAN leer los sensores (t >= 0) según el modelo:
    modelo -> temperatura real en cada sensor -> retardo del sensor."""
    s = ens["t"] >= 0
    t, Ta = ens["t"][s], ens["Tamb"][s]
    T_ini = ens["T_ini"] if T_ini is None else T_ini
    tau = ens["tau"] if tau is None else tau
    if modelo == "concentrado":
        # CAMBIO: el promedio simple de los sensores, que es con lo que después se compara
        # (media_volumen pesa más los sensores del centro, que leen más alto por el montaje)
        T = M.concentrado(t, float(np.mean(T_ini)), Ta, H, beta)
        real = np.repeat(T[:, None], len(ens["x"]), axis=1)
    else:
        xc = (np.arange(C.N_CELDAS) + 0.5) * C.BARRA["largo_m"] / C.N_CELDAS
        tg, xc, Tc = M.barra_1d(t[-1] + C.DT_S, C.DT_S, np.interp(xc, ens["x"], T_ini), t, Ta, H,
                                beta=beta, k=k)
        en_x = M.en_sensores(xc, Tc, ens["x"])
        real = np.column_stack([np.interp(t, tg, en_x[:, j]) for j in range(len(ens["x"]))])
    return np.column_stack([M.sensor(t, real[:, j], tau[j]) for j in range(real.shape[1])])


def ajustar_H(ens, modelo, tau=None, extension=False):
    """Mínimos cuadrados: el H que hace que las lecturas predichas se parezcan
    lo más posible a las medidas (todos los sensores, exceso >= EXCESO_MINIMO_K)."""
    s = ens["t"] >= 0
    usar = ens["theta"][s] >= C.EXCESO_MINIMO_K
    D = ens["Tb"][s][usar]
    ok = np.isfinite(D)

    # CAMBIO: la temperatura inicial es un parámetro libre (último elemento de p:
    # corrimiento que se suma a las lecturas iniciales). Fijarla sesga H.
    def residuos(p):
        pred = predecir(ens, modelo, p[0], p[1] if extension else 0.0, tau,
                        T_ini=ens["T_ini"] + p[-1])[usar]
        return (pred - D)[ok]

    p0, esc = ([0.15, 0.0, 0.0], [0.05, 0.005, 1.0]) if extension else ([0.15, 0.0], [0.05, 1.0])
    p, cov, r = minimos_cuadrados(residuos, p0, esc)
    R = np.full(D.shape, np.nan)
    R[ok] = r
    N_ef = np.mean([n_efectivo(R[:, j]) for j in range(R.shape[1])])
    factor = R.shape[0] / N_ef            # los sensores comparten el error: N_ef por sensor
    cov_c = cov * factor
    pred = predecir(ens, modelo, p[0], p[1] if extension else 0.0, tau, T_ini=ens["T_ini"] + p[-1])
    out = {"H": p[0], "dT0": p[-1], "u_formal": math.sqrt(cov[0, 0]), "u_H": math.sqrt(cov_c[0, 0]),
           "rmse": float(np.sqrt(np.mean(r ** 2))), "N": int(ok.sum()), "N_ef": N_ef,
           "pred": pred, "modelo": modelo}
    out["u_total"] = math.hypot(out["u_H"], p[0] * M.geometria()["u_C_rel"])
    if extension:
        out["beta"], out["u_beta"] = p[1], math.sqrt(cov_c[1, 1])
        out["corr"] = cov_c[0, 1] / math.sqrt(cov_c[0, 0] * cov_c[1, 1])
    return out


def errores(ens, pred):
    s = ens["t"] >= 0
    usar = ens["theta"][s] >= C.EXCESO_MINIMO_K
    e = (pred - ens["Tb"][s])[usar]
    e = e[np.isfinite(e)]
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "me": float(np.mean(e))}


# ===========================================================================
# PASO 8: ventanas temporales
# ===========================================================================
def ventanas(ens):
    """Ventanas de VENTANA_S segundos (sin solaparse). En cada una se ajusta
    H y la temperatura de la barra al comienzo de la ventana."""
    filas = []
    t_a = 0.0
    while t_a + C.VENTANA_S <= ens["t"][-1]:
        s = (ens["t"] >= t_a) & (ens["t"] < t_a + C.VENTANA_S)
        th = float(np.nanmean(ens["theta"][s]))
        if th < C.EXCESO_MINIMO_K:
            break
        sub = {"t": ens["t"][s] - t_a, "Tamb": ens["Tamb"][s], "x": ens["x"], "tau": ens["tau"]}
        D = ens["Tb"][s]
        lect0 = D[0]
        ok = np.isfinite(D)

        def residuos(p):
            pred = predecir(sub, "concentrado", p[0], T_ini=np.full(len(lect0), p[1]))
            # el sensor arranca en su propia lectura, no en la de la barra
            pred = pred + (lect0 - pred[0]) * np.exp(-sub["t"][:, None] / np.maximum(sub["tau"], 1e-9))
            return (pred - D)[ok]

        p, cov, r = minimos_cuadrados(residuos, [0.15, float(np.nanmean(lect0))], [0.05, 1.0])
        u = math.sqrt(cov[0, 0] * len(r) / n_efectivo(r))
        filas.append([t_a + C.VENTANA_S / 2, th, p[0], u])
        t_a += C.VENTANA_S
    return np.array(filas).reshape(-1, 4)


def recta_ponderada(x, y, u):
    """y = a + b x con pesos 1/u^2. Devuelve b y su incertidumbre."""
    w = 1 / u ** 2
    A = np.column_stack([np.ones_like(x), x])
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a, b = cov @ (A.T @ (w * y))
    return b, math.sqrt(cov[1, 1])


# ===========================================================================
# PASO 9: gradientes
# ===========================================================================
def gradientes(ens, pred_1d):
    """Diferencias entre sensores vecinos. Se comparan con:
      - su incertidumbre: u_dif = sqrt(u_i^2 + u_j^2)
      - lo que produciría sólo el retardo: -(tau_i - tau_j) dT/dt
        (un sensor más lento lee más caliente mientras la barra se enfría)
      - lo que predice el modelo 1D."""
    s = ens["t"] >= 0
    t = ens["t"][s]
    media = np.convolve(np.nanmean(ens["Tb"][s], axis=1), np.ones(60) / 60, mode="same")
    dTdt = np.gradient(media, t)
    dTdt[:60] = dTdt[-60:] = np.nan
    out = []
    for i in range(len(C.CANALES) - 1):
        j = i + 1
        dif = ens["Tb"][s, i] - ens["Tb"][s, j]
        u = math.hypot(ens["u"][i], ens["u"][j])
        ret = -(ens["tau"][i] - ens["tau"][j]) * dTdt
        ok = np.isfinite(dif) & np.isfinite(ret)
        sin_ret = dif[ok] - ret[ok]
        out.append({"par": f"{C.CANALES[i]}-{C.CANALES[j]}", "t": t, "dif": dif, "u": u, "ret": ret,
                    "modelo": pred_1d[:, i] - pred_1d[:, j],
                    "frac": float(np.mean(np.abs(dif[ok]) > 2 * u)),
                    "frac_sin_ret": float(np.mean(np.abs(sin_ret - np.mean(sin_ret)) > 2 * u)),
                    "offset": float(np.mean(sin_ret))})
    return out


# ===========================================================================
# PASO 10: figuras
# ===========================================================================
def figuras(A, B, aj, pr, vent, grad, cal_datos, cal, curvas_tau, prueb, demo):
    os.makedirs(SALIDA["fig"], exist_ok=True)

    def guardar(fig, nombre):
        if demo:
            fig.text(0.99, 0.01, "DATOS DE PRUEBA (inventados)", ha="right", fontsize=7, color="red")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(SALIDA["fig"], f"{nombre}.{ext}"), dpi=170)
        plt.close(fig)

    # 1. datos
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), sharex="col")
    for c, e in enumerate((A, B)):
        for j, ch in enumerate(C.CANALES):
            ax[0, c].plot(e["t"] / 60, e["Tb"][:, j], color=COL[j], lw=1, label=f"{ch} (x={C.POSICIONES_CM[j]:g} cm)")
        ax[0, c].plot(e["t"] / 60, e["Tamb"], "k--", lw=1, label="ambiente")
        ax[0, c].axvline(0, color="gray", lw=0.7)
        ax[0, c].set_title(f"{e['nombre']}: exceso inicial {e['exceso0']:.1f} K")
        s = e["theta"] > 0.3
        ax[1, c].semilogy(e["t"][s] / 60, e["theta"][s], color=COL[5])
        ax[1, c].set_xlabel("t desde el inicio del enfriamiento [min]")
    ax[0, 0].set_ylabel("T corregida [°C]")
    ax[1, 0].set_ylabel("exceso θ = T_media - T_amb [K]")
    ax[0, 0].legend(fontsize=7)
    guardar(fig, "fig1_datos")

    # 2. calibración y retardo
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    nombres = C.CANALES + ["Tamb"]
    a1.bar(nombres, [cal[ch][1] for ch in nombres], color=COL[0])
    a1.set_ylabel("corrección b [K]")
    a1.set_title("Calibración: cuánto se corrige cada sensor" if cal_datos else "Sin mesetas: sin corrección")
    if curvas_tau:
        for j, (ch, (tt, yy, ff)) in enumerate(curvas_tau.items()):
            a2.plot(tt, yy, ".", ms=2, color=COL[j])
            a2.plot(tt, ff, color=COL[j], label=f"{ch}: τ = {A['tau'][j]:.1f} s")
        a2.set_xlabel("t desde el contacto [s]")
        a2.set_ylabel("T [°C]")
        a2.legend(fontsize=7)
        a2.set_title("Escalón: el sensor tarda en llegar a la T de la barra")
    else:
        a2.text(0.5, 0.5, "Sin ensayos escalón", ha="center")
    guardar(fig, "fig2_calibracion_y_retardo")

    # 3 y 4. ajuste de A y predicción de B
    for e, preds, nombre, tit in ((A, {"concentrado": aj["conc"]["pred"], "1D": aj["1d"]["pred"],
                                        "extensión": aj["ext"]["pred"]}, "fig3_ajuste_A",
                                   f"Ajuste de H con {A['nombre']}"),
                                  (B, pr, "fig4_prediccion_B",
                                   f"Predicción de {B['nombre']} con el H de A (sin reajustar)")):
        s = e["t"] >= 0
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.5), gridspec_kw={"height_ratios": [2, 1.4]})
        a1.plot(e["t"][s] / 60, np.nanmean(e["Tb"][s], axis=1), color="gray", lw=4, alpha=0.4,
                label="medido (promedio de sensores)")
        for k_, (et, p) in enumerate(preds.items()):
            a1.plot(e["t"][s] / 60, p.mean(axis=1), ["-", "--", "-."][k_], color=COL[k_], label=et)
            a2.plot(e["theta"][s], np.nanmean(p - e["Tb"][s], axis=1), color=COL[k_], label=et)
        a2.axhline(0, color="k", lw=0.6)
        a2.axhspan(-2 * e["u"].mean(), 2 * e["u"].mean(), color="gray", alpha=0.15, label="±2u")
        a2.invert_xaxis()
        a2.set_xlabel("exceso θ [K]   (el tiempo avanza hacia la derecha)")
        a2.set_ylabel("modelo - medido [K]")
        a1.set_xlabel("t desde el inicio del enfriamiento [min]")
        a1.set_ylabel("T [°C]")
        a1.set_title(tit)
        a1.legend(fontsize=8)
        a2.legend(fontsize=7)
        guardar(fig, nombre)

    # 5. ventanas
    fig, ax = plt.subplots(figsize=(7, 4))
    for k_, (nom, v) in enumerate(vent.items()):
        if len(v):
            ax.errorbar(v[:, 1], v[:, 2], yerr=2 * v[:, 3], fmt="o", capsize=3, color=COL[k_],
                        label=f"ventanas de {nom}")
    H, u = aj["conc"]["H"], aj["conc"]["u_H"]
    ax.axhspan(H - 2 * u, H + 2 * u, color="gray", alpha=0.2, label="H global de A (±2u)")
    ax.set_xlabel("exceso medio de la ventana [K]")
    ax.set_ylabel("H [W/K]")
    ax.set_title("Si un solo H alcanza, los puntos quedan en una franja horizontal")
    ax.legend(fontsize=8)
    guardar(fig, "fig5_ventanas")

    # 6. gradientes
    fig, axs = plt.subplots(len(grad), 1, figsize=(8, 1.7 * len(grad) + 0.5), sharex=True)
    for a, g in zip(np.atleast_1d(axs), grad):
        a.fill_between(g["t"] / 60, -2 * g["u"], 2 * g["u"], color="gray", alpha=0.2, label="±2u")
        a.plot(g["t"] / 60, g["dif"], "k", lw=0.6, label="medido")
        a.plot(g["t"] / 60, g["ret"], color=COL[1], label="esperado sólo por retardo")
        a.plot(g["t"] / 60, g["modelo"], "--", color=COL[2], label="modelo 1D")
        a.set_ylabel(f"{g['par']} [K]", fontsize=8)
    np.atleast_1d(axs)[0].legend(fontsize=7, ncol=4)
    np.atleast_1d(axs)[-1].set_xlabel("t [min]")
    guardar(fig, "fig6_gradientes")

    # 7. pruebas numéricas
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    h, e = prueb["temporal"]
    a1.loglog(h, e, "o-")
    a1.loglog(h, e[-1] * (np.array(h) / h[-1]) ** 2, ":", color="gray", label="pendiente 2")
    a1.set_xlabel("dt [s]")
    a1.set_ylabel("error máximo [K]")
    a1.set_title(f"Paso temporal: orden {prueb['orden_t']:.2f}")
    a1.legend()
    h, e = prueb["espacial"]
    a2.loglog(np.array(h) * 100, e, "o-")
    a2.loglog(np.array(h) * 100, e[-1] * (np.array(h) / h[-1]) ** 2, ":", color="gray")
    a2.set_xlabel("dx [cm]")
    a2.set_title(f"Tamaño de celda: orden {prueb['orden_x']:.2f}")
    guardar(fig, "fig7_pruebas_numericas")


# ===========================================================================
# Datos de prueba (INVENTADOS) para el modo --demo
# ===========================================================================
def crear_demo(carpeta="datos_demo"):
    """Escribe archivos con el mismo formato que adquirir.py, a partir de una
    barra simulada con H que crece con el exceso, sensores con retardo,
    offsets y ruido. Sirve para ver que el análisis recupera lo que se puso."""
    rng = np.random.default_rng(7)
    os.makedirs(carpeta, exist_ok=True)
    tau_v = [9.0, 11.0, 13.0, 10.0, 12.0]
    off = [0.35, -0.20, 0.10, -0.40, 0.25, -0.15]
    x = np.array(C.POSICIONES_CM) / 100

    def escribir(nombre, t, T6, t_marca=None):
        T6 = T6 + np.array(off) + rng.normal(0, 0.03, T6.shape)
        with open(os.path.join(carpeta, nombre), "w", encoding="utf-8") as fh:
            fh.write("# SIMULADO: datos de prueba, no son mediciones\n# vref_mV: 1100.0\n")
            fh.write("pc_s,id,t_ms," + ",".join([f"adc{i}" for i in range(1, 6)] + ["adc_amb"]
                                                 + C.CANALES + ["Tamb", "estado"]) + "\n")
            for n, (tt, fila) in enumerate(zip(t, T6)):
                if t_marca is not None and abs(tt - t_marca) < 0.5:
                    fh.write(f"# MARCA,pc_s={tt:.3f},id={n},t_ms={int(tt * 1000)},exceso_K=0\n")
                adc = fila * 10 * 1024 / 1100
                fh.write(f"{tt:.3f},{n},{int(tt * 1000)}," + ",".join(f"{v:.3f}" for v in adc) + ","
                         + ",".join(f"{v:.3f}" for v in fila) + ",OK\n")

    def ensayo(nombre, T_meseta, H0=0.12, beta=0.007):
        t = np.arange(0, 300 + 3600, 1.0)
        Ta = 22 + 0.4 * t / 3600 + 0.2 * np.sin(2 * np.pi * t / 1500)
        xc = (np.arange(60) + 0.5) * C.BARRA["largo_m"] / 60
        T_hold = T_meseta + 0.3 * (xc / C.BARRA["largo_m"] - 0.5)
        tg, xc, Tc = M.barra_1d(3600, 0.5, T_hold, t[300:] - 300, Ta[300:], H0, N=60, beta=beta)
        enx = M.en_sensores(xc, Tc, x)
        real = np.vstack([np.repeat(M.en_sensores(xc, T_hold[None, :], x), 300, axis=0),
                          np.column_stack([np.interp(t[300:] - 300, tg, enx[:, j]) for j in range(5)])])
        leido = np.column_stack([M.sensor(t, real[:, j], tau_v[j]) for j in range(5)] + [Ta])
        escribir(nombre, t, leido, t_marca=300.0)

    for nombre, T0 in (("meseta_22C.csv", 22.5), ("meseta_50C.csv", 50.0)):
        t = np.arange(0, 900, 1.0)
        escribir(nombre, t, np.full((len(t), 6), T0))
    for j, ch in enumerate(C.CANALES):
        t = np.arange(0, 300, 1.0)
        Tb = 22 + 33 * np.exp(-(t + 300) / 700)
        u = np.where(t < 60, 22.0, Tb)
        T6 = np.full((len(t), 6), 22.0)
        T6[:, j] = M.sensor(t, u, tau_v[j])
        escribir(f"escalon_{ch}.csv", t, T6)
    ensayo("ensayo_A.csv", 70.0)
    ensayo("ensayo_B.csv", 45.0)
    C.ENSAYO_AJUSTE = f"{carpeta}/ensayo_A.csv"
    C.ENSAYO_PREDICCION = f"{carpeta}/ensayo_B.csv"
    C.MESETAS = [f"{carpeta}/meseta_22C.csv", f"{carpeta}/meseta_50C.csv"]
    C.ESCALONES = {ch: f"{carpeta}/escalon_{ch}.csv" for ch in C.CANALES}
    SALIDA.update({"res": "resultados_demo", "fig": "figuras_demo"})
    print(f"Datos de PRUEBA creados en {carpeta}/ (barra con H = 0,12 (1 + 0,007 θ) W/K, "
          f"tau = {tau_v} s). NO son mediciones.")


# ===========================================================================
# Programa principal
# ===========================================================================
def comprobar_config():
    titulo(0, "comprobar config.py")
    errores_cfg = []
    pos = C.POSICIONES_CM
    if not isinstance(pos, (list, tuple)) or len(pos) != len(C.CANALES):
        errores_cfg.append(f"POSICIONES_CM debe tener {len(C.CANALES)} números (uno por sensor)")
    elif not all(isinstance(p, (int, float)) for p in pos):
        errores_cfg.append("POSICIONES_CM debe contener sólo números (en cm)")
    elif max(pos) > 100 * C.BARRA["largo_m"] + 0.5 or min(pos) < 0:
        errores_cfg.append(f"POSICIONES_CM fuera de la barra (0 a {100 * C.BARRA['largo_m']:.1f} cm). "
                           "¿Están en cm?")
    elif list(pos) != sorted(pos):
        errores_cfg.append("POSICIONES_CM debe ir de menor a mayor")
    if errores_cfg:
        sys.exit("Corregir config.py:\n  - " + "\n  - ".join(errores_cfg))
    g = M.geometria()
    print(f"  barra {C.BARRA['nombre']}: m cp = {g['C']:.1f} J/K, área de metal {g['A'] * 1e6:.1f} mm², "
          f"superficie expuesta {g['A_exp'] * 1e4:.1f} cm²")
    print(f"  sensores en x = {pos} cm; Vref = {C.VREF_MV or '1100 (nominal: medirla)'} mV")


def main():
    demo = "--demo" in sys.argv
    if demo:
        crear_demo()
    comprobar_config()
    titulo(1, "leer los ensayos")
    for r in (C.ENSAYO_AJUSTE, C.ENSAYO_PREDICCION):
        print(f"  {r}")
    cal, u, cal_datos = calibracion()
    tau, u_tau, curvas = retardos(cal)

    titulo(4, "preparar los ensayos (t = 0 en la marca, exceso θ = T_media - T_amb)")
    A = preparar(C.ENSAYO_AJUSTE, cal, u, tau, u_tau)
    B = preparar(C.ENSAYO_PREDICCION, cal, u, tau, u_tau)
    g = M.geometria()

    titulo(5, "estimación rápida: si H es constante, ln θ es una recta de pendiente -H/(m cp)")
    s = (A["t"] >= 0) & (A["theta"] >= C.EXCESO_MINIMO_K)
    pend = np.polyfit(A["t"][s], np.log(A["theta"][s]), 1)[0]
    print(f"  pendiente = {pend:.3e} 1/s  ->  H ≈ -m cp · pendiente = {-g['C'] * pend:.4f} W/K"
          f"  (tiempo de enfriamiento m cp/H ≈ {-1 / pend:.0f} s)")

    titulo(6, f"AJUSTE de H con {A['nombre']}")
    aj = {"conc": ajustar_H(A, "concentrado"), "1d": ajustar_H(A, "1d"),
          "ext": ajustar_H(A, "concentrado", extension=True),
          "conc_sin_tau": ajustar_H(A, "concentrado", tau=np.zeros(len(C.CANALES)))}
    for k_, nom in (("conc", "concentrado          "), ("1d", "1D                   "),
                    ("conc_sin_tau", "concentrado sin tau  ")):
        a = aj[k_]
        print(f"  {nom} H = {a['H']:.4f} ± {a['u_total']:.4f} W/K   (error típico {a['rmse']:.3f} K)")
    print(f"  ojo: la incertidumbre 'ingenua' sería ±{aj['conc']['u_formal']:.5f}; se corrige porque "
          f"los {aj['conc']['N']} datos equivalen a ~{aj['conc']['N_ef']:.0f} independientes por sensor")
    dH = 100 * (aj["conc"]["H"] - aj["conc_sin_tau"]["H"]) / aj["conc"]["H"]
    print(f"  corrección por retardo: cambia H en {dH:+.1f} % (es un efecto de la LECTURA, no de las pérdidas)")
    print(f"  h efectivo = H / superficie = {aj['conc']['H'] / g['A_exp']:.1f} W/(m² K) "
          "(convección + radiación + apoyos)")

    titulo(7, f"PREDICCIÓN de {B['nombre']} con el H de A (sin reajustar)")
    pr = {"concentrado": predecir(B, "concentrado", aj["conc"]["H"]),
          "1D": predecir(B, "1d", aj["1d"]["H"]),
          "extensión": predecir(B, "concentrado", aj["ext"]["H"], aj["ext"]["beta"])}
    err = {k_: errores(B, v) for k_, v in pr.items()}
    for k_, e in err.items():
        print(f"  {k_:12s} error típico {e['rmse']:.3f} K, error medio {e['me']:+.3f} K")
    bC = ajustar_H(B, "concentrado")
    print(f"  (sólo para comparar, DESPUÉS: H ajustado con B = {bC['H']:.4f} ± {bC['u_total']:.4f} W/K)")

    titulo(8, "¿alcanza un solo H?")
    vent = {A["nombre"]: ventanas(A), B["nombre"]: ventanas(B)}
    todas = np.vstack(list(vent.values()))
    b, ub = recta_ponderada(todas[:, 1], todas[:, 2], todas[:, 3])
    print(f"  H por ventanas va de {todas[:, 2].min():.4f} a {todas[:, 2].max():.4f} W/K")
    print(f"  pendiente dH/dθ = {b:.5f} ± {ub:.5f} W/K² -> "
          + ("compatible con H constante" if abs(b) < 2 * ub else "H CAMBIA con el exceso"))
    e = aj["ext"]
    print(f"  extensión H = H0 (1 + β θ): H0 = {e['H']:.4f}, β = {e["beta"]:.5f} ± {e["u_beta"]:.5f} 1/K; "
          f"correlación H0-β = {e['corr']:.2f} (cerca de ±1 = difíciles de separar)")

    titulo(9, "gradientes entre sensores y modelo 1D")
    grad = gradientes(A, aj["1d"]["pred"])
    for gg in grad:
        print(f"  {gg['par']}: supera ±2u el {100 * gg['frac']:.0f} % del tiempo; "
              f"tras restar el retardo y un offset, el {100 * gg['frac_sin_ret']:.0f} %")
    d1 = float(np.nanmax(np.abs(aj["1d"]["pred"] - aj["conc"]["pred"])))
    print(f"  diferencia máx entre lo que predicen el 1D y el concentrado: {d1:.3f} K "
          f"(vs 2u ≈ {2 * A['u'].mean():.2f} K)")
    base = predecir(A, "1d", aj["1d"]["H"], tau=np.zeros(5))
    dk = float(np.nanmax(np.abs(predecir(A, "1d", aj["1d"]["H"], tau=np.zeros(5), k=C.K * 10) - base)))
    print(f"  si k fuera 10 veces mayor, las lecturas cambiarían como máximo {dk:.3f} K: "
          "con enfriamiento casi uniforme los datos casi no 'ven' la conducción axial")

    titulo(10, "figuras y resumen")
    prueb = M.pruebas(imprimir=False)
    figuras(A, B, aj, pr, vent, grad, cal_datos, cal, curvas, prueb, demo)
    os.makedirs(SALIDA["res"], exist_ok=True)
    with open(os.path.join(SALIDA["res"], "resumen.txt"), "w", encoding="utf-8") as fh:
        if demo:
            fh.write("DATOS DE PRUEBA (inventados): sólo para comprobar el programa\n\n")
        fh.write(f"H (concentrado, ensayo A) = {aj['conc']['H']:.4f} ± {aj['conc']['u_total']:.4f} W/K\n")
        fh.write(f"H (1D, ensayo A)          = {aj['1d']['H']:.4f} ± {aj['1d']['u_total']:.4f} W/K\n")
        fh.write(f"H sin corregir el retardo = {aj['conc_sin_tau']['H']:.4f} W/K ({dH:+.1f} %)\n")
        fh.write(f"h efectivo = {aj['conc']['H'] / g['A_exp']:.2f} W/(m2 K)\n")
        for k_, ee in err.items():
            fh.write(f"Predicción de B, {k_}: RMSE {ee['rmse']:.3f} K, error medio {ee['me']:+.3f} K\n")
        fh.write(f"Pendiente dH/dθ = {b:.5f} ± {ub:.5f} W/K²\n")
        fh.write(f"Extensión: H0 = {e['H']:.4f} W/K, β = {e['beta']:.5f} ± {e['u_beta']:.5f} 1/K, "
                 f"corr = {e['corr']:.2f}\n")
        fh.write("tau [s]: " + ", ".join(f"{c} {v:.1f}" for c, v in zip(C.CANALES, A["tau"])) + "\n")
        fh.write("Pruebas numéricas: " + ("pasan" if prueb["ok"] else "FALLAN") +
                 f" (orden dt {prueb['orden_t']:.2f}, orden dx {prueb['orden_x']:.2f})\n")
        fh.write("\nVentanas [t_medio_s, exceso_K, H_W_K, u_H]:\n")
        for nom, v in vent.items():
            for f in v:
                fh.write(f"  {nom}: {f[0]:.0f} {f[1]:.2f} {f[2]:.4f} {f[3]:.4f}\n")
    print(f"  figuras en {SALIDA['fig']}/ y resumen en {SALIDA['res']}/resumen.txt")


if __name__ == "__main__":
    main()
