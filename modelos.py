"""
modelos.py  -  La física del problema (y sus pruebas).

    python modelos.py      corre las pruebas numéricas

Contenido
  1. geometria()      m cp, área de metal, perímetro, área expuesta
  2. sensor()         respuesta de primer orden de un LM35 (su retardo tau)
  3. concentrado()    m cp dT/dt = -H (T - Tamb)          (toda la barra a una T)
  4. barra_1d()       rho cp A dT/dt = k A d2T/dx2 - G' (T - Tamb)   (T(x, t))
  5. thomas()         resuelve el sistema tridiagonal de cada paso
  6. pruebas()        comparación con soluciones exactas
"""
import math

import numpy as np

import config as C


# ===========================================================================
# 1. Geometría y capacidad
# ===========================================================================
def geometria():
    b = C.BARRA
    L, D, m = b["largo_m"], b["diametro_m"], b["masa_kg"]
    A = m / (C.RHO * L)              # área de metal deducida de la masa medida
    P = math.pi * D                  # perímetro
    A_lat = P * L                    # superficie lateral
    n_puntas = 2 if C.EXTREMOS == "robin" else 0
    return {"L": L, "A": A, "P": P, "C": m * C.CP,
            "A_exp": A_lat + n_puntas * A,
            "u_C_rel": math.hypot(b["u_masa_kg"] / m, C.U_CP_RELATIVA),
            "alpha": C.K / (C.RHO * C.CP)}


# ===========================================================================
# 2. Sensor de primer orden:  tau dTs/dt = T - Ts
# ===========================================================================
def sensor(t, T, tau, Ts0=None):
    """Lectura de un sensor con retardo tau a partir de la temperatura real T(t).
    Fórmula exacta si T varía en línea recta entre muestras:
        Ts[n+1] = a Ts[n] + (1-a) T[n] + s (dt - tau (1-a)),  a = exp(-dt/tau)
    con s = pendiente de T en ese intervalo. Con tau = 0 devuelve T."""
    T = np.asarray(T, float)
    if tau <= 0:
        return T.copy()
    Ts = np.empty_like(T)
    Ts[0] = T[0] if Ts0 is None else Ts0
    for n in range(len(t) - 1):
        dt = t[n + 1] - t[n]
        a = math.exp(-dt / tau)
        s = (T[n + 1] - T[n]) / dt
        Ts[n + 1] = a * Ts[n] + (1 - a) * T[n] + s * (dt - tau * (1 - a))
    return Ts


# ===========================================================================
# 3. Modelo concentrado:  m cp dT/dt = -H(theta) (T - Tamb),  theta = T - Tamb
# ===========================================================================
def concentrado(t, T0, Tamb, H, beta=0.0):
    """T(t) de la barra entera. Tamb: ambiente medido en los mismos instantes t.
    Con beta = 0 es la misma ecuación que la del sensor, con tau = m cp / H:
    se usa la fórmula exacta. Con beta != 0, H = H0 (1 + beta theta) se
    evalúa en el exceso de la mitad de cada paso (dos iteraciones)."""
    Cap = geometria()["C"]
    if beta == 0.0:
        return sensor(t, Tamb, Cap / H, T0)
    T = np.empty(len(t))
    T[0] = T0
    for n in range(len(t) - 1):
        dt = t[n + 1] - t[n]
        Tn = T[n]
        for _ in range(2):
            th_mid = 0.5 * (T[n] + Tn) - 0.5 * (Tamb[n] + Tamb[n + 1])
            Hn = H * (1 + beta * th_mid)
            Tn = sensor([0, dt], [Tamb[n], Tamb[n + 1]], Cap / Hn, T[n])[1]
        T[n + 1] = Tn
    return T


# ===========================================================================
# 4. Modelo 1D: volúmenes finitos + Crank-Nicolson
# ===========================================================================
def thomas(a, b, c, d):
    """Sistema tridiagonal a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i (eliminación
    de Gauss para matriz tridiagonal; directo: no hay error iterativo)."""
    n = len(d)
    cp, dp = np.empty(n), np.empty(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def barra_1d(t_fin, dt, T0, t_amb, T_amb, H, N=None, beta=0.0, k=None, extremos=None):
    """Integra la barra dividida en N celdas iguales.

    Celda i:  C_i dT_i/dt = K (T_{i+1} - T_i) + K (T_{i-1} - T_i) - g_i (T_i - Tamb)
       C_i = m cp / N,  K = k A / dx  (conducción entre celdas vecinas),
       g_i = G' dx  (pérdida lateral),  G' = h P,  h = H / A_expuesta.
    Extremos "robin": la cara también pierde calor; entre el centro de la
    celda y el aire hay conducción en media celda y convección en serie:
       G_punta = 1 / (dx/(2kA) + 1/(hA)).
    Extremos "aislado": no hay flujo por la cara.
    Tiempo: Crank-Nicolson (promedio entre el paso viejo y el nuevo).

    T0: escalar o vector con N valores. Devuelve (tiempos, x_celdas, T[tiempos, N]).
    """
    g = geometria()
    N = N or C.N_CELDAS
    k = k or C.K
    extremos = extremos or C.EXTREMOS
    L, A = g["L"], g["A"]
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    Ci = g["C"] / N
    Kc = k * A / dx
    A_exp = g["P"] * L + (2 * A if extremos == "robin" else 0.0)   # superficie que pierde calor
    h = H / A_exp
    g0 = np.full(N, h * g["P"] * dx)
    if extremos == "robin":
        Gp = 1 / (dx / (2 * k * A) + 1 / (h * A))
        g0[0] += Gp
        g0[-1] += Gp
    vecinos = np.full(N, 2 * Kc)
    vecinos[0] = vecinos[-1] = Kc            # las celdas de las puntas tienen un solo vecino
    a = np.full(N, -0.5 * Kc); a[0] = 0.0
    c = np.full(N, -0.5 * Kc); c[-1] = 0.0

    n_pasos = int(round(t_fin / dt))
    tiempos = dt * np.arange(n_pasos + 1)
    Ta = np.interp(tiempos, t_amb, T_amb)
    T = np.full(N, float(T0)) if np.ndim(T0) == 0 else np.array(T0, float)
    salida = np.empty((n_pasos + 1, N))
    salida[0] = T
    for n in range(n_pasos):
        Tnuevo = T.copy()
        for _ in range(2 if beta else 1):
            gi = g0 * (1 + beta * (0.5 * (T + Tnuevo) - 0.5 * (Ta[n] + Ta[n + 1])))
            cond = -vecinos * T                      # conducción en el paso viejo
            cond[1:] += Kc * T[:-1]
            cond[:-1] += Kc * T[1:]
            b = Ci / dt + 0.5 * (vecinos + gi)
            d = Ci / dt * T + 0.5 * (cond - gi * (T - Ta[n])) + 0.5 * gi * Ta[n + 1]
            Tnuevo = thomas(a, b, c, d)
        T = Tnuevo
        salida[n + 1] = T
    return tiempos, x, salida


def en_sensores(x_celdas, T_celdas, x_sensores):
    """Interpola el campo T[tiempo, celda] en las posiciones de los sensores."""
    return np.column_stack([np.array([np.interp(xs, x_celdas, fila) for fila in T_celdas])
                            for xs in x_sensores])


# ===========================================================================
# 5. Pruebas con soluciones exactas
# ===========================================================================
def pruebas(imprimir=True):
    g = geometria()
    L, Cap = g["L"], g["C"]
    H, Ta = 0.15, 20.0
    res = {}

    # (a) Barra uniforme, extremos aislados, ambiente constante:
    #     T = Ta + (T0 - Ta) exp(-H t / m cp). Se achica dt: el error debe caer como dt^2.
    errs = []
    for dt in (40.0, 20.0, 10.0, 5.0):
        t, x, T = barra_1d(1200, dt, 60.0, [0, 1e5], [Ta, Ta], H, N=10, extremos="aislado")
        errs.append(np.max(np.abs(T[-1] - (Ta + 40 * math.exp(-H * 1200 / Cap)))))
    res["temporal"] = ([40, 20, 10, 5], errs)

    # (b) Perfil coseno, extremos aislados: cada parte decae con su tiempo
    #     theta = exp(-H t/C) [30 + 5 cos(pi x/L) exp(-alpha (pi/L)^2 t)]
    alpha = C.K * g["A"] * L / Cap
    errs = []
    Ns = (10, 20, 40, 80)
    for N in Ns:
        xc = (np.arange(N) + 0.5) * L / N
        T0 = Ta + 30 + 5 * np.cos(np.pi * xc / L)
        t, x, T = barra_1d(300, 0.1, T0, [0, 1e5], [Ta, Ta], H, N=N, extremos="aislado")
        ex = Ta + math.exp(-H * 300 / Cap) * (30 + 5 * np.cos(np.pi * x / L)
                                              * math.exp(-alpha * (np.pi / L) ** 2 * 300))
        errs.append(np.max(np.abs(T[-1] - ex)))
    res["espacial"] = ([L / N for N in Ns], errs)

    # (c) 1D con T inicial uniforme = concentrado (mismo H, ambiente variable)
    ta = np.arange(0, 3601, 1.0)
    Tamb = 22 + 0.8 * np.sin(2 * np.pi * ta / 1800)
    _, _, T1 = barra_1d(3600, 1.0, 60.0, ta, Tamb, H, extremos="aislado")
    Tc = concentrado(ta, 60.0, Tamb, H)
    res["1d_vs_concentrado"] = float(np.max(np.abs(T1 - Tc[:, None])))

    # (d) Sin pérdidas: la energía total no cambia
    xc = (np.arange(40) + 0.5) * L / 40
    _, _, T = barra_1d(2000, 2.0, np.where(xc < L / 2, 60.0, 30.0), [0, 1e5], [Ta, Ta], 1e-12,
                       extremos="aislado")
    res["energia"] = float(np.max(np.abs(T.mean(axis=1) - 45.0)))

    orden = lambda h, e: math.log(e[-2] / e[-1]) / math.log(h[-2] / h[-1])
    ot = orden(*res["temporal"])
    ox = orden(*res["espacial"])
    res["orden_t"], res["orden_x"] = ot, ox
    res["ok"] = abs(ot - 2) < 0.2 and abs(ox - 2) < 0.2 and res["1d_vs_concentrado"] < 1e-4 \
        and res["energia"] < 1e-9
    if imprimir:
        print("PRUEBAS DEL MODELO NUMÉRICO")
        print(f"  (a) uniforme vs exponencial exacta: errores {['%.1e' % e for e in res['temporal'][1]]}"
              f" -> orden en dt = {ot:.2f} (esperado 2)")
        print(f"  (b) perfil coseno vs exacta: errores {['%.1e' % e for e in res['espacial'][1]]}"
              f" -> orden en dx = {ox:.2f} (esperado 2)")
        print(f"  (c) 1D con T uniforme vs concentrado: diferencia máx {res['1d_vs_concentrado']:.1e} K"
              " (deben coincidir; queda el error de Crank-Nicolson con dt = 1 s)")
        print(f"  (d) sin pérdidas: la media cambia {res['energia']:.1e} K (energía conservada)")
        print("  RESULTADO: " + ("todas pasan" if res["ok"] else "HAY PRUEBAS QUE FALLAN"))
    return res


if __name__ == "__main__":
    pruebas()
