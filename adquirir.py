"""
adquirir.py  -  Registra los datos del Arduino y los muestra en la terminal.

USO
    python adquirir.py                     pregunta nombre del ensayo y puerto
    python adquirir.py ensayo_A            nombre directo (puerto de config.py)
    python adquirir.py ensayo_A --puerto /dev/ttyUSB0 --duracion 3600
    python adquirir.py prueba --demo       sin Arduino (datos simulados)
    python adquirir.py --puertos           lista los puertos disponibles
    python adquirir.py ensayo_A --simple   sin pantalla interactiva (tabla en la terminal)
    python adquirir.py --txt datos/j.csv   convierte un .csv viejo en tabla .txt

TECLAS EN LA PANTALLA
    t  cambiar entre la vista de sensores y la TABLA DE DATOS
    m  marcar el INICIO DEL ENFRIAMIENTO (cuando se saca la fuente de calor)
    n  escribir una nota (p. ej. "se abrió la puerta")
    q  terminar (pide confirmación)

QUÉ GUARDA:  datos/<nombre>.csv
    - líneas que empiezan con '#': información (Vref, posiciones, marcas, notas)
    - después, una fila por muestra: pc_s (segundos en la PC) y la línea del
      Arduino SIN CAMBIOS: id, t_ms, cuentas del ADC, temperaturas, estado.
    Cada fila se escribe en el disco apenas llega: si se corta, no se pierde nada.
ADEMÁS:      datos/<nombre>.txt
    - la misma medición en una tabla con columnas alineadas, fácil de leer:
      muestra, t [s], t [min], T1..T5, Tamb, media de la barra, exceso y estado,
      con las marcas y notas intercaladas como separadores.
"""
import argparse
import locale
import math
import os
import sys
import threading
import time
from collections import deque

import config as C


# ===========================================================================
# 1. Conexión con el Arduino (real o simulado)
# ===========================================================================
def importar_serial():
    try:
        import serial
        import serial.tools.list_ports  # noqa: F401
        return serial
    except ImportError:
        sys.exit("Falta pyserial:  pip install pyserial   (o probar con --demo)")


def listar_puertos():
    serial = importar_serial()
    puertos = list(serial.tools.list_ports.comports())
    if not puertos:
        print("No hay puertos serie. ¿Está enchufado el Arduino?")
    for p in puertos:
        print(f"  {p.device:18s} {p.description}")


def abrir_puerto(puerto):
    serial = importar_serial()
    try:
        disp = serial.Serial(puerto, C.BAUDIOS, timeout=1)
    except Exception as e:
        sys.exit(f"No se pudo abrir {puerto}: {e}\n"
                 "  - ¿Está abierto el Monitor Serie del IDE? Cerrarlo.\n"
                 "  - Linux, permiso denegado: sudo usermod -a -G dialout $USER (y reiniciar sesión)\n"
                 "  - Ver los puertos con:  python adquirir.py --puertos")
    time.sleep(2)                     # el Arduino se reinicia al abrir el puerto
    disp.reset_input_buffer()
    return disp


class ArduinoSimulado:
    """Responde como el sketch, con una barra que se enfría. Sólo para probar."""

    def __init__(self, velocidad=10.0):
        import random
        self.r = random.Random(1)
        self.v = velocidad
        self.cola = ["# listo: mandar S para empezar"]
        self.enviando = False
        self.marca = False
        self.t0 = 0.0
        self.prox = 0
        self.id = 0
        self.Ts = None
        self.tau = [9, 11, 13, 10, 12]

    def write(self, b):
        c = b.decode().strip()
        if c == "I":
            cols = ",".join([f"adc{i}" for i in range(1, 6)] + ["adc_amb"]
                            + [f"T{i}" for i in range(1, 6)])
            self.cola += ["# vref_mV: 1100.0", "# periodo_ms: 1000", "# n_promedio: 32",
                          f"# columnas: id,t_ms,{cols},Tamb,estado", "OK I"]
        elif c == "S":
            self.enviando, self.t0, self.prox, self.id = True, time.time(), 0, 0
            self.cola.append("OK S")
        elif c == "X":
            self.enviando = False
            self.cola.append("OK X")
        elif c == "M":
            self.marca = True
            t = int((time.time() - self.t0) * self.v * 1000)
            self.cola.append(f"# MARCA id={self.id} t_ms={t}")
        else:
            self.cola.append(f"OK {c}")

    def readline(self):
        if self.cola:
            return (self.cola.pop(0) + "\n").encode()
        if not self.enviando:
            time.sleep(0.02)
            return b""
        t_ms = (time.time() - self.t0) * self.v * 1000
        if t_ms < self.prox:
            time.sleep(0.01)
            return b""
        t = self.prox / 1000
        self.prox += 1000
        # barra: meseta a 60 °C los primeros 60 s, después se enfría
        Tb = 60.0 if t < 60 else 22 + 38 * math.exp(-(t - 60) / 550)
        T_real = [Tb + 0.2 * (j - 2) * (1 if t < 60 else math.exp(-(t - 60) / 300))
                  for j in range(5)]
        if self.Ts is None:
            self.Ts = list(T_real)
        self.Ts = [s + (T - s) * (1 - math.exp(-1 / tau))
                   for s, T, tau in zip(self.Ts, T_real, self.tau)]
        vals = self.Ts + [22.0]
        adc = [(T * 10 + self.r.gauss(0, 0.3)) * 1024 / 1100 for T in vals]
        est = "MARCA" if self.marca else "OK"
        self.marca = False
        linea = (f"{self.id},{int(t * 1000)}," + ",".join(f"{a:.3f}" for a in adc) + ","
                 + ",".join(f"{a * 1100 / 10240:.3f}" for a in adc) + f",{est}")
        self.id += 1
        return (linea + "\n").encode()

    def reset_input_buffer(self):
        pass

    def close(self):
        pass


def enviar(disp, texto, espera=3.0):
    """Manda un comando y espera OK/ERR. Devuelve las líneas '#' recibidas."""
    disp.write((texto + "\n").encode())
    info, limite = [], time.time() + espera
    while time.time() < limite:
        ln = disp.readline().decode(errors="replace").strip()
        if ln.startswith("#"):
            info.append(ln)
        elif ln.startswith(("OK", "ERR")):
            return info
    raise SystemExit(f"El Arduino no respondió a '{texto}'. ¿Se cargó adquisicion_barra.ino? "
                     f"¿Baudios = {C.BAUDIOS}?")


# ===========================================================================
# 2. Tabla de texto con columnas alineadas (pantalla y archivo .txt)
# ===========================================================================
class TablaTexto:
    """Arma filas alineadas: tiempo, temperaturas de la barra, ambiente, exceso y estado."""

    def __init__(self, columnas):
        self.columnas = columnas
        self.i_id = columnas.index("id")
        self.i_t = columnas.index("t_ms")
        self.nombres_T = [c for c in columnas if c.startswith("T") and c[1:].isdigit()]
        self.i_T = [columnas.index(c) for c in self.nombres_T]
        self.i_amb = columnas.index("Tamb") if "Tamb" in columnas else None
        self.i_est = len(columnas) - 1
        self.ancho = 0
        self.ancho = len(self.encabezado()[0])

    def encabezado(self):
        nom = (f"{'muestra':>7}  {'t [s]':>9}  {'t [min]':>8}  "
               + "  ".join(f"{n:>7}" for n in self.nombres_T)
               + f"  {'Tamb':>6}  {'media':>7}  {'exceso':>7}  estado")
        uni = (f"{'':>7}  {'':>9}  {'':>8}  "
               + "  ".join(f"{'[°C]':>7}" for _ in self.nombres_T)
               + f"  {'[°C]':>6}  {'[°C]':>7}  {'[K]':>7}")
        return [nom, uni, "-" * max(len(nom), self.ancho)]

    @staticmethod
    def _num(x, ancho, dec):
        return f"{'---':>{ancho}}" if (x is None or math.isnan(x)) else f"{x:{ancho}.{dec}f}"

    def fila(self, campos):
        sid = campos[self.i_id]
        t = int(campos[self.i_t]) / 1000
        T = [float(campos[i]) for i in self.i_T]
        Tamb = float(campos[self.i_amb]) if self.i_amb is not None else float("nan")
        validos = [x for x in T if not math.isnan(x)]
        media = sum(validos) / len(validos) if validos else float("nan")
        exceso = media - Tamb
        return (f"{sid:>7}  {t:9.1f}  {t / 60:8.2f}  "
                + "  ".join(self._num(x, 7, 2) for x in T)
                + f"  {self._num(Tamb, 6, 1)}  {self._num(media, 7, 2)}  {self._num(exceso, 7, 2)}"
                + f"  {campos[self.i_est]}")

    def separador(self, texto):
        return f"{'':-<4} {texto} ".ljust(self.ancho, "-")


def exportar_txt(ruta_csv):
    """Convierte un .csv ya guardado en una tabla .txt alineada (para ensayos viejos)."""
    if not os.path.exists(ruta_csv):
        sys.exit(f"No existe {ruta_csv}")
    ruta_txt = os.path.splitext(ruta_csv)[0] + ".txt"
    with open(ruta_csv, encoding="utf-8") as f:
        lineas = [ln.rstrip("\n") for ln in f]
    i_cab = next((i for i, ln in enumerate(lineas) if ln.startswith("pc_s,")), None)
    if i_cab is None:
        sys.exit("El archivo no tiene la fila de columnas 'pc_s,...'")
    columnas = lineas[i_cab].split(",")[1:]
    tabla = TablaTexto(columnas)
    n = 0
    with open(ruta_txt, "w", encoding="utf-8") as g:
        for ln in lineas[:i_cab]:
            g.write(ln + "\n")
        g.write("\n" + "\n".join(tabla.encabezado()) + "\n")
        for ln in lineas[i_cab + 1:]:
            if ln.startswith("# MARCA"):
                d = dict(p.split("=", 1) for p in ln.split(",")[1:] if "=" in p)
                t = int(d.get("t_ms", 0)) / 1000
                g.write(tabla.separador(f"MARCA: inicio del enfriamiento en t = {t:.1f} s") + "\n")
            elif ln.startswith("# NOTA"):
                d = dict(p.split("=", 1) for p in ln.split(",")[1:] if "=" in p)
                g.write(tabla.separador(f"NOTA: {d.get('texto', '')}") + "\n")
            elif ln.startswith("# FIN"):
                g.write("-" * tabla.ancho + "\n" + ln + "\n")
            elif ln.startswith("#") or not ln.strip():
                continue
            else:
                try:
                    g.write(tabla.fila(ln.split(",")[1:]) + "\n")
                    n += 1
                except (ValueError, IndexError):
                    pass
    print(f"Tabla guardada: {ruta_txt}  ({n} muestras)")


# ===========================================================================
# 3. Registro: guarda cada línea y lleva la cuenta de lo que pasa
# ===========================================================================
class Registro:
    def __init__(self, ruta, columnas, encabezado):
        self.ruta = ruta
        self.columnas = columnas
        self.f = open(ruta, "w", encoding="utf-8")
        for ln in encabezado:
            self.f.write(ln + "\n")
        self.f.write("pc_s," + ",".join(columnas) + "\n")
        self.f.flush()
        # misma información, en una tabla alineada fácil de leer
        self.tabla = TablaTexto(columnas)
        self.ruta_txt = os.path.splitext(ruta)[0] + ".txt"
        self.ft = open(self.ruta_txt, "w", encoding="utf-8")
        for ln in encabezado:
            self.ft.write(ln + "\n")
        self.ft.write("\n" + "\n".join(self.tabla.encabezado()) + "\n")
        self.ft.flush()
        self.filas_txt = deque(maxlen=500)  # últimas filas formateadas (para la pantalla)
        self.total_txt = 0                  # cuántas filas se agregaron en total
        n = len([c for c in columnas if c.startswith("adc") and c != "adc_amb"])
        self.i_adc = [columnas.index(f"adc{i}") for i in range(1, n + 1)] + [columnas.index("adc_amb")]
        self.i_T = [columnas.index(f"T{i}") for i in range(1, n + 1)] + [columnas.index("Tamb")]
        self.nombres = [f"T{i}" for i in range(1, n + 1)] + ["Tamb"]
        self.t_pc0 = time.time()
        self.n = self.perdidas = self.invalidas = 0
        self.ultimo_id = None
        self.ultima = None                  # (t_s, adc[], T[], estado)
        self.historia = deque(maxlen=3600)  # (t_s, media_barra, Tamb)
        self.marca = None                   # (t_s, exceso)
        self.eventos = deque(maxlen=6)
        self.lock = threading.Lock()

    def pc(self):
        return time.time() - self.t_pc0

    def evento(self, texto):
        self.eventos.appendleft(f"[{time.strftime('%H:%M:%S')}] {texto}")

    def exceso(self):
        if self.ultima is None:
            return float("nan"), float("nan")
        T = [x for x in self.ultima[2][:-1] if not math.isnan(x)]
        if not T:
            return float("nan"), float("nan")
        return sum(T) / len(T) - self.ultima[2][-1], max(T) - min(T)

    def procesar(self, ln):
        if not ln:
            return
        if ln.startswith("# MARCA"):
            d = dict(p.split("=") for p in ln[8:].split() if "=" in p)
            exc, _ = self.exceso()
            t = int(d.get("t_ms", 0)) / 1000
            self.f.write(f"# MARCA,pc_s={self.pc():.3f},id={d.get('id')},t_ms={d.get('t_ms')},"
                         f"exceso_K={exc:.2f}\n")
            self.f.flush()
            self.marca = (t, exc)
            sep = self.tabla.separador(f"MARCA: inicio del enfriamiento en t = {t:.1f} s")
            self.ft.write(sep + "\n")
            self.ft.flush()
            with self.lock:
                self.filas_txt.append(sep)
            self.total_txt += 1
            self.evento(f"MARCA en t = {t:.1f} s, exceso inicial ≈ {exc:.1f} K")
            return
        if ln.startswith("#") or ln.startswith(("OK", "ERR")):
            return
        campos = ln.split(",")
        try:
            assert len(campos) == len(self.columnas)
            sid, t_ms = int(campos[0]), int(campos[1])
            valores = [float(x) for x in campos[2:-1]]       # 'nan' se acepta
        except (AssertionError, ValueError):
            self.invalidas += 1
            self.f.write(f"# INVALIDA,pc_s={self.pc():.3f},linea={ln}\n")
            self.f.flush()
            self.evento("línea inválida (guardada como comentario)")
            return
        if self.ultimo_id is not None and sid != self.ultimo_id + 1:
            self.perdidas += sid - self.ultimo_id - 1
            self.evento(f"se perdieron {sid - self.ultimo_id - 1} muestras")
        self.ultimo_id = sid
        self.f.write(f"{self.pc():.3f},{ln}\n")
        self.f.flush()
        fila_txt = self.tabla.fila(campos)
        self.ft.write(fila_txt + "\n")
        self.ft.flush()
        self.n += 1
        fila = [float(x) for x in campos[:-1]]
        adc = [fila[i] for i in self.i_adc]
        T = [fila[i] for i in self.i_T]
        with self.lock:
            self.filas_txt.append(fila_txt)
            self.total_txt += 1
            self.ultima = (t_ms / 1000, adc, T, campos[-1])
            Tb = [x for x in T[:-1] if not math.isnan(x)]
            if Tb:
                self.historia.append((t_ms / 1000, sum(Tb) / len(Tb), T[-1]))

    def nota(self, texto):
        t = self.ultima[0] if self.ultima else 0.0
        self.f.write(f"# NOTA,pc_s={self.pc():.3f},id={self.ultimo_id},t_ms={int(t * 1000)},"
                     f"texto={texto.replace(',', ';')}\n")
        self.f.flush()
        sep = self.tabla.separador(f"NOTA (t = {t:.1f} s): {texto}")
        self.ft.write(sep + "\n")
        self.ft.flush()
        with self.lock:
            self.filas_txt.append(sep)
            self.total_txt += 1
        self.evento(f"nota: {texto}")

    def cerrar(self, motivo):
        fin = (f"# FIN,{time.strftime('%Y-%m-%d %H:%M:%S')},motivo={motivo},muestras={self.n},"
               f"perdidas={self.perdidas},invalidas={self.invalidas}")
        self.f.write(fin + "\n")
        self.f.close()
        self.ft.write("-" * self.tabla.ancho + "\n" + fin + "\n")
        self.ft.close()


def lector(disp, reg, parar, duracion):
    while not parar.is_set():
        try:
            ln = disp.readline().decode(errors="replace").strip()
        except Exception as e:
            reg.evento(f"ERROR de lectura: {e}")
            parar.set()
            break
        reg.procesar(ln)
        if duracion and reg.ultima and reg.ultima[0] >= duracion:
            parar.set()


# ===========================================================================
# 4. Pantalla en la terminal
# ===========================================================================
BLOQUES = "▁▂▃▄▅▆▇█"


def mini_grafico(valores, ancho):
    if len(valores) < 2:
        return ""
    paso = max(1, len(valores) // ancho)
    v = valores[::paso][-ancho:]
    lo, hi = min(v), max(v)
    if hi - lo < 1e-9:
        return BLOQUES[3] * len(v)
    return "".join(BLOQUES[int((x - lo) / (hi - lo) * 7)] for x in v)


def pantalla(stdscr, reg, disp, parar, info):
    import curses
    curses.curs_set(0)
    stdscr.nodelay(True)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_GREEN, -1)
    curses.init_pair(2, curses.COLOR_RED, -1)
    curses.init_pair(3, curses.COLOR_CYAN, -1)
    curses.init_pair(4, curses.COLOR_YELLOW, -1)
    VERDE, ROJO, CIAN, AMAR = (curses.color_pair(i) for i in (1, 2, 3, 4))
    pos = C.POSICIONES_CM
    vista_tabla = False

    def esc(y, x, txt, attr=0):
        h, w = stdscr.getmaxyx()
        if 0 <= y < h - 1:
            stdscr.addnstr(y, x, txt, max(w - x - 1, 0), attr)

    def dibujar_sensores(ult, hist):
        esc(3, 0, " Sensor  x [cm]   ADC (0-1023)   T [°C]   estado  "
                  "T - media de la barra (frío ◄ | ► caliente)", curses.A_UNDERLINE)
        if not ult:
            esc(4, 1, "esperando datos del Arduino...")
            return
        _, adc, T, estado = ult
        Tb = [x for x in T[:-1] if not math.isnan(x)]
        media = sum(Tb) / len(Tb) if Tb else float("nan")
        escala = max([0.5] + [abs(x - media) for x in Tb])     # K a fondo de escala
        for j, nombre in enumerate(reg.nombres):
            x = f"{pos[j]:6.1f}" if j < len(pos) and nombre != "Tamb" else "   -  "
            malo = (nombre == "Tamb" and "AMB_" in estado) or (nombre + "_") in estado
            Tt = "  nan " if math.isnan(T[j]) else f"{T[j]:6.2f}"
            esc(4 + j, 0, f" {nombre:6s} {x}   {adc[j]:9.2f}    {Tt}   ")
            esc(4 + j, 40, "FALLA" if malo else "OK", ROJO if malo else VERDE)
            if nombre != "Tamb" and not math.isnan(T[j]):
                d = T[j] - media
                n = int(round(12 * abs(d) / escala))
                barra = (" " * (12 - n) + "◄" * n + "|" + " " * 12) if d < 0 else \
                    (" " * 12 + "|" + "►" * n)
                esc(4 + j, 48, barra + f" {d:+.2f} K", AMAR)
        y = 5 + len(reg.nombres)
        exc, disp_ = reg.exceso()
        esc(y, 0, f" Exceso (media barra - ambiente): {exc:6.2f} K     "
                  f"Diferencia entre sensores: {disp_:5.2f} K")
        if len(hist) > 30:
            dT = (hist[-1][1] - hist[-31][1]) / (hist[-1][0] - hist[-31][0])
            esc(y + 1, 0, f" Velocidad de enfriamiento: {dT * 60:+6.2f} K/min")
        if reg.marca:
            esc(y + 2, 0, f" Inicio del enfriamiento marcado en t = {reg.marca[0]:.0f} s "
                          f"(exceso inicial {reg.marca[1]:.1f} K)", VERDE)
        else:
            esc(y + 2, 0, " Todavía NO se marcó el inicio del enfriamiento (tecla m)", AMAR)
        esc(y + 4, 0, " Media de la barra, últimos minutos:")
        esc(y + 5, 1, mini_grafico([h[1] for h in hist], 60), CIAN)
        esc(y + 7, 0, " Últimos eventos:", curses.A_UNDERLINE)
        for k, ev in enumerate(reg.eventos):
            esc(y + 8 + k, 1, ev)
        esc(y + 15, 0, " ADC = promedio de las lecturas del conversor; "
                       "T = ADC × Vref / 1024 / 10 mV (sin calibrar)", curses.A_DIM)

    def dibujar_tabla(filas):
        h, _ = stdscr.getmaxyx()
        cab = reg.tabla.encabezado()
        for k, ln in enumerate(cab):
            esc(3 + k, 1, ln, curses.A_BOLD if k == 0 else CIAN)
        if not filas:
            esc(3 + len(cab), 1, "esperando datos del Arduino...")
            return
        lugar = max(h - 3 - len(cab) - 3, 1)          # filas que entran en la pantalla
        for k, ln in enumerate(filas[-lugar:]):
            fin = ln.rstrip()
            if ln.startswith("-"):
                attr = VERDE                            # marcas y notas
            elif fin.endswith(" OK") or fin.endswith(" MARCA"):
                attr = 0
            else:
                attr = ROJO                             # alguna falla en esa muestra
            esc(3 + len(cab) + k, 1, ln, attr)

    while not parar.is_set():
        stdscr.erase()
        with reg.lock:
            ult = reg.ultima
            hist = list(reg.historia)
            filas = list(reg.filas_txt)
        t = ult[0] if ult else 0.0
        esc(0, 0, f" ADQUISICIÓN - BARRA 1D   archivo: {reg.ruta}  (+ tabla {reg.ruta_txt})",
            curses.A_BOLD | CIAN)
        esc(1, 0, f" {info}   t = {int(t // 60):02d}:{int(t % 60):02d} min   muestras {reg.n}   "
                  f"perdidas {reg.perdidas}   inválidas {reg.invalidas}")
        if vista_tabla:
            dibujar_tabla(filas)
            ayuda = " [t] vista sensores   [m] marcar inicio del enfriamiento   [n] nota   [q] terminar "
        else:
            dibujar_sensores(ult, hist)
            ayuda = " [t] tabla de datos   [m] marcar inicio del enfriamiento   [n] nota   [q] terminar "
        h, _ = stdscr.getmaxyx()
        esc(h - 2, 0, ayuda, curses.A_REVERSE)
        stdscr.refresh()

        tecla = stdscr.getch()
        if tecla in (ord("t"), ord("T")):
            vista_tabla = not vista_tabla
        elif tecla in (ord("m"), ord("M")):
            disp.write(b"M\n")
        elif tecla in (ord("n"), ord("N")):
            curses.echo()
            stdscr.nodelay(False)
            esc(h - 2, 0, " Nota (Enter para guardar): " + " " * 50)
            stdscr.move(h - 2, 29)
            texto = stdscr.getstr(h - 2, 29, 60).decode(errors="replace")
            curses.noecho()
            stdscr.nodelay(True)
            if texto.strip():
                reg.nota(texto.strip())
        elif tecla in (ord("q"), ord("Q")):
            stdscr.nodelay(False)
            esc(h - 2, 0, " ¿Terminar la adquisición? (s/n) " + " " * 40, curses.A_REVERSE)
            if stdscr.getch() in (ord("s"), ord("S")):
                parar.set()
            stdscr.nodelay(True)
        time.sleep(0.25)


def modo_simple(reg, disp, parar):
    """Sin pantalla interactiva: imprime la tabla de datos; comandos con Enter."""
    def consola():
        while not parar.is_set():
            try:
                c = input().strip()
            except EOFError:
                return
            if c in ("", "m"):
                disp.write(b"M\n")
            elif c.startswith("n "):
                reg.nota(c[2:])
            elif c == "q":
                parar.set()
    threading.Thread(target=consola, daemon=True).start()
    print("Enter = marcar inicio | n texto = nota | q = terminar")
    print(f"Tabla guardándose en: {reg.ruta_txt}\n")
    impresas = 0          # filas de la tabla ya mostradas
    desde_cabecera = 0
    while not parar.is_set():
        time.sleep(1)
        with reg.lock:
            nuevas = reg.total_txt - impresas
            filas = list(reg.filas_txt)[-nuevas:] if nuevas > 0 else []
            impresas = reg.total_txt
        for ln in filas:
            if desde_cabecera % 25 == 0:           # repite la cabecera cada 25 filas
                print("\n".join(reg.tabla.encabezado()))
            print(ln, flush=True)
            desde_cabecera += 1


# ===========================================================================
# 5. Programa principal
# ===========================================================================
def ruta_libre(nombre):
    os.makedirs(C.CARPETA_DATOS, exist_ok=True)
    ruta = os.path.join(C.CARPETA_DATOS, f"{nombre}.csv")
    k = 2
    while os.path.exists(ruta):                 # nunca se pisa un archivo
        ruta = os.path.join(C.CARPETA_DATOS, f"{nombre}_{k}.csv")
        k += 1
    return ruta


def main():
    ap = argparse.ArgumentParser(description="Registro de la barra 1D")
    ap.add_argument("nombre", nargs="?")
    ap.add_argument("--puerto", default=None)
    ap.add_argument("--duracion", type=float, default=None, help="segundos (vacío = hasta q)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--simple", action="store_true")
    ap.add_argument("--puertos", action="store_true")
    ap.add_argument("--txt", metavar="ARCHIVO_CSV",
                    help="convierte un .csv ya guardado en tabla .txt y termina")
    a = ap.parse_args()
    if a.puertos:
        listar_puertos()
        return
    if a.txt:
        exportar_txt(a.txt)
        return
    nombre = a.nombre or input("Nombre del ensayo (ej: ensayo_A, meseta_amb, escalon_T1): ").strip()
    nombre = "".join(c if c.isalnum() or c in "-_" else "_" for c in nombre) or "ensayo"
    puerto = "SIMULADO" if a.demo else (a.puerto or C.PUERTO)
    disp = ArduinoSimulado() if a.demo else abrir_puerto(puerto)

    info = []
    for c in (f"P{C.PERIODO_MS}", f"N{C.N_PROMEDIO}") + ((f"V{C.VREF_MV}",) if C.VREF_MV else ()) + ("I",):
        info += enviar(disp, c)
    cols = next(ln.split(":", 1)[1].strip() for ln in info if ln.startswith("# columnas"))
    columnas = cols.split(",")
    ruta = ruta_libre(nombre)
    encabezado = [f"# ensayo: {nombre}", f"# fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                  f"# puerto: {puerto}", f"# posiciones_cm: {C.POSICIONES_CM}",
                  f"# barra: {C.BARRA['nombre']}"] + [ln for ln in info if not ln.startswith("# columnas")]
    if a.demo:
        encabezado.insert(0, "# SIMULADO: datos de prueba, no son mediciones")
    reg = Registro(ruta, columnas, encabezado)
    parar = threading.Event()
    enviar(disp, "S")
    reg.t_pc0 = time.time()
    hilo = threading.Thread(target=lector, args=(disp, reg, parar, a.duracion), daemon=True)
    hilo.start()

    motivo = "usuario"
    try:
        usar_curses = not a.simple and sys.stdout.isatty()
        if usar_curses:
            try:
                import curses
                locale.setlocale(locale.LC_ALL, "")
                curses.wrapper(pantalla, reg, disp, parar, f"puerto {puerto}")
            except ImportError:
                print("Sin 'curses' (en Windows: pip install windows-curses). Modo simple.")
                modo_simple(reg, disp, parar)
        else:
            modo_simple(reg, disp, parar)
        if a.duracion and reg.ultima and reg.ultima[0] >= a.duracion:
            motivo = "duración"
    except KeyboardInterrupt:
        motivo = "Ctrl+C"
    finally:
        parar.set()
        hilo.join(timeout=3)
        try:
            disp.write(b"X\n")
        except Exception:
            pass
        disp.close()
        reg.cerrar(motivo)
    print(f"\nGuardado: {ruta}")
    print(f"Tabla:    {reg.ruta_txt}")
    print(f"  {reg.n} muestras, {reg.perdidas} perdidas, {reg.invalidas} líneas inválidas")
    if reg.marca:
        print(f"  inicio del enfriamiento: t = {reg.marca[0]:.1f} s, exceso ≈ {reg.marca[1]:.1f} K")
    else:
        print("  OJO: no se marcó el inicio. Si es un ensayo de enfriamiento, anotar el instante "
              "en config.T_INICIO_S.")


if __name__ == "__main__":
    main()
