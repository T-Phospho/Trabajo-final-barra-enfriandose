"""
config.py  -  TODOS los datos que hay que completar están acá.

Unidades: lo que dice cada nombre (_cm, _m, _kg, _s, _mV).
Lo marcado  # MEDIR  debe reemplazarse por lo medido en el laboratorio.
"""

# ---------------------------------------------------------------------------
# BARRA (medida en el laboratorio)
# ---------------------------------------------------------------------------
BARRA = {
    "nombre": "maciza",
    "masa_kg": 0.2240,      "u_masa_kg": 0.0001,
    "largo_m": 0.504,       "u_largo_m": 0.001,
    "diametro_m": 0.0080,   "u_diametro_m": 0.0001,
}
# Cobre (valores de la cátedra). cp y k se toman de tabla.
RHO = 8960.0          # kg/m3
CP = 385.0            # J/(kg K)
K = 400.0             # W/(m K)
U_CP_RELATIVA = 0.02  # 2 %: la aleación real puede diferir de la tabla

# ---------------------------------------------------------------------------
# SENSORES
# ---------------------------------------------------------------------------
CANALES = ["T1", "T2", "T3", "T4", "T5"]          # en el mismo orden que A0..A4
POSICIONES_CM = [0.0, 12.5, 25.0, 37.5, 50.0]     # desde un extremo, en cm  # MEDIR
VREF_MV = None        # tensión medida en el pin AREF (mV). None = 1100 nominal  # MEDIR

# Retardo de cada sensor, en segundos. Si se hicieron los ensayos escalón
# (ESCALONES abajo), se calcula solo. Si no, se puede escribir a mano o
# dejar en None (sin corrección por retardo).
TAU_S = None          # ej: {"T1": 9.0, "T2": 11.0, ...}

# ---------------------------------------------------------------------------
# ADQUISICIÓN
# ---------------------------------------------------------------------------
PUERTO = "/dev/ttyUSB0"     # Linux: /dev/ttyACM0 o /dev/ttyUSB0 ; Windows: COM3
BAUDIOS = 115200
PERIODO_MS = 1000
N_PROMEDIO = 32
CARPETA_DATOS = "datos"

# ---------------------------------------------------------------------------
# ARCHIVOS PARA EL ANÁLISIS (los genera adquirir.py dentro de datos/)
# ---------------------------------------------------------------------------
ENSAYO_AJUSTE = "datos/2ahora.csv"        # con este se ajusta H
ENSAYO_PREDICCION = "datos/3ahora.csv"    # este se predice con el H de A
# Opcionales (dejar la lista vacía si no se hicieron):
MESETAS = []          # calibración: ["datos/meseta_amb.csv", "datos/meseta_50C.csv"]
ESCALONES = {}        # retardo: {"T1": "datos/escalon_T1.csv", ...}
T_INICIO_S = {}       # si no se marcó el inicio: {"datos/ensayo_A.csv": 300.0}
T_FIN_S = {"datos/2ahora.csv": 1864.0}   # corte: salto eléctrico en 2ahora a t = 1865 s desde la marca
# Corrimiento LM35 - DHT11 medido con la barra en reposo al comienzo de cada ensayo
# (A: 1,31 K; B: 1,23 K). Se SUMA al ambiente medido. 0.0 = sin corregir.
CORRIMIENTO_AMB_K = 1.27

# ---------------------------------------------------------------------------
# ANÁLISIS (en general no hace falta tocar)
# ---------------------------------------------------------------------------
DURACION_S = 3600.0         # tiempo analizado desde el inicio del enfriamiento
EXCESO_MINIMO_K = 2.0       # no se usan datos con T - Tamb menor a esto
VENTANA_S = 600.0           # ancho de las ventanas temporales
N_CELDAS = 40               # modelo 1D: número de celdas
DT_S = 1.0                  # modelo 1D: paso de tiempo
EXTREMOS = "robin"          # "aislado" o "robin" (las puntas también pierden calor)
