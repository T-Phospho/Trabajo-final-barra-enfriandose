# Trabajo-final-barra-enfriandose

Informe final: `trabajofinal.tex` (fuente) y `trabajofinal.pdf` (compilado).

## Requisitos
Python 3 con numpy, scipy y matplotlib; pyserial solo para adquirir datos:
```
pip install numpy scipy matplotlib pyserial
```

## Estructura
- `datos/`: datos originales de los ensayos (2ahora = ensayo A, 3ahora = ensayo B), sin modificar.
- `figuras/`: figuras del informe (f1 a f6).
- `config.py`: parámetros medidos (barra, sensores, archivos, corrimiento del ambiente).
- Todos los `.py` tienen que estar en la misma carpeta: adquirir.py, config.py, modelos.py, analisis.py, analisis_informe.py, analisis_complementario.py.

## Reproducción
Con el sketch de arduino, lo cargamos a un Arduino UNO, con los LM35 en los pines A0 a A4 y el DHT11 en el pin 7.

```
python3 adquirir.py nombre_ensayo      # -> datos/nombre_ensayo.csv y datos/nombre_ensayo.txt
python3 analisis.py                    # -> resultados/resumen.txt y figuras/fig1..fig7
python3 analisis_informe.py            # -> figuras/f1..f5.pdf y resultados.json (~15 s)
python3 analisis_complementario.py     # -> figuras/f6.pdf, extra.json, A_desde_maximo.json, ventanas_desde_maximo.json
pdflatex trabajofinal.tex && pdflatex trabajofinal.tex
```

Los parámetros medidos (masa, largo, diámetro, propiedades del cobre, posiciones de los sensores) están en `config.py`. Las muestras de reposo y el corte por el salto eléctrico del ensayo A están al comienzo de `analisis_informe.py`.

## Herramientas
Las figuras y los números del informe se generaron con Python 3.13, NumPy 2.5.3, SciPy 1.18.1 y Matplotlib 3.11.2, y el informe se compiló con pdfLaTeX. La adquisición usó Arduino IDE, la biblioteca DHT de Adafruit y pyserial.
