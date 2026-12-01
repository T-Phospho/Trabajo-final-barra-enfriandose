# Trabajo-final-barra-enfriandose
python3 analisis_informe.py          # -> figuras/f1..f5.pdf y resultados.json (~15 s)
python3 analisis_complementario.py   # -> extra.json
pdflatex informe.tex && pdflatex informe.tex
Los parámetros que dependen del montaje (C, L, posiciones, muestras de reposo y corte por el salto eléctrico) están al comienzo de analisis\_informe.py. 
Herramientas: las figuras y los números de este informe se generaron con Python 3.13, NumPy 2.5.3, SciPy 1.18.1 y Matplotlib 3.11.2 \cite{python}, y con pdf\LaTeX. La adquisición usó Arduino IDE, la biblioteca DHT de Adafruit y pyserial.
