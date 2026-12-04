# Identificación de fases del compostaje

Trabajo de Título INFO-1197 — Nicolás Escobar Videla
Profesor guía: Ricardo Soto Catalán · Profesor co-guía: Andrés Pérez-San Martín

Software de escritorio que identifica las fases del proceso de compostaje
(mesófila, termófila, enfriamiento y maduración) a partir de la curva de
temperatura de una pila.

Se implementan y contrastan cuatro técnicas de análisis de series temporales:

- **Detección de puntos de cambio**, que segmenta la curva en tramos con comportamiento homogéneo.
- **Dynamic Time Warping (DTW)**, que compara la forma de la curva con ventanas de referencia de cada fase.
- **Híbrido** (Etapa 3, técnica recomendada): los puntos de cambio proponen los tramos y DTW
  decide la fase de cada uno, respetando el orden del proceso y la regla térmica de 40 °C. El
  número de tramos se calcula en cada curva con la derivada discreta de la temperatura.
- **KNN-DTW**: plantillas por fase (DBA) y KNN sobre fragmentos causales; clasifica con días pasados.

Resultado final (Etapa 4, 28 curvas reales, validación dejando una curva fuera): el híbrido
obtuvo F1 macro 0,81 y 4,3 días de error medio en el inicio de las fases.

## Estado del proyecto

| Etapa | Contenido | Estado |
|---|---|---|
| 1 | Definición del problema, objetivos y requerimientos | Entregada |
| 2 | Diseño del software e implementación inicial (núcleo de análisis) | Entregada |
| 3 | Enfoque híbrido, aplicación de escritorio, pruebas y validación preliminar | Entregada |
| 4 | Etiquetado de pilas de campo, validación final, reporte PDF, comparación de pilas e informe final | Entregada |

## Estructura del repositorio

```
├── compostaje/            Núcleo de análisis (capa Modelo del diseño MVC)
│   ├── serie.py             SerieTemperatura
│   ├── importador.py        ImportadorDatos (CSV/XLSX)
│   ├── validador.py         ValidadorDatos
│   ├── preprocesador.py     Preprocesador (periodo diario, PCHIP y filtro de ruido)
│   ├── filtros.py           Savitzky-Golay, mediana + media móvil y polinomio de grado 12
│   ├── identificadores.py   IdentificadorFases y sus tres estrategias, ModeloFases
│   ├── knn_dtw.py           Plantillas por fase y clasificador KNN-DTW causal
│   ├── resultado.py         ResultadoFases
│   ├── exportador.py        ExportadorReporte (reporte PDF y CSV)
│   ├── comparacion.py       Tabla de comparación de varias pilas
│   ├── indicadores.py       Higienización (55 °C × 3 días) e inicio tardío de la termófila
│   ├── manejos.py           Registro de manejos (volteo, riego...) y relación con recalentamientos
│   ├── proyeccion.py        Proyección de la fecha de inicio de la maduración
│   └── compilacion.py       Carga de la compilación de datos del proyecto
├── app/                   Aplicación de escritorio (Vista y Controlador)
│   ├── main.py
│   ├── vista.py             VentanaPrincipal, GraficoFases, PanelComparacion
│   └── controlador.py       ControladorPrincipal
├── experimentos/          Evaluación de técnicas, rendimiento y entrenamiento del modelo
├── tests/                 Pruebas unitarias, de integración y de regresión (pytest)
├── etapa2/                Scripts de la Etapa 2, sin cambios (línea base "antes")
├── abrir_app.py           Abre la aplicación con doble clic o desde VS Code
└── compostaje.spec        Configuración de PyInstaller para generar el ejecutable
```

## Instalación

Python 3.10 o superior:

```
python -m pip install -r requirements.txt
```

## Datos

Los scripts usan `Compilacion_temperatura_compost.xlsx`, que **no se incluye en el
repositorio**.

## Uso

```
python experimentos/etiquetado_criterio.py  # etiquetas de las pilas de campo (una vez)
python experimentos/entrenar_modelo.py      # genera el modelo y las duraciones en app/recursos/ (una vez)
python -m app.main                         # abre la aplicación
python -m pytest                           # pruebas automáticas
```

Sin el modelo de fases, la aplicación funciona solo con la técnica de puntos de cambio.

Funciones de la aplicación: identificar las fases (híbrido, DTW o puntos de cambio), ver la
fase actual y las fechas de cada tramo, saber si se cumplió la higienización (más de 55 °C
durante 3 días), registrar manejos (se guardan en `<registro>_manejos.csv` junto al archivo),
estimar cuándo comenzaría la maduración, comparar varias pilas (también desde un Excel con
una pila por hoja o por columna) y exportar reportes en PDF o CSV.
Acepta archivos CSV o XLSX con una columna de tiempo (fechas o días transcurridos) y una de
temperatura en °C.

### Resultados del informe final (Etapa 4)

Ejecutar en este orden. Cada script escribe sus tablas y figuras en `salida_etapa4/`:

| Script | Resultado | Tiempo aprox. |
|---|---|---|
| `experimentos/etiquetado_criterio.py` | Etiquetas de las pilas de campo con el criterio del co-guía (PDF y planilla para revisar) | 1 min |
| `experimentos/comparar_etiquetado.py` | Software de la Etapa 3 frente al criterio, pila por pila | 2 min |
| `experimentos/entrenar_modelo.py` | Modelo de la aplicación con las 28 curvas del conjunto oficial | 1 min |
| `experimentos/evaluacion_final.py` | Técnicas × variantes (LOO), Etapa 3 vs 4 en campo, casos atípicos | 5 min |
| `experimentos/detalle_por_curva.py` | Resultado LOO por curva y en las 5 series de referencia | 2 min |
| `experimentos/bootstrap_final.py` | Bootstrap OOB con 28 curvas (admite `--inicio` y `--cantidad` para repartirlo; `--resumir` al final) | ~4 h |
| `experimentos/rendimiento.py --salida salida_etapa4` | Rendimiento y estrés | 3 min |
| `experimentos/figuras_metodologia.py` | Esquema del híbrido, fragmentos y particiones | 1 min |
| `experimentos/validar_proyeccion.py` | Error de la proyección de la maduración (dejando una curva fuera) | 1 min |
| `experimentos/capturas_app.py` | Capturas de la aplicación y de los reportes PDF | 1 min |

Si existe `salida_etapa4/etiquetado/Etiquetado_revisado.xlsx` (la planilla de etiquetado
revisada), sus decisiones (OK, Corregir con días corregidos, Dudosa) reemplazan la propuesta.

Los scripts de la Etapa 3 (`evaluar_tecnicas.py`, `comparar_filtros.py`, `plantillas_*.py`,
`bootstrap_oob.py`, `validacion_campo.py`, `material_etiquetado.py`) se conservan y escriben en
`salida_etapa3/`.

Para reproducir los resultados de la Etapa 2 (la prueba de regresión los compara con el paquete):

```
cd etapa2
python preprocesamiento.py ../Compilacion_temperatura_compost.xlsx
python changepoint.py
python dtw_fases.py
```

## Ejecutable para Windows

```
pip install pyinstaller
python -m PyInstaller compostaje.spec
```

El ejecutable queda en `dist/FasesCompostaje/FasesCompostaje.exe`. Antes, generar el modelo
y las duraciones con `experimentos/entrenar_modelo.py`.
