"""Capa Vista: ventana principal, gráfico de fases y comparación de pilas (PySide6 + pyqtgraph)."""

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QScrollArea,
                               QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolBar,
                               QVBoxLayout, QWidget)

from compostaje import COLORES, FASES

pg.setConfigOptions(antialias=True, background="w", foreground="k")
TEXTO_SOBRE_COLOR = "#222222"   # texto oscuro sobre los colores claros de las fases
MARGEN_DIAS, MARGEN_C = 2, 5    # margen alrededor de los datos hasta donde se puede desplazar
ALTO_FILA_COMPARACION = 190     # píxeles por pila en la vista de comparación


class EjeFechas(pg.AxisItem):
    """Eje horizontal en días que muestra la fecha calendario cuando el registro trae fechas."""

    def __init__(self):
        super().__init__(orientation="bottom")
        self.inicio = None

    def fijar_inicio(self, fecha):
        self.inicio = None if fecha is None else pd.Timestamp(fecha).normalize()
        self.picture = None          # obliga a redibujar las marcas
        self.update()

    def tickStrings(self, values, scale, spacing):
        if self.inicio is None:
            return super().tickStrings(values, scale, spacing)
        return [(self.inicio + pd.Timedelta(days=round(v))).strftime("%d-%m") for v in values]

    def tickSpacing(self, minVal, maxVal, size):
        # en modo fecha, marcas en días enteros (1, 2, 7, 14 o 30 días según el espacio)
        if self.inicio is None:
            return super().tickSpacing(minVal, maxVal, size)
        rango = max(maxVal - minVal, 1)
        caben = max(size / 45, 1)                       # ~45 px por etiqueta dd-mm
        paso = next((p for p in (1, 2, 7, 14, 30, 60) if rango / p <= caben), 90)
        return [(paso, 0), (1 if paso > 1 else 0.5, 0)]


def etiqueta_eje_x(serie):
    if serie.fecha_inicio is None:
        return "Días desde el inicio del registro"
    return f"Fecha (el registro comienza el {serie.fecha_de_dia(0):%d-%m-%Y})"


def limitar_vista(plot_item, x_max, y_min, y_max):
    """Impide desplazar o alejar el gráfico más allá de los datos (más un margen)."""
    x0, x1 = -MARGEN_DIAS, x_max + MARGEN_DIAS
    y0, y1 = min(y_min, 40) - MARGEN_C, max(y_max, 40) + MARGEN_C
    vb = plot_item.getViewBox()
    vb.setLimits(xMin=x0, xMax=x1, yMin=y0, yMax=y1,
                 minXRange=3, maxXRange=x1 - x0, minYRange=5, maxYRange=y1 - y0)
    vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)


def sombrear_fases(plot_item, resultado):
    """Agrega el fondo de color de cada fase y devuelve las regiones creadas."""
    regiones = []
    for fase, ini, fin in resultado.segmentos():
        color = QColor(COLORES[fase])
        color.setAlpha(140)
        reg = pg.LinearRegionItem((ini, fin), movable=False, brush=color, pen=pg.mkPen(None))
        reg.setZValue(-10)
        plot_item.addItem(reg)
        regiones.append(reg)
    return regiones


def linea_40(plot_item):
    plot_item.addItem(pg.InfiniteLine(40, angle=0, pen=pg.mkPen("#888", style=Qt.DashLine),
                                      label="40 °C", labelOpts=dict(position=0.03, color="#666")))


class GraficoFases(pg.PlotWidget):
    """Curva de temperatura con las fases coloreadas de fondo (RF-03, RF-06)."""

    def __init__(self):
        self.eje_x = EjeFechas()
        super().__init__(axisItems={"bottom": self.eje_x})
        self.setLabel("bottom", "Días desde el inicio del registro")
        self.setLabel("left", "Temperatura (°C)")
        self.showGrid(x=True, y=True, alpha=0.2)
        self.addLegend(offset=(-10, 10))
        self._regiones = []
        self.procesada = None
        self.resultado = None
        self.al_mover = None          # función que recibe el texto de la posición del mouse
        self.scene().sigMouseMoved.connect(self._mouse_movido)

    def _mouse_movido(self, pos):
        if self.procesada is None or self.al_mover is None:
            return
        if not self.getPlotItem().sceneBoundingRect().contains(pos):
            return
        x = self.getPlotItem().getViewBox().mapSceneToView(pos).x()
        dia = int(round(x))
        if not 0 <= dia < len(self.procesada):
            return
        texto = f"{self.procesada.texto_dia(dia)} · {self.procesada.temperaturas[dia]:.1f} °C"
        if self.resultado is not None:
            texto += f" · {self.resultado.fase_por_dia[dia]}"
        self.al_mover(texto)

    def mostrar_curva(self, cruda, procesada):
        self.clear()
        self._regiones = []
        self.procesada, self.resultado = procesada, None
        self.eje_x.fijar_inicio(procesada.fecha_inicio)
        self.setLabel("bottom", etiqueta_eje_x(procesada))
        linea_40(self.getPlotItem())
        self.plot(cruda.tiempos, cruda.temperaturas, pen=None, symbol="o", symbolSize=4,
                  symbolBrush="#9a9a9a", symbolPen=None, name="Medición")
        self.plot(procesada.tiempos, procesada.temperaturas, pen=pg.mkPen("k", width=2),
                  name="Curva suavizada")
        y = np.concatenate([cruda.temperaturas, procesada.temperaturas])
        limitar_vista(self.getPlotItem(), procesada.tiempos.max() + 1, y.min(), y.max())

    def mostrar_fases(self, resultado):
        for r in self._regiones:
            self.removeItem(r)
        self.resultado = resultado
        self._regiones = sombrear_fases(self.getPlotItem(), resultado)


class PanelComparacion(QWidget):
    """Varias pilas, una debajo de otra con el mismo eje de días, y una tabla resumen (US-10)."""

    COLUMNAS = [("Pila", "pila"), ("Inicio registro", "fecha_inicio_registro"),
                ("Duración (días)", "dias"), ("T máx (°C)", "t_max"),
                ("Días ≥ 40 °C", "dias_sobre_40"), ("Inicio termófila", "inicio_termófila"),
                ("Días termófila", "dias_termófila"), ("Recalent.", "recalentamientos"),
                ("Inicio enfriam.", "inicio_enfriamiento"), ("Inicio maduración", "inicio_maduración"),
                ("Fase actual", "fase_actual")]

    def __init__(self):
        super().__init__()
        capa = QVBoxLayout(self)
        self.lbl = QLabel("Use «Comparar pilas…» para abrir dos o más registros. "
                          "Para ver otra técnica, cámbiela en el menú «Técnica».")
        self.lbl.setWordWrap(True)
        self.graficos = pg.GraphicsLayoutWidget()
        self.desplazable = QScrollArea()
        self.desplazable.setWidgetResizable(True)
        self.desplazable.setWidget(self.graficos)
        self.tabla = QTableWidget(0, len(self.COLUMNAS))
        self.tabla.setHorizontalHeaderLabels([c for c, _ in self.COLUMNAS])
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tabla.horizontalHeader().setStretchLastSection(True)
        self.tabla.setEditTriggers(QTableWidget.NoEditTriggers)
        division = QSplitter(Qt.Vertical)
        division.addWidget(self.desplazable)
        division.addWidget(self.tabla)
        division.setSizes([430, 170])
        capa.addWidget(self.lbl)
        capa.addWidget(division)
        self.plots = []

    def mostrar(self, elementos, resumen, tecnica):
        """elementos: [(cruda, procesada, resultado)]; resumen: DataFrame de tabla_comparacion."""
        self.graficos.clear()
        self.plots = []
        x_max = max(p.tiempos.max() for _, p, _ in elementos) + 1
        y_min = min(min(c.temperaturas.min(), p.temperaturas.min()) for c, p, _ in elementos)
        y_max = max(max(c.temperaturas.max(), p.temperaturas.max()) for c, p, _ in elementos)
        for i, (cruda, procesada, resultado) in enumerate(elementos):
            eje = EjeFechas()
            eje.fijar_inicio(procesada.fecha_inicio)
            plot = self.graficos.addPlot(row=i, col=0, axisItems={"bottom": eje})
            inicio = f" · desde {procesada.fecha_de_dia(0):%d-%m-%Y}" if procesada.fecha_inicio is not None else ""
            plot.setTitle(f"{cruda.nombre}{inicio}", size="10pt")
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setLabel("left", "°C")
            sombrear_fases(plot, resultado)
            linea_40(plot)
            plot.plot(cruda.tiempos, cruda.temperaturas, pen=None, symbol="o", symbolSize=4,
                      symbolBrush="#9a9a9a", symbolPen=None)
            plot.plot(procesada.tiempos, procesada.temperaturas, pen=pg.mkPen("k", width=1.6))
            limitar_vista(plot, x_max, y_min, y_max)       # mismas escalas en todas las pilas
            if self.plots:
                plot.setXLink(self.plots[0])               # el zoom en días se aplica a todas
                plot.setYLink(self.plots[0])
            self.plots.append(plot)
        self.plots[-1].setLabel("bottom", "Fecha de cada registro (todas alineadas por día del proceso)"
                                if all(p.fecha_inicio is not None for _, p, _ in elementos)
                                else "Días desde el inicio del registro")
        self.graficos.setMinimumHeight(ALTO_FILA_COMPARACION * len(elementos))

        self.tabla.setRowCount(len(resumen))
        for i, fila in resumen.reset_index(drop=True).iterrows():
            for j, (_, clave) in enumerate(self.COLUMNAS):
                v = fila[clave]
                vacio = v is None or (isinstance(v, float) and np.isnan(v))
                if vacio:
                    texto = "—"
                elif clave.startswith("inicio_"):          # fecha y día del proceso
                    fecha = fila.get("fecha_" + clave)
                    texto = f"{fecha} (día {int(v)})" if isinstance(fecha, str) else f"día {int(v)}"
                elif clave in ("t_max", "fecha_inicio_registro", "pila", "fase_actual"):
                    texto = str(v)
                else:
                    texto = f"{int(v)}"
                item = QTableWidgetItem(texto)
                if clave == "fase_actual":
                    item.setBackground(QColor(COLORES[v]))
                    item.setForeground(QColor(TEXTO_SOBRE_COLOR))
                self.tabla.setItem(i, j, item)
        self.lbl.setText(f"{len(elementos)} pilas comparadas con la técnica «{tecnica}». "
                         "Cambie la técnica en el menú superior para recalcular. "
                         "El zoom y el desplazamiento se aplican a todas a la vez.")


class VentanaPrincipal(QMainWindow):
    """Barra de acciones, pestaña de un registro y pestaña de comparación."""

    abrir = Signal(str)
    identificar = Signal(str)
    exportar = Signal(str)
    comparar = Signal(list, str)
    exportar_comparacion = Signal(str)
    tecnica_cambiada = Signal(str)

    def __init__(self, tecnicas):
        super().__init__()
        self.setWindowTitle("Fases del compostaje")
        self.resize(1150, 680)

        barra = QToolBar("Acciones")
        barra.setMovable(False)
        self.addToolBar(barra)
        self.accion_abrir = QAction("Abrir registro…", self)
        self.accion_abrir.triggered.connect(self._elegir_archivo)
        barra.addAction(self.accion_abrir)
        barra.addSeparator()
        barra.addWidget(QLabel(" Técnica: "))
        self.combo_tecnica = QComboBox()
        self.combo_tecnica.addItems(tecnicas)
        self.combo_tecnica.currentTextChanged.connect(self.tecnica_cambiada.emit)
        barra.addWidget(self.combo_tecnica)
        self.accion_identificar = QAction("Identificar fases", self)
        self.accion_identificar.triggered.connect(
            lambda: self.identificar.emit(self.combo_tecnica.currentText()))
        barra.addAction(self.accion_identificar)
        barra.addSeparator()
        self.accion_exportar = QAction("Exportar reporte…", self)
        self.accion_exportar.triggered.connect(self._elegir_destino)
        barra.addAction(self.accion_exportar)
        barra.addSeparator()
        self.accion_comparar = QAction("Comparar pilas…", self)
        self.accion_comparar.triggered.connect(self._elegir_varios)
        barra.addAction(self.accion_comparar)
        self.accion_exportar_comp = QAction("Exportar comparación…", self)
        self.accion_exportar_comp.triggered.connect(self._elegir_destino_comparacion)
        self.accion_exportar_comp.setEnabled(False)
        barra.addAction(self.accion_exportar_comp)

        # --- pestaña 1: un registro ---
        self.grafico = GraficoFases()
        lateral = QWidget()
        capa = QVBoxLayout(lateral)
        self.lbl_serie = QLabel("Ningún registro abierto")
        self.lbl_serie.setWordWrap(True)
        self.lbl_serie.setFont(QFont("", 11, QFont.Bold))
        self.lbl_fase = QLabel("—")
        self.lbl_fase.setAlignment(Qt.AlignCenter)
        self.lbl_fase.setFont(QFont("", 15, QFont.Bold))
        self.lbl_fase.setMinimumHeight(48)
        self.tabla = QTableWidget(len(FASES), 2)
        self.tabla.setHorizontalHeaderLabels(["Fase", "Días"])
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabla.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabla.setMaximumHeight(150)
        for i, f in enumerate(FASES):
            item = QTableWidgetItem(f)
            item.setBackground(QColor(COLORES[f]))
            item.setForeground(QColor(TEXTO_SOBRE_COLOR))   # legible también en modo oscuro
            self.tabla.setItem(i, 0, item)
            self.tabla.setItem(i, 1, QTableWidgetItem("—"))
        self.tabla_tramos = QTableWidget(0, 4)
        self.tabla_tramos.setHorizontalHeaderLabels(["Fase", "Desde", "Hasta", "Días"])
        self.tabla_tramos.verticalHeader().setVisible(False)
        self.tabla_tramos.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabla_tramos.setEditTriggers(QTableWidget.NoEditTriggers)
        self.lista_avisos = QListWidget()
        self.lista_avisos.setWordWrap(True)
        self.lista_avisos.setMaximumHeight(110)
        capa.addWidget(self.lbl_serie)
        capa.addWidget(QLabel("Fase actual"))
        capa.addWidget(self.lbl_fase)
        capa.addWidget(QLabel("Duración de cada fase"))
        capa.addWidget(self.tabla)
        capa.addWidget(QLabel("Registro de fases (cada tramo)"))
        capa.addWidget(self.tabla_tramos)
        capa.addWidget(QLabel("Avisos de validación"))
        capa.addWidget(self.lista_avisos)
        self.grafico.al_mover = self.mostrar_estado
        division = QSplitter()
        division.addWidget(self.grafico)
        division.addWidget(lateral)
        division.setSizes([790, 360])

        # --- pestaña 2: comparación ---
        self.comparacion = PanelComparacion()

        self.pestanas = QTabWidget()
        self.pestanas.addTab(division, "Registro")
        self.pestanas.addTab(self.comparacion, "Comparación")
        self.setCentralWidget(self.pestanas)
        self.habilitar_acciones(serie=False, resultado=False)
        self.statusBar().showMessage("Abra un registro de temperatura (CSV o XLSX), "
                                     "o compare varias pilas.")

    # --- interacción con el usuario ---------------------------------------
    def _elegir_archivo(self):
        ruta = self.seleccionar_archivo()
        if ruta:
            self.abrir.emit(ruta)

    def seleccionar_archivo(self) -> str:
        ruta, _ = QFileDialog.getOpenFileName(self, "Abrir registro de temperatura", "",
                                              "Registros (*.csv *.xlsx *.xls)")
        return ruta

    def _elegir_varios(self):
        rutas, _ = QFileDialog.getOpenFileNames(self, "Seleccione dos o más registros", "",
                                                "Registros (*.csv *.xlsx *.xls)")
        if rutas:
            self.comparar.emit(rutas, self.combo_tecnica.currentText())

    def _elegir_destino(self):
        ruta, _ = QFileDialog.getSaveFileName(self, "Exportar reporte", "reporte_fases.pdf",
                                              "Reporte PDF (*.pdf);;Fases por día CSV (*.csv)")
        if ruta:
            self.exportar.emit(ruta)

    def _elegir_destino_comparacion(self):
        ruta, _ = QFileDialog.getSaveFileName(self, "Exportar comparación", "comparacion.csv",
                                              "CSV (*.csv)")
        if ruta:
            self.exportar_comparacion.emit(ruta)

    # --- actualizaciones que llama el controlador --------------------------
    def habilitar_acciones(self, serie: bool, resultado: bool):
        self.accion_identificar.setEnabled(serie)
        self.accion_exportar.setEnabled(resultado)

    def mostrar_serie(self, cruda, procesada, avisos):
        self.pestanas.setCurrentIndex(0)
        self.grafico.mostrar_curva(cruda, procesada)
        periodo = (f"\n{procesada.fecha_de_dia(0):%d-%m-%Y} a "
                   f"{procesada.fecha_de_dia(procesada.tiempos.max()):%d-%m-%Y}"
                   if procesada.fecha_inicio is not None else "")
        self.lbl_serie.setText(f"{cruda.nombre}\n{len(cruda)} mediciones · "
                               f"{procesada.duracion():.0f} días{periodo}")
        self.tabla_tramos.setRowCount(0)
        self.lbl_fase.setText("—")
        self.lbl_fase.setStyleSheet("")
        for i in range(len(FASES)):
            self.tabla.item(i, 1).setText("—")
        self.lista_avisos.clear()
        for a in avisos:
            item = QListWidgetItem(("⛔ " if a.nivel == "error" else "⚠ ") + a.mensaje)
            self.lista_avisos.addItem(item)
        if not avisos:
            self.lista_avisos.addItem("✓ Sin observaciones")

    def mostrar_resultado(self, resultado, segundos):
        self.grafico.mostrar_fases(resultado)
        fase = resultado.fase_actual()
        self.lbl_fase.setText(fase)
        self.lbl_fase.setStyleSheet(f"background:{COLORES[fase]}; color:{TEXTO_SOBRE_COLOR}; "
                                    "border-radius:6px;")
        for i, (f, n) in enumerate(resultado.duracion_por_fase().items()):
            self.tabla.item(i, 1).setText(str(n))
        serie = self.grafico.procesada
        tramos = resultado.segmentos()
        self.tabla_tramos.setRowCount(len(tramos))
        for i, (f, ini, fin) in enumerate(tramos):
            fmt = "%d-%m-%Y"
            desde = serie.texto_dia(ini, fmt) if serie is not None else f"día {int(ini)}"
            hasta = serie.texto_dia(fin - 1, fmt) if serie is not None else f"día {int(fin - 1)}"
            celdas = [f, desde, hasta, str(int(fin - ini))]
            for j, texto in enumerate(celdas):
                item = QTableWidgetItem(texto)
                if j == 0:
                    item.setBackground(QColor(COLORES[f]))
                    item.setForeground(QColor(TEXTO_SOBRE_COLOR))
                self.tabla_tramos.setItem(i, j, item)
        self.tabla_tramos.resizeColumnsToContents()
        coh = "secuencia coherente" if resultado.es_coherente() else "secuencia NO coherente"
        self.statusBar().showMessage(f"{resultado.tecnica}: {len(resultado.segmentos())} tramos, "
                                     f"{coh} · {segundos:.2f} s")

    def mostrar_comparacion(self, elementos, resumen, tecnica, omitidos, cambiar_pestana=True):
        self.comparacion.mostrar(elementos, resumen, tecnica)
        if cambiar_pestana:
            self.pestanas.setCurrentIndex(1)
        self.accion_exportar_comp.setEnabled(True)
        msg = f"Comparación de {len(elementos)} pilas lista."
        if omitidos:
            msg += f" Se omitieron {len(omitidos)} archivos con errores."
            self.mostrar_error("Algunos archivos no se pudieron comparar:\n\n" + "\n".join(omitidos))
        self.statusBar().showMessage(msg)

    def mostrar_error(self, mensaje: str):
        QMessageBox.warning(self, "No se pudo completar la acción", mensaje)

    def mostrar_estado(self, mensaje: str):
        self.statusBar().showMessage(mensaje)
