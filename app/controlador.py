"""Capa Controlador: coordina la Vista y el Modelo (casos de uso CU-01 a CU-05)."""

import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import numpy as np

from compostaje import (ErrorImportacion, SerieTemperatura, ExportadorReporte, IdentificadorDTW,
                        IdentificadorHibrido, calcular_indicadores, IdentificadorPuntosCambio, ImportadorDatos,
                        ModeloFases, Preprocesador, ValidadorDatos, tabla_comparacion)

from compostaje import manejos as mod_manejos
from compostaje import proyeccion as mod_proyeccion

RUTA_MODELO = Path(__file__).resolve().parent / "recursos" / "modelo_fases.npz"
RUTA_DURACIONES = Path(__file__).resolve().parent / "recursos" / "duraciones_fases.json"


class ControladorPrincipal:

    def __init__(self, vista_cls, ruta_modelo=RUTA_MODELO):
        self.importador = ImportadorDatos()
        self.validador = ValidadorDatos()
        self.preprocesador = Preprocesador()
        self.exportador = ExportadorReporte()
        self.tecnicas = {"Puntos de cambio": IdentificadorPuntosCambio()}
        if Path(ruta_modelo).exists():
            modelo = ModeloFases.cargar(ruta_modelo)
            # Configuración final de la Etapa 3: número de tramos por derivada discreta (D-13)
            self.tecnicas = {"Híbrido (recomendada)": IdentificadorHibrido(
                                 modelo, n_tramos="derivada", umbral_derivada=1.0),
                             "DTW": IdentificadorDTW(modelo), **self.tecnicas}
        self.serie_cruda = self.serie_actual = self.resultado = None
        self.avisos, self.ruta_actual = [], ""
        self.manejos = []
        self.duraciones = mod_proyeccion.cargar(Path(ruta_modelo).with_name(RUTA_DURACIONES.name))
        self.comparadas = []          # [(cruda, procesada, resultado)] de la última comparación
        self.resumen_comparacion = None

        self.vista = vista_cls(list(self.tecnicas))
        self.vista.abrir.connect(self.abrir_archivo)
        self.vista.identificar.connect(self.identificar_fases)
        self.vista.exportar.connect(self.exportar)
        self.vista.comparar.connect(self.comparar)
        self.vista.exportar_comparacion.connect(self.exportar_comparacion)
        self.vista.tecnica_cambiada.connect(self.cambiar_tecnica)
        self.vista.manejo_agregado.connect(self.agregar_manejo)
        self.vista.manejo_quitado.connect(self.quitar_manejo)
        if Path(ruta_modelo).exists():
            # La primera llamada a DTW compila código (unos 6 s). Se hace en segundo
            # plano al abrir la app para que el usuario no perciba la espera.
            threading.Thread(target=self._precalentar, daemon=True).start()
        else:
            self.vista.mostrar_estado("No se encontró el modelo de fases: solo está disponible "
                                      "la técnica de puntos de cambio.")

    def _precalentar(self):
        t = np.arange(30.0)
        serie = self.preprocesador.procesar(SerieTemperatura("_", t, 20 + 30 * np.exp(-((t - 8) / 6) ** 2)))
        self.tecnicas["DTW"].identificar(serie)

    def _cargar(self, ruta):
        """Importa, valida y preprocesa un archivo. Lanza ErrorImportacion si no sirve."""
        return self._procesar(self.importador.leer(ruta))

    def _procesar(self, cruda):
        avisos = self.validador.validar(cruda)
        if self.validador.hay_errores(avisos):
            raise ErrorImportacion("\n".join(a.mensaje for a in avisos if a.nivel == "error"))
        return cruda, self.preprocesador.procesar(cruda), avisos

    # CU-01 importar + CU-02 visualizar
    def abrir_archivo(self, ruta):
        try:
            cruda, procesada, avisos = self._cargar(ruta)
        except ErrorImportacion as e:
            self.vista.mostrar_error(str(e))
            return
        self.serie_cruda = cruda
        self.serie_actual = procesada
        self.avisos, self.ruta_actual = avisos, ruta
        self.resultado = None
        self.manejos = mod_manejos.leer(ruta) if mod_manejos.ruta_manejos(ruta).exists() \
            else mod_manejos.desde_notas(cruda)
        self.vista.mostrar_serie(cruda, self.serie_actual, avisos)
        self.vista.mostrar_manejos(self.manejos)
        self.vista.habilitar_acciones(serie=True, resultado=False)
        self.vista.mostrar_estado(f"Registro cargado: {Path(ruta).name}")

    # CU-03 identificar fases
    def identificar_fases(self, tecnica):
        if self.serie_actual is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            t0 = time.perf_counter()
            self.resultado = self.tecnicas[tecnica].identificar(self.serie_actual)
            segundos = time.perf_counter() - t0
        except Exception as e:  # el usuario debe ver el problema, no un cierre de la app
            self.vista.mostrar_error(f"Error al identificar las fases: {e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._mostrar_resultado(segundos)
        self.vista.habilitar_acciones(serie=True, resultado=True)

    def _proyeccion(self):
        if self.duraciones is None:
            return None
        return mod_proyeccion.proyectar(self.resultado, self.duraciones, self.serie_actual)

    def _mostrar_resultado(self, segundos=0.0):
        self.indicadores = calcular_indicadores(self.serie_actual, self.resultado)
        relaciones = mod_manejos.relacionar(self.manejos, self.resultado, self.serie_actual)
        self.vista.mostrar_resultado(self.resultado, segundos, self.indicadores, self._proyeccion(), relaciones)

    # Registro de manejos (volteo, riego...): se guardan junto al archivo del registro
    def agregar_manejo(self, dia, tipo, nota):
        self.manejos.append(mod_manejos.Manejo(int(dia), tipo, nota))
        self.manejos.sort(key=lambda m: m.dia)
        self._guardar_manejos()

    def quitar_manejo(self, indice):
        if 0 <= indice < len(self.manejos):
            del self.manejos[indice]
            self._guardar_manejos()

    def _guardar_manejos(self):
        try:
            destino = mod_manejos.guardar(self.manejos, self.ruta_actual, self.serie_actual)
            self.vista.mostrar_estado(f"Manejos guardados en {destino.name}")
        except OSError as e:
            self.vista.mostrar_error(f"No se pudieron guardar los manejos: {e}")
        self.vista.mostrar_manejos(self.manejos)
        if self.resultado is not None:
            self._mostrar_resultado()

    # CU-04 exportar: reporte PDF o fases por día en CSV, según la extensión elegida
    def exportar(self, ruta):
        try:
            if str(ruta).lower().endswith(".pdf"):
                ind = calcular_indicadores(self.serie_actual, self.resultado)
                relaciones = mod_manejos.relacionar(self.manejos, self.resultado, self.serie_actual)
                self.exportador.exportar_pdf(self.serie_actual, self.resultado, ruta, cruda=self.serie_cruda,
                                             avisos=list(self.avisos) + ind.avisos() + relaciones,
                                             nombre=Path(self.ruta_actual).name, indicadores=ind,
                                             manejos=self.manejos, proyeccion=self._proyeccion())
            else:
                self.exportador.exportar_csv(self.serie_actual, self.resultado, ruta)
            self.vista.mostrar_estado(f"Fases exportadas a {ruta}")
        except OSError as e:
            self.vista.mostrar_error(f"No se pudo guardar el archivo: {e}")

    # CU-05 comparar series (US-10, RF-08)
    def comparar(self, rutas, tecnica):
        elementos, omitidos = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for ruta in rutas:
                try:
                    pilas = self.importador.leer_varias(ruta)     # un Excel puede traer varias pilas
                except ErrorImportacion as e:
                    omitidos.append(f"{Path(ruta).name}: {e}")
                    continue
                for pila in pilas:
                    try:
                        cruda, procesada, _ = self._procesar(pila)
                        elementos.append((cruda, procesada, self.tecnicas[tecnica].identificar(procesada)))
                    except ErrorImportacion as e:
                        omitidos.append(f"{pila.nombre}: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        if not elementos:
            self.vista.mostrar_error("Ningún archivo se pudo comparar:\n\n" + "\n".join(omitidos))
            return
        self._mostrar_comparacion(elementos, tecnica, omitidos)

    def _mostrar_comparacion(self, elementos, tecnica, omitidos=(), cambiar_pestana=True):
        self.comparadas, self.tecnica_comparacion = elementos, tecnica
        self.resumen_comparacion = tabla_comparacion([(p, r) for _, p, r in elementos])
        self.vista.mostrar_comparacion(elementos, self.resumen_comparacion, tecnica, list(omitidos),
                                       cambiar_pestana)

    def cambiar_tecnica(self, tecnica):
        """Al elegir otra técnica, recalcula lo que ya está en pantalla (sin volver a abrir archivos)."""
        if self.resultado is not None:
            self.identificar_fases(tecnica)
        if self.comparadas:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                elementos = [(c, p, self.tecnicas[tecnica].identificar(p)) for c, p, _ in self.comparadas]
            finally:
                QApplication.restoreOverrideCursor()
            self._mostrar_comparacion(elementos, tecnica, cambiar_pestana=False)

    def exportar_comparacion(self, ruta):
        try:
            if str(ruta).lower().endswith(".pdf"):
                self.exportador.exportar_comparacion_pdf(self.comparadas, self.resumen_comparacion, ruta,
                                                         self.tecnica_comparacion)
            else:
                self.resumen_comparacion.to_csv(ruta, index=False, encoding="utf-8-sig")
            self.vista.mostrar_estado(f"Comparación exportada a {ruta}")
        except OSError as e:
            self.vista.mostrar_error(f"No se pudo guardar el archivo: {e}")
