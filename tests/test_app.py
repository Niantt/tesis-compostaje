"""Pruebas de integración de la aplicación (Vista + Controlador + Modelo), sin pantalla."""

import os

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from app.controlador import RUTA_MODELO, ControladorPrincipal  # noqa: E402
from app.vista import VentanaPrincipal  # noqa: E402
from conftest import curva_sintetica  # noqa: E402


@pytest.fixture
def controlador(qtbot, monkeypatch):
    c = ControladorPrincipal(VentanaPrincipal)
    qtbot.addWidget(c.vista)
    errores = []
    monkeypatch.setattr(c.vista, "mostrar_error", errores.append)
    c.errores = errores
    return c


@pytest.fixture
def csv_valido(tmp_path):
    s, _ = curva_sintetica()
    ruta = tmp_path / "pila.csv"
    pd.DataFrame({"Día": s.tiempos, "Temperatura": s.temperaturas}).to_csv(ruta, index=False)
    return ruta


def test_tecnicas_disponibles(controlador):
    esperadas = 3 if RUTA_MODELO.exists() else 1
    assert controlador.vista.combo_tecnica.count() == esperadas


def test_flujo_completo(controlador, csv_valido, tmp_path):
    vista = controlador.vista
    assert not vista.accion_identificar.isEnabled()
    controlador.abrir_archivo(str(csv_valido))
    assert vista.accion_identificar.isEnabled() and not vista.accion_exportar.isEnabled()
    for i in range(vista.combo_tecnica.count()):
        tecnica = vista.combo_tecnica.itemText(i)
        controlador.identificar_fases(tecnica)
        if tecnica != "DTW":            # DTW solo no garantiza el orden (limitación de la Etapa 2)
            assert controlador.resultado.es_coherente()
        assert vista.lbl_fase.text() == controlador.resultado.fase_actual()
    controlador.exportar(str(tmp_path / "salida.csv"))
    assert len(pd.read_csv(tmp_path / "salida.csv")) == len(controlador.serie_actual)
    assert controlador.errores == []


def test_archivo_malformado_muestra_error(controlador, tmp_path):
    ruta = tmp_path / "malo.csv"
    ruta.write_text("hola\nmundo\n", encoding="utf-8")
    controlador.abrir_archivo(str(ruta))
    assert controlador.errores and controlador.serie_actual is None


def test_serie_invalida_no_se_carga(controlador, tmp_path):
    ruta = tmp_path / "corta.csv"
    ruta.write_text("Día,Temperatura\n0,20\n1,25\n2,30\n", encoding="utf-8")
    controlador.abrir_archivo(str(ruta))
    assert controlador.errores and controlador.serie_actual is None


def _csv(tmp_path, nombre, **kw):
    s, _ = curva_sintetica(nombre=nombre, **kw)
    ruta = tmp_path / f"{nombre}.csv"
    pd.DataFrame({"Día": s.tiempos, "Temperatura": s.temperaturas}).to_csv(ruta, index=False)
    return str(ruta)


def test_comparar_varias_pilas(controlador, tmp_path):
    rutas = [_csv(tmp_path, "A", semilla=1), _csv(tmp_path, "B", semilla=2, recalentamiento=30),
             _csv(tmp_path, "C", semilla=3, dias=60)]
    malo = tmp_path / "malo.csv"
    malo.write_text("hola\nmundo\n", encoding="utf-8")
    tecnica = controlador.vista.combo_tecnica.itemText(0)
    controlador.comparar(rutas + [str(malo)], tecnica)
    assert len(controlador.comparadas) == 3
    assert list(controlador.resumen_comparacion["pila"]) == ["A", "B", "C"]
    assert len(controlador.errores) == 1 and "malo.csv" in controlador.errores[0]   # se informa el omitido
    vista = controlador.vista
    assert vista.pestanas.currentIndex() == 1 and vista.comparacion.tabla.rowCount() == 3
    assert len(vista.comparacion.plots) == 3
    controlador.exportar_comparacion(str(tmp_path / "comp.csv"))
    assert len(pd.read_csv(tmp_path / "comp.csv")) == 3


def test_grafico_no_se_desplaza_sin_limite(controlador, csv_valido):
    controlador.abrir_archivo(str(csv_valido))
    limites = controlador.vista.grafico.getPlotItem().getViewBox().state["limits"]
    x0, x1 = limites["xLimits"]
    y0, y1 = limites["yLimits"]
    dur = controlador.serie_actual.tiempos.max()
    assert -5 < x0 < 0 and dur < x1 < dur + 5          # solo un margen alrededor de los datos
    assert y0 < 40 < y1 and y1 < 100


def test_cambiar_tecnica_recalcula(controlador, tmp_path, csv_valido):
    vista = controlador.vista
    if vista.combo_tecnica.count() < 2:
        pytest.skip("se necesita el modelo de fases para tener varias técnicas")
    controlador.abrir_archivo(str(csv_valido))
    controlador.identificar_fases(vista.combo_tecnica.itemText(0))
    controlador.comparar([_csv(tmp_path, "A", semilla=1), _csv(tmp_path, "B", semilla=2)],
                         vista.combo_tecnica.itemText(0))
    vista.combo_tecnica.setCurrentText("Puntos de cambio")      # el usuario cambia el menú
    assert controlador.resultado.tecnica == "Puntos de cambio"
    assert all(r.tecnica == "Puntos de cambio" for _, _, r in controlador.comparadas)
    assert "Puntos de cambio" in vista.comparacion.lbl.text()


def test_eje_muestra_fechas(controlador, tmp_path):
    ruta = tmp_path / "con_fechas.csv"
    s, _ = curva_sintetica()
    fechas = pd.Timestamp("2025-04-04") + pd.to_timedelta(s.tiempos, unit="D")
    pd.DataFrame({"Fecha": fechas.strftime("%d-%m-%Y"), "Temperatura": s.temperaturas}).to_csv(ruta, index=False)
    controlador.abrir_archivo(str(ruta))
    eje = controlador.vista.grafico.eje_x
    assert eje.tickStrings([0, 12], 1, 1) == ["04-04", "16-04"]
    controlador.identificar_fases(controlador.vista.combo_tecnica.itemText(0))
    tabla = controlador.vista.tabla_tramos
    assert tabla.rowCount() >= 3 and tabla.item(0, 1).text() == "04-04-2025 (día 0)"
