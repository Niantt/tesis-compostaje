"""Pruebas de lo agregado tras la retroalimentación de la Etapa 2."""

import numpy as np
import pytest
from conftest import curva_sintetica, serie_etiquetada

from compostaje import FASES, Preprocesador, SerieTemperatura
from compostaje.filtros import mediana_media, polinomio
from compostaje.identificadores import episodios_de_cambio, n_cambios_por_derivada
from compostaje.knn_dtw import ClasificadorKNNDTW, PlantillasFase, fragmentos_causales


def test_mediana_quita_pico_aislado():
    y = np.full(15, 30.0)
    y[7] = 80                                         # error de medición
    assert mediana_media(y, 5, 3).max() < 31


def test_mediana_centrada_respeta_el_borde():
    y = np.array([19, 37, 51, 60, 66, 64, 60], float)
    assert mediana_media(y, 5, 3)[0] < 30             # no hereda el calor de días posteriores


def test_filtro_causal_no_usa_el_futuro():
    y = np.array([20, 21, 22, 23, 24, 60, 61, 62], float)
    f1 = mediana_media(y, 5, 3, causal=True)
    y2 = y.copy()
    y2[5:] = 0                                        # cambiar el futuro no altera el pasado
    f2 = mediana_media(y2, 5, 3, causal=True)
    assert np.allclose(f1[:5], f2[:5])


def test_polinomio_limita_grado_con_pocas_mediciones():
    t = np.arange(8.0)
    _, g = polinomio(t, np.sin(t), np.arange(8.0), grado=12)
    assert g < 8


@pytest.mark.parametrize("filtro", Preprocesador.FILTROS)
def test_preprocesador_con_cada_filtro(filtro):
    s = Preprocesador(filtro=filtro).procesar(curva_sintetica()[0])
    assert s.es_periodica() and np.all(np.isfinite(s.temperaturas))


def test_derivada_detecta_subida_y_bajada():
    y = np.concatenate([np.linspace(20, 60, 6), np.full(10, 60), np.linspace(60, 25, 15), np.full(20, 25)])
    ep = episodios_de_cambio(y, umbral=1.5)
    assert len(ep) == 2
    assert n_cambios_por_derivada(y, 1.5) == 4
    assert n_cambios_por_derivada(np.full(30, 25.0), 1.5) == 3      # mínimo


def test_fragmentos_causales():
    f = fragmentos_causales(np.arange(10.0), 3)
    assert len(f) == 10 and list(f[0]) == [0] and list(f[5]) == [3, 4, 5]


def test_plantillas_tienen_largo_de_la_fase(etiquetadas):
    p = PlantillasFase().entrenar(etiquetadas)
    for f in FASES:
        assert len(p.plantillas[f]) == p.duraciones[f]
    assert p.duraciones["Mesófila"] < p.duraciones["Maduración"]


def test_knn_dtw_clasifica_curva_nueva(etiquetadas):
    p = PlantillasFase().entrenar(etiquetadas[:2])
    c = ClasificadorKNNDTW(p, largos=(3, 7)).entrenar(etiquetadas[2:])
    s = serie_etiquetada(nombre="N", semilla=11)
    assert np.mean(c.predecir(s) == s.fase_ref) > 0.6


def test_resumen_de_comparacion(etiquetadas):
    from compostaje import IdentificadorPuntosCambio, resumir
    s = etiquetadas[0]
    r = IdentificadorPuntosCambio().identificar(s)
    fila = resumir(s, r)
    assert fila["dias"] == len(s) - 1 and fila["t_max"] > 40
    assert sum(fila[f"dias_{f.lower()}"] for f in FASES) == len(s)
    assert fila["inicio_mesófila"] == 0 and fila["fase_actual"] == "Maduración"
    assert fila["recalentamientos"] == 0 and fila["coherente"]


def test_fechas_del_registro(tmp_path):
    from compostaje import ExportadorReporte, IdentificadorPuntosCambio, ImportadorDatos, Preprocesador
    import pandas as pd
    f = tmp_path / "pila.csv"
    filas = ["Fecha;Temperatura"] + [f"{(pd.Timestamp('2025-04-04') + pd.Timedelta(days=2 * i)):%d-%m-%Y};"
                                     f"{20 + 40 * (i in range(2, 8)) - i * 0.2:.1f}".replace(".", ",")
                                     for i in range(30)]
    f.write_text("\n".join(filas), encoding="utf-8")
    s = Preprocesador().procesar(ImportadorDatos().leer(f))
    assert s.fecha_de_dia(0) == pd.Timestamp("2025-04-04")
    assert s.texto_dia(12) == "16-04-2025 (día 12)"
    r = IdentificadorPuntosCambio().identificar(s)
    ExportadorReporte().exportar_csv(s, r, tmp_path / "r.csv")
    df = pd.read_csv(tmp_path / "r.csv")
    assert df["fecha"].iloc[0] == "04-04-2025" and df["fecha"].iloc[-1] == "01-06-2025"


def test_sin_fechas_usa_dias():
    from compostaje import SerieTemperatura
    s = SerieTemperatura("x", [0, 1, 2], [20, 30, 40])
    assert s.fecha_inicio is None and s.texto_dia(2) == "día 2"


# ---------------- Etapa 4 ----------------

def test_aviso_pila_que_no_supera_40():
    from compostaje import ValidadorDatos
    t = np.arange(40.0)
    fria = SerieTemperatura("fria", t, 20 + 19 * np.exp(-((t - 8) / 6) ** 2))
    caliente = SerieTemperatura("caliente", t, 20 + 40 * np.exp(-((t - 8) / 6) ** 2))
    mensajes = lambda s: " ".join(a.mensaje for a in ValidadorDatos().validar(s))  # noqa: E731
    assert "no supera claramente los 40" in mensajes(fria)
    assert "no supera claramente los 40" not in mensajes(caliente)


def test_reporte_pdf(tmp_path):
    from compostaje import ExportadorReporte, IdentificadorPuntosCambio, Preprocesador
    t = np.arange(60.0)
    cruda = SerieTemperatura("p", t, 20 + 40 * np.exp(-((t - 10) / 7) ** 2))
    serie = Preprocesador().procesar(cruda)
    res = IdentificadorPuntosCambio().identificar(serie)
    ex = ExportadorReporte()
    tramos = ex.tabla_tramos(serie, res)
    assert tramos["Días"].sum() == len(serie)
    ruta = tmp_path / "reporte.pdf"
    ex.exportar_pdf(serie, res, ruta, cruda=cruda)
    assert ruta.read_bytes()[:4] == b"%PDF" and ruta.stat().st_size > 5000


def test_indicadores_higienizacion_e_inicio_tardio():
    from compostaje import IdentificadorPuntosCambio, Preprocesador, calcular_indicadores
    from compostaje.indicadores import rachas
    assert rachas([False, True, True, False, True]) == [(1, 2), (4, 4)]
    t = np.arange(60.0)
    # pila que sube rápido y pasa ~8 días sobre 55 °C
    rapida = Preprocesador().procesar(SerieTemperatura("r", t, 20 + 42 * np.exp(-((t - 8) / 6) ** 2)))
    ind = calcular_indicadores(rapida, IdentificadorPuntosCambio().identificar(rapida))
    assert ind.higienizacion and ind.racha_max_55 >= 3 and not ind.inicio_tardio
    assert ind.texto_higienizacion().startswith("Sí")
    # pila que tarda en partir y nunca llega a 55 °C
    lenta = Preprocesador().procesar(SerieTemperatura("l", t, 20 + 28 * np.exp(-((t - 25) / 6) ** 2)))
    ind = calcular_indicadores(lenta, IdentificadorPuntosCambio().identificar(lenta))
    assert not ind.higienizacion and ind.texto_higienizacion() == "No: nunca supera 55 °C"
    assert ind.inicio_tardio and "tardó en calentarse" in ind.avisos()[0].mensaje


def test_manejos_guardar_leer_y_relacionar(tmp_path):
    from compostaje import manejos
    from compostaje.resultado import ResultadoFases
    reg = tmp_path / "PILA_X.csv"
    reg.write_text("dia;temp\n0;20\n", encoding="utf-8")
    lista = [manejos.Manejo(20, "Volteo", "con pala"), manejos.Manejo(3, "Riego")]
    destino = manejos.guardar(lista, reg)
    assert destino.name == "PILA_X_manejos.csv"
    leidos = manejos.leer(reg)
    assert [m.dia for m in leidos] == [3, 20] and leidos[1].nota == "con pala"
    fases = ["Mesófila"] * 3 + ["Termófila"] * 7 + ["Enfriamiento"] * 12 + ["Termófila"] * 4 + ["Maduración"] * 4
    res = ResultadoFases("x", np.array(fases, dtype=object), np.arange(len(fases)))
    assert manejos.recalentamientos(res) == [22]
    avisos = manejos.relacionar(leidos, res)
    assert len(avisos) == 1 and "volteo" in avisos[0].mensaje and avisos[0].nivel == "info"


def test_importar_notas_y_varias_pilas(tmp_path):
    from compostaje import ImportadorDatos, manejos
    ruta = tmp_path / "p.csv"
    ruta.write_text("Fecha;Temperatura;Observación\n01-04-2025;20;\n03-04-2025;45;Volteo\n05-04-2025;50;\n",
                    encoding="utf-8")
    s = ImportadorDatos().leer(ruta)
    notas = manejos.desde_notas(s)
    assert len(notas) == 1 and notas[0].dia == 2 and notas[0].nota == "Volteo"
    varias = tmp_path / "varias.csv"
    varias.write_text("Día;Pila A;Pila B\n0;20;21\n1;30;35\n2;45;50\n3;40;44\n", encoding="utf-8")
    pilas = ImportadorDatos().leer_varias(varias)
    assert [p.nombre for p in pilas] == ["Pila A", "Pila B"] and len(pilas[1]) == 4


def test_proyeccion_maduracion():
    from compostaje import proyeccion
    from compostaje.resultado import ResultadoFases
    dur = {"enfriamiento": [10, 20, 30, 40], "termofila_enfriamiento": [20, 30, 40, 50]}
    fases = ["Mesófila"] * 2 + ["Termófila"] * 6 + ["Enfriamiento"] * 5
    p = proyeccion.proyectar(ResultadoFases("x", np.array(fases, dtype=object), np.arange(13)), dur)
    assert p.disponible and p.dia_mediana == 8 + 25           # inicio del enfriamiento + mediana
    mad = ResultadoFases("x", np.array(fases + ["Maduración"] * 3, dtype=object), np.arange(16))
    assert not proyeccion.proyectar(mad, dur).disponible


def test_reporte_comparacion_pdf(tmp_path):
    from compostaje import ExportadorReporte, IdentificadorPuntosCambio, Preprocesador, tabla_comparacion
    t = np.arange(50.0)
    elementos = []
    for k in range(7):                                       # 7 pilas: dos páginas de gráficos
        cruda = SerieTemperatura(f"p{k}", t, 20 + (35 + k) * np.exp(-((t - 8 - k) / 6) ** 2))
        serie = Preprocesador().procesar(cruda)
        elementos.append((cruda, serie, IdentificadorPuntosCambio().identificar(serie)))
    resumen = tabla_comparacion([(p, r) for _, p, r in elementos])
    ruta = tmp_path / "comp.pdf"
    ExportadorReporte().exportar_comparacion_pdf(elementos, resumen, ruta, "Puntos de cambio")
    assert ruta.read_bytes()[:4] == b"%PDF"
