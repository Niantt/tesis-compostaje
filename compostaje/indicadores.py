"""Indicadores del proceso sugeridos por el profesor co-guía (Etapa 4).

- Higienización: la norma evalúa temperaturas sobre 55 °C durante al menos 3 días
  seguidos (Azim et al., 2018). Se calcula sobre la curva diaria interpolada SIN
  suavizar, porque el suavizado atenúa los picos y podría ocultar días sobre 55 °C.
- Inicio tardío: si la fase termófila comienza después del día 10, la pila tardó en
  calentarse ("no partió": mezcla, humedad, tapado o residuos muy ácidos).
"""

from dataclasses import dataclass, field

import numpy as np

from .resultado import ResultadoFases
from .serie import SerieTemperatura
from .validador import Aviso

T_HIGIENIZACION = 55.0
DIAS_HIGIENIZACION = 3
DIA_INICIO_TARDIO = 10


@dataclass
class IndicadoresProceso:
    higienizacion: bool
    periodos_55: list = field(default_factory=list)   # [(día inicio, día fin inclusive), ...]
    racha_max_55: int = 0
    inicio_termofila: int | None = None
    inicio_tardio: bool = False

    def texto_higienizacion(self, serie: SerieTemperatura | None = None) -> str:
        if self.higienizacion:
            a, b = max(self.periodos_55, key=lambda p: p[1] - p[0])
            if serie is not None and serie.fecha_inicio is not None:
                rango = f"{serie.fecha_de_dia(a):%d-%m} al {serie.fecha_de_dia(b):%d-%m}"
            else:
                rango = f"días {a} a {b}"
            return f"Sí: {b - a + 1} días seguidos sobre 55 °C ({rango})"
        if self.racha_max_55:
            return f"No: máximo {self.racha_max_55} día(s) seguido(s) sobre 55 °C"
        return "No: nunca supera 55 °C"

    def avisos(self) -> list[Aviso]:
        out = []
        if self.inicio_tardio:
            out.append(Aviso("advertencia",
                             f"La fase termófila comienza el día {self.inicio_termofila}: la pila tardó en "
                             "calentarse (mesófila alargada). Revise la mezcla, la humedad, el tapado o la "
                             "acidez de los residuos."))
        return out


def rachas(mascara) -> list[tuple[int, int]]:
    """Tramos de días consecutivos en que la máscara es verdadera: [(inicio, fin inclusive)]."""
    out, ini = [], None
    for i, v in enumerate(list(mascara) + [False]):
        if v and ini is None:
            ini = i
        elif not v and ini is not None:
            out.append((ini, i - 1))
            ini = None
    return out


def calcular(serie: SerieTemperatura, resultado: ResultadoFases) -> IndicadoresProceso:
    """`serie` es la serie preprocesada sobre la que se identificaron las fases."""
    y = np.asarray(serie.metadatos.get("temp_interp", serie.temperaturas), dtype=float)
    tramos = rachas(y > T_HIGIENIZACION)
    largos = [b - a + 1 for a, b in tramos]
    validos = [p for p, n in zip(tramos, largos) if n >= DIAS_HIGIENIZACION]
    idx = np.flatnonzero(np.asarray(resultado.fase_por_dia) == "Termófila")
    ini = int(idx[0]) if len(idx) else None
    return IndicadoresProceso(higienizacion=bool(validos), periodos_55=validos,
                              racha_max_55=max(largos, default=0), inicio_termofila=ini,
                              inicio_tardio=ini is not None and ini > DIA_INICIO_TARDIO)
