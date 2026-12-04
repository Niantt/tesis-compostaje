"""Importación de un registro de temperatura desde CSV o XLSX (US-04, RF-01)."""

from pathlib import Path

import warnings

import numpy as np
import pandas as pd

from .serie import SerieTemperatura

_PALABRAS_TIEMPO = ("fecha", "dia", "día", "tiempo", "hora", "time", "date", "day")
_PALABRAS_TEMP = ("temp", "°c", "grados")
_PALABRAS_NOTA = ("manejo", "observ", "diagn", "nota", "coment")


class ErrorImportacion(Exception):
    """El archivo no se pudo leer como un registro de temperatura."""


class ImportadorDatos:
    """Lee un archivo con una columna de tiempo y una de temperatura.

    Formato aceptado:
      - Columna de tiempo: fechas (con o sin hora) o días transcurridos.
      - Columna de temperatura en °C. Se acepta coma decimal.
    Si no hay encabezados reconocibles, se usan las dos primeras columnas.
    """

    def leer(self, ruta) -> SerieTemperatura:
        ruta = Path(ruta)
        ext = ruta.suffix.lower()
        if ext == ".csv":
            return self.leer_csv(ruta)
        if ext in (".xlsx", ".xls"):
            return self.leer_xlsx(ruta)
        raise ErrorImportacion(f"Formato no soportado: '{ext}'. Use un archivo CSV o XLSX.")

    def leer_csv(self, ruta) -> SerieTemperatura:
        try:
            df = pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(ruta, sep=None, engine="python", encoding="latin-1")
        except Exception as e:  # archivo vacío, binario, etc.
            raise ErrorImportacion(f"No se pudo leer el CSV: {e}") from e
        return self._a_serie(df, Path(ruta).stem)

    def leer_varias(self, ruta) -> list[SerieTemperatura]:
        """Todas las pilas de un archivo, para compararlas (Etapa 4).

        - XLSX con varias hojas: una pila por hoja que tenga datos válidos.
        - Una hoja (o CSV) con una columna de tiempo y varias de temperatura: una pila por
          columna de temperatura, con el nombre de su encabezado.
        - En otro caso, el archivo es una sola pila.
        """
        ruta = Path(ruta)
        ext = ruta.suffix.lower()
        if ext == ".csv":
            try:
                tablas = {"": pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig")}
            except Exception as e:
                raise ErrorImportacion(f"No se pudo leer el CSV: {e}") from e
        elif ext in (".xlsx", ".xls"):
            try:
                tablas = pd.read_excel(ruta, sheet_name=None)
            except Exception as e:
                raise ErrorImportacion(f"No se pudo leer el XLSX: {e}") from e
        else:
            raise ErrorImportacion(f"Formato no soportado: '{ext}'. Use un archivo CSV o XLSX.")
        series, errores = [], []
        for hoja, df in tablas.items():
            base = f"{ruta.stem} · {hoja}" if len(tablas) > 1 else ruta.stem
            df = df.dropna(how="all").dropna(axis=1, how="all")
            cols = [str(c).strip().lower() for c in df.columns]
            c_t = next((i for i, c in enumerate(cols) if any(p in c for p in _PALABRAS_TIEMPO)), 0)
            numericas = [i for i in range(df.shape[1]) if i != c_t and _a_numero(df.iloc[:, i]).notna().mean() >= 0.5]
            try:
                if len(numericas) >= 2:      # varias columnas de temperatura: una pila por columna
                    for i in numericas:
                        sub = df.iloc[:, [c_t, i]]
                        sub.columns = ["tiempo", "temperatura"]
                        series.append(self._a_serie(sub, str(df.columns[i]).strip()))
                else:
                    series.append(self._a_serie(df, base))
            except ErrorImportacion as e:
                errores.append(f"{base}: {e}")
        if not series:
            raise ErrorImportacion("No se encontró ninguna pila válida.\n" + "\n".join(errores))
        return series

    def leer_xlsx(self, ruta, hoja=0) -> SerieTemperatura:
        try:
            df = pd.read_excel(ruta, sheet_name=hoja)
        except Exception as e:
            raise ErrorImportacion(f"No se pudo leer el XLSX: {e}") from e
        return self._a_serie(df, Path(ruta).stem)

    # ------------------------------------------------------------------
    def _a_serie(self, df: pd.DataFrame, nombre: str) -> SerieTemperatura:
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.shape[1] < 2 or len(df) == 0:
            raise ErrorImportacion("El archivo debe tener al menos dos columnas: tiempo y temperatura.")

        cols = [str(c).strip().lower() for c in df.columns]
        c_t = next((i for i, c in enumerate(cols) if any(p in c for p in _PALABRAS_TIEMPO)), 0)
        c_y = next((i for i, c in enumerate(cols)
                    if i != c_t and any(p in c for p in _PALABRAS_TEMP)), 1 if c_t == 0 else 0)

        temp = _a_numero(df.iloc[:, c_y])
        tiempo = df.iloc[:, c_t]
        dias = _a_numero(tiempo)
        fecha_base = None
        if dias.notna().mean() < 0.5:                 # no son números: se interpretan como fechas
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                texto = tiempo.astype(str).str.strip()
                iso = texto.str.match(r"^\d{4}-").mean() > 0.5      # 2025-04-01 (año primero)
                fechas = pd.to_datetime(texto, errors="coerce", format="mixed",
                                        dayfirst=not iso)
            if fechas.notna().mean() < 0.5:
                raise ErrorImportacion("No se reconoce la columna de tiempo (fechas o días).")
            fecha_base = fechas.min()
            dias = (fechas - fecha_base).dt.total_seconds() / 86400

        c_n = next((i for i, c in enumerate(cols) if i not in (c_t, c_y)
                    and any(p in c for p in _PALABRAS_NOTA)), None)
        ok = dias.notna() & temp.notna()
        descartadas = int((~ok).sum())
        if ok.sum() < 2:
            raise ErrorImportacion("El archivo no tiene suficientes mediciones numéricas.")
        d = pd.DataFrame({"t": dias[ok].to_numpy(float), "y": temp[ok].to_numpy(float)})
        desordenado = bool((np.diff(d["t"]) < 0).any())
        d = d.sort_values("t", kind="stable")
        meta = dict(filas_descartadas=descartadas, estaba_desordenada=desordenado)
        if fecha_base is not None:          # fecha y hora de la primera medición válida (día 0)
            meta["fecha_inicio"] = fecha_base + pd.Timedelta(days=float(d["t"].min()))
        if c_n is not None:                 # anotaciones de campo en una columna de texto
            crudas = df.iloc[:, c_n]
            notas = crudas.where(crudas.notna(), "").astype(str).str.strip()
            con_nota = ok & dias.notna() & crudas.notna() & ~notas.isin(["", "nan", "None", "<NA>"])
            meta["notas"] = [(float(t) - float(d["t"].min()), n)
                             for t, n in zip(dias[con_nota], notas[con_nota])]
        return SerieTemperatura(nombre, d["t"] - d["t"].min(), d["y"], metadatos=meta)


def _a_numero(col: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(col):
        return pd.to_numeric(col, errors="coerce")
    return pd.to_numeric(col.astype(str).str.replace(",", ".").str.strip(), errors="coerce")
