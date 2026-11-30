"""Operadores (transformadores compatibles con scikit-learn) del pipeline de ingeniería de características.

Se definen en un módulo del proyecto (y no dentro de los notebooks) para que los archivos .pkl del pipeline
se puedan cargar desde cualquier notebook: pickle guarda la ruta de la clase (future_sales.features.X).

Operadores:
- Mapper: reemplaza o crea columnas a partir de un diccionario de mapeo (similar al operador visto en clase).
- HistoriaVentas: contenedor de la historia mensual de ventas que usa LagFeatures (con representación corta).
- LagFeatures: construye los lags (y variables derivadas de la historia) usando SOLO meses anteriores al mes de
  cada fila, a partir de la historia mensual de ventas que recibe al construirse.
- RecortadorCuantiles: tratamiento de outliers por recorte (winsorización) en cuantiles aprendidos en el fit.
- log_con_signo / a_float32: funciones para FunctionTransformer (transformación logarítmica y tipo de dato).
- recortar_objetivo: recorte a [0, 20] del objetivo y de las predicciones (TransformedTargetRegressor).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Mapper(BaseEstimator, TransformerMixin):
    """Aplica un diccionario de mapeo a una columna.

    Parámetros
    ----------
    variable : str
        Columna de entrada cuyos valores se mapean.
    mapeo : dict
        Diccionario valor_original -> valor_nuevo.
    destino : str o None
        Columna donde se escribe el resultado. Si es None se sobrescribe `variable`.
    conservar_no_mapeados : bool
        Si es True, los valores que no están en el diccionario se conservan (como `replace`);
        si es False quedan como NaN (como `map`), para que los imputadores posteriores los traten.
    """

    def __init__(self, variable, mapeo, destino=None, conservar_no_mapeados=False):
        self.variable = variable
        self.mapeo = mapeo
        self.destino = destino
        self.conservar_no_mapeados = conservar_no_mapeados

    def fit(self, X, y=None):
        return self  # El mapeo es fijo: no se aprende nada de los datos

    def transform(self, X):
        X = X.copy()  # No modificamos el DataFrame original
        if self.conservar_no_mapeados:
            mapeado = X[self.variable].replace(self.mapeo)  # Reemplaza solo las llaves del diccionario (conserva el tipo)
        else:
            mapeado = X[self.variable].map(self.mapeo)  # Valores mapeados (NaN si no están en el diccionario)
        X[self.destino or self.variable] = mapeado
        return X


class HistoriaVentas:
    """Contenedor de la historia mensual de ventas (DataFrame) que se guarda dentro del pipeline.

    Envolver el DataFrame evita que sklearn imprima la tabla completa al mostrar el pipeline y deja claro
    qué meses contiene la historia.
    """

    def __init__(self, tabla):
        self.tabla = tabla  # Columnas: date_block_num, shop_id, item_id, item_category_id, item_cnt_month, ingreso

    def __repr__(self):
        meses = self.tabla["date_block_num"]
        return f"HistoriaVentas({len(self.tabla):,} registros, meses {meses.min()}-{meses.max()})"


class LagFeatures(BaseEstimator, TransformerMixin):
    """Agrega lags de ventas y variables de historia sin fuga de información.

    Para una fila del mes m, todo se calcula con los meses m-1, m-2, ... de `historia`
    (ventas mensuales tienda-producto ya limpias). Un mes anterior sin venta vale 0; un lag que cae antes del
    inicio del dataset (m - k < 0) queda como NaN, porque no se conoce (se imputa más adelante en el pipeline).

    Variables creadas
    -----------------
    - lag_par_k: unidades del mismo par tienda-producto en el mes m-k, para cada k en `lags_par`. Si `recorte_par`
      es (mín, máx), la serie del par se recorta a ese rango (la misma definición del objetivo, p. ej. [0, 20]).
    - lag_item_k: unidades del producto en todas las tiendas en el mes m-k, para cada k en `lags_item`.
    - lag_tienda_1, lag_categoria_1: unidades totales de la tienda y de la categoría en el mes m-1.
    - precio_hist_item: precio promedio ponderado del producto en todos los meses anteriores a m.
    - meses_desde_primera_venta_item / _par: m - mes de la primera venta (NaN si nunca se vendió antes de m).
    - item_nuevo / par_nuevo: banderas 1 si el producto (o el par) nunca se vendió antes de m.
    - mes_del_anio, dias_del_mes: calendario del mes m.
    """

    def __init__(self, historia, lags_par=(1, 2, 3), lags_item=(1, 2, 3), mes_inicio=0, recorte_par=None):
        self.historia = historia
        self.lags_par = lags_par
        self.lags_item = lags_item
        self.mes_inicio = mes_inicio
        self.recorte_par = recorte_par

    def fit(self, X, y=None):
        h = self.historia.tabla if isinstance(self.historia, HistoriaVentas) else self.historia  # Historia mensual
        h = h.astype({"date_block_num": "int64", "shop_id": "int64", "item_id": "int64", "item_category_id": "float64"})  # Tipos homogéneos
        llave = ["date_block_num", "shop_id", "item_id"]
        self.par_ = h.groupby(llave)["item_cnt_month"].sum()  # Unidades por par y mes
        if self.recorte_par is not None:  # Serie del par con la misma definición que el objetivo
            self.par_ = self.par_.clip(*self.recorte_par)
        self.item_ = h.groupby(["date_block_num", "item_id"])["item_cnt_month"].sum()  # Unidades por producto y mes
        self.tienda_ = h.groupby(["date_block_num", "shop_id"])["item_cnt_month"].sum()  # Unidades por tienda y mes
        self.categoria_ = h.groupby(["date_block_num", "item_category_id"])["item_cnt_month"].sum()  # Por categoría
        self.primera_item_ = h.groupby("item_id")["date_block_num"].min()  # Mes de la primera venta del producto
        self.primera_par_ = h.groupby(["shop_id", "item_id"])["date_block_num"].min()  # Primera venta del par

        # Precio histórico: ingreso y unidades acumulados del producto hasta el mes m-1 (solo ventas positivas)
        pos = h[h["item_cnt_month"] > 0]
        acum = (pos.groupby(["item_id", "date_block_num"])[["ingreso", "item_cnt_month"]].sum()
                .groupby(level="item_id").cumsum().reset_index())
        acum["precio_hist_item"] = acum["ingreso"] / acum["item_cnt_month"]  # Precio hasta ese mes inclusive
        acum["date_block_num"] = acum["date_block_num"] + 1  # Se usa a partir del mes siguiente
        self.precio_ = acum[["item_id", "date_block_num", "precio_hist_item"]].sort_values("date_block_num")
        return self

    def _lag(self, X, serie, llaves, k, nombre):
        """Une la serie (indexada por date_block_num + llaves) desplazada k meses."""
        s = serie.rename(nombre).reset_index()
        s["date_block_num"] = s["date_block_num"] + k  # El valor del mes m-k se asigna al mes m
        X = X.merge(s, on=["date_block_num", *llaves], how="left")
        sin_historia = X["date_block_num"] - k < self.mes_inicio  # Lag antes del inicio del dataset
        X[nombre] = X[nombre].fillna(0).where(~sin_historia, np.nan).astype("float32")
        return X

    def transform(self, X):
        X = X.copy()
        # Tipos homogéneos con la historia para que las uniones funcionen con cualquier entrada (grid o test.csv)
        X = X.astype({"date_block_num": "int64", "shop_id": "int64", "item_id": "int64", "item_category_id": "float64"})
        orden = np.arange(len(X))  # Para devolver las filas en el mismo orden de entrada
        X["_orden"] = orden
        for k in self.lags_par:  # Lags del par tienda-producto
            X = self._lag(X, self.par_, ["shop_id", "item_id"], k, f"lag_par_{k}")
        for k in self.lags_item:  # Lags del producto (todas las tiendas)
            X = self._lag(X, self.item_, ["item_id"], k, f"lag_item_{k}")
        X = self._lag(X, self.tienda_, ["shop_id"], 1, "lag_tienda_1")  # Tienda, mes anterior
        X = self._lag(X, self.categoria_, ["item_category_id"], 1, "lag_categoria_1")  # Categoría, mes anterior

        # Precio histórico del producto (último valor acumulado disponible antes del mes de la fila)
        X = X.sort_values("date_block_num")
        X = pd.merge_asof(X, self.precio_, on="date_block_num", by="item_id", direction="backward")

        # Antigüedad y banderas de novedad (solo cuentan ventas en meses anteriores al de la fila)
        primera_item = X["item_id"].map(self.primera_item_)
        primera_item = primera_item.where(primera_item < X["date_block_num"])  # Ventas futuras no cuentan
        X["meses_desde_primera_venta_item"] = (X["date_block_num"] - primera_item).astype("float32")
        idx_par = pd.MultiIndex.from_arrays([X["shop_id"], X["item_id"]])
        primera_par = pd.Series(self.primera_par_.reindex(idx_par).to_numpy(), index=X.index)
        primera_par = primera_par.where(primera_par < X["date_block_num"])
        X["meses_desde_primera_venta_par"] = (X["date_block_num"] - primera_par).astype("float32")
        X["item_nuevo"] = X["meses_desde_primera_venta_item"].isna().astype("int8")  # Bandera producto nuevo
        X["par_nuevo"] = X["meses_desde_primera_venta_par"].isna().astype("int8")  # Bandera par nuevo

        # Calendario: date_block_num 0 = enero 2013
        X["mes_del_anio"] = (X["date_block_num"] % 12 + 1).astype("int8")
        fechas = pd.to_datetime({"year": 2013 + X["date_block_num"] // 12, "month": X["mes_del_anio"], "day": 1})
        X["dias_del_mes"] = fechas.dt.days_in_month.astype("int8")
        return X.sort_values("_orden").drop(columns="_orden").reset_index(drop=True)


class RecortadorCuantiles(BaseEstimator, TransformerMixin):
    """Tratamiento de outliers: recorta cada columna entre los cuantiles q_inf y q_sup aprendidos en el fit."""

    def __init__(self, q_inf=None, q_sup=0.999):
        self.q_inf = q_inf
        self.q_sup = q_sup

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        self.inf_ = np.nanquantile(X, self.q_inf, axis=0) if self.q_inf is not None else np.full(X.shape[1], -np.inf)
        self.sup_ = np.nanquantile(X, self.q_sup, axis=0) if self.q_sup is not None else np.full(X.shape[1], np.inf)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype="float64"), self.inf_, self.sup_)  # Los NaN se conservan

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def log_con_signo(X):
    """Transformación log1p que conserva el signo: sign(x) * log(1 + |x|). Admite valores negativos (devoluciones)."""
    X = np.asarray(X, dtype="float64")
    return np.sign(X) * np.log1p(np.abs(X))


def a_float32(X):
    """Convierte la matriz final a float32 para reducir a la mitad la memoria usada por los modelos."""
    return np.asarray(X, dtype="float32")


RECORTE_OBJETIVO = (0, 20)  # Rango de item_cnt_month (regla de evaluación de Kaggle)


def recortar_objetivo(y):
    """Recorta el objetivo o las predicciones al rango [0, 20]. Se usa en TransformedTargetRegressor
    (func e inverse_func), de modo que el modelo se entrena con el objetivo recortado y sus predicciones también se recortan."""
    return np.clip(y, *RECORTE_OBJETIVO)
