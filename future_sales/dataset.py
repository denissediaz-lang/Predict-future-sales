"""Carga, limpieza y construcción del dataset mensual de Predict Future Sales.

Reproduce exactamente la limpieza decidida en el EDA (notebooks/01_exploratory_data_analysis.ipynb):
- eliminación de duplicados exactos,
- imputación de precios <= 0 con la mediana del mismo producto, tienda y mes,
- eliminación de outliers extremos (item_price > 100,000 o item_cnt_day > 1,000),
- unificación de tiendas repetidas (0 -> 57, 1 -> 58, 11 -> 10).

Además construye la tabla mensual tienda-producto (item_cnt_month) y la cuadrícula ("grid") de pares
tienda-producto por mes rellenada con cero, que es la base de los notebooks 02 a 05.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Tiendas repetidas detectadas en el EDA (sección 4.c): ID original -> ID que aparece en test.csv
MAPA_TIENDAS = {0: 57, 1: 58, 11: 10}

# Ciudades cuyo nombre en español tiene más de una palabra (el resto se toma como la primera palabra del nombre)
CIUDADES_COMPUESTAS = ["Nizhni Nóvgorod", "Rostov del Don", "San Petersburgo", "Sergiev Posad"]

# Tiendas que no pertenecen a una ciudad (venta itinerante, tienda en línea y almacén digital)
TIENDAS_SIN_CIUDAD = {9: "Sin ciudad (itinerante/en línea)", 12: "Sin ciudad (itinerante/en línea)",
                      55: "Sin ciudad (itinerante/en línea)"}


def rutas_proyecto():
    """Devuelve la raíz del proyecto, buscando hacia arriba la carpeta que contiene data/raw."""
    for base in [Path.cwd(), *Path.cwd().parents]:  # Desde la carpeta actual hacia arriba
        if (base / "data" / "raw").exists():  # La raíz es la que tiene data/raw
            return base
    raise FileNotFoundError("No se encontró la carpeta data/raw del proyecto")


def cargar_raw(raiz):
    """Lee los 5 CSV de Kaggle desde data/raw."""
    raw = Path(raiz) / "data" / "raw"  # Carpeta de datos crudos
    sales = pd.read_csv(raw / "sales_train.csv")  # Ventas diarias
    items = pd.read_csv(raw / "items.csv")  # Catálogo de productos
    categorias = pd.read_csv(raw / "item_categories.csv")  # Catálogo de categorías
    shops = pd.read_csv(raw / "shops.csv")  # Catálogo de tiendas
    test = pd.read_csv(raw / "test.csv")  # Pares a predecir (mes 34)
    return sales, items, categorias, shops, test


def limpiar_ventas(sales):
    """Aplica la limpieza del EDA a sales_train y devuelve (ventas_limpias, resumen)."""
    resumen = {"filas_originales": len(sales)}  # Bitácora de lo que se elimina o corrige
    sales = sales.drop_duplicates().reset_index(drop=True)  # Duplicados exactos
    resumen["duplicados_eliminados"] = resumen["filas_originales"] - len(sales)

    invalidos = sales.index[sales["item_price"] <= 0]  # Precios <= 0
    for idx in invalidos:  # Imputación con la mediana del mismo producto/tienda/mes (o del producto)
        fila = sales.loc[idx]
        validos = sales[(sales["item_id"] == fila["item_id"]) & (sales["item_price"] > 0)]
        contexto = validos[(validos["shop_id"] == fila["shop_id"])
                           & (validos["date_block_num"] == fila["date_block_num"])]
        sales.loc[idx, "item_price"] = (contexto if len(contexto) else validos)["item_price"].median()
    resumen["precios_imputados"] = len(invalidos)

    outlier = (sales["item_price"] > 100_000) | (sales["item_cnt_day"] > 1_000)  # Outliers extremos del EDA
    sales = sales[~outlier].reset_index(drop=True)
    resumen["outliers_eliminados"] = int(outlier.sum())

    sales["shop_id"] = sales["shop_id"].replace(MAPA_TIENDAS)  # Unificación de tiendas repetidas
    resumen["filas_finales"] = len(sales)
    return sales, resumen


def catalogos_es(raiz, items, categorias):
    """Devuelve catálogos con nombres en español: categorías con familia y tiendas con ciudad."""
    ref = Path(raiz) / "references"  # Tablas de traducción generadas en el proyecto 1
    tr_cat = pd.read_csv(ref / "traduccion_categorias.csv")
    tr_tie = pd.read_csv(ref / "traduccion_tiendas.csv")

    cat = categorias[["item_category_id"]].merge(
        tr_cat[["item_category_id", "item_category_name_es"]], on="item_category_id", how="left")
    cat = cat.rename(columns={"item_category_name_es": "item_category_name"})
    cat["familia"] = cat["item_category_name"].str.split(" - ").str[0].str.strip()  # Mismo criterio del EDA
    cat["familia"] = cat["familia"].replace({"Juegos": "Juegos (consola)", "PC": "PC (audífonos)"})

    tie = tr_tie[["shop_id", "shop_name_es"]].rename(columns={"shop_name_es": "shop_name"})
    tie["ciudad"] = tie.apply(lambda f: extraer_ciudad(f["shop_id"], f["shop_name"]), axis=1)
    return cat, tie


def extraer_ciudad(shop_id, nombre):
    """Ciudad = primera palabra del nombre en español (o nombre compuesto conocido)."""
    if shop_id in TIENDAS_SIN_CIUDAD:  # Tiendas que no son físicas en una ciudad
        return TIENDAS_SIN_CIUDAD[shop_id]
    nombre = nombre.lstrip("!").strip()  # Quitamos el "!" de las franquicias
    for ciudad in CIUDADES_COMPUESTAS:  # Ciudades de varias palabras
        if nombre.startswith(ciudad):
            return ciudad
    return nombre.split()[0]  # Primera palabra


def ventas_mensuales(sales, items):
    """Agrega las ventas diarias a nivel tienda-producto-mes (item_cnt_month) con el precio promedio."""
    sales = sales.assign(ingreso=sales["item_price"] * sales["item_cnt_day"])  # Ingreso diario
    mensual = (sales.groupby(["date_block_num", "shop_id", "item_id"], as_index=False)
               .agg(item_cnt_month=("item_cnt_day", "sum"), ingreso=("ingreso", "sum"),
                    precio_medio=("item_price", "mean")))
    mensual = mensual.merge(items[["item_id", "item_category_id"]], on="item_id", how="left")
    tipos = {"date_block_num": "int16", "shop_id": "int16", "item_id": "int32", "item_category_id": "int16",
             "item_cnt_month": "float32", "ingreso": "float64", "precio_medio": "float32"}
    return mensual.astype(tipos)


def construir_grid(sales):
    """Cuadrícula mensual: para cada mes, todas las tiendas activas x todos los productos vendidos ese mes.

    Los pares sin venta en el mes quedan con item_cnt_month = 0 (recomendación del enunciado).
    """
    bloques = []  # Una matriz por mes
    for mes, grupo in sales.groupby("date_block_num"):
        tiendas = np.sort(grupo["shop_id"].unique())  # Tiendas con ventas en el mes
        productos = np.sort(grupo["item_id"].unique())  # Productos vendidos en el mes
        t, p = np.meshgrid(tiendas, productos, indexing="ij")  # Producto cartesiano
        bloques.append(pd.DataFrame({"date_block_num": np.int16(mes), "shop_id": t.ravel().astype("int16"),
                                     "item_id": p.ravel().astype("int32")}))
    grid = pd.concat(bloques, ignore_index=True)
    objetivo = (sales.groupby(["date_block_num", "shop_id", "item_id"])["item_cnt_day"].sum()
                .astype("float32").rename("item_cnt_month").reset_index())
    grid = grid.merge(objetivo, on=["date_block_num", "shop_id", "item_id"], how="left")
    grid["item_cnt_month"] = grid["item_cnt_month"].fillna(0).astype("float32")  # Meses sin venta = 0
    return grid.sort_values(["date_block_num", "shop_id", "item_id"]).reset_index(drop=True)
