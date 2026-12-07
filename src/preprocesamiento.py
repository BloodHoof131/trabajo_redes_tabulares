
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE = Path(__file__).resolve().parents[1]

DATOS = BASE / "datos/procesados"
MODELOS = BASE / "modelos"

VARIABLES_NUMERICAS = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "antiguedad_crediticia",
]

VARIABLES_CATEGORICAS = [
    "term",
    "emp_length",
    "home_ownership",
    "purpose",
]

PREDICTORES = (
    VARIABLES_NUMERICAS
    + VARIABLES_CATEGORICAS
)

PARTICIONES = [
    "entrenamiento",
    "validacion",
    "prueba",
]


def limpiar_entradas(datos):

    datos = datos[PREDICTORES].copy()

    for columna in VARIABLES_NUMERICAS:

        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="coerce"
        )

        datos[columna] = datos[columna].replace(
            [np.inf, -np.inf],
            np.nan
        )

    for columna in VARIABLES_CATEGORICAS:

        datos[columna] = (
            datos[columna]
            .astype("string")
            .str.strip()
            .fillna("Desconocido")
            .replace("", "Desconocido")
            .astype(str)
        )

    return datos


def crear_preprocesador():

    pipeline_numerico = Pipeline([
        (
            "imputacion",
            SimpleImputer(strategy="median")
        ),
        (
            "escalamiento",
            StandardScaler()
        ),
    ])

    pipeline_categorico = Pipeline([
        (
            "codificacion",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32
            )
        ),
    ])

    return ColumnTransformer([
        (
            "numericas",
            pipeline_numerico,
            VARIABLES_NUMERICAS
        ),
        (
            "categoricas",
            pipeline_categorico,
            VARIABLES_CATEGORICAS
        ),
    ])


def cargar_datos(tarea):

    if tarea not in ["pd", "lgd"]:
        raise ValueError("Tarea no reconocida")

    datos = pd.read_csv(
        DATOS / f"datos_{tarea}.csv.gz"
    )

    objetivo = f"{tarea}_objetivo"

    conjuntos = {}

    for particion in PARTICIONES:

        grupo = datos.loc[
            datos["particion"] == particion
        ]

        X = limpiar_entradas(grupo)

        y = grupo[objetivo].to_numpy(
            dtype=np.float32
        )

        conjuntos[particion] = (X, y)

    return conjuntos


def preparar_tarea(tarea, guardar=True):

    conjuntos = cargar_datos(tarea)

    preprocesador = crear_preprocesador()

    X_train, _ = conjuntos["entrenamiento"]

    # Ajustar exclusivamente con entrenamiento
    preprocesador.fit(X_train)

    transformados = {}

    for particion, (X, y) in conjuntos.items():

        X_transformado = (
            preprocesador.transform(X)
            .astype(np.float32)
        )

        if not np.isfinite(X_transformado).all():
            raise ValueError(
                f"Valores no finitos en {particion}"
            )

        if not np.isfinite(y).all():
            raise ValueError(
                f"Objetivo no finito en {particion}"
            )

        transformados[particion] = (
            X_transformado,
            y
        )

    if guardar:

        MODELOS.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            preprocesador,
            MODELOS / f"preprocesador_{tarea}.joblib"
        )

    return transformados, preprocesador


def main():

    for tarea in ["pd", "lgd"]:

        print("\n" + "=" * 60)
        print("PREPROCESAMIENTO:", tarea.upper())
        print("=" * 60)

        conjuntos, preprocesador = preparar_tarea(
            tarea
        )

        for particion, (X, y) in conjuntos.items():

            print("\nParticion:", particion)
            print("Dimensiones X:", X.shape)
            print("Dimensiones y:", y.shape)
            print("Tipo de datos:", X.dtype)
            print("Valores faltantes:", np.isnan(X).sum())
            print("Valores infinitos:", np.isinf(X).sum())
            print("Memoria X:", round(X.nbytes / 1e6, 2), "MB")

        nombres = (
            preprocesador.get_feature_names_out()
        )

        print("\nVARIABLES TRANSFORMADAS:")

        for i, nombre in enumerate(
            nombres,
            start=1
        ):
            print(f"{i:3}. {nombre}")

        print("\nTotal variables:", len(nombres))

    print("\nPREPROCESAMIENTO FINALIZADO")


if __name__ == "__main__":
    main()
