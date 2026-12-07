
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from preprocesamiento import (
    cargar_datos,
    PREDICTORES
)

from redes_neuronales import (
    cargar_modelo,
    predecir
)

from metricas import (
    evaluar_pd,
    evaluar_lgd
)


BASE = Path(__file__).resolve().parents[1]

MODELOS = BASE / "modelos"
RESULTADOS = BASE / "resultados/interpretabilidad"

RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)

SEMILLA = 42
REPETICIONES = 10
MAX_REGISTROS = 10000


NOMBRES = {
    "loan_amnt": "Monto del prestamo",
    "annual_inc": "Ingreso anual",
    "dti": "Relacion deuda-ingreso",
    "delinq_2yrs": "Moras anteriores",
    "inq_last_6mths": "Consultas crediticias",
    "open_acc": "Cuentas abiertas",
    "pub_rec": "Registros publicos",
    "revol_bal": "Saldo rotativo",
    "revol_util": "Utilizacion de credito",
    "total_acc": "Total de cuentas",
    "antiguedad_crediticia": "Antiguedad crediticia",
    "term": "Plazo del prestamo",
    "emp_length": "Antiguedad laboral",
    "home_ownership": "Tipo de vivienda",
    "purpose": "Proposito del prestamo"
}


def calcular_metrica(
    tarea,
    y,
    predicciones
):

    if tarea == "pd":

        return evaluar_pd(
            y,
            predicciones
        )["LogLoss"]

    return evaluar_lgd(
        y,
        predicciones
    )["RMSE"]


def transformar(
    preprocesador,
    X
):

    return preprocesador.transform(
        X
    ).astype(np.float32)


def importancia_permutacion(tarea):

    print("\n" + "=" * 65)
    print("INTERPRETABILIDAD:", tarea.upper())
    print("=" * 65, flush=True)

    inicio = perf_counter()

    rng = np.random.default_rng(SEMILLA)

    modelo, contenido = cargar_modelo(
        MODELOS / f"mlp_final_{tarea}.pt"
    )

    preprocesador = joblib.load(
        MODELOS
        / f"preprocesador_{tarea}.joblib"
    )

    conjuntos = cargar_datos(tarea)

    X, y = conjuntos["validacion"]

    # Muestra reproducible para reducir
    # el costo computacional.
    cantidad = min(
        MAX_REGISTROS,
        len(X)
    )

    indices = rng.choice(
        len(X),
        size=cantidad,
        replace=False
    )

    X = X.iloc[indices].reset_index(
        drop=True
    )

    y = y[indices]

    X_transformado = transformar(
        preprocesador,
        X
    )

    predicciones = predecir(
        modelo,
        X_transformado
    )

    metrica_original = calcular_metrica(
        tarea,
        y,
        predicciones
    )

    nombre_metrica = (
        "LogLoss"
        if tarea == "pd"
        else "RMSE"
    )

    print("Registros evaluados:", cantidad)

    print(
        "Metrica original:",
        nombre_metrica,
        round(metrica_original, 6)
    )

    print("Repeticiones:", REPETICIONES)

    resultados = []
    detalles = []

    for numero, variable in enumerate(
        PREDICTORES,
        start=1
    ):

        importancias = []

        for repeticion in range(
            REPETICIONES
        ):

            X_permutado = X.copy()

            X_permutado[variable] = (
                rng.permutation(
                    X[variable].to_numpy()
                )
            )

            X_permutado_transformado = (
                transformar(
                    preprocesador,
                    X_permutado
                )
            )

            predicciones_permutadas = (
                predecir(
                    modelo,
                    X_permutado_transformado
                )
            )

            metrica_permutada = (
                calcular_metrica(
                    tarea,
                    y,
                    predicciones_permutadas
                )
            )

            importancia = (
                metrica_permutada
                - metrica_original
            )

            importancias.append(
                importancia
            )

            detalles.append({
                "tarea": tarea,
                "variable": variable,
                "repeticion": repeticion,
                "metrica": nombre_metrica,
                "metrica_original": metrica_original,
                "metrica_permutada": metrica_permutada,
                "importancia": importancia
            })

        media = float(
            np.mean(importancias)
        )

        desviacion = float(
            np.std(
                importancias,
                ddof=1
            )
        )

        resultados.append({
            "variable": variable,
            "nombre": NOMBRES.get(
                variable,
                variable
            ),
            "metrica": nombre_metrica,
            "registros": cantidad,
            "repeticiones": REPETICIONES,
            "metrica_original": metrica_original,
            "importancia_media": media,
            "desviacion": desviacion,
            "importancia_minima": min(
                importancias
            ),
            "importancia_maxima": max(
                importancias
            )
        })

        print(
            f"{numero:02d}/{len(PREDICTORES)} "
            f"{variable:25s} "
            f"{media:.8f} "
            f"+/- {desviacion:.8f}",
            flush=True
        )

    tabla = pd.DataFrame(
        resultados
    ).sort_values(
        "importancia_media",
        ascending=False
    )

    tabla.to_csv(
        RESULTADOS
        / f"importancia_{tarea}.csv",
        index=False
    )

    pd.DataFrame(detalles).to_csv(
        RESULTADOS
        / f"permutaciones_{tarea}.csv",
        index=False
    )

    grafica = tabla.sort_values(
        "importancia_media",
        ascending=True
    )

    colores = [
        "steelblue" if valor >= 0
        else "indianred"
        for valor in grafica[
            "importancia_media"
        ]
    ]

    plt.figure(figsize=(11, 8))

    plt.barh(
        grafica["nombre"],
        grafica["importancia_media"],
        xerr=grafica["desviacion"],
        color=colores,
        capsize=3
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel(
        f"Incremento de {nombre_metrica}"
    )

    plt.ylabel("Variable")

    plt.title(
        f"Importancia por permutacion - "
        f"{tarea.upper()}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTADOS
        / f"importancia_{tarea}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nRESULTADOS ORDENADOS:")

    print(
        tabla[
            [
                "variable",
                "importancia_media",
                "desviacion"
            ]
        ].round(8).to_string(
            index=False
        )
    )

    print(
        "\nTiempo:",
        round(
            perf_counter() - inicio,
            3
        ),
        "segundos"
    )


def main():

    importancia_permutacion("pd")
    importancia_permutacion("lgd")

    print(
        "\nINTERPRETABILIDAD "
        "FINALIZADA CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()
