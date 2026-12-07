
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve

from scorecard import pd_a_score


BASE = Path(__file__).resolve().parents[1]

TRADICIONALES = BASE / "resultados/tradicionales"
FINALES = BASE / "resultados/finales"
RESULTADOS = BASE / "resultados/comparacion"

RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)


def guardar(nombre):

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / nombre,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Generado:", nombre)


def cargar_prueba(ruta):

    datos = pd.read_csv(ruta)

    return datos.loc[
        datos["particion"] == "prueba"
    ].reset_index(drop=True)


def comparar_pd():

    tradicional = cargar_prueba(
        TRADICIONALES
        / "predicciones_pd.csv.gz"
    )

    neuronal = cargar_prueba(
        FINALES
        / "predicciones_finales_pd.csv.gz"
    )

    y = tradicional[
        "pd_real"
    ].to_numpy()

    assert np.array_equal(
        y,
        neuronal["real"].to_numpy()
    )

    modelos = {
        "Regresion logistica":
            tradicional["pd_predicha"].to_numpy(),
        "MLP":
            neuronal["prediccion"].to_numpy()
    }

    # 1. Curvas ROC
    plt.figure(figsize=(8, 6))

    for nombre, prediccion in modelos.items():

        fpr, tpr, _ = roc_curve(
            y,
            prediccion
        )

        plt.plot(
            fpr,
            tpr,
            label=nombre
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos")
    plt.title("Comparacion de curvas ROC - PD")
    plt.legend()

    guardar("01_comparacion_roc.png")

    # 2. Curvas de calibracion
    plt.figure(figsize=(8, 6))

    for nombre, prediccion in modelos.items():

        observada, predicha = (
            calibration_curve(
                y,
                prediccion,
                n_bins=10,
                strategy="quantile"
            )
        )

        plt.plot(
            predicha,
            observada,
            marker="o",
            label=nombre
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Calibracion perfecta"
    )

    plt.xlabel("Probabilidad predicha")
    plt.ylabel("Frecuencia observada")
    plt.title("Comparacion de calibracion - PD")
    plt.legend()

    guardar("02_comparacion_calibracion.png")

    # 3. Distribucion de probabilidades
    plt.figure(figsize=(9, 6))

    bins = np.linspace(0, 1, 41)

    for nombre, prediccion in modelos.items():

        plt.hist(
            prediccion,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            label=nombre
        )

    plt.xlabel("Probabilidad de incumplimiento")
    plt.ylabel("Densidad")
    plt.title("Distribucion de probabilidades PD")
    plt.legend()

    guardar("03_distribucion_pd.png")

    # 4. Curvas KS
    plt.figure(figsize=(9, 6))

    for nombre, prediccion in modelos.items():

        fpr, tpr, umbrales = roc_curve(
            y,
            prediccion
        )

        validos = np.isfinite(umbrales)

        plt.plot(
            umbrales[validos],
            (tpr - fpr)[validos],
            label=nombre
        )

    plt.xlabel("Umbral de clasificacion")
    plt.ylabel("TPR - FPR")
    plt.title("Comparacion del estadistico KS")
    plt.legend()

    guardar("04_comparacion_ks.png")

    # 5. Distribucion del scorecard
    scores = pd_a_score(
        modelos["MLP"]
    )

    plt.figure(figsize=(9, 6))

    plt.hist(
        scores[y == 0],
        bins=30,
        density=True,
        alpha=0.6,
        label="Sin incumplimiento"
    )

    plt.hist(
        scores[y == 1],
        bins=30,
        density=True,
        alpha=0.6,
        label="Con incumplimiento"
    )

    plt.xlabel("Puntaje crediticio")
    plt.ylabel("Densidad")
    plt.title("Distribucion del scorecard")
    plt.legend()

    guardar("05_distribucion_scorecard.png")

    # Poblacion de referencia de entrenamiento
    datos = pd.read_csv(
        FINALES
        / "predicciones_finales_pd.csv.gz"
    )

    referencia = datos.loc[
        datos["particion"] == "entrenamiento",
        "prediccion"
    ].to_numpy()

    scores_referencia = pd_a_score(
        referencia,
        limitar=False
    )

    np.save(
        BASE / "modelos"
        / "scores_referencia.npy",
        np.sort(scores_referencia)
    )

    print(
        "Poblacion de referencia:",
        len(scores_referencia)
    )

    print(
        "Score medio en prueba:",
        round(scores.mean(), 4)
    )

    print(
        "PD media predicha en prueba:",
        round(modelos["MLP"].mean(), 6)
    )

    print(
        "PD observada en prueba:",
        round(y.mean(), 6)
    )


def comparar_lgd():

    tradicional = cargar_prueba(
        TRADICIONALES
        / "predicciones_lgd.csv.gz"
    )

    neuronal = cargar_prueba(
        FINALES
        / "predicciones_finales_lgd.csv.gz"
    )

    y = neuronal["real"].to_numpy()

    assert np.allclose(
        y,
        tradicional["lgd_real"].to_numpy()
    )

    lineal = np.clip(
        tradicional[
            "lgd_predicha"
        ].to_numpy(),
        0,
        1
    )

    mlp = neuronal[
        "prediccion"
    ].to_numpy()

    # 6. Distribuciones observadas y predichas
    plt.figure(figsize=(10, 6))

    bins = np.linspace(0, 1, 41)

    plt.hist(
        y,
        bins=bins,
        density=True,
        alpha=0.35,
        label="LGD observada"
    )

    plt.hist(
        lineal,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="Regresion lineal"
    )

    plt.hist(
        mlp,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="MLP"
    )

    plt.xlabel("LGD")
    plt.ylabel("Densidad")
    plt.title("Distribuciones LGD en prueba")
    plt.legend()

    guardar("06_comparacion_distribucion_lgd.png")

    # 7. Valores reales frente a predicciones
    plt.figure(figsize=(8, 7))

    plt.scatter(
        y,
        lineal,
        alpha=0.2,
        s=10,
        label="Regresion lineal"
    )

    plt.scatter(
        y,
        mlp,
        alpha=0.2,
        s=10,
        label="MLP"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="black"
    )

    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)

    plt.xlabel("LGD observada")
    plt.ylabel("LGD predicha")
    plt.title("LGD observada frente a predicha")
    plt.legend()

    guardar("07_comparacion_real_predicha.png")

    # 8. Distribucion de residuos
    plt.figure(figsize=(9, 6))

    plt.hist(
        y - lineal,
        bins=40,
        alpha=0.5,
        label="Regresion lineal"
    )

    plt.hist(
        y - mlp,
        bins=40,
        alpha=0.5,
        label="MLP"
    )

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Residuo: observado - predicho")
    plt.ylabel("Frecuencia")
    plt.title("Comparacion de residuos LGD")
    plt.legend()

    guardar("08_comparacion_residuos_lgd.png")

    resumen = pd.DataFrame({
        "modelo": [
            "Observado",
            "Regresion lineal",
            "MLP"
        ],
        "media": [
            y.mean(),
            lineal.mean(),
            mlp.mean()
        ],
        "desviacion": [
            y.std(ddof=1),
            lineal.std(ddof=1),
            mlp.std(ddof=1)
        ],
        "mediana": [
            np.median(y),
            np.median(lineal),
            np.median(mlp)
        ]
    })

    resumen.to_csv(
        RESULTADOS
        / "distribuciones_lgd.csv",
        index=False
    )

    print("\nDISTRIBUCIONES LGD:")

    print(
        resumen.round(6)
        .to_string(index=False)
    )


def main():

    print("\nCOMPARACION FINAL PD")

    comparar_pd()

    print("\nCOMPARACION FINAL LGD")

    comparar_lgd()

    print(
        "\nGRAFICAS COMPARATIVAS "
        "FINALIZADAS CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()

