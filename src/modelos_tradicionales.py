
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve

from preprocesamiento import preparar_tarea
from metricas import evaluar_pd, evaluar_lgd


BASE = Path(__file__).resolve().parents[1]

MODELOS = BASE / "modelos"
RESULTADOS = BASE / "resultados/tradicionales"

MODELOS.mkdir(parents=True, exist_ok=True)
RESULTADOS.mkdir(parents=True, exist_ok=True)

SEMILLA = 42


def guardar_figura(nombre):

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / nombre,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def entrenar_pd():

    print("\n" + "=" * 60)
    print("REGRESION LOGISTICA - PD")
    print("=" * 60)

    conjuntos, preprocesador = preparar_tarea(
        "pd"
    )

    X_train, y_train = conjuntos[
        "entrenamiento"
    ]

    modelo = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=SEMILLA
    )

    inicio = perf_counter()

    modelo.fit(
        X_train,
        y_train
    )

    tiempo = perf_counter() - inicio

    parametros = (
        modelo.coef_.size
        + modelo.intercept_.size
    )

    print(
        "Tiempo de entrenamiento:",
        round(tiempo, 3),
        "segundos"
    )

    print("Parametros:", parametros)

    print(
        "Iteraciones:",
        modelo.n_iter_
    )

    resultados = []
    predicciones = []

    plt.figure(figsize=(8, 6))

    for particion, (X, y) in conjuntos.items():

        probabilidades = modelo.predict_proba(
            X
        )[:, 1]

        metricas = evaluar_pd(
            y,
            probabilidades
        )

        resultados.append({
            "modelo": "Regresion logistica",
            "particion": particion,
            "parametros": parametros,
            "tiempo_entrenamiento": tiempo,
            **metricas
        })

        predicciones.append(
            pd.DataFrame({
                "particion": particion,
                "pd_real": y,
                "pd_predicha": probabilidades
            })
        )

        fpr, tpr, _ = roc_curve(
            y,
            probabilidades
        )

        plt.plot(
            fpr,
            tpr,
            label=(
                f"{particion} "
                f"AUC={metricas['AUC']:.4f}"
            )
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos")
    plt.title("Curvas ROC - Regresion logistica")
    plt.legend()

    guardar_figura("01_curvas_roc_pd.png")

    # Curvas de calibracion
    plt.figure(figsize=(8, 6))

    for particion, (X, y) in conjuntos.items():

        probabilidades = modelo.predict_proba(
            X
        )[:, 1]

        reales, estimadas = calibration_curve(
            y,
            probabilidades,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            estimadas,
            reales,
            marker="o",
            label=particion
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Calibracion perfecta"
    )

    plt.xlabel("Probabilidad estimada")
    plt.ylabel("Frecuencia observada")
    plt.title("Calibracion - Regresion logistica")
    plt.legend()

    guardar_figura("02_calibracion_pd.png")

    # Curva KS en prueba
    X_test, y_test = conjuntos["prueba"]

    probabilidades = modelo.predict_proba(
        X_test
    )[:, 1]

    fpr, tpr, umbrales = roc_curve(
        y_test,
        probabilidades
    )

    ks = tpr - fpr
    indice = np.argmax(ks)

    validos = np.isfinite(umbrales)

    plt.figure(figsize=(8, 6))

    plt.plot(
        umbrales[validos],
        tpr[validos],
        label="TPR"
    )

    plt.plot(
        umbrales[validos],
        fpr[validos],
        label="FPR"
    )

    if np.isfinite(umbrales[indice]):

        plt.vlines(
            umbrales[indice],
            fpr[indice],
            tpr[indice],
            colors="black",
            linestyles="--",
            label=f"KS={ks[indice]:.4f}"
        )

    plt.xlabel("Umbral de probabilidad")
    plt.ylabel("Proporcion acumulada")
    plt.title("Estadistico KS - Prueba")
    plt.legend()

    guardar_figura("03_ks_pd.png")

    # Guardar coeficientes
    coeficientes = pd.DataFrame({
        "variable": (
            preprocesador.get_feature_names_out()
        ),
        "coeficiente": modelo.coef_.ravel()
    })

    coeficientes["magnitud"] = (
        coeficientes["coeficiente"].abs()
    )

    coeficientes = coeficientes.sort_values(
        "magnitud",
        ascending=False
    )

    coeficientes.to_csv(
        RESULTADOS / "coeficientes_pd.csv",
        index=False
    )

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        RESULTADOS / "metricas_pd.csv",
        index=False
    )

    pd.concat(
        predicciones,
        ignore_index=True
    ).to_csv(
        RESULTADOS / "predicciones_pd.csv.gz",
        index=False,
        compression="gzip"
    )

    joblib.dump(
        modelo,
        MODELOS / "regresion_logistica.joblib"
    )

    print("\nRESULTADOS PD:")

    print(
        tabla.round(6).to_string(index=False)
    )

    print("\n10 COEFICIENTES DE MAYOR MAGNITUD:")

    print(
        coeficientes.head(10)
        .round(6)
        .to_string(index=False)
    )


def entrenar_lgd():

    print("\n" + "=" * 60)
    print("REGRESION LINEAL - LGD")
    print("=" * 60)

    conjuntos, preprocesador = preparar_tarea(
        "lgd"
    )

    X_train, y_train = conjuntos[
        "entrenamiento"
    ]

    modelo = LinearRegression()

    inicio = perf_counter()

    # Float64 para mayor estabilidad numerica
    modelo.fit(
        X_train.astype(np.float64),
        y_train.astype(np.float64)
    )

    tiempo = perf_counter() - inicio

    parametros = modelo.coef_.size + 1

    print(
        "Tiempo de entrenamiento:",
        round(tiempo, 3),
        "segundos"
    )

    print("Parametros:", parametros)

    resultados = []
    predicciones = []

    media_train = float(
        np.mean(y_train)
    )

    for particion, (X, y) in conjuntos.items():

        originales = modelo.predict(
            X.astype(np.float64)
        )

        restringidas = np.clip(
            originales,
            0,
            1
        )

        fuera_rango = int(
            (
                (originales < 0)
                | (originales > 1)
            ).sum()
        )

        print(
            f"\n{particion}: "
            f"{fuera_rango} predicciones "
            "fuera de [0, 1]"
        )

        for nombre, valores in [
            ("Regresion lineal original", originales),
            ("Regresion lineal restringida", restringidas),
            (
                "Modelo constante",
                np.full(
                    len(y),
                    media_train
                )
            ),
        ]:

            metricas = evaluar_lgd(
                y,
                valores
            )

            es_constante = (
                nombre == "Modelo constante"
            )

            resultados.append({
                "modelo": nombre,
                "particion": particion,
                "parametros": (
                    1 if es_constante else parametros
                ),
                "tiempo_entrenamiento": (
                    np.nan if es_constante else tiempo
                ),
                **metricas
            })

        predicciones.append(
            pd.DataFrame({
                "particion": particion,
                "lgd_real": y,
                "lgd_original": originales,
                "lgd_predicha": restringidas
            })
        )

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        RESULTADOS / "metricas_lgd.csv",
        index=False
    )

    pd.concat(
        predicciones,
        ignore_index=True
    ).to_csv(
        RESULTADOS / "predicciones_lgd.csv.gz",
        index=False,
        compression="gzip"
    )

    coeficientes = pd.DataFrame({
        "variable": (
            preprocesador.get_feature_names_out()
        ),
        "coeficiente": modelo.coef_.ravel()
    })

    coeficientes.to_csv(
        RESULTADOS / "coeficientes_lgd.csv",
        index=False
    )

    # Graficas sobre prueba
    X_test, y_test = conjuntos["prueba"]

    estimadas = np.clip(
        modelo.predict(
            X_test.astype(np.float64)
        ),
        0,
        1
    )

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        estimadas,
        alpha=0.25,
        s=10
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="black"
    )

    plt.xlabel("LGD observada")
    plt.ylabel("LGD predicha")
    plt.title("LGD observada frente a predicha")

    guardar_figura("04_lgd_real_predicha.png")

    plt.figure(figsize=(9, 6))

    bins = np.linspace(0, 1, 31)

    plt.hist(
        y_test,
        bins=bins,
        alpha=0.6,
        label="Observada"
    )

    plt.hist(
        estimadas,
        bins=bins,
        alpha=0.6,
        label="Predicha"
    )

    plt.xlabel("LGD")
    plt.ylabel("Cantidad de creditos")
    plt.title("Distribuciones LGD - Prueba")
    plt.legend()

    guardar_figura("05_distribucion_lgd.png")

    residuos = y_test - estimadas

    plt.figure(figsize=(8, 6))

    plt.scatter(
        estimadas,
        residuos,
        alpha=0.25,
        s=10
    )

    plt.axhline(
        0,
        linestyle="--",
        color="black"
    )

    plt.xlabel("LGD predicha")
    plt.ylabel("Residuo")
    plt.title("Residuos de regresion lineal")

    guardar_figura("06_residuos_lgd.png")

    joblib.dump(
        modelo,
        MODELOS / "regresion_lineal.joblib"
    )

    print("\nRESULTADOS LGD:")

    print(
        tabla.round(6).to_string(index=False)
    )


def main():

    inicio = perf_counter()

    entrenar_pd()
    entrenar_lgd()

    print("\nARCHIVOS GENERADOS:")

    for archivo in sorted(
        RESULTADOS.iterdir()
    ):
        print(archivo.name)

    print(
        "\nTiempo total:",
        round(perf_counter() - inicio, 3),
        "segundos"
    )

    print(
        "\nMODELOS TRADICIONALES "
        "FINALIZADOS CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()

