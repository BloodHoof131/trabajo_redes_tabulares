
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


BASE = Path(__file__).resolve().parents[1]

DATOS = BASE / "datos/procesados"
RESULTADOS = BASE / "resultados/exploratorio"

RESULTADOS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

VARIABLES_HIPOTESIS = {
    "dti": "Relacion deuda-ingresos",
    "annual_inc": "Ingreso anual",
    "revol_util": "Utilizacion del credito rotativo",
    "delinq_2yrs": "Incumplimientos anteriores",
    "inq_last_6mths": "Consultas crediticias recientes",
    "antiguedad_crediticia": "Antiguedad crediticia",
    "term": "Plazo del prestamo",
    "emp_length": "Antiguedad laboral",
}

VARIABLES_CATEGORICAS = [
    "term",
    "emp_length",
    "home_ownership",
    "purpose",
]


def guardar_figura(nombre):

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / nombre,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def analizar_pd(datos):

    print("\nANALISIS DE PROBABILIDAD DE INCUMPLIMIENTO")

    # Analisis de hipotesis solo en entrenamiento
    train = datos.loc[
        datos["particion"] == "entrenamiento"
    ].copy()

    print("Registros de entrenamiento:", len(train))

    resumen = (
        datos.groupby("particion")
        .agg(
            registros=("pd_objetivo", "size"),
            incumplimientos=("pd_objetivo", "sum"),
            tasa_incumplimiento=("pd_objetivo", "mean")
        )
        .reset_index()
    )

    resumen.to_csv(
        RESULTADOS / "resumen_pd.csv",
        index=False
    )

    print(resumen.to_string(index=False))

    # Distribucion de clases
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=train,
        x="pd_objetivo",
        color="steelblue"
    )

    plt.xticks(
        [0, 1],
        ["Buenos pagadores", "Malos pagadores"]
    )

    plt.title("Distribucion de clases en entrenamiento")
    plt.xlabel("Estado crediticio")
    plt.ylabel("Cantidad de creditos")

    guardar_figura("01_distribucion_pd.png")

    # Evolucion temporal
    temporal = (
        datos.assign(
            anio=pd.to_datetime(datos["issue_d"]).dt.year
        )
        .groupby("anio")["pd_objetivo"]
        .agg(["size", "mean"])
        .reset_index()
    )

    temporal.to_csv(
        RESULTADOS / "evolucion_temporal_pd.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        temporal["anio"],
        temporal["mean"] * 100,
        marker="o"
    )

    plt.xlabel("Anio de originacion")
    plt.ylabel("Incumplimiento observado (%)")
    plt.title("Evolucion temporal del incumplimiento")

    guardar_figura("02_evolucion_temporal_pd.png")

    resultados_hipotesis = []

    for numero, (variable, titulo) in enumerate(
        VARIABLES_HIPOTESIS.items(),
        start=1
    ):

        auxiliar = train[
            [variable, "pd_objetivo"]
        ].copy()

        # Correccion H4:
        # Los cuantiles generaban un unico intervalo
        # debido a la concentracion de valores repetidos.
        # Se utilizan categorias explicitas.

        if variable == "delinq_2yrs":

            auxiliar = auxiliar.dropna(
                subset=[variable]
            )

            auxiliar["grupo"] = pd.cut(
                auxiliar[variable],
                bins=[-np.inf, 0, 1, 2, np.inf],
                labels=["0", "1", "2", "3 o mas"]
            )

        elif variable in VARIABLES_CATEGORICAS:

            auxiliar["grupo"] = (
                auxiliar[variable]
                .fillna("Desconocido")
                .astype(str)
            )

        else:

            auxiliar = auxiliar.dropna(
                subset=[variable]
            )

            if auxiliar[variable].nunique() <= 12:

                auxiliar["grupo"] = auxiliar[variable]

            else:

                auxiliar["grupo"] = pd.qcut(
                    auxiliar[variable],
                    q=5,
                    duplicates="drop"
                )

        tabla = (
            auxiliar.groupby(
                "grupo",
                observed=True
            )["pd_objetivo"]
            .agg(
                registros="size",
                incumplimientos="sum",
                tasa="mean"
            )
            .reset_index()
        )

        tabla["tasa_porcentaje"] = tabla["tasa"] * 100

        tabla["variable"] = variable

        resultados_hipotesis.append(tabla)

        print("\n", titulo)

        print(
            tabla[
                ["grupo", "registros", "tasa_porcentaje"]
            ].to_string(index=False)
        )

        plt.figure(figsize=(10, 5))

        plt.bar(
            tabla["grupo"].astype(str),
            tabla["tasa_porcentaje"]
        )

        plt.xticks(rotation=35, ha="right")

        plt.axhline(
            train["pd_objetivo"].mean() * 100,
            linestyle="--",
            color="black",
            label="Promedio entrenamiento"
        )

        plt.title(titulo + " e incumplimiento")
        plt.xlabel(titulo)
        plt.ylabel("Incumplimiento (%)")
        plt.legend()

        guardar_figura(
            f"hipotesis_{numero:02d}_{variable}.png"
        )

    pd.concat(
        resultados_hipotesis,
        ignore_index=True
    ).to_csv(
        RESULTADOS / "analisis_hipotesis.csv",
        index=False
    )

    # Correlaciones numericas
    numericas = train.select_dtypes(
        include=np.number
    )

    correlacion = numericas.corr(
        method="spearman"
    )

    correlacion.to_csv(
        RESULTADOS / "correlaciones_spearman.csv"
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        correlacion,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title("Correlaciones de Spearman")

    guardar_figura("03_correlaciones.png")

    print("\nCORRELACIONES CON PD:")

    print(
        correlacion["pd_objetivo"]
        .sort_values(ascending=False)
    )


def analizar_lgd(datos):

    print("\nANALISIS DE PERDIDA DADO INCUMPLIMIENTO")

    resumen = (
        datos.groupby("particion")["lgd_objetivo"]
        .agg(
            registros="size",
            media="mean",
            desviacion="std",
            mediana="median",
            minimo="min",
            maximo="max"
        )
        .reset_index()
    )

    resumen.to_csv(
        RESULTADOS / "resumen_lgd.csv",
        index=False
    )

    print(resumen.to_string(index=False))

    train = datos.loc[
        datos["particion"] == "entrenamiento"
    ]

    print("\nLGD igual a cero:")

    print(
        (train["lgd_objetivo"] == 0).sum()
    )

    print("\nLGD igual a uno:")

    print(
        (train["lgd_objetivo"] == 1).sum()
    )

    # Distribucion LGD
    plt.figure(figsize=(9, 5))

    plt.hist(
        train["lgd_objetivo"],
        bins=40,
        edgecolor="white"
    )

    plt.xlabel("LGD")
    plt.ylabel("Cantidad de creditos")
    plt.title("Distribucion LGD en entrenamiento")

    guardar_figura("04_distribucion_lgd.png")

    # LGD por particion
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=datos,
        x="particion",
        y="lgd_objetivo",
        order=[
            "entrenamiento",
            "validacion",
            "prueba"
        ]
    )

    plt.title("Distribucion LGD por particion")
    plt.xlabel("Particion")
    plt.ylabel("LGD")

    guardar_figura("05_lgd_particiones.png")

    # Modelo constante de referencia
    media_train = train["lgd_objetivo"].mean()

    resultados = []

    for particion, grupo in datos.groupby("particion"):

        error = (
            grupo["lgd_objetivo"].to_numpy()
            - media_train
        )

        resultados.append({
            "particion": particion,
            "prediccion_constante": media_train,
            "MAE": np.mean(np.abs(error)),
            "RMSE": np.sqrt(np.mean(error ** 2))
        })

    baseline = pd.DataFrame(resultados)

    baseline.to_csv(
        RESULTADOS / "baseline_constante_lgd.csv",
        index=False
    )

    print("\nMODELO CONSTANTE LGD:")

    print(baseline.to_string(index=False))


def main():

    datos_pd = pd.read_csv(
        DATOS / "datos_pd.csv.gz"
    )

    datos_lgd = pd.read_csv(
        DATOS / "datos_lgd.csv.gz"
    )

    analizar_pd(datos_pd)

    analizar_lgd(datos_lgd)

    print("\nARCHIVOS GENERADOS:")

    for archivo in sorted(RESULTADOS.iterdir()):

        print(archivo.name)

    print("\nANALISIS EXPLORATORIO FINALIZADO")


if __name__ == "__main__":
    main()
