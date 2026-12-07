
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]

ORIGEN = BASE / "datos/originales/loan/loan.csv"
DESTINO = BASE / "datos/procesados"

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
]

VARIABLES_CATEGORICAS = [
    "term",
    "emp_length",
    "home_ownership",
    "purpose",
]

VARIABLES_ADICIONALES = [
    "earliest_cr_line",
    "issue_d",
    "loan_status",
    "funded_amnt",
    "total_rec_prncp",
    "recoveries",
    "collection_recovery_fee",
]

MAPA_PD = {
    "Fully Paid": 0,
    "Does not meet the credit policy. Status:Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
    "Late (31-120 days)": 1,
    "Does not meet the credit policy. Status:Charged Off": 1,
}

ESTADOS_LGD = [
    "Charged Off",
    "Does not meet the credit policy. Status:Charged Off",
]


def main():

    DESTINO.mkdir(parents=True, exist_ok=True)

    columnas = (
        VARIABLES_NUMERICAS
        + VARIABLES_CATEGORICAS
        + VARIABLES_ADICIONALES
    )

    datos = pd.read_csv(
        ORIGEN,
        usecols=columnas,
        low_memory=False
    )

    print("Registros originales:", len(datos))

    # Conversion de variables numericas
    for columna in VARIABLES_NUMERICAS:

        if columna == "revol_util":
            datos[columna] = (
                datos[columna]
                .astype("string")
                .str.replace("%", "", regex=False)
            )

        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="coerce"
        )

    # Fechas de originacion e historial crediticio
    datos["issue_d"] = pd.to_datetime(
        datos["issue_d"],
        format="%b-%Y",
        errors="coerce"
    )

    datos["earliest_cr_line"] = pd.to_datetime(
        datos["earliest_cr_line"],
        format="%b-%Y",
        errors="coerce"
    )

    datos["antiguedad_crediticia"] = (
        (
            datos["issue_d"].dt.year
            - datos["earliest_cr_line"].dt.year
        ) * 12
        + datos["issue_d"].dt.month
        - datos["earliest_cr_line"].dt.month
    )

    datos.loc[
        datos["antiguedad_crediticia"] < 0,
        "antiguedad_crediticia"
    ] = np.nan

    # Particion temporal
    datos["particion"] = np.select(
        [
            datos["issue_d"].dt.year <= 2013,
            datos["issue_d"].dt.year == 2014,
            datos["issue_d"].dt.year == 2015,
        ],
        [
            "entrenamiento",
            "validacion",
            "prueba",
        ],
        default="excluir"
    )

    predictores = (
        VARIABLES_NUMERICAS
        + VARIABLES_CATEGORICAS
        + ["antiguedad_crediticia"]
    )

    # =========================================
    # PARTE 1: PROBABILIDAD DE INCUMPLIMIENTO
    # =========================================

    datos["pd_objetivo"] = datos["loan_status"].map(
        MAPA_PD
    )

    pd_datos = datos.loc[
        datos["pd_objetivo"].notna()
        & datos["particion"].ne("excluir")
    ].copy()

    pd_datos["pd_objetivo"] = (
        pd_datos["pd_objetivo"].astype("int8")
    )

    columnas_pd = predictores + [
        "issue_d",
        "particion",
        "pd_objetivo"
    ]

    pd_datos = pd_datos[columnas_pd]

    pd_datos.to_csv(
        DESTINO / "datos_pd.csv.gz",
        index=False,
        compression="gzip"
    )

    print("\nDATOS DE CLASIFICACION")
    print("Registros:", len(pd_datos))

    print(
        pd.crosstab(
            pd_datos["particion"],
            pd_datos["pd_objetivo"],
            margins=True
        )
    )

    print("\nTasa de incumplimiento por particion:")

    print(
        pd_datos.groupby("particion")["pd_objetivo"]
        .mean()
    )

    # =========================================
    # PARTE 2: PERDIDA DADO INCUMPLIMIENTO
    # =========================================

    lgd = datos.loc[
        datos["loan_status"].isin(ESTADOS_LGD)
        & datos["particion"].ne("excluir")
    ].copy()

    registros_lgd_iniciales = len(lgd)

    campos_economicos = [
        "funded_amnt",
        "total_rec_prncp",
        "recoveries",
        "collection_recovery_fee",
    ]

    for columna in campos_economicos:
        lgd[columna] = pd.to_numeric(
            lgd[columna],
            errors="coerce"
        )

    lgd["ead_historica"] = (
        lgd["funded_amnt"]
        - lgd["total_rec_prncp"]
    )

    lgd["recuperacion_neta"] = (
        lgd["recoveries"]
        - lgd["collection_recovery_fee"]
    )

    # Excluir registros economicamente invalidos
    mascara = (
        lgd[campos_economicos].notna().all(axis=1)
        & lgd[campos_economicos].ge(0).all(axis=1)
        & lgd["ead_historica"].gt(0)
    )

    lgd = lgd.loc[mascara].copy()

    lgd["lgd_original"] = (
        1
        - lgd["recuperacion_neta"]
        / lgd["ead_historica"]
    )

    fuera_rango = int(
        (
            lgd["lgd_original"].lt(0)
            | lgd["lgd_original"].gt(1)
        ).sum()
    )

    # Restringir la LGD al intervalo [0, 1]
    lgd["lgd_objetivo"] = (
        lgd["lgd_original"].clip(0, 1)
    )

    columnas_lgd = predictores + [
        "issue_d",
        "particion",
        "ead_historica",
        "recuperacion_neta",
        "lgd_original",
        "lgd_objetivo",
    ]

    lgd = lgd[columnas_lgd]

    lgd.to_csv(
        DESTINO / "datos_lgd.csv.gz",
        index=False,
        compression="gzip"
    )

    print("\nDATOS DE REGRESION")
    print("Registros iniciales:", registros_lgd_iniciales)
    print("Registros validos:", len(lgd))
    print("LGD fuera de rango antes del recorte:", fuera_rango)

    print("\nDistribucion por particion:")
    print(lgd["particion"].value_counts())

    print("\nEstadisticas LGD:")
    print(lgd["lgd_objetivo"].describe())

    print("\nLGD media por particion:")
    print(
        lgd.groupby("particion")["lgd_objetivo"]
        .mean()
    )

    print("\nValores faltantes PD:")
    print(
        pd_datos[predictores]
        .isna()
        .mean()
        .mul(100)
        .round(3)
    )

    # Metadatos para reproducibilidad
    metadatos = {
        "registros_originales": len(datos),
        "registros_pd": len(pd_datos),
        "registros_lgd_iniciales": registros_lgd_iniciales,
        "registros_lgd_validos": len(lgd),
        "lgd_fuera_rango": fuera_rango,
        "predictores": predictores,
        "fecha_descarga": "2026-12-06",
        "particiones": {
            "entrenamiento": "2007-2013",
            "validacion": "2014",
            "prueba": "2015",
        },
    }

    with open(
        DESTINO / "metadatos.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            metadatos,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nARCHIVOS GENERADOS:")

    for archivo in DESTINO.iterdir():
        if archivo.is_file():
            print(
                archivo.name,
                f"{archivo.stat().st_size / 1e6:.2f} MB"
            )

    print("\nPREPARACION FINALIZADA")


if __name__ == "__main__":
    main()
