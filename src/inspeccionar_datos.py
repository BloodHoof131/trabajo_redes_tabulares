
from pathlib import Path

import pandas as pd


RUTA_BASE = Path(__file__).resolve().parents[1]

RUTA_DATOS = (
    RUTA_BASE / "datos" / "originales" / "loan" / "loan.csv"
)

RUTA_DICCIONARIO = (
    RUTA_BASE / "datos" / "originales" / "LCDataDictionary.xlsx"
)

RUTA_RESULTADOS = RUTA_BASE / "resultados" / "inspeccion"


def main():

    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("INSPECCION INICIAL DEL CONJUNTO DE DATOS")
    print("=" * 70)

    # Inspeccionar una muestra inicial
    muestra = pd.read_csv(
        RUTA_DATOS,
        nrows=1000,
        low_memory=False
    )

    columnas = muestra.columns.tolist()

    print("\nNumero de variables:", len(columnas))

    print("\nCOLUMNAS DISPONIBLES:")

    for i, columna in enumerate(columnas, start=1):
        print(f"{i:3}. {columna}")

    # Contar registros y valores faltantes por bloques
    total_registros = 0
    faltantes = pd.Series(0, index=columnas, dtype="int64")
    estados = pd.Series(dtype="int64")
    fechas = pd.Series(dtype="int64")

    print("\nProcesando archivo por bloques...")

    for i, bloque in enumerate(
        pd.read_csv(
            RUTA_DATOS,
            chunksize=50000,
            low_memory=False
        ),
        start=1
    ):

        total_registros += len(bloque)

        faltantes += bloque.isna().sum()

        if "loan_status" in bloque.columns:
            estados = estados.add(
                bloque["loan_status"].value_counts(dropna=False),
                fill_value=0
            )

        if "issue_d" in bloque.columns:
            fechas = fechas.add(
                bloque["issue_d"].value_counts(dropna=False),
                fill_value=0
            )

        print(
            f"Bloque {i}: "
            f"{total_registros:,} registros acumulados"
        )

    print("\nTOTAL DE REGISTROS:", total_registros)

    print("\nDISTRIBUCION DE LOAN_STATUS:")

    print(
        estados.sort_values(ascending=False)
        .astype(int)
        .to_string()
    )

    # Periodo de originacion
    fechas_validas = pd.to_datetime(
        fechas.index,
        format="%b-%Y",
        errors="coerce"
    ).dropna()

    if len(fechas_validas) > 0:

        print("\nPERIODO DE ORIGINACION:")
        print("Primera fecha:", fechas_validas.min())
        print("Ultima fecha:", fechas_validas.max())

    # Resumen de valores faltantes
    resumen = pd.DataFrame({
        "variable": columnas,
        "faltantes": faltantes.values,
        "porcentaje_faltantes": (
            faltantes.values / total_registros * 100
        )
    })

    resumen = resumen.sort_values(
        "porcentaje_faltantes",
        ascending=False
    )

    print("\n20 VARIABLES CON MAS VALORES FALTANTES:")

    print(resumen.head(20).to_string(index=False))

    resumen.to_csv(
        RUTA_RESULTADOS / "valores_faltantes.csv",
        index=False
    )

    estados.rename("cantidad").to_csv(
        RUTA_RESULTADOS / "distribucion_estados.csv"
    )

    fechas.rename("cantidad").to_csv(
        RUTA_RESULTADOS / "distribucion_fechas.csv"
    )

    # Inspeccionar el diccionario original
    diccionario = pd.ExcelFile(RUTA_DICCIONARIO)

    print("\nHOJAS DEL DICCIONARIO:")

    for hoja in diccionario.sheet_names:

        datos_hoja = pd.read_excel(
            diccionario,
            sheet_name=hoja
        )

        print(f"\nHoja: {hoja}")
        print("Dimensiones:", datos_hoja.shape)
        print("Columnas:", datos_hoja.columns.tolist())
        print(datos_hoja.head(5).to_string(index=False))

    print("\nArchivos generados en:")
    print(RUTA_RESULTADOS)

    print("\nINSPECCION FINALIZADA CORRECTAMENTE")


if __name__ == "__main__":
    main()
