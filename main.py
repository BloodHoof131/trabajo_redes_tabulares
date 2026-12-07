
from pathlib import Path
from time import perf_counter

import argparse
import subprocess
import sys


BASE = Path(__file__).resolve().parent


COMANDOS = {
    "configuracion": ["verificar_configuracion.py"],
    "datos": [
        "preparar_datos.py"
    ],
    "exploratorio": [
        "analisis_exploratorio.py"
    ],
    "preprocesar": [
        "preprocesamiento.py"
    ],
    "tradicionales": [
        "modelos_tradicionales.py"
    ],
    "piloto": [
        "prueba_redes.py"
    ],
    "optimizar": [
        "optimizar_hiperparametros.py"
    ],
    "experimentos": [
        "experimentos_finales.py"
    ],
    "interpretar": [
        "interpretabilidad.py"
    ],
    "comparar": [
        "comparacion_final.py"
    ]
}


def ejecutar(argumentos):

    comando = [
        sys.executable,
        *argumentos
    ]

    subprocess.run(
        comando,
        cwd=BASE,
        check=True
    )


def verificar_archivos():

    archivos = [
        "datos/procesados/datos_pd.csv.gz",
        "datos/procesados/datos_lgd.csv.gz",
        "modelos/mlp_final_pd.pt",
        "modelos/mlp_final_lgd.pt",
        "modelos/preprocesador_pd.joblib",
        "modelos/preprocesador_lgd.joblib",
        "modelos/scores_referencia.npy",
        "resultados/finales/resumen_pd.csv",
        "resultados/finales/resumen_lgd.csv"
    ]

    faltantes = []

    for archivo in archivos:

        ruta = BASE / archivo

        if ruta.is_file():

            print(f"[OK] {archivo}")

        else:

            print(f"[FALTA] {archivo}")

            faltantes.append(archivo)

    if faltantes:

        raise FileNotFoundError(
            "Faltan archivos necesarios: "
            + ", ".join(faltantes)
        )


def mostrar_resultados():

    import pandas as pd

    print("\nRESULTADOS FINALES PD")

    pd_resultados = pd.read_csv(
        BASE
        / "resultados/finales/resumen_pd.csv"
    )

    pd_prueba = pd_resultados.loc[
        (
            pd_resultados["particion"]
            == "prueba"
        )
        & pd_resultados["metrica"].isin([
            "AUC",
            "Gini",
            "KS",
            "Brier",
            "LogLoss"
        ]),
        [
            "metrica",
            "experimentos",
            "media",
            "desviacion",
            "mejor",
            "peor"
        ]
    ]

    print(
        pd_prueba.round(6).to_string(
            index=False
        )
    )

    print("\nRESULTADOS FINALES LGD")

    lgd_resultados = pd.read_csv(
        BASE
        / "resultados/finales/resumen_lgd.csv"
    )

    lgd_prueba = lgd_resultados.loc[
        lgd_resultados["particion"]
        == "prueba",
        [
            "metrica",
            "experimentos",
            "media",
            "desviacion",
            "mejor",
            "peor"
        ]
    ]

    print(
        lgd_prueba.round(6).to_string(
            index=False
        )
    )


def pruebas():

    print("\nPRUEBAS DE METRICAS", flush=True)

    ejecutar(["metricas.py"])

    print("\nPRUEBAS DEL SCORECARD", flush=True)

    ejecutar(["scorecard.py"])

    print("\nPRUEBAS DEL MOTOR CREDITICIO", flush=True)

    ejecutar(["motor_crediticio.py"])


def demo():

    inicio = perf_counter()

    print("=" * 65)
    print("CREDITRISK AI")
    print("REDES NEURONALES PARA DATOS TABULARES")
    print("Universidad Nacional de Colombia")
    print("Brayan Laverde Florez")
    print("=" * 65, flush=True)

    print("\n1. VERIFICACION DE ARCHIVOS")

    verificar_archivos()

    print("\n2. RESULTADOS EXPERIMENTALES")

    mostrar_resultados()

    print("\n3. PRUEBAS FUNCIONALES", flush=True)

    pruebas()

    tiempo = perf_counter() - inicio

    print("\n" + "=" * 65)

    print(
        "DEMOSTRACION FINALIZADA CORRECTAMENTE"
    )

    print(
        f"Tiempo total: {tiempo:.2f} segundos"
    )

    if tiempo <= 120:

        print(
            "Demostracion inferior a 2 minutos: SI"
        )

    else:

        print(
            "Demostracion inferior a 2 minutos: NO"
        )

    print("=" * 65)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "CreditRisk AI - "
            "Proyecto de riesgo crediticio"
        )
    )

    parser.add_argument(
        "comando",
        choices=[
            "demo",
            "app",
            "pruebas",
            *COMANDOS.keys()
        ]
    )

    args, adicionales = (
        parser.parse_known_args()
    )

    if args.comando == "demo":

        demo()

    elif args.comando == "pruebas":

        pruebas()

    elif args.comando == "app":

        ejecutar([
            "-m",
            "streamlit",
            "run",
            "aplicacion/app.py",
            *adicionales
        ])

    else:

        ejecutar([
            *COMANDOS[args.comando],
            *adicionales
        ])


if __name__ == "__main__":
    main()
