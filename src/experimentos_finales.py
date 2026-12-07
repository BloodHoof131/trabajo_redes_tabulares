
from pathlib import Path
from time import perf_counter

import argparse
import json
from configuracion import cargar_configuracion, validar_red, validar_semillas
import shutil

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from preprocesamiento import preparar_tarea

from redes_neuronales import (
    entrenar_modelo,
    evaluar_modelo,
    guardar_modelo,
    cargar_modelo,
    predecir
)


BASE = Path(__file__).resolve().parents[1]

OPTIMIZACION = BASE / "resultados/optimizacion"
RESULTADOS = BASE / "resultados/finales"
MODELOS = BASE / "modelos"

RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)

AJUSTES = cargar_configuracion()["experimentos"]
SEMILLAS = AJUSTES["semillas"]

METRICAS_PD = [
    "AUC",
    "Gini",
    "KS",
    "Brier",
    "LogLoss",
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]

METRICAS_LGD = [
    "MAE",
    "RMSE",
    "MSE",
    "R2"
]

METRICAS_MINIMIZAR = {
    "Brier",
    "LogLoss",
    "MAE",
    "RMSE",
    "MSE",
    "tiempo_entrenamiento"
}


def cargar_json(ruta):

    with open(
        ruta,
        "r",
        encoding="utf-8"
    ) as archivo:

        return json.load(archivo)


def guardar_json(datos, ruta):

    temporal = ruta.with_suffix(".tmp")

    with open(
        temporal,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            datos,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    temporal.replace(ruta)


def guardar_csv(tabla, ruta):

    temporal = ruta.with_suffix(".tmp")

    tabla.to_csv(
        temporal,
        index=False
    )

    temporal.replace(ruta)


def guardar_figura(ruta):

    plt.tight_layout()

    plt.savefig(
        ruta,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def generar_resumen(tarea, tabla):

    metricas = (
        METRICAS_PD
        if tarea == "pd"
        else METRICAS_LGD
    )

    resultados = []

    for particion in [
        "entrenamiento",
        "validacion",
        "prueba"
    ]:

        grupo = tabla.loc[
            tabla["particion"] == particion
        ]

        for metrica in metricas:

            valores = grupo[metrica]

            minimizar = (
                metrica in METRICAS_MINIMIZAR
            )

            indice_mejor = (
                valores.idxmin()
                if minimizar
                else valores.idxmax()
            )

            indice_peor = (
                valores.idxmax()
                if minimizar
                else valores.idxmin()
            )

            resultados.append({
                "tarea": tarea,
                "particion": particion,
                "metrica": metrica,
                "experimentos": len(valores),
                "media": valores.mean(),
                "desviacion": valores.std(ddof=1),
                "mediana": valores.median(),
                "mejor": tabla.loc[
                    indice_mejor, metrica
                ],
                "peor": tabla.loc[
                    indice_peor, metrica
                ],
                "semilla_mejor": int(
                    tabla.loc[
                        indice_mejor, "semilla"
                    ]
                ),
                "semilla_peor": int(
                    tabla.loc[
                        indice_peor, "semilla"
                    ]
                )
            })

    resumen = pd.DataFrame(resultados)

    guardar_csv(
        resumen,
        RESULTADOS / f"resumen_{tarea}.csv"
    )

    return resumen


def generar_graficas(tarea, tabla):

    prueba = tabla.loc[
        tabla["particion"] == "prueba"
    ].sort_values("semilla")

    metricas = (
        ["AUC", "Gini", "KS", "Brier", "LogLoss"]
        if tarea == "pd"
        else ["MAE", "RMSE", "R2"]
    )

    for metrica in metricas:

        valores = prueba[metrica]

        plt.figure(figsize=(10, 5))

        plt.plot(
            prueba["semilla"],
            valores,
            marker="o",
            markersize=4
        )

        plt.axhline(
            valores.mean(),
            linestyle="--",
            color="black",
            label=f"Media: {valores.mean():.6f}"
        )

        plt.fill_between(
            prueba["semilla"],
            valores.mean() - valores.std(ddof=1),
            valores.mean() + valores.std(ddof=1),
            alpha=0.15,
            label="Media +/- una desviacion"
        )

        plt.xlabel("Semilla")
        plt.ylabel(metrica)

        plt.title(
            f"Variabilidad de {metrica} - "
            f"{tarea.upper()}"
        )

        plt.legend()

        guardar_figura(
            RESULTADOS
            / f"variabilidad_{tarea}_{metrica}.png"
        )

        plt.figure(figsize=(8, 5))

        plt.boxplot(
            valores.to_numpy(),
            showmeans=True
        )

        plt.xticks([1], [metrica])
        plt.ylabel(metrica)

        plt.title(
            f"Distribucion de {metrica} "
            f"en {len(SEMILLAS)} experimentos"
        )

        guardar_figura(
            RESULTADOS
            / f"boxplot_{tarea}_{metrica}.png"
        )


def seleccionar_modelo(
    tarea,
    tabla,
    carpeta_modelos,
    conjuntos,
    seleccion
):

    validacion = tabla.loc[
        tabla["particion"] == "validacion"
    ]

    metrica = seleccion["metrica_seleccion"]

    mejor = validacion.sort_values(
        [metrica, "semilla"],
        ascending=[True, True]
    ).iloc[0]

    semilla = int(mejor["semilla"])

    origen = (
        carpeta_modelos
        / f"semilla_{semilla:02d}.pt"
    )

    destino = MODELOS / f"mlp_final_{tarea}.pt"

    shutil.copy2(
        origen,
        destino
    )

    modelo, contenido = cargar_modelo(
        destino
    )

    resultados = []

    predicciones = []

    for particion, (X, y) in conjuntos.items():

        valores = predecir(
            modelo,
            X
        )

        metricas = evaluar_modelo(
            modelo,
            X,
            y
        )

        resultados.append({
            "tarea": tarea,
            "semilla": semilla,
            "particion": particion,
            **metricas
        })

        predicciones.append(
            pd.DataFrame({
                "particion": particion,
                "real": y,
                "prediccion": valores
            })
        )

    tabla_final = pd.DataFrame(resultados)

    guardar_csv(
        tabla_final,
        RESULTADOS
        / f"metricas_modelo_final_{tarea}.csv"
    )

    pd.concat(
        predicciones,
        ignore_index=True
    ).to_csv(
        RESULTADOS
        / f"predicciones_finales_{tarea}.csv.gz",
        index=False,
        compression="gzip"
    )

    informacion = {
        "tarea": tarea,
        "configuracion_id": seleccion["id"],
        "semilla_seleccionada": semilla,
        "metrica_seleccion": metrica,
        "valor_validacion": float(
            mejor[metrica]
        ),
        "parametros": int(
            mejor["parametros"]
        ),
        "mejor_epoca": int(
            mejor["mejor_epoca"]
        ),
        "configuracion": seleccion["configuracion"],
        "modelo": str(destino.relative_to(BASE) if destino.is_relative_to(BASE) else destino)
    }

    guardar_json(
        informacion,
        RESULTADOS
        / f"modelo_seleccionado_{tarea}.json"
    )

    print("\nMODELO FINAL SELECCIONADO:")

    print(
        json.dumps(
            informacion,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nMETRICAS DEL MODELO FINAL:")

    print(
        tabla_final.round(6)
        .to_string(index=False)
    )


def ejecutar_experimentos(tarea):

    print("\n" + "=" * 70)

    print(
        "EXPERIMENTOS FINALES:",
        tarea.upper()
    )

    print("=" * 70, flush=True)

    seleccion = cargar_json(
        OPTIMIZACION
        / f"mejor_configuracion_{tarea}.json"
    )

    configuracion = seleccion[
        "configuracion"
    ]

    configuracion = validar_red({**configuracion, **AJUSTES[tarea]})
    seleccion["configuracion"] = configuracion
    max_epocas = AJUSTES["epocas"] if AJUSTES["epocas"] is not None else seleccion["max_epocas"]
    paciencia = AJUSTES["paciencia"] if AJUSTES["paciencia"] is not None else seleccion["paciencia"]
    if max_epocas < 1 or paciencia < 1:
        raise ValueError("Epocas y paciencia deben ser positivas")

    carpeta_modelos = (
        MODELOS / "finales" / tarea
    )

    carpeta_modelos.mkdir(
        parents=True,
        exist_ok=True
    )

    carpeta_historiales = (
        RESULTADOS / "historiales" / tarea
    )

    carpeta_historiales.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_resultados = (
        RESULTADOS
        / f"experimentos_{tarea}.csv"
    )

    ruta_protocolo = (
        RESULTADOS
        / f"protocolo_final_{tarea}.json"
    )

    protocolo = {
        "tarea": tarea,
        "configuracion_id": seleccion["id"],
        "configuracion": configuracion,
        "semillas": SEMILLAS,
        "max_epocas": max_epocas,
        "paciencia": paciencia,
        "metrica_seleccion": seleccion[
            "metrica_seleccion"
        ]
    }

    if ruta_protocolo.exists():

        anterior = cargar_json(
            ruta_protocolo
        )

        if anterior != protocolo:

            raise RuntimeError(
                "El protocolo de experimentos cambio. "
                "No se pueden mezclar resultados."
            )

    else:

        if ruta_resultados.exists():

            raise RuntimeError(
                "Existen resultados sin protocolo."
            )

        guardar_json(
            protocolo,
            ruta_protocolo
        )

    resultados = []

    if ruta_resultados.exists():

        resultados = pd.read_csv(
            ruta_resultados
        ).to_dict(orient="records")

    completadas = set()

    particiones_esperadas = {
        "entrenamiento",
        "validacion",
        "prueba"
    }

    for semilla in SEMILLAS:

        filas = [
            fila
            for fila in resultados
            if fila["semilla"] == semilla
        ]

        particiones = {
            fila["particion"]
            for fila in filas
        }

        ruta_modelo = (
            carpeta_modelos
            / f"semilla_{semilla:02d}.pt"
        )

        ruta_historial = (
            carpeta_historiales
            / f"semilla_{semilla:02d}.csv"
        )

        if (
            len(filas) == 3
            and particiones == particiones_esperadas
            and ruta_modelo.exists()
            and ruta_historial.exists()
        ):

            completadas.add(semilla)

    # Eliminar registros incompletos antes de reanudar
    resultados = [
        fila
        for fila in resultados
        if fila["semilla"] in completadas
    ]

    print(
        "Configuracion:",
        seleccion["id"]
    )

    print(
        "Experimentos completados:",
        len(completadas),
        "/",
        len(SEMILLAS)
    )

    conjuntos, _ = preparar_tarea(
        tarea,
        guardar=False
    )

    for numero, semilla in enumerate(
        SEMILLAS,
        start=1
    ):

        if semilla in completadas:

            print(
                f"Semilla {semilla:02d}: "
                "ya completada",
                flush=True
            )

            continue

        print("\n" + "-" * 60)

        print(
            f"EXPERIMENTO {numero}/"
            f"{len(SEMILLAS)} | "
            f"SEMILLA {semilla}",
            flush=True
        )

        modelo, historial, informacion = (
            entrenar_modelo(
                tarea=tarea,
                conjuntos=conjuntos,
                configuracion=configuracion,
                semilla=semilla,
                max_epocas=max_epocas,
                paciencia=paciencia,
                verbose=True
            )
        )

        filas_nuevas = []

        for particion, (X, y) in conjuntos.items():

            metricas = evaluar_modelo(
                modelo,
                X,
                y
            )

            filas_nuevas.append({
                "tarea": tarea,
                "configuracion_id": seleccion["id"],
                "particion": particion,
                **informacion,
                **metricas
            })

            # No mostrar resultados de prueba
            # durante los entrenamientos.
            if particion == "validacion":

                metrica = seleccion[
                    "metrica_seleccion"
                ]

                print(
                    f"Validacion {metrica}: "
                    f"{metricas[metrica]:.6f}"
                )

        guardar_modelo(
            modelo,
            configuracion,
            informacion,
            carpeta_modelos
            / f"semilla_{semilla:02d}.pt"
        )

        guardar_csv(
            pd.DataFrame(historial),
            carpeta_historiales
            / f"semilla_{semilla:02d}.csv"
        )

        resultados.extend(
            filas_nuevas
        )

        guardar_csv(
            pd.DataFrame(resultados),
            ruta_resultados
        )

        completadas.add(semilla)

        print(
            "Tiempo de entrenamiento:",
            round(
                informacion["tiempo_entrenamiento"],
                3
            ),
            "segundos"
        )

        print(
            "Progreso guardado:",
            f"{len(completadas)}/"
            f"{len(SEMILLAS)}",
            flush=True
        )

    tabla = pd.DataFrame(resultados)

    tabla = tabla.sort_values(
        ["semilla", "particion"]
    ).reset_index(drop=True)

    assert len(tabla) == 3 * len(SEMILLAS)

    assert tabla["semilla"].nunique() == len(SEMILLAS)

    assert not tabla.duplicated(
        subset=["semilla", "particion"]
    ).any()

    guardar_csv(
        tabla,
        ruta_resultados
    )

    resumen = generar_resumen(
        tarea,
        tabla
    )

    generar_graficas(
        tarea,
        tabla
    )

    seleccionar_modelo(
        tarea,
        tabla,
        carpeta_modelos,
        conjuntos,
        seleccion
    )

    # Cada entrenamiento aparece tres veces
    # en el CSV, una por particion.
    tiempos = tabla.drop_duplicates(
        subset=["semilla"]
    )["tiempo_entrenamiento"]

    resumen_tiempos = {
        "tarea": tarea,
        "entrenamientos": len(tiempos),
        "tiempo_total_segundos": float(
            tiempos.sum()
        ),
        "tiempo_medio_segundos": float(
            tiempos.mean()
        ),
        "desviacion_segundos": float(
            tiempos.std(ddof=1)
        ),
        "tiempo_minimo_segundos": float(
            tiempos.min()
        ),
        "tiempo_maximo_segundos": float(
            tiempos.max()
        )
    }

    guardar_json(
        resumen_tiempos,
        RESULTADOS
        / f"tiempos_{tarea}.json"
    )

    print("\n" + "=" * 70)

    print(
        "RESUMEN ESTADISTICO:",
        tarea.upper()
    )

    print("=" * 70)

    print(
        resumen.loc[
            resumen["particion"] == "prueba"
        ].round(6).to_string(index=False)
    )

    print("\nRESUMEN DE TIEMPOS:")

    print(
        json.dumps(
            resumen_tiempos,
            indent=4
        )
    )

    print(
        f"\n{len(SEMILLAS)} EXPERIMENTOS COMPLETADOS:",
        tarea.upper()
    )


def main():
    global AJUSTES, SEMILLAS, RESULTADOS, MODELOS, OPTIMIZACION

    parser = argparse.ArgumentParser(
        description=(
            "Experimentos independientes "
            "de redes neuronales PD y LGD"
        )
    )

    parser.add_argument(
        "--tarea",
        choices=["pd", "lgd", "ambas"],
        default="ambas"
    )

    parser.add_argument("--config", type=Path)
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--usar-optimizacion-personalizada", action="store_true")
    parser.add_argument("--ver-config", action="store_true")
    args = parser.parse_args()
    AJUSTES = cargar_configuracion(args.config)["experimentos"]
    SEMILLAS = validar_semillas(AJUSTES["semillas"])
    if args.ver_config:
        print(json.dumps(AJUSTES, indent=2))
        return
    if args.config and not args.salida:
        parser.error("--config requiere --salida")
    if args.salida:
        raiz = args.salida.resolve()
        if raiz == BASE or BASE / "resultados" in (raiz, *raiz.parents) or BASE / "modelos" in (raiz, *raiz.parents):
            parser.error("Usa una carpeta independiente")
        RESULTADOS = raiz / "resultados/finales"
        MODELOS = raiz / "modelos"
        RESULTADOS.mkdir(parents=True, exist_ok=True)
        if args.usar_optimizacion_personalizada:
            OPTIMIZACION = raiz / "resultados/optimizacion"
    elif args.usar_optimizacion_personalizada:
        parser.error("Se requiere --salida")

    tareas = (
        ["pd", "lgd"]
        if args.tarea == "ambas"
        else [args.tarea]
    )

    inicio = perf_counter()

    for tarea in tareas:

        ejecutar_experimentos(tarea)

    print(
        "\nTiempo de esta ejecucion:",
        round(
            perf_counter() - inicio,
            3
        ),
        "segundos"
    )

    print(
        "\nEXPERIMENTOS FINALES "
        "COMPLETADOS CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()
