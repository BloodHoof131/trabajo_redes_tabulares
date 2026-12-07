
from pathlib import Path
from time import perf_counter

import argparse
import json
from configuracion import cargar_configuracion, validar_red

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from preprocesamiento import preparar_tarea

from redes_neuronales import (
    entrenar_modelo,
    evaluar_modelo,
    guardar_modelo
)


BASE = Path(__file__).resolve().parents[1]

RESULTADOS = BASE / "resultados/optimizacion"
MODELOS = BASE / "modelos"

RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)

MODELOS.mkdir(
    parents=True,
    exist_ok=True
)

AJUSTES = cargar_configuracion()["optimizacion"]
SEMILLA = AJUSTES["semilla"]
CONFIGURACION_BASE = AJUSTES["base"]


def generar_configuraciones():
    modificaciones = AJUSTES["modificaciones"]

    configuraciones = []

    for numero, cambios in enumerate(
        modificaciones,
        start=1
    ):

        configuracion = {
            **CONFIGURACION_BASE,
            **cambios
        }

        configuraciones.append({
            "id": f"C{numero:02d}",
            "configuracion": validar_red(configuracion)
        })

    return configuraciones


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


def cargar_json(ruta):

    with open(
        ruta,
        "r",
        encoding="utf-8"
    ) as archivo:

        return json.load(archivo)


def guardar_tabla(tabla, ruta):

    temporal = ruta.with_suffix(".tmp")

    tabla.to_csv(
        temporal,
        index=False
    )

    temporal.replace(ruta)


def generar_graficas(tarea, tabla):

    metrica = (
        "LogLoss"
        if tarea == "pd"
        else "RMSE"
    )

    ordenada = tabla.sort_values(
        metrica,
        ascending=True
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        ordenada["id"],
        ordenada[metrica],
        color="steelblue"
    )

    plt.gca().invert_yaxis()

    plt.xlabel(metrica)
    plt.ylabel("Configuracion")

    plt.title(
        f"Comparacion de configuraciones - {tarea.upper()}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / f"comparacion_{tarea}.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    plt.scatter(
        tabla["tiempo_entrenamiento"],
        tabla[metrica],
        s=65
    )

    for _, fila in tabla.iterrows():

        plt.annotate(
            fila["id"],
            (
                fila["tiempo_entrenamiento"],
                fila[metrica]
            ),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points"
        )

    plt.xlabel("Tiempo de entrenamiento (s)")
    plt.ylabel(metrica)

    plt.title(
        f"Costo computacional y rendimiento - {tarea.upper()}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / f"tiempo_rendimiento_{tarea}.png",
        dpi=150
    )

    plt.close()

    mejor_id = ordenada.iloc[0]["id"]

    historial = pd.read_csv(
        RESULTADOS
        / f"historial_{tarea}_{mejor_id}.csv"
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        historial["epoca"],
        historial["perdida_train"],
        marker="o",
        label="Entrenamiento"
    )

    plt.plot(
        historial["epoca"],
        historial["perdida_val"],
        marker="o",
        label="Validacion"
    )

    plt.xlabel("Epoca")
    plt.ylabel("Funcion de perdida")

    plt.title(
        f"Curva de aprendizaje - {tarea.upper()} {mejor_id}"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTADOS / f"aprendizaje_{tarea}.png",
        dpi=150
    )

    plt.close()


def optimizar(
    tarea,
    max_epocas,
    paciencia,
    reiniciar=False
):

    print("\n" + "=" * 70)
    print("OPTIMIZACION:", tarea.upper())
    print("=" * 70, flush=True)

    configuraciones = generar_configuraciones()

    ruta_resultados = (
        RESULTADOS / f"busqueda_{tarea}.csv"
    )

    ruta_protocolo = (
        RESULTADOS / f"protocolo_{tarea}.json"
    )

    ruta_mejor = (
        RESULTADOS / f"mejor_configuracion_{tarea}.json"
    )

    carpeta_modelos = (
        MODELOS / "optimizacion" / tarea
    )

    carpeta_modelos.mkdir(
        parents=True,
        exist_ok=True
    )

    protocolo = {
        "tarea": tarea,
        "semilla": SEMILLA,
        "max_epocas": max_epocas,
        "paciencia": paciencia,
        "configuraciones": configuraciones
    }

    if reiniciar:

        for ruta in [
            ruta_resultados,
            ruta_protocolo,
            ruta_mejor
        ]:

            if ruta.exists():
                ruta.unlink()

    if ruta_protocolo.exists():

        anterior = cargar_json(
            ruta_protocolo
        )

        if anterior != protocolo:

            raise ValueError(
                "El protocolo cambio. "
                "Usa --reiniciar para comenzar "
                "una nueva busqueda."
            )

    else:

        if ruta_resultados.exists():

            raise RuntimeError(
                "Existen resultados sin protocolo. "
                "Usa --reiniciar."
            )

        guardar_json(
            protocolo,
            ruta_protocolo
        )

    resultados = []

    if ruta_resultados.exists():

        anteriores = pd.read_csv(
            ruta_resultados
        )

        resultados = anteriores.to_dict(
            orient="records"
        )

    completadas = {
        fila["id"]
        for fila in resultados
    }

    print(
        "Configuraciones totales:",
        len(configuraciones)
    )

    print(
        "Configuraciones completadas:",
        len(completadas)
    )

    conjuntos, _ = preparar_tarea(
        tarea,
        guardar=False
    )

    X_val, y_val = conjuntos[
        "validacion"
    ]

    metrica_seleccion = (
        "LogLoss"
        if tarea == "pd"
        else "RMSE"
    )

    for numero, elemento in enumerate(
        configuraciones,
        start=1
    ):

        identificador = elemento["id"]

        configuracion = elemento[
            "configuracion"
        ]

        if identificador in completadas:

            print(
                f"{identificador}: "
                "ya completada",
                flush=True
            )

            continue

        print("\n" + "-" * 60)

        print(
            f"CONFIGURACION {numero}/"
            f"{len(configuraciones)}: "
            f"{identificador}",
            flush=True
        )

        print(
            configuracion,
            flush=True
        )

        modelo, historial, informacion = (
            entrenar_modelo(
                tarea=tarea,
                conjuntos=conjuntos,
                configuracion=configuracion,
                semilla=SEMILLA,
                max_epocas=max_epocas,
                paciencia=paciencia,
                verbose=True
            )
        )

        metricas = evaluar_modelo(
            modelo,
            X_val,
            y_val
        )

        fila = {
            "id": identificador,
            "capas": json.dumps(
                configuracion["capas"]
            ),
            "activacion": configuracion["activacion"],
            "dropout": configuracion["dropout"],
            "optimizador": configuracion["optimizador"],
            "lr": configuracion["lr"],
            "weight_decay": configuracion["weight_decay"],
            "batch_size": configuracion["batch_size"],
            **informacion,
            **metricas
        }

        guardar_modelo(
            modelo,
            configuracion,
            informacion,
            carpeta_modelos
            / f"{identificador}.pt"
        )

        pd.DataFrame(historial).to_csv(
            RESULTADOS
            / f"historial_{tarea}_{identificador}.csv",
            index=False
        )

        resultados.append(fila)

        guardar_tabla(
            pd.DataFrame(resultados),
            ruta_resultados
        )

        print("\nRESULTADO:")

        print(
            f"{metrica_seleccion}: "
            f"{metricas[metrica_seleccion]:.6f}"
        )

        print(
            "Parametros:",
            informacion["parametros"]
        )

        print(
            "Tiempo:",
            round(
                informacion["tiempo_entrenamiento"],
                3
            ),
            "segundos"
        )

        print(
            "Progreso guardado:",
            f"{len(resultados)}/"
            f"{len(configuraciones)}",
            flush=True
        )

    tabla = pd.DataFrame(
        resultados
    ).sort_values(
        metrica_seleccion,
        ascending=True
    )

    guardar_tabla(
        tabla,
        ruta_resultados
    )

    mejor = tabla.iloc[0]

    mejor_id = mejor["id"]

    mejor_configuracion = next(
        elemento["configuracion"]
        for elemento in configuraciones
        if elemento["id"] == mejor_id
    )

    seleccion = {
        "tarea": tarea,
        "id": mejor_id,
        "metrica_seleccion": metrica_seleccion,
        "valor_validacion": float(
            mejor[metrica_seleccion]
        ),
        "parametros": int(
            mejor["parametros"]
        ),
        "configuracion": mejor_configuracion,
        "semilla_busqueda": SEMILLA,
        "max_epocas": max_epocas,
        "paciencia": paciencia,
        "configuraciones_evaluadas": len(tabla),
        "tiempo_total_entrenamiento": float(
            tabla["tiempo_entrenamiento"].sum()
        )
    }

    guardar_json(
        seleccion,
        ruta_mejor
    )

    generar_graficas(
        tarea,
        tabla
    )

    columnas = [
        "id",
        "capas",
        "activacion",
        "dropout",
        "optimizador",
        "lr",
        "weight_decay",
        "parametros",
        "mejor_epoca",
        "tiempo_entrenamiento"
    ]

    if tarea == "pd":

        columnas += [
            "AUC",
            "Gini",
            "KS",
            "Brier",
            "LogLoss"
        ]

    else:

        columnas += [
            "MAE",
            "RMSE",
            "R2"
        ]

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES:", tarea.upper())
    print("=" * 70)

    print(
        tabla[columnas]
        .round(6)
        .to_string(index=False)
    )

    print("\nMEJOR CONFIGURACION:")

    print(
        json.dumps(
            seleccion,
            indent=4,
            ensure_ascii=False
        )
    )

    print(
        "\nOPTIMIZACION FINALIZADA:",
        tarea.upper()
    )


def main():
    global AJUSTES, SEMILLA, CONFIGURACION_BASE, RESULTADOS, MODELOS

    parser = argparse.ArgumentParser(
        description=(
            "Busqueda controlada de "
            "hiperparametros para PD y LGD"
        )
    )

    parser.add_argument(
        "--tarea",
        choices=["pd", "lgd", "ambas"],
        default="ambas"
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=None
    )

    parser.add_argument(
        "--paciencia",
        type=int,
        default=None
    )

    parser.add_argument(
        "--reiniciar",
        action="store_true"
    )

    parser.add_argument("--config", type=Path)
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--ver-config", action="store_true")
    args = parser.parse_args()
    AJUSTES = cargar_configuracion(args.config)["optimizacion"]
    SEMILLA = AJUSTES["semilla"]
    CONFIGURACION_BASE = AJUSTES["base"]
    args.epocas = AJUSTES["epocas"] if args.epocas is None else args.epocas
    args.paciencia = AJUSTES["paciencia"] if args.paciencia is None else args.paciencia
    if args.ver_config:
        print(json.dumps({"semilla": SEMILLA, "epocas": args.epocas, "paciencia": args.paciencia, "configuraciones": generar_configuraciones()}, indent=2))
        return
    if args.config and not args.salida:
        parser.error("--config requiere --salida para proteger resultados originales")
    if args.salida:
        raiz = args.salida.resolve()
        if raiz == BASE or BASE / "resultados" in (raiz, *raiz.parents) or BASE / "modelos" in (raiz, *raiz.parents):
            parser.error("Usa una carpeta independiente, por ejemplo ejecuciones/prueba")
        RESULTADOS = raiz / "resultados/optimizacion"
        MODELOS = raiz / "modelos"
        RESULTADOS.mkdir(parents=True, exist_ok=True)
        MODELOS.mkdir(parents=True, exist_ok=True)
    if args.reiniciar and not args.salida:
        parser.error("--reiniciar requiere --salida para proteger resultados originales")

    if args.epocas < 1 or args.paciencia < 1:

        parser.error(
            "Epocas y paciencia deben ser positivas"
        )

    inicio = perf_counter()

    tareas = (
        ["pd", "lgd"]
        if args.tarea == "ambas"
        else [args.tarea]
    )

    for tarea in tareas:

        optimizar(
            tarea=tarea,
            max_epocas=args.epocas,
            paciencia=args.paciencia,
            reiniciar=args.reiniciar
        )

    print(
        "\nTiempo de esta ejecucion:",
        round(
            perf_counter() - inicio,
            3
        ),
        "segundos"
    )

    print(
        "\nBUSQUEDA DE HIPERPARAMETROS "
        "FINALIZADA CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()
