from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))



import pandas as pd
import numpy as np

from preprocesamiento import preparar_tarea

from redes_neuronales import (
    entrenar_modelo,
    evaluar_modelo,
    guardar_modelo,
    cargar_modelo,
    predecir
)


BASE = Path(__file__).resolve().parents[1]

RESULTADOS = BASE / "resultados/piloto"
MODELOS = BASE / "modelos"

RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)

MODELOS.mkdir(
    parents=True,
    exist_ok=True
)


CONFIGURACION = {
    "capas": [64, 32],
    "activacion": "relu",
    "dropout": 0.1,
    "optimizador": "adam",
    "lr": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 1024,
}


def main():

    resultados = []

    for tarea in ["pd", "lgd"]:

        print("\n" + "=" * 60)
        print("PRUEBA PILOTO:", tarea.upper())
        print("=" * 60, flush=True)

        conjuntos, _ = preparar_tarea(
            tarea,
            guardar=False
        )

        modelo, historial, informacion = (
            entrenar_modelo(
                tarea=tarea,
                conjuntos=conjuntos,
                configuracion=CONFIGURACION,
                semilla=42,
                max_epocas=10,
                paciencia=3,
                verbose=True
            )
        )

        pd.DataFrame(historial).to_csv(
            RESULTADOS / f"historial_{tarea}.csv",
            index=False
        )

        print("\nINFORMACION DEL ENTRENAMIENTO:")

        for nombre, valor in informacion.items():

            print(nombre, ":", valor)

        # No evaluar prueba durante la seleccion
        for particion in [
            "entrenamiento",
            "validacion"
        ]:

            X, y = conjuntos[particion]

            metricas = evaluar_modelo(
                modelo,
                X,
                y
            )

            resultados.append({
                "tarea": tarea,
                "particion": particion,
                **informacion,
                **metricas
            })

            print("\nMETRICAS:", particion)

            for nombre, valor in metricas.items():

                print(
                    f"{nombre}: {valor:.6f}"
                )

        ruta = MODELOS / f"mlp_piloto_{tarea}.pt"

        guardar_modelo(
            modelo,
            CONFIGURACION,
            informacion,
            ruta
        )

        modelo_recuperado, _ = cargar_modelo(
            ruta
        )

        X_val, _ = conjuntos["validacion"]

        originales = predecir(
            modelo,
            X_val[:100]
        )

        recuperadas = predecir(
            modelo_recuperado,
            X_val[:100]
        )

        assert np.allclose(
            originales,
            recuperadas
        )

        print(
            "\nGuardado y recuperacion:",
            "CORRECTOS"
        )

    pd.DataFrame(resultados).to_csv(
        RESULTADOS / "metricas_piloto.csv",
        index=False
    )

    print("\nPRUEBAS PILOTO FINALIZADAS")


if __name__ == "__main__":
    main()
