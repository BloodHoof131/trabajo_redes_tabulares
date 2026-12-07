
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from preprocesamiento import (
    limpiar_entradas,
    PREDICTORES
)

from redes_neuronales import (
    cargar_modelo,
    predecir
)

from scorecard import (
    pd_a_score,
    calcular_percentil,
    perdida_esperada
)


BASE = Path(__file__).resolve().parents[1]
MODELOS = BASE / "modelos"


PERFIL_EJEMPLO = {
    "loan_amnt": 10000.0,
    "annual_inc": 50000.0,
    "dti": 18.0,
    "delinq_2yrs": 0,
    "inq_last_6mths": 1,
    "open_acc": 8,
    "pub_rec": 0,
    "revol_bal": 5000.0,
    "revol_util": 40.0,
    "total_acc": 15,
    "antiguedad_crediticia": 120,
    "term": "36 months",
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "purpose": "debt_consolidation"
}


@lru_cache(maxsize=1)
def cargar_recursos():

    modelo_pd, _ = cargar_modelo(
        MODELOS / "mlp_final_pd.pt"
    )

    modelo_lgd, _ = cargar_modelo(
        MODELOS / "mlp_final_lgd.pt"
    )

    preprocesador_pd = joblib.load(
        MODELOS / "preprocesador_pd.joblib"
    )

    preprocesador_lgd = joblib.load(
        MODELOS / "preprocesador_lgd.joblib"
    )

    referencia = np.load(
        MODELOS / "scores_referencia.npy"
    )

    return {
        "modelo_pd": modelo_pd,
        "modelo_lgd": modelo_lgd,
        "preprocesador_pd": preprocesador_pd,
        "preprocesador_lgd": preprocesador_lgd,
        "referencia": referencia
    }


def validar_perfil(perfil):

    faltantes = [
        variable
        for variable in PREDICTORES
        if variable not in perfil
    ]

    if faltantes:

        raise ValueError(
            f"Variables faltantes: {faltantes}"
        )

    numericas = [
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
        "antiguedad_crediticia"
    ]

    for variable in numericas:

        valor = float(perfil[variable])

        if not np.isfinite(valor) or valor < 0:

            raise ValueError(
                f"Valor invalido: {variable}"
            )

    if perfil["loan_amnt"] <= 0:

        raise ValueError(
            "El monto debe ser positivo"
        )

    if perfil["annual_inc"] <= 0:

        raise ValueError(
            "El ingreso debe ser positivo"
        )

    if perfil["open_acc"] > perfil["total_acc"]:

        raise ValueError(
            "Las cuentas abiertas no pueden "
            "superar el total de cuentas"
        )

    if perfil["term"] not in [
        "36 months",
        "60 months"
    ]:

        raise ValueError(
            "Plazo no valido"
        )


def evaluar_solicitud(perfil):

    validar_perfil(perfil)

    recursos = cargar_recursos()

    datos = pd.DataFrame(
        [perfil]
    )

    datos = limpiar_entradas(
        datos
    )

    X_pd = recursos[
        "preprocesador_pd"
    ].transform(datos).astype(
        np.float32
    )

    X_lgd = recursos[
        "preprocesador_lgd"
    ].transform(datos).astype(
        np.float32
    )

    pd_estimada = float(
        predecir(
            recursos["modelo_pd"],
            X_pd
        )[0]
    )

    lgd_estimada = float(
        predecir(
            recursos["modelo_lgd"],
            X_lgd
        )[0]
    )

    score_original = float(
        pd_a_score(
            pd_estimada,
            limitar=False
        )
    )

    score = float(
        pd_a_score(
            pd_estimada,
            limitar=True
        )
    )

    percentil = calcular_percentil(
        score_original,
        recursos["referencia"]
    )

    ead = float(
        perfil["loan_amnt"]
    )

    el = float(
        perdida_esperada(
            pd_estimada,
            lgd_estimada,
            ead
        )
    )

    return {
        "pd": pd_estimada,
        "lgd": lgd_estimada,
        "score": score,
        "score_original": score_original,
        "percentil": percentil,
        "ead": ead,
        "el": el
    }


def generar_contrafactuales(perfil):

    original = evaluar_solicitud(
        perfil
    )

    escenarios = []

    if perfil["loan_amnt"] > 500:

        nuevo_monto = max(
            500,
            perfil["loan_amnt"] * 0.8
        )

        escenarios.append((
            "Reducir monto solicitado",
            {
                "loan_amnt": nuevo_monto
            }
        ))

    if perfil["term"] == "60 months":

        escenarios.append((
            "Cambiar plazo a 36 meses",
            {
                "term": "36 months"
            }
        ))

    if perfil["revol_util"] > 0:

        escenarios.append((
            "Reducir saldo y utilizacion rotativa 25%",
            {
                "revol_util":
                    perfil["revol_util"] * 0.75,
                "revol_bal":
                    perfil["revol_bal"] * 0.75
            }
        ))

    if perfil["dti"] > 0:

        escenarios.append((
            "Reducir relacion deuda-ingreso 20%",
            {
                "dti": perfil["dti"] * 0.8
            }
        ))

    resultados = []

    for nombre, cambios in escenarios:

        modificado = {
            **perfil,
            **cambios
        }

        nuevo = evaluar_solicitud(
            modificado
        )

        resultados.append({
            "escenario": nombre,
            "cambios": cambios,
            **nuevo,
            "delta_pd":
                nuevo["pd"] - original["pd"],
            "delta_score":
                nuevo["score_original"]
                - original["score_original"],
            "delta_el":
                nuevo["el"] - original["el"]
        })

    return sorted(
        resultados,
        key=lambda fila: fila["delta_pd"]
    )


def main():

    print("=" * 60)
    print("PRUEBA DEL MOTOR CREDITICIO")
    print("=" * 60)

    recursos = cargar_recursos()

    print(
        "Poblacion de referencia:",
        len(recursos["referencia"])
    )

    resultado = evaluar_solicitud(
        PERFIL_EJEMPLO
    )

    print("\nPERFIL DE EJEMPLO:")

    for variable, valor in PERFIL_EJEMPLO.items():

        print(variable, ":", valor)

    print("\nRESULTADOS:")

    print(f"PD: {resultado['pd']:.4%}")
    print(f"LGD: {resultado['lgd']:.4%}")
    print(f"Score: {resultado['score']:.2f}")
    print(f"Percentil: {resultado['percentil']:.2f}")
    print(f"EAD: USD {resultado['ead']:,.2f}")
    print(f"EL: USD {resultado['el']:,.2f}")

    assert 0 <= resultado["pd"] <= 1
    assert 0 <= resultado["lgd"] <= 1
    assert 300 <= resultado["score"] <= 850
    assert 0 <= resultado["percentil"] <= 100
    assert 0 <= resultado["el"] <= resultado["ead"]

    print("\nESCENARIOS CONTRAFACTUALES:")

    for escenario in generar_contrafactuales(
        PERFIL_EJEMPLO
    ):

        print("\n", escenario["escenario"])
        print("Cambios:", escenario["cambios"])
        print(f"PD: {escenario['pd']:.4%}")
        print(f"LGD: {escenario['lgd']:.4%}")
        print(f"Score: {escenario['score']:.2f}")
        print(f"Delta score sin recorte: {escenario['delta_score']:+.2f}")
        print(f"Delta PD: {escenario['delta_pd'] * 100:+.4f} pp")
        print(f"Delta EL: USD {escenario['delta_el']:+,.2f}")

    print("\nMOTOR CREDITICIO VERIFICADO")


if __name__ == "__main__":
    main()
