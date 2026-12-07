
import numpy as np


from configuracion import cargar_configuracion

AJUSTES = cargar_configuracion()["scorecard"]
PUNTAJE_BASE = AJUSTES["puntaje_base"]
ODDS_REFERENCIA = AJUSTES["odds_referencia"]
PDO = AJUSTES["pdo"]
PUNTAJE_MINIMO = AJUSTES["minimo"]
PUNTAJE_MAXIMO = AJUSTES["maximo"]
if not all(np.isfinite(x) for x in AJUSTES.values()) or PDO <= 0 or ODDS_REFERENCIA <= 0 or PUNTAJE_MINIMO >= PUNTAJE_MAXIMO:
    raise ValueError("Configuracion de scorecard invalida")

EPSILON = 1e-7

FACTOR = PDO / np.log(2)

OFFSET = (
    PUNTAJE_BASE
    - FACTOR * np.log(ODDS_REFERENCIA)
)


def pd_a_score(probabilidad, limitar=True):

    probabilidad = np.asarray(
        probabilidad,
        dtype=np.float64
    )

    if not np.isfinite(probabilidad).all():

        raise ValueError("PD no finita")

    if np.any(
        (probabilidad < 0)
        | (probabilidad > 1)
    ):

        raise ValueError("PD fuera de [0, 1]")

    probabilidad = np.clip(
        probabilidad,
        EPSILON,
        1 - EPSILON
    )

    odds = (
        (1 - probabilidad)
        / probabilidad
    )

    score = (
        OFFSET
        + FACTOR * np.log(odds)
    )

    if limitar:

        score = np.clip(
            score,
            PUNTAJE_MINIMO,
            PUNTAJE_MAXIMO
        )

    return score


def score_a_pd(score):

    score = np.asarray(
        score,
        dtype=np.float64
    )

    log_odds = (
        score - OFFSET
    ) / FACTOR

    log_odds = np.clip(
        log_odds,
        -700,
        700
    )

    return 1 / (
        1 + np.exp(log_odds)
    )


def logit_a_score(logit, limitar=True):

    logit = np.asarray(
        logit,
        dtype=np.float64
    )

    score = OFFSET - FACTOR * logit

    if limitar:

        score = np.clip(
            score,
            PUNTAJE_MINIMO,
            PUNTAJE_MAXIMO
        )

    return score


def calcular_percentil(score, poblacion):

    poblacion = np.asarray(
        poblacion,
        dtype=np.float64
    ).reshape(-1)

    if len(poblacion) == 0:

        raise ValueError(
            "Poblacion de referencia vacia"
        )

    menores = np.sum(
        poblacion < score
    )

    iguales = np.sum(
        poblacion == score
    )

    return float(
        100 * (
            menores + 0.5 * iguales
        ) / len(poblacion)
    )


def perdida_esperada(pd, lgd, ead):

    pd = np.asarray(
        pd,
        dtype=np.float64
    )

    lgd = np.asarray(
        lgd,
        dtype=np.float64
    )

    ead = np.asarray(
        ead,
        dtype=np.float64
    )

    if not all(
        np.isfinite(x).all()
        for x in [pd, lgd, ead]
    ):

        raise ValueError("Valores no finitos")

    if np.any((pd < 0) | (pd > 1)):

        raise ValueError("PD fuera de rango")

    if np.any((lgd < 0) | (lgd > 1)):

        raise ValueError("LGD fuera de rango")

    if np.any(ead < 0):

        raise ValueError("EAD negativa")

    return pd * lgd * ead


def main():

    print("=" * 60)
    print("PRUEBAS DEL SCORECARD")
    print("=" * 60)

    print("Factor:", FACTOR)
    print("Offset:", OFFSET)

    pd_referencia = 1 / (1 + ODDS_REFERENCIA)

    assert np.isclose(
        pd_a_score(
            pd_referencia,
            limitar=False
        ),
        PUNTAJE_BASE
    )

    assert np.isclose(
        pd_a_score(
            1 / (1 + 2 * ODDS_REFERENCIA),
            limitar=False
        ),
        PUNTAJE_BASE + PDO
    )

    probabilidades = np.array([
        0.01,
        0.05,
        0.10,
        0.20,
        0.30,
        0.50,
        0.90
    ])

    puntajes = pd_a_score(
        probabilidades,
        limitar=False
    )

    recuperadas = score_a_pd(
        puntajes
    )

    assert np.allclose(
        probabilidades,
        recuperadas
    )

    logits = np.log(
        probabilidades
        / (1 - probabilidades)
    )

    assert np.allclose(
        puntajes,
        logit_a_score(
            logits,
            limitar=False
        )
    )

    assert np.all(
        np.diff(puntajes) < 0
    )

    print("\nPD          SCORE       SCORE LIMITADO")

    for pd in probabilidades:

        print(
            f"{pd:8.2%}    "
            f"{pd_a_score(pd, False):10.4f}    "
            f"{pd_a_score(pd):10.4f}"
        )

    poblacion = [
        300,
        400,
        500,
        600,
        700
    ]

    percentil = calcular_percentil(
        600,
        poblacion
    )

    assert np.isclose(
        percentil,
        70
    )

    print("\nPercentil de prueba:", percentil)

    el = perdida_esperada(
        pd=0.20,
        lgd=0.90,
        ead=10000
    )

    assert np.isclose(
        el,
        1800
    )

    print("Perdida esperada:", el)

    print("\nTODAS LAS PRUEBAS CORRECTAS")


if __name__ == "__main__":
    main()
