
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    brier_score_loss,
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluar_pd(y_real, probabilidades, umbral=0.5):

    y_real = np.asarray(y_real).reshape(-1)

    probabilidades = np.asarray(
        probabilidades,
        dtype=np.float64
    ).reshape(-1)

    probabilidades = np.clip(
        probabilidades,
        0,
        1
    )

    predicciones = (
        probabilidades >= umbral
    ).astype(int)

    auc = roc_auc_score(
        y_real,
        probabilidades
    )

    fpr, tpr, _ = roc_curve(
        y_real,
        probabilidades
    )

    ks = np.max(tpr - fpr)

    return {
        "AUC": float(auc),
        "Gini": float(2 * auc - 1),
        "KS": float(ks),
        "Brier": float(
            brier_score_loss(
                y_real,
                probabilidades
            )
        ),
        "LogLoss": float(
            log_loss(
                y_real,
                probabilidades
            )
        ),
        "Accuracy": float(
            accuracy_score(
                y_real,
                predicciones
            )
        ),
        "Precision": float(
            precision_score(
                y_real,
                predicciones,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_real,
                predicciones,
                zero_division=0
            )
        ),
        "F1": float(
            f1_score(
                y_real,
                predicciones,
                zero_division=0
            )
        ),
    }


def evaluar_lgd(y_real, predicciones):

    y_real = np.asarray(
        y_real,
        dtype=np.float64
    ).reshape(-1)

    predicciones = np.asarray(
        predicciones,
        dtype=np.float64
    ).reshape(-1)

    mse = mean_squared_error(
        y_real,
        predicciones
    )

    return {
        "MAE": float(
            mean_absolute_error(
                y_real,
                predicciones
            )
        ),
        "RMSE": float(np.sqrt(mse)),
        "MSE": float(mse),
        "R2": float(
            r2_score(
                y_real,
                predicciones
            )
        ),
    }


def main():

    y_pd = [0, 0, 1, 1]

    probabilidades = [
        0.1,
        0.2,
        0.8,
        0.9
    ]

    resultados_pd = evaluar_pd(
        y_pd,
        probabilidades
    )

    assert np.isclose(
        resultados_pd["AUC"],
        1.0
    )

    assert np.isclose(
        resultados_pd["Gini"],
        1.0
    )

    assert np.isclose(
        resultados_pd["KS"],
        1.0
    )

    assert np.isclose(
        resultados_pd["Brier"],
        0.025
    )

    print("PRUEBA METRICAS PD: CORRECTA")

    for nombre, valor in resultados_pd.items():
        print(f"{nombre}: {valor:.6f}")

    y_lgd = [0.2, 0.5, 0.8]

    predicciones = [
        0.2,
        0.5,
        0.8
    ]

    resultados_lgd = evaluar_lgd(
        y_lgd,
        predicciones
    )

    assert np.isclose(
        resultados_lgd["MAE"],
        0.0
    )

    assert np.isclose(
        resultados_lgd["RMSE"],
        0.0
    )

    assert np.isclose(
        resultados_lgd["R2"],
        1.0
    )

    print("\nPRUEBA METRICAS LGD: CORRECTA")

    for nombre, valor in resultados_lgd.items():
        print(f"{nombre}: {valor:.6f}")

    print("\nTODAS LAS PRUEBAS CORRECTAS")


if __name__ == "__main__":
    main()
