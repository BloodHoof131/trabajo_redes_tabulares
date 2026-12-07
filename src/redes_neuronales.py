
import copy
import random
from time import perf_counter

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from metricas import evaluar_pd, evaluar_lgd


DISPOSITIVO = torch.device("cpu")

# Limitar los hilos para evitar sobrecargar el equipo
torch.set_num_threads(2)


def fijar_semilla(semilla):

    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)

    torch.use_deterministic_algorithms(True)


def obtener_activacion(nombre):

    activaciones = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "leaky_relu": nn.LeakyReLU,
    }

    if nombre not in activaciones:

        raise ValueError(
            f"Activacion desconocida: {nombre}"
        )

    return activaciones[nombre]()


class MLP(nn.Module):

    def __init__(
        self,
        entradas,
        capas,
        activacion="relu",
        dropout=0.0,
        tarea="pd"
    ):

        super().__init__()

        if tarea not in ["pd", "lgd"]:

            raise ValueError(
                "Tarea no reconocida"
            )

        self.tarea = tarea

        modulos = []

        anterior = entradas

        for neuronas in capas:

            modulos.append(
                nn.Linear(anterior, neuronas)
            )

            modulos.append(
                obtener_activacion(activacion)
            )

            if dropout > 0:

                modulos.append(
                    nn.Dropout(dropout)
                )

            anterior = neuronas

        modulos.append(
            nn.Linear(anterior, 1)
        )

        if tarea == "lgd":

            modulos.append(
                nn.Sigmoid()
            )

        self.red = nn.Sequential(*modulos)

    def forward(self, X):

        return self.red(X).reshape(-1)


def contar_parametros(modelo):

    return sum(
        parametro.numel()
        for parametro in modelo.parameters()
        if parametro.requires_grad
    )


def obtener_perdida(tarea):

    if tarea == "pd":

        return nn.BCEWithLogitsLoss()

    if tarea == "lgd":

        return nn.MSELoss()

    raise ValueError("Tarea no reconocida")


def obtener_optimizador(modelo, configuracion):

    nombre = configuracion["optimizador"]

    argumentos = {
        "lr": configuracion["lr"],
        "weight_decay": configuracion["weight_decay"]
    }

    if nombre == "adam":

        return torch.optim.Adam(
            modelo.parameters(),
            **argumentos
        )

    if nombre == "sgd":

        return torch.optim.SGD(
            modelo.parameters(),
            momentum=0.9,
            **argumentos
        )

    raise ValueError(
        f"Optimizador desconocido: {nombre}"
    )


def crear_loader(X, y, batch_size, semilla):

    X_tensor = torch.from_numpy(
        np.ascontiguousarray(
            X,
            dtype=np.float32
        )
    )

    y_tensor = torch.from_numpy(
        np.ascontiguousarray(
            y,
            dtype=np.float32
        )
    )

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    generador = torch.Generator()

    generador.manual_seed(semilla)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generador
    )


def predecir(modelo, X, batch_size=4096):

    modelo.eval()

    resultados = []

    with torch.no_grad():

        for inicio in range(
            0,
            len(X),
            batch_size
        ):

            bloque = X[
                inicio:inicio + batch_size
            ]

            tensor = torch.from_numpy(
                np.ascontiguousarray(
                    bloque,
                    dtype=np.float32
                )
            ).to(DISPOSITIVO)

            salida = modelo(tensor)

            if modelo.tarea == "pd":

                salida = torch.sigmoid(salida)

            resultados.append(
                salida.cpu().numpy()
            )

    return np.concatenate(resultados)


def evaluar_modelo(modelo, X, y):

    predicciones = predecir(
        modelo,
        X
    )

    if modelo.tarea == "pd":

        return evaluar_pd(
            y,
            predicciones
        )

    return evaluar_lgd(
        y,
        predicciones
    )


def entrenar_modelo(
    tarea,
    conjuntos,
    configuracion,
    semilla=42,
    max_epocas=40,
    paciencia=5,
    verbose=False
):

    fijar_semilla(semilla)

    X_train, y_train = conjuntos[
        "entrenamiento"
    ]

    X_val, y_val = conjuntos[
        "validacion"
    ]

    modelo = MLP(
        entradas=X_train.shape[1],
        capas=configuracion["capas"],
        activacion=configuracion["activacion"],
        dropout=configuracion["dropout"],
        tarea=tarea
    ).to(DISPOSITIVO)

    criterio = obtener_perdida(tarea)

    optimizador = obtener_optimizador(
        modelo,
        configuracion
    )

    loader = crear_loader(
        X_train,
        y_train,
        configuracion["batch_size"],
        semilla
    )

    X_val_tensor = torch.from_numpy(
        np.ascontiguousarray(
            X_val,
            dtype=np.float32
        )
    ).to(DISPOSITIVO)

    y_val_tensor = torch.from_numpy(
        np.ascontiguousarray(
            y_val,
            dtype=np.float32
        )
    ).to(DISPOSITIVO)

    mejor_perdida = float("inf")
    mejores_pesos = None
    mejor_epoca = 0

    sin_mejora = 0

    historial = []

    inicio = perf_counter()

    for epoca in range(1, max_epocas + 1):

        modelo.train()

        perdida_acumulada = 0.0
        registros = 0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DISPOSITIVO)
            y_batch = y_batch.to(DISPOSITIVO)

            optimizador.zero_grad(
                set_to_none=True
            )

            salida = modelo(X_batch)

            perdida = criterio(
                salida,
                y_batch
            )

            if not torch.isfinite(perdida):

                raise RuntimeError(
                    "Perdida no finita durante entrenamiento"
                )

            perdida.backward()

            optimizador.step()

            cantidad = len(y_batch)

            perdida_acumulada += (
                perdida.item() * cantidad
            )

            registros += cantidad

        perdida_train = (
            perdida_acumulada / registros
        )

        # Validacion sin actualizar parametros
        modelo.eval()

        with torch.no_grad():

            salida_val = modelo(
                X_val_tensor
            )

            perdida_val = criterio(
                salida_val,
                y_val_tensor
            ).item()

        if not np.isfinite(perdida_val):

            raise RuntimeError(
                "Perdida de validacion no finita"
            )

        historial.append({
            "epoca": epoca,
            "perdida_train": perdida_train,
            "perdida_val": perdida_val
        })

        if verbose:

            print(
                f"Epoca {epoca:02d} | "
                f"Train: {perdida_train:.6f} | "
                f"Val: {perdida_val:.6f}",
                flush=True
            )

        # Early stopping
        if perdida_val < mejor_perdida - 1e-6:

            mejor_perdida = perdida_val

            mejores_pesos = copy.deepcopy(
                modelo.state_dict()
            )

            mejor_epoca = epoca

            sin_mejora = 0

        else:

            sin_mejora += 1

        if sin_mejora >= paciencia:

            if verbose:

                print(
                    "Parada temprana en epoca:",
                    epoca
                )

            break

    tiempo = perf_counter() - inicio

    # Recuperar el mejor modelo de validacion
    modelo.load_state_dict(
        mejores_pesos
    )

    modelo.eval()

    informacion = {
        "semilla": semilla,
        "parametros": contar_parametros(modelo),
        "epocas_ejecutadas": len(historial),
        "mejor_epoca": mejor_epoca,
        "mejor_perdida_val": mejor_perdida,
        "tiempo_entrenamiento": tiempo,
    }

    return modelo, historial, informacion


def guardar_modelo(
    modelo,
    configuracion,
    informacion,
    ruta
):

    torch.save(
        {
            "tarea": modelo.tarea,
            "entradas": modelo.red[0].in_features,
            "configuracion": configuracion,
            "informacion": informacion,
            "state_dict": modelo.state_dict()
        },
        ruta
    )


def cargar_modelo(ruta):

    contenido = torch.load(
        ruta,
        map_location=DISPOSITIVO,
        weights_only=True
    )

    configuracion = contenido[
        "configuracion"
    ]

    modelo = MLP(
        entradas=contenido["entradas"],
        capas=configuracion["capas"],
        activacion=configuracion["activacion"],
        dropout=configuracion["dropout"],
        tarea=contenido["tarea"]
    ).to(DISPOSITIVO)

    modelo.load_state_dict(
        contenido["state_dict"]
    )

    modelo.eval()

    return modelo, contenido


def main():

    print("VERSION PYTORCH:", torch.__version__)
    print("DISPOSITIVO:", DISPOSITIVO)
    print("HILOS:", torch.get_num_threads())

    fijar_semilla(42)

    X = torch.randn(10, 44)

    modelo_pd = MLP(
        entradas=44,
        capas=[64, 32],
        activacion="relu",
        dropout=0.1,
        tarea="pd"
    )

    modelo_lgd = MLP(
        entradas=44,
        capas=[64, 32],
        activacion="relu",
        dropout=0.1,
        tarea="lgd"
    )

    modelo_pd.eval()
    modelo_lgd.eval()

    with torch.no_grad():

        salida_pd = torch.sigmoid(
            modelo_pd(X)
        )

        salida_lgd = modelo_lgd(X)

    assert salida_pd.shape == (10,)
    assert salida_lgd.shape == (10,)

    assert torch.all(salida_pd >= 0)
    assert torch.all(salida_pd <= 1)

    assert torch.all(salida_lgd >= 0)
    assert torch.all(salida_lgd <= 1)

    assert contar_parametros(modelo_pd) == 4993
    assert contar_parametros(modelo_lgd) == 4993

    print("\nARQUITECTURA PD:")
    print(modelo_pd)

    print("\nARQUITECTURA LGD:")
    print(modelo_lgd)

    print(
        "\nParametros PD:",
        contar_parametros(modelo_pd)
    )

    print(
        "Parametros LGD:",
        contar_parametros(modelo_lgd)
    )

    print("\nPRUEBAS DE ARQUITECTURA CORRECTAS")


if __name__ == "__main__":
    main()
