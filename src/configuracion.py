from pathlib import Path
import json
import math

BASE = Path(__file__).resolve().parents[1]

def cargar_configuracion(ruta=None):
    with open(ruta or BASE / "configuracion.json", encoding="utf-8") as f:
        return json.load(f)

def validar_red(c):
    assert set(c) == {"capas", "activacion", "dropout", "optimizador", "lr", "weight_decay", "batch_size"}, "Claves de red invalidas"
    assert isinstance(c["capas"], list) and c["capas"] and all(type(x) is int and x > 0 for x in c["capas"])
    assert c["activacion"] in ("relu", "tanh", "leaky_relu")
    assert c["optimizador"] in ("adam", "sgd")
    assert all(math.isfinite(c[k]) for k in ("dropout", "lr", "weight_decay"))
    assert 0 <= c["dropout"] < 1 and c["lr"] > 0 and c["weight_decay"] >= 0
    assert type(c["batch_size"]) is int and c["batch_size"] > 0
    return c

def validar_semillas(s):
    assert isinstance(s, list) and len(s) >= 2 and len(set(s)) == len(s)
    assert all(type(x) is int and 0 <= x < 2**32 for x in s)
    return s
