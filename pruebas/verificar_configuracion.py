from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from configuracion import cargar_configuracion, validar_red, validar_semillas
import json
c = cargar_configuracion()
for cambios in c["optimizacion"]["modificaciones"]:
    validar_red({**c["optimizacion"]["base"], **cambios})
validar_semillas(c["experimentos"]["semillas"])
print(json.dumps(c, indent=2))
print("CONFIGURACION VALIDADA (sin entrenamiento)")
