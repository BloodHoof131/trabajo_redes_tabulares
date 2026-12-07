
# Origen y tratamiento de los datos

## Fuente original

- Dataset: Credit Risk Analysis.
- Publicador en Kaggle: ranadeep.
- Fuente de los registros: Lending Club.
- URL: https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset
- Licencia reportada: GNU General Public License v2.0.
- Texto de la licencia: https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html

La atribución y los derechos del material original
corresponden a sus respectivos titulares.

La ficha de Kaggle declara GNU GPL v2 para el conjunto de datos, según la comprobación directa del estudiante el 7 de diciembre de 2026 (el enlace de licencia conduce al texto oficial de GNU). No se verificó independientemente la titularidad del distribuidor ni el alcance de la licencia sobre el diccionario original de Lending Club. La copia de la licencia se conserva en `datos/LICENSE-DATOS.txt`. Esta declaración no asigna automáticamente una licencia al código propio del proyecto.

## Características originales

- Registros: 887.379.
- Variables: 74.
- Periodo: junio de 2007 a diciembre de 2015.

## Transformaciones realizadas

Descarga y preparación inicial: 6 de diciembre de 2026.
Responsable de las modificaciones: Brayan Laverde Florez.

Los datos fueron modificados para construir dos
conjuntos destinados al entrenamiento de modelos
de riesgo crediticio:

- Probabilidad de incumplimiento (PD).
- Pérdida dado el incumplimiento (LGD).

Las transformaciones incluyen selección de variables,
construcción de objetivos, exclusión de registros,
tratamiento de valores inválidos, construcción de
variables derivadas y partición temporal.

Se excluyeron estados no resueltos de PD, se restringió LGD a préstamos castigados, se construyó la antigüedad crediticia y se recortaron 38 objetivos LGD al intervalo [0,1]. Las particiones son 2007–2013, 2014 y 2015. Los archivos CSV comprimidos son versiones modificadas del conjunto original; se documentan bajo la GPLv2 declarada para los datos, en la medida en que esta resulte aplicable. Se conservan sin garantía.

El procedimiento se encuentra implementado en
preparar_datos.py y preprocesamiento.py.

## Datos procesados

| Archivo | Registros |
|---|---:|
| datos_pd.csv.gz | 268.530 |
| datos_lgd.csv.gz | 46.009 |

Los archivos procesados no incluyen identificadores
directos de los prestatarios. Esto no demuestra anonimización irreversible.

## Datos originales

El archivo loan.csv no se incluye en el repositorio
debido a su tamaño. El diccionario original debe obtenerse de la fuente de descarga; su redistribución pública queda pendiente de resolver, incluido su registro en el historial de Git.

Para reproducir el procesamiento desde los datos
originales, descargar el dataset desde Kaggle y
ubicar los archivos en:

datos/originales/loan/loan.csv

datos/originales/LCDataDictionary.xlsx

Ejecutar:

    py src/inspeccionar_datos.py
    py src/preparar_datos.py

## Uso académico

Los modelos fueron desarrollados exclusivamente
con fines académicos y no han sido validados
para decisiones crediticias reales.

Universidad Nacional de Colombia, Sede Medellín.

Autor: Brayan Laverde Florez.
