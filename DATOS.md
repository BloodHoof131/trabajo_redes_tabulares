
# Origen y tratamiento de los datos

## Fuente original

- Dataset: Credit Risk Dataset.
- Publicador en Kaggle: ranadeep.
- Fuente de los registros: Lending Club.
- URL: https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset
- Licencia reportada: GNU General Public License v2.0.
- Texto de la licencia: https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html

La atribución y los derechos del material original
corresponden a sus respectivos titulares.

## Características originales

- Registros: 887.379.
- Variables: 74.
- Periodo: junio de 2007 a diciembre de 2015.

## Transformaciones realizadas

Los datos fueron modificados para construir dos
conjuntos destinados al entrenamiento de modelos
de riesgo crediticio:

- Probabilidad de incumplimiento (PD).
- Pérdida dado el incumplimiento (LGD).

Las transformaciones incluyen selección de variables,
construcción de objetivos, exclusión de registros,
tratamiento de valores inválidos, construcción de
variables derivadas y partición temporal.

El procedimiento se encuentra implementado en
preparar_datos.py y preprocesamiento.py.

## Datos procesados

| Archivo | Registros |
|---|---:|
| datos_pd.csv.gz | 268.530 |
| datos_lgd.csv.gz | 46.009 |

Los archivos procesados no incluyen identificadores
directos de los prestatarios.

## Datos originales

El archivo loan.csv no se incluye en el repositorio
debido a su tamaño.

Para reproducir el procesamiento desde los datos
originales, descargar el dataset desde Kaggle y
ubicar los archivos en:

datos/originales/loan/loan.csv

datos/originales/LCDataDictionary.xlsx

Ejecutar:

    py inspeccionar_datos.py
    py preparar_datos.py

## Uso académico

Los modelos fueron desarrollados exclusivamente
con fines académicos y no han sido validados
para decisiones crediticias reales.

Universidad Nacional de Colombia, Sede Medellín.

Autor: Brayan Laverde Florez.
