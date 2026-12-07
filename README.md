
# CreditRisk AI

## Redes neuronales para datos tabulares: ¿Me prestas?

Proyecto académico de evaluación de riesgo crediticio
mediante redes neuronales artificiales y modelos
estadísticos tradicionales.

### Información académica

- Universidad Nacional de Colombia, Sede Medellín.
- Asignatura: Redes neuronales y algoritmos bioinspirados.
- Estudiante: Brayan Laverde Florez.
- Profesor: Juan David Ospina Arango.
- Monitor: Andrés Mauricio Zapata Rincón.
- Periodo académico: 2026-02.
- Modalidad: individual.

## 1. Descripción

CreditRisk AI implementa un sistema experimental
de evaluación de riesgo crediticio utilizando datos
históricos de Lending Club.

El proyecto aborda cuatro componentes principales:

- PD: probabilidad de incumplimiento.
- LGD: pérdida dado el incumplimiento.
- EAD: exposición estimada al incumplimiento.
- EL: pérdida esperada.

Se comparan modelos tradicionales con redes
neuronales multicapa (MLP), utilizando particiones
temporales, optimización de hiperparámetros,
entrenamientos independientes e interpretabilidad
mediante importancia por permutación.

## 2. Dataset

Fuente original:

https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset

Características:

- 887.379 registros originales.
- 74 variables originales.
- Periodo: junio de 2007 a diciembre de 2015.
- 268.530 registros procesados para PD.
- 46.009 registros procesados para LGD.
- 15 variables predictoras originales o derivadas.
- 44 características después del preprocesamiento.

### Particiones temporales

| Partición | Periodo | PD | LGD |
|---|---|---:|---:|
| Entrenamiento | 2007-2013 | 163.541 | 29.255 |
| Validación | 2014 | 74.154 | 13.981 |
| Prueba | 2015 | 30.835 | 2.773 |

El preprocesamiento se ajusta exclusivamente
con el conjunto de entrenamiento.

Consultar DATOS.md para conocer el origen,
tratamiento y licencia reportada de los datos.

La ficha de Kaggle declara GNU GPL v2 para el conjunto de datos, según la comprobación directa del estudiante el 7 de diciembre de 2026 (el enlace de licencia conduce al texto oficial de GNU). No se verificó independientemente la titularidad del distribuidor ni el alcance de la licencia sobre el diccionario original de Lending Club. La copia de la licencia se conserva en `datos/LICENSE-DATOS.txt`. Esta declaración no asigna automáticamente una licencia al código propio del proyecto.

## 3. Requisitos

- Python 3.12.
- Git.
- Sistema operativo Windows, utilizado durante
  el desarrollo.
- Procesador compatible con PyTorch para CPU.
- No se requiere GPU.

Las versiones de las dependencias están
especificadas en requirements.txt.

## 4. Instalación

Clonar el repositorio:

    git clone https://github.com/BloodHoof131/trabajo_redes_tabulares.git
    cd trabajo_redes_tabulares

Crear el entorno virtual:

    py -3.12 -m venv .venv

Activar el entorno virtual en Windows CMD:

    .venv\Scripts\activate

Instalar las dependencias:

    py -m pip install --upgrade pip
    py -m pip install -r requirements.txt

Verificar las dependencias:

    py -m pip check

## 5. Demostración rápida

Ejecutar:

    py main.py demo

La demostración utiliza los modelos previamente
entrenados y no requiere descargar el dataset
original ni repetir los entrenamientos.

Incluye:

- Verificación de archivos.
- Resultados estadísticos de los experimentos.
- Pruebas de métricas.
- Pruebas del scorecard.
- Evaluación de un perfil crediticio.
- Estimación de pérdida esperada.
- Escenarios contrafactuales.

Tiempo observado en el equipo de desarrollo:
31,08 segundos (7 de diciembre de 2026, después de limpiar el historial y registrar el informe).

La duración puede variar según el equipo utilizado.

## 6. Aplicación web

**[Abrir la aplicación pública](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/)**

La versión estática utiliza JavaScript en GitHub Pages y los pesos exportados de las redes entrenadas, junto con los parámetros de preprocesamiento y los puntajes de referencia. No requiere instalar Python para utilizarla. El estudiante confirmó la verificación local de los cuatro perfiles de referencia; el despliegue público debe comprobarse en el navegador.

Para regenerar la exportación y probarla localmente:

    py src/exportar_web.py
    py -m http.server 8000

Abrir http://localhost:8000/aplicacion_web/ y detener el servidor con Ctrl+C al terminar.

### Versión local Streamlit

Ejecutar:

    py main.py app

Alternativamente:

    py -m streamlit run aplicacion/app.py

Abrir en el navegador:

http://localhost:8501

La aplicación permite introducir las características
de un solicitante y obtener:

- Probabilidad de incumplimiento.
- Pérdida dado el incumplimiento.
- Puntaje crediticio.
- Percentil respecto a la población de referencia.
- Exposición estimada.
- Pérdida esperada.
- Escenarios contrafactuales.

La aplicación tiene fines exclusivamente académicos.

## 7. Reproducción de experimentos

Los comandos disponibles son:

| Comando | Funcionalidad |
|---|---|
| `py main.py demo` | Demostración rápida |
| `py main.py datos` | Preparación de datos originales |
| `py main.py exploratorio` | Análisis exploratorio |
| `py main.py preprocesar` | Preprocesamiento |
| `py main.py tradicionales` | Modelos tradicionales |
| `py main.py piloto` | Entrenamientos piloto |
| `py main.py optimizar` | Optimización de hiperparámetros |
| `py main.py experimentos` | Experimentos independientes |
| `py main.py interpretar` | Interpretabilidad |
| `py main.py comparar` | Gráficas comparativas |
| `py main.py pruebas` | Pruebas funcionales |
| `py main.py app` | Aplicación web |
| `py main.py configuracion` | Validación de configuración sin entrenamiento |
| `py main.py --help` | Ayuda |

Para consultar los argumentos específicos:

    py src/optimizar_hiperparametros.py --help
    py src/experimentos_finales.py --help

La reproducción completa de los experimentos
requiere considerablemente más tiempo que
la demostración rápida.

### Configuración externa

`configuracion.json` contiene la arquitectura base, activación, optimizador, tasa de aprendizaje, dropout, weight decay, batch size, variantes de búsqueda, semillas, épocas, paciencia y parámetros del scorecard. Los valores originales se mantienen como predeterminados. En experimentos finales, `null` en épocas y paciencia y los objetos vacíos `pd` y `lgd` permiten heredar los ajustes seleccionados en la búsqueda.

Consultar sin entrenar:

    py main.py configuracion
    py main.py optimizar --ver-config
    py main.py experimentos --ver-config

Para ensayos personalizados, copiar `configuracion.json` a `configuracion_prueba.json`, editar la copia y usar una carpeta independiente:

    py main.py optimizar --tarea pd --config configuracion_prueba.json --salida ejecuciones/prueba
    py main.py experimentos --tarea pd --config configuracion_prueba.json --salida ejecuciones/prueba --usar-optimizacion-personalizada

Estos dos últimos comandos sí entrenan. Usar una carpeta nueva para cada configuración. No modificar los resultados originales. Si se cambia la escala del scorecard, regenerar los puntajes de referencia antes de usar los percentiles. Se verificaron la lectura de configuración, los valores predeterminados y la demostración; todavía no se comprobó un entrenamiento personalizado completo.

### Datos originales

Para reconstruir los datos procesados desde
la fuente original, descargar el dataset
de Kaggle y ubicar los archivos en:

    datos/originales/loan/loan.csv
    datos/originales/LCDataDictionary.xlsx

Posteriormente ejecutar:

    py src/inspeccionar_datos.py
    py main.py datos

## 8. Arquitecturas seleccionadas

### Modelo PD

- Configuración: C10.
- Entradas: 44.
- Capas ocultas: 64 y 32 neuronas.
- Activación oculta: ReLU.
- Salida probabilística: sigmoide.
- Dropout: 0,1.
- Optimizador: Adam.
- Tasa de aprendizaje: 0,003.
- Weight decay: 0,0001.
- Batch size: 1024.
- Parámetros entrenables: 4.993.
- Semilla del modelo seleccionado: 24.

La función de pérdida utilizada es
Binary Cross Entropy with Logits.

### Modelo LGD

- Configuración: C08.
- Entradas: 44.
- Capas ocultas: 64 y 32 neuronas.
- Activación oculta: ReLU.
- Activación de salida: sigmoide.
- Dropout: 0,2.
- Optimizador: Adam.
- Tasa de aprendizaje: 0,001.
- Weight decay: 0,0001.
- Batch size: 1024.
- Parámetros entrenables: 4.993.
- Semilla del modelo seleccionado: 27.

La función de pérdida utilizada es
Mean Squared Error.

## 9. Resultados experimentales

Se evaluaron 16 configuraciones de hiperparámetros
por tarea, para un total de 32 configuraciones.

Posteriormente se realizaron 30 entrenamientos
independientes por tarea, para un total de
60 entrenamientos finales.

### Resultados PD en prueba

| Métrica | Media | Desviación estándar |
|---|---:|---:|
| AUC | 0,675890 | 0,003977 |
| Gini | 0,351780 | 0,007955 |
| KS | 0,255456 | 0,006820 |
| Brier | 0,177289 | 0,000671 |
| LogLoss | 0,533379 | 0,002021 |

### Resultados LGD en prueba

| Métrica | Media | Desviación estándar |
|---|---:|---:|
| MAE | 0,064379 | 0,002014 |
| RMSE | 0,082566 | 0,001120 |
| MSE | 0,006818 | 0,000185 |
| R2 | -0,365321 | 0,036977 |

### Comparación de modelos seleccionados

Resultados sobre el conjunto de prueba:

| Tarea | Métrica | Modelo tradicional | MLP |
|---|---|---:|---:|
| PD | AUC | 0,668961 | 0,679456 |
| PD | Gini | 0,337923 | 0,358912 |
| PD | KS | 0,245499 | 0,262815 |
| PD | Brier | 0,179188 | 0,176371 |
| PD | LogLoss | 0,541277 | 0,530336 |
| LGD | MAE | 0,083362 | 0,065639 |
| LGD | RMSE | 0,096461 | 0,082804 |
| LGD | R2 | -0,863204 | -0,372981 |

Para LGD se utiliza la regresión lineal
con predicciones limitadas al intervalo [0,1].

La selección de los modelos finales se realizó
utilizando las métricas de validación.

Las mejoras observadas no eliminan las
limitaciones predictivas de los modelos,
especialmente el R2 negativo de LGD.

## 10. Tiempo computacional

| Etapa | Tiempo |
|---|---:|
| Optimización PD | 654,44 s |
| Optimización LGD | 245,58 s |
| 30 entrenamientos PD | 1.689,77 s |
| 30 entrenamientos LGD | 237,96 s |
| Total de estas etapas | 2.827,76 s |

Los tiempos corresponden al entrenamiento
registrado por los programas y no incluyen
todas las actividades del proyecto.

## 11. Scorecard crediticio

El puntaje se obtiene mediante una transformación
logarítmica de las probabilidades de incumplimiento.

- Puntaje base: 600.
- Odds de referencia: 20 a 1.
- Points to Double the Odds (PDO): 50.
- Rango visual: 300 a 850.
- Población de referencia: 163.541 registros.

El percentil se calcula utilizando el puntaje
sin recorte y la población de entrenamiento.

La pérdida esperada se calcula mediante:

    EL = PD * LGD * EAD

La exposición de una nueva solicitud se aproxima
mediante el monto solicitado.

## 12. Estructura del repositorio

    trabajo_redes_tabulares/
    |
    |-- aplicacion/
    |   |-- app.py
    |
    |-- aplicacion_web/
    |   |-- index.html
    |   |-- motor.js
    |   |-- modelos.json
    |   |-- verificar.cjs
    |
    |-- datos/
    |   |-- originales/
    |   |-- procesados/
    |   |-- LICENSE-DATOS.txt
    |
    |-- modelos/
    |-- resultados/
    |   |-- exploratorio/
    |   |-- tradicionales/
    |   |-- piloto/
    |   |-- optimizacion/
    |   |-- finales/
    |   |-- interpretabilidad/
    |   |-- comparacion/
    |
    |-- informe/
    |-- src/
    |   |-- analisis_exploratorio.py
    |   |-- comparacion_final.py
    |   |-- configuracion.py
    |   |-- experimentos_finales.py
    |   |-- exportar_web.py
    |   |-- inspeccionar_datos.py
    |   |-- interpretabilidad.py
    |   |-- metricas.py
    |   |-- modelos_tradicionales.py
    |   |-- motor_crediticio.py
    |   |-- optimizar_hiperparametros.py
    |   |-- preparar_datos.py
    |   |-- preprocesamiento.py
    |   |-- redes_neuronales.py
    |   |-- scorecard.py
    |-- pruebas/
    |   |-- prueba_redes.py
    |   |-- verificar_configuracion.py
    |-- configuracion.json
    |-- main.py
    |-- requirements.txt
    |-- DATOS.md
    |-- README.md

## 13. Reproducibilidad

El proyecto incluye:

- Dependencias con versiones específicas.
- Semillas registradas.
- Datos procesados comprimidos.
- Modelos entrenados.
- Preprocesadores ajustados.
- Resultados experimentales.
- Historiales de entrenamiento.
- Gráficas generadas mediante código.
- Configuraciones externas de hiperparámetros y scorecard.
- Comandos de reproducción.
- Pruebas funcionales.

Los modelos pueden utilizarse sin repetir
los entrenamientos. El 7 de diciembre de 2026 se verificó una clonación limpia en el mismo computador, antes de reorganizar el código: demo de 29,90 s, dependencias sin conflictos, 32 configuraciones y 60 experimentos recuperados. La verificación posterior a la reorganización y en otra máquina permanece pendiente.

## 14. Limitaciones

- Datos históricos que no representan necesariamente
  las condiciones crediticias actuales.
- Capacidad discriminatoria moderada para PD.
- Ausencia de un horizonte temporal fijo para PD.
- Aproximaciones en la construcción de LGD y EAD.
- Diferencias temporales entre las particiones.
- Posible subestimación de las pérdidas.
- R2 negativo para LGD.
- Los escenarios contrafactuales no representan
  efectos causales demostrados.
- El sistema no ha sido validado para decisiones
  crediticias reales.

## 15. Recursos del proyecto

- [Blog del proyecto](https://bloodhoof131.github.io/trabajo_redes_tabulares/)
- [Informe técnico](https://bloodhoof131.github.io/trabajo_redes_tabulares/informe/informe_tecnico.html)
- [Aplicación pública](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/)
- Video promocional: pendiente de publicación.

## 16. Uso de inteligencia artificial

Se utilizó inteligencia artificial generativa como
herramienta de apoyo durante el desarrollo,
la implementación, la depuración y la documentación.

Las propuestas fueron sometidas a pruebas,
verificaciones matemáticas y contrastación
con los resultados experimentales.

El informe técnico documenta el uso de IA
y la cacería de la alucinación.

## 17. Autor

Brayan Laverde Florez.

Universidad Nacional de Colombia,
Sede Medellín.

2026.
