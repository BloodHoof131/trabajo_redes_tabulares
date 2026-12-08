---
layout: default
title: Inicio
---

# ¿Qué tan riesgoso es prestar dinero?

CreditRisk AI es un proyecto académico que explora
la aplicación de redes neuronales artificiales
a la evaluación del riesgo crediticio.

El sistema utiliza información histórica de
Lending Club para estimar la probabilidad de
incumplimiento y la pérdida asociada a un crédito.

## El proyecto en cifras

| Indicador | Resultado |
|---|---:|
| Registros originales | 887.379 |
| Registros utilizados para PD | 268.530 |
| Registros utilizados para LGD | 46.009 |
| Variables predictoras | 15 |
| Configuraciones neuronales evaluadas | 32 |
| Entrenamientos finales independientes | 60 |
| Parámetros por red seleccionada | 4.993 |
| Tiempo de demostración local | 31,08 segundos |

## ¿Qué ofrece CreditRisk AI?

- Estimación de probabilidad de incumplimiento.
- Estimación de pérdida dado el incumplimiento.
- Puntaje crediticio.
- Percentil frente a la población de referencia.
- Estimación de pérdida esperada.
- Análisis de escenarios contrafactuales.

## Resultados

La comparación experimental muestra mejoras de
las redes neuronales frente a los modelos
tradicionales, aunque también evidencia
limitaciones importantes en su capacidad predictiva.

![Comparación ROC](resultados/comparacion/01_comparacion_roc.png)

*Figura 1. Comparación de la capacidad discriminatoria
de los modelos PD. Fuente: elaboración propia
a partir de los datos de Lending Club.*

La Figura 1 presenta la comparación de las curvas
ROC de la regresión logística y la red neuronal.

## Explorar el proyecto

- [Leer el informe técnico](informe/informe_tecnico.html)
- [Consultar el repositorio GitHub](https://github.com/BloodHoof131/trabajo_redes_tabulares)
- [Consultar la fuente de datos](https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset)

**[Abrir la aplicación interactiva CreditRisk AI](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/index.html)**

[Acceso directo alternativo a la aplicación](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/)

## Videos del proyecto

- [Video de presentación individual — Trabajo 2](https://drive.google.com/file/d/1InZMykLCqCfIyoq52vgyRBo3-qZrU22c/view?usp=drive_link)
- [Video promocional — Trabajo 2](https://drive.google.com/file/d/1TtHy-gimmLE1zrUlDujz--RXrXb5LRTZ/view?usp=drive_link)

## Información académica

**Autor:** Brayan Laverde Florez.

**Universidad:** Universidad Nacional de Colombia,
Sede Medellín.

**Facultad:** Facultad de Minas.

**Asignatura:** Redes neuronales y algoritmos
bioinspirados.

**Profesor:** Juan David Ospina Arango.

**Monitor:** Andrés Mauricio Zapata Rincón.

**Semestre:** 2026-02.

> Este proyecto tiene fines exclusivamente
> académicos. No constituye un sistema validado
> para tomar decisiones crediticias reales.
