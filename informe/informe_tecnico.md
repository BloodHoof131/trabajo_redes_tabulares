---
layout: default
title: Informe técnico
---

# CreditRisk AI: estimación del riesgo crediticio mediante redes neuronales artificiales y modelos estadísticos tradicionales

**Brayan Laverde Florez** — Universidad Nacional de Colombia, Sede Medellín, Facultad de Minas. Redes neuronales y algoritmos bioinspirados, 2026-02. Profesor: Juan David Ospina Arango. Monitor: Andrés Mauricio Zapata Rincón.

[Repositorio del proyecto](https://github.com/BloodHoof131/trabajo_redes_tabulares) · [Blog](https://bloodhoof131.github.io/trabajo_redes_tabulares/) · [Aplicación pública](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/) · Video promocional: pendiente de publicación.

## 1. Resumen

Se estudió el riesgo crediticio con 887.379 registros de Lending Club. Se construyeron dos tareas supervisadas: probabilidad de incumplimiento (PD, 268.530 registros) y pérdida dado incumplimiento (LGD, 46.009 registros). Se compararon regresiones logística y lineal con perceptrones multicapa (MLP), mediante particiones temporales, 16 configuraciones neuronales por tarea y 30 semillas independientes por configuración seleccionada. En prueba, la red PD seleccionada alcanzó AUC de 0,679456 frente a 0,668961 de la logística; la red LGD alcanzó RMSE de 0,082804 frente a 0,096461 de la regresión lineal recortada. La mejora no implica suficiencia para decisiones reales: la discriminación es moderada y el R² de LGD es negativo. Se implementaron una aplicación local y una versión web estática con puntaje, percentil, pérdida esperada y escenarios contrafactuales.

**Palabras clave:** riesgo crediticio, PD, LGD, MLP, scorecard, aprendizaje supervisado.

## 2. Introducción y caso de uso

El objetivo es comparar modelos de distinta complejidad para estimar el riesgo de un préstamo antes de desembolsarlo. Un analista utilizaría las características declaradas del solicitante y las condiciones propuestas del préstamo para evaluar escenarios, no para aprobar automáticamente solicitudes. Se excluyen pagos posteriores, recuperaciones, estado final, tasa asignada y calificación interna de los predictores. El monto registrado puede haber sido reducido por el departamento de crédito; por ello el modelo representa una evaluación condicionada a un monto y plazo propuestos, no una reconstrucción perfecta de la solicitud inicial. La fecha de originación aproxima el momento de evaluación.

## 3. Datos y objetivos

Fuente: Credit Risk Analysis (ranadeep, s. f.), 887.379 registros, 74 columnas, junio de 2007 a diciembre de 2015; descarga registrada el 6 de diciembre de 2026. El diccionario LoanStats acompaña el conjunto. La ficha de Kaggle declara GNU GPL v2 para el conjunto de datos, según la comprobación directa del estudiante el 7 de diciembre de 2026 (el enlace de licencia conduce al texto oficial de GNU). No se verificó independientemente la titularidad del distribuidor ni el alcance de la licencia sobre el diccionario original de Lending Club. La copia de la licencia se conserva en `datos/LICENSE-DATOS.txt`. Esta declaración no asigna automáticamente una licencia al código propio del proyecto. Los conjuntos PD y LGD se modificaron inicialmente el 6 de diciembre de 2026 mediante selección, filtrado, construcción de objetivos y partición temporal; las transformaciones se documentan en DATOS.md y en el código de preparación. La redistribución pública del diccionario original permanece pendiente de resolver. La Tabla 1 muestra la codificación exigida en el enunciado.

**Tabla 1. Codificación del estado del préstamo.**

| Estado | PD objetivo |
|---|---:|
| Fully Paid | 0 |
| Does not meet the credit policy. Status:Fully Paid | 0 |
| Charged Off | 1 |
| Default | 1 |
| Late (31-120 days) | 1 |
| Does not meet the credit policy. Status:Charged Off | 1 |
| Current, Issued, In Grace Period, Late (16-30 days) | Excluido |

*Fuente: enunciado del trabajo y elaboración propia.*

Se obtuvieron 209.711 buenos y 58.819 malos; se excluyeron 618.849 casos. No se dispone de un horizonte uniforme de observación: los créditos recientes pueden presentar sesgo de maduración y la exclusión de estados no resueltos induce selección.

Para LGD se restringió la muestra a Charged Off y su equivalente fuera de política, evitando interpretar pérdidas todavía no resueltas como definitivas. Según LoanStats, funded_amnt es el monto comprometido, total_rec_prncp el principal recibido hasta la fecha, recoveries la recuperación bruta posterior al castigo y collection_recovery_fee la comisión de cobro posterior al castigo. Se definió:

$$EAD_h=\text{funded\_amnt}-\text{total\_rec\_prncp}$$

$$R_n=\text{recoveries}-\text{collection\_recovery\_fee},\qquad LGD=\operatorname{clip}(1-R_n/EAD_h,0,1).$$

Se verificaron exposiciones positivas y valores finitos; 46.009 registros resultaron válidos y 38 objetivos se recortaron. La exposición histórica es una aproximación: el diccionario no garantiza que el principal recibido corresponda exactamente al instante del incumplimiento. Puede existir solapamiento temporal con recuperaciones; tampoco se descuentan flujos futuros ni todos los costos de cobranza. La población LGD no coincide exactamente con todos los positivos PD.

**Tabla 2. Predictores utilizados.**

| Variable | Interpretación |
|---|---|
| loan_amnt | Monto solicitado registrado |
| annual_inc | Ingreso anual |
| dti | Relación deuda-ingreso |
| delinq_2yrs | Incidencias de mora de 30 días o más en dos años |
| inq_last_6mths | Consultas crediticias recientes |
| open_acc, total_acc | Cuentas abiertas y totales |
| pub_rec | Registros públicos derogatorios |
| revol_bal, revol_util | Saldo y utilización rotativa |
| term | Plazo de 36 o 60 meses |
| emp_length | Antigüedad laboral |
| home_ownership | Situación de vivienda |
| purpose | Propósito del préstamo |
| antiguedad_crediticia | Meses entre earliest_cr_line e issue_d |

*Fuente: diccionario LoanStats y elaboración propia. La Tabla 2 resume los 15 predictores.*

## 4. Análisis exploratorio

Las hipótesis se evaluaron descriptivamente en entrenamiento. La Tabla 3 resume las tasas de los grupos extremos; no constituyen pruebas causales ni de significancia estadística.

**Tabla 3. Hipótesis y evidencia descriptiva.**

| Hipótesis | Tasas extremas (%) | Balance |
|---|---|---|
| H1: mayor dti, mayor riesgo | 14,18 → 25,48 | Respaldada |
| H2: mayor ingreso, menor riesgo | 23,34 → 14,39 | Respaldada |
| H3: mayor utilización, mayor riesgo | 13,13 → 24,02 | Respaldada |
| H4: más moras, mayor riesgo | 19,06 → 22,72 | Respaldada |
| H5: más consultas, mayor riesgo | 18,12 → 24,76 | Respaldada |
| H6: mayor historial, menor riesgo | 19,83 → 18,07 | Parcial; no monótona |
| H7: plazo mayor, mayor riesgo | 15,85 → 33,58 | Respaldada |
| H8: mayor antigüedad laboral, menor riesgo | 18,49 (<1 año), 19,66 (10+ años) | No respaldada |

*Fuente: elaboración propia, analisis_hipotesis.csv.*

La categoría laboral desconocida presentó 26,69 % de incumplimiento. El plazo de 60 meses presentó aproximadamente 2,12 veces la tasa del de 36 meses. Las Figuras 1–4 ilustran el cambio temporal, las moras, el plazo y la concentración de LGD.

![Evolución PD](../resultados/exploratorio/02_evolucion_temporal_pd.png)

*Figura 1. Evolución temporal de PD observada. Fuente: elaboración propia.*

![Moras](../resultados/exploratorio/hipotesis_04_delinq_2yrs.png)

*Figura 2. Incumplimiento según número de moras. Fuente: elaboración propia.*

![Plazo](../resultados/exploratorio/hipotesis_07_term.png)

*Figura 3. Incumplimiento según plazo. Fuente: elaboración propia.*

![LGD](../resultados/exploratorio/04_distribucion_lgd.png)

*Figura 4. Distribución observada de LGD. Fuente: elaboración propia.*

## 5. Partición y preprocesamiento

La Tabla 4 presenta la separación temporal, que simula entrenar en el pasado y evaluar en originaciones posteriores. Los parámetros de imputación y escalamiento se ajustaron únicamente en entrenamiento, con mediana para variables numéricas, categoría Desconocido para faltantes categóricos, estandarización $x'=(x-\mu)/s$ y one-hot con categorías desconocidas ignoradas. Se obtuvieron 44 entradas float32 por tarea. Se usaron las mismas transformaciones para ambos modelos de cada tarea.

**Tabla 4. Particiones temporales.**

| Periodo | PD n | PD observada (%) | LGD n | LGD media |
|---|---:|---:|---:|---:|
| 2007–2013 | 163541 | 19,28 | 29255 | 0,917363 |
| 2014 | 74154 | 26,22 | 13981 | 0,945151 |
| 2015 | 30835 | 25,46 | 2773 | 0,980747 |

*Fuente: elaboración propia.*

Se inspeccionaron descriptivamente las tres particiones antes de finalizar el entrenamiento; la selección de configuraciones y semillas se basó en validación, no en las métricas de prueba. La prueba no fue completamente ciega en sentido estricto.

## 6. Fundamentación matemática

### 6.1. Neurona y MLP

Una neurona calcula $z=w^Tx+b$ y $a=\phi(z)$. Para una red de $L$ capas, $a^{(0)}=x$, $z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)}$, $a^{(l)}=\phi_l(z^{(l)})$. La composición permite representar interacciones no lineales (Goodfellow et al., 2016).

Las activaciones evaluadas fueron:

$$\operatorname{ReLU}(z)=\max(0,z),\quad \operatorname{LeakyReLU}(z)=\max(0,z)+0.01\min(0,z).$$

$$\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}},\qquad \sigma(z)=\frac1{1+e^{-z}}.$$

Sus derivadas son respectivamente 0 o 1, 0,01 o 1, $1-\tanh^2(z)$ y $\sigma(z)(1-\sigma(z))$; en cero se adopta la convención de la biblioteca para las activaciones por tramos. PD usa un logit y aplica sigmoide al inferir; LGD aplica sigmoide dentro de la red para limitar la predicción.

### 6.2. Pérdidas y máxima verosimilitud

Para PD, $Y_i\mid x_i\sim\operatorname{Bernoulli}(p_i)$, $p_i=\sigma(z_i)$. La verosimilitud es $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$. Al tomar el negativo del logaritmo y dividir por $n$:

$$J_{PD}=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].$$

En términos del logit, la pérdida individual es $\log(1+e^{z_i})-y_i z_i$, implementada de forma estable con BCEWithLogitsLoss. Su derivada respecto al logit es $p_i-y_i$.

Para LGD, como modelo de trabajo, se supone $Y_i=\mu_i+\epsilon_i$, $\epsilon_i\sim N(0,s^2)$ independientes y varianza fija. El negativo del logaritmo de la verosimilitud es

$$-\log L=\frac n2\log(2\pi s^2)+\frac1{2s^2}\sum_i(y_i-\mu_i)^2.$$

Minimizarlo equivale a minimizar $J_{LGD}=n^{-1}\sum_i(y_i-\mu_i)^2$. La salida sigmoide restringe la media estimada; la hipótesis gaussiana es una aproximación, no una distribución realista de una variable acotada con masa en uno. La derivada individual respecto al logit es $2(\mu_i-y_i)\mu_i(1-\mu_i)$.

### 6.3. Retropropagación y optimizadores

Por regla de la cadena, $\delta^{(l)}=((W^{(l+1)})^T\delta^{(l+1)})\odot\phi_l'(z^{(l)})$, y $\nabla_{W^{(l)}}J=\delta^{(l)}(a^{(l-1)})^T$, $\nabla_{b^{(l)}}J=\delta^{(l)}$. Se promedian los gradientes del minibatch.

SGD con momentum 0,9 utiliza $v_t=0.9v_{t-1}+g_t$, $\theta_t=\theta_{t-1}-\eta v_t$. Adam (Kingma & Ba, 2015) utiliza

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$

$$\hat m_t=m_t/(1-\beta_1^t),\quad\hat v_t=v_t/(1-\beta_2^t),\quad\theta_t=\theta_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon).$$

Se usaron los valores predeterminados de Adam de PyTorch (0,9; 0,999; $10^{-8}$). El weight decay acoplado añade $\lambda\theta$ al gradiente, equivalente al gradiente de $\lambda\|\theta\|_2^2/2$, no a AdamW. Dropout (Srivastava et al., 2014) usa $\tilde a=m\odot a/(1-q)$ con $m_j\sim Bernoulli(1-q)$ durante entrenamiento; en inferencia se desactiva. La parada temprana conserva el estado con menor pérdida de validación y detiene tras tres épocas sin mejora suficiente ($10^{-6}$).

### 6.4. Métricas

Para un umbral $t$, $TPR=TP/(TP+FN)$ y $FPR=FP/(FP+TN)$. AUC es el área bajo ROC, equivalente a la probabilidad de ordenar un positivo por encima de un negativo más la mitad de los empates (Fawcett, 2006). $Gini=2AUC-1$; $KS=\max_t(TPR-FPR)$ según la implementación. Brier $=n^{-1}\sum_i(p_i-y_i)^2$ (Brier, 1950). La curva de calibración compara media de probabilidades y frecuencia observada por grupos de cuantiles. LogLoss es la entropía cruzada anterior. Accuracy $=(TP+TN)/n$, Precision $=TP/(TP+FP)$, Recall $=TPR$, $F1=2PR/(P+R)$, con cero cuando el denominador correspondiente es cero.

Para regresión, $MAE=n^{-1}\sum|y_i-\hat y_i|$, $MSE=n^{-1}\sum(y_i-\hat y_i)^2$, $RMSE=\sqrt{MSE}$ y $R^2=1-\sum(y_i-\hat y_i)^2/\sum(y_i-\bar y)^2$. Un R² negativo significa peor error cuadrático que la media del conjunto evaluado, que no es un predictor disponible de antemano.

## 7. Modelos y búsqueda

La regresión logística usa $p=\sigma(b+w^Tx)$, con penalización L2, C=1 y LBFGS. La regresión lineal minimiza el error cuadrático y se evalúa también con recorte [0,1]. Ambas tienen 45 coeficientes incluyendo intercepto; la codificación one-hot completa puede inducir colinealidad y los coeficientes lineales individuales no son necesariamente identificables.

Se exploraron 16 configuraciones por tarea, variando capas [16], [32], [64,32], [128,64,32], [32,16], activación, dropout, tasa de aprendizaje, weight decay y Adam/SGD. La búsqueda manual acotada responde a restricciones de CPU; no es exhaustiva. Semilla 42, batch 1024, máximo 15 épocas, paciencia 3. Se eligió LogLoss en PD y RMSE en LGD. Las Figuras 5 y 6 muestran la comparación de configuraciones.

![Búsqueda PD](../resultados/optimizacion/comparacion_pd.png)

*Figura 5. Búsqueda de hiperparámetros PD. Fuente: elaboración propia.*

![Búsqueda LGD](../resultados/optimizacion/comparacion_lgd.png)

*Figura 6. Búsqueda de hiperparámetros LGD. Fuente: elaboración propia.*

**Tabla 5. Configuraciones seleccionadas.**

| Parámetro | PD C10 | LGD C08 |
|---|---|---|
| Arquitectura | 44–64–32–1 | 44–64–32–1 |
| Activación oculta | ReLU | ReLU |
| Dropout | 0,1 | 0,2 |
| Adam, tasa | 0,003 | 0,001 |
| Weight decay | 0,0001 | 0,0001 |
| Métrica de búsqueda | LogLoss 0,537267 | RMSE 0,083390 |
| Semilla final | 24 | 27 |

*Fuente: archivos mejor_configuracion y modelo_seleccionado.*

La Tabla 5 identifica las redes definitivas. Cada una tiene $(44+1)64+(64+1)32+(32+1)=4993$ parámetros. Se entrenaron 30 semillas (0–29) por tarea, seleccionando el estado final por validación. El costo de búsqueda es desigual: una configuración por modelo tradicional frente a 16 por red, más un piloto y 30 corridas finales por tarea. No se atribuye toda mejora exclusivamente a la arquitectura.

## 8. Resultados

**Tabla 6. PD en prueba, 30 semillas.**

| Métrica | Media | DE | Mejor | Peor |
|---|---:|---:|---:|---:|
| AUC | .675890 | .003977 | .682597 | .666551 |
| Gini | .351780 | .007955 | .365195 | .333101 |
| KS | .255456 | .006820 | .270420 | .240883 |
| Brier | .177289 | .000671 | .176344 | .178703 |
| LogLoss | .533379 | .002021 | .530336 | .538179 |
| Accuracy | .745836 | .000955 | .747981 | .743311 |
| Precision | .497935 | .096934 | .577821 | 0 |
| Recall | .046398 | .023717 | .086741 | 0 |
| F1 | .083345 | .040362 | .146815 | 0 |

*Fuente: resumen_pd.csv. Mejor y peor se definen por la dirección de cada métrica.*

**Tabla 7. LGD en prueba, 30 semillas.**

| Métrica | Media | DE | Mejor | Peor |
|---|---:|---:|---:|---:|
| MAE | .064379 | .002014 | .059705 | .067859 |
| RMSE | .082566 | .001120 | .080365 | .084628 |
| MSE | .006818 | .000185 | .006459 | .007162 |
| R² | -.365321 | .036977 | -.293299 | -.434139 |

*Fuente: resumen_lgd.csv.*

Las Tablas 6 y 7 muestran variabilidad entre inicializaciones, no incertidumbre poblacional. Las Figuras 7 y 8 ilustran la dispersión de AUC y RMSE.

![AUC semillas](../resultados/finales/boxplot_pd_AUC.png)

*Figura 7. Variabilidad de AUC. Fuente: elaboración propia.*

![RMSE semillas](../resultados/finales/boxplot_lgd_RMSE.png)

*Figura 8. Variabilidad de RMSE. Fuente: elaboración propia.*

**Tabla 8. Comparación en prueba de modelos seleccionados.**

| Métrica | Tradicional | MLP |
|---|---:|---:|
| AUC | .668961 | .679456 |
| Gini | .337923 | .358912 |
| KS | .245499 | .262815 |
| Brier | .179188 | .176371 |
| LogLoss | .541277 | .530336 |
| MAE LGD | .083362 | .065639 |
| RMSE LGD | .096461 | .082804 |
| R² LGD | -.863204 | -.372981 |

*Fuente: métricas de modelos finales y tradicionales; lineal recortada.*

La Tabla 8 evidencia una mejora de AUC de 0,010495 y de RMSE LGD de aproximadamente 14,16 %. El MAE LGD disminuyó 21,26 %. La media constante de entrenamiento obtuvo RMSE de 0,094929 en prueba, superando a la lineal recortada pero no a la red. La red PD tiene recall de 0,061648 al umbral 0,5: no debe confundirse AUC con capacidad de detectar todos los malos. Las Figuras 9–11 muestran discriminación, calibración y KS. La PD media predicha fue 23,57 % frente a 25,46 % observado, señal de subestimación agregada.

![ROC](../resultados/comparacion/01_comparacion_roc.png)

*Figura 9. Curvas ROC. Fuente: elaboración propia.*

![Calibración](../resultados/comparacion/02_comparacion_calibracion.png)

*Figura 10. Curvas de calibración. Fuente: elaboración propia.*

![KS](../resultados/comparacion/04_comparacion_ks.png)

*Figura 11. Comparación KS. Fuente: elaboración propia.*

La LGD observada en prueba tiene media 0,980747 y desviación 0,070680; la lineal predice media 0,917824 y desviación 0,020195, y la MLP 0,940451 y 0,017109. Las Figuras 12 y 13 muestran la concentración excesiva de predicciones y la dificultad para representar los extremos. La mejora de error no elimina el sesgo temporal.

![Distribución LGD](../resultados/comparacion/06_comparacion_distribucion_lgd.png)

*Figura 12. Distribución observada y predicha de LGD. Fuente: elaboración propia.*

![LGD real predicha](../resultados/comparacion/07_comparacion_real_predicha.png)

*Figura 13. LGD real frente a predicha. Fuente: elaboración propia.*

**Tabla 9. Presupuesto de entrenamiento registrado (segundos).**

| Etapa | PD | LGD |
|---|---:|---:|
| Tradicional | .79 | .13 |
| Piloto | 30.75 | 5.49 |
| Búsqueda | 654.44 | 245.58 |
| 30 semillas | 1689.77 | 237.96 |

*Fuente: registros de ejecución. Total aproximado 2864,92 s, sin incluir otras tareas.*

La Tabla 9 evidencia el costo adicional de las redes. La logística conserva una ventaja importante en simplicidad, tiempo e interpretación.

## 9. Scorecard e interpretabilidad

Se definen odds buenas:malas $O=(1-p)/p$, puntaje base 600 en $O_0=20$ y PDO=50. Si $S=A+B\ln O$, exigir $S(2O)-S(O)=50$ implica $B=50/\ln2=72.134752$. De $S(20)=600$ se obtiene $A=600-B\ln20=383.903595$. Por tanto,

$$S=383.903595+72.134752\ln((1-p)/p)=A-Bz.$$

La red produce el logit $z$; el puntaje se obtiene directamente de este o de la probabilidad equivalente. El puntaje visual se recorta a [300,850]; la inversión y el percentil utilizan el puntaje sin recorte. No existe una tabla aditiva fija de puntos por variable en esta MLP debido a las interacciones no lineales. Los cambios de puntos se calculan reevaluando perfiles: $\Delta S=-B[z(x')-z(x)]$. La Figura 14 presenta la distribución del puntaje.

![Scorecard](../resultados/comparacion/05_distribucion_scorecard.png)

*Figura 14. Distribución del puntaje crediticio. Fuente: elaboración propia.*

El percentil es $100(N_{<}+0.5N_=)/N$ sobre 163.541 registros de entrenamiento. Para interpretar las redes se aplicó importancia por permutación (Fisher et al., 2019): 10.000 casos de validación por tarea, 10 permutaciones por predictor original, midiendo el incremento de LogLoss o RMSE. Se permuta antes de codificar para conservar coherencia de categorías. Las Figuras 15 y 16 muestran las importancias.

![Importancia PD](../resultados/interpretabilidad/importancia_pd.png)

*Figura 15. Importancia por permutación PD. Fuente: elaboración propia.*

![Importancia LGD](../resultados/interpretabilidad/importancia_lgd.png)

*Figura 16. Importancia por permutación LGD. Fuente: elaboración propia.*

En PD destacan ingreso anual (incremento medio 0,022965), plazo (0,018800) y utilización rotativa (0,016194). En LGD destacan ingreso (0,000380) y cuentas abiertas (0,000190), con efectos pequeños. Importancias negativas pueden surgir por ruido o dependencia entre variables. La permutación mide dependencia predictiva, no dirección ni causalidad; la dirección se explora con las hipótesis y los escenarios.

## 10. Pérdida esperada y aplicación

Para un indicador de incumplimiento $D$, pérdida $L=D\cdot LGD\cdot EAD$. Con exposición fija condicionada al perfil, $E[L\mid x]=P(D=1\mid x)E[LGD\mid D=1,x]EAD$. Se aproxima EAD por monto solicitado, sin amortización futura ni horizonte fijo. La combinación es experimental porque la población LGD difiere de la definición PD.

La aplicación Streamlit local permite ingresar los 15 predictores. Para el perfil de ejemplo (USD 10.000, ingreso 50.000, dti 18, plazo 36 meses), PD=16,4066 %, LGD=93,9434 %, score=501,36, percentil=62,86 y EL=USD 1541,29. La Tabla 10 presenta escenarios obtenidos por reevaluación.

**Tabla 10. Escenarios contrafactuales del perfil de ejemplo.**

| Cambio | PD (%) | Score | Cambio EL (USD) |
|---|---:|---:|---:|
| Saldo y utilización rotativa −25 % | 14,3448 | 512,80 | −190,09 |
| DTI −20 % | 15,6120 | 505,62 | −76,29 |
| Monto a 8000 USD | 15,9370 | 503,86 | −341,87 |

*Fuente: prueba del motor crediticio.*

Los escenarios no garantizan resultados reales ni representan intervenciones causales. La [versión web estática](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/) utiliza JavaScript y exporta los pesos y sesgos de los modelos originales, los parámetros de preprocesamiento y los puntajes de referencia mediante `py src/exportar_web.py`. La inferencia se realiza en el navegador sin repetir entrenamientos. Se generaron cuatro perfiles de referencia con resultados de Python y el estudiante confirmó que las verificaciones locales fueron satisfactorias. Esta comprobación no equivale a una validación exhaustiva de todos los perfiles ni a una comprobación independiente del despliegue público. El video promocional sigue pendiente de publicación.

## 11. Reproducibilidad y discusión

El repositorio incluye datos procesados comprimidos, código de preparación, dependencias fijadas, modelos guardados, preprocesadores, semillas e historiales. En Windows CMD, con entorno Python 3.12 activo, `py main.py demo` verificó archivos y ejecutó pruebas en 31,08 s (7 de diciembre de 2026, después de limpiar el historial y registrar el informe); `py main.py app` inicia la aplicación. Los comandos `py main.py optimizar`, `py main.py experimentos`, `py main.py interpretar` y `py main.py comparar` reproducen las etapas correspondientes. La demostración usa modelos guardados y no equivale a repetir un entrenamiento. La configuración externa se implementó en `configuracion.json`: arquitectura, activaciones, optimizador, tasa de aprendizaje, regularización, batch size, épocas, paciencia, semillas y escala del scorecard. Los comandos `py main.py configuracion`, `py main.py optimizar --ver-config` y `py main.py experimentos --ver-config` verificaron los ajustes sin entrenar. Se conservaron las 16 configuraciones y las 30 semillas por tarea. Las opciones `--config` y `--salida` permiten ensayos separados; se debe utilizar una copia de la configuración y una carpeta nueva. Un cambio de escala requiere regenerar los puntajes de referencia. La demostración y las pruebas del scorecard y motor crediticio finalizaron correctamente; un entrenamiento personalizado completo y la clonación limpia en otra máquina siguen pendientes. El 7 de diciembre de 2026, antes de reorganizar el código, una clonación limpia en el mismo computador ejecutó la demo en 29,90 s, recuperó las 32 configuraciones y los 60 experimentos guardados, y pip check no detectó conflictos. La verificación de la nueva estructura queda pendiente.

Los resultados sugieren que la no linealidad aporta mejoras moderadas en PD y mayores en error absoluto LGD, a cambio de costo computacional y menor transparencia. La deriva temporal, la maduración desigual de préstamos, la selección de estados resueltos, la concentración de LGD y la ausencia de validación externa limitan el uso. No se evaluó equidad entre grupos ni se estableció un umbral operativo basado en costos. Se aprendió que el preprocesamiento temporal, la definición de objetivos, la calibración y la comparación con predictores constantes son tan importantes como la arquitectura. Las hipótesis se valoran según la Tabla 3; la antigüedad laboral no mostró la tendencia esperada.

## 12. Uso de IA y cacería de la alucinación

Se utilizó ChatGPT para proponer código, organizar experimentos, explicar ecuaciones y preparar documentación. Las ejecuciones locales, archivos de resultados y diccionario constituyen evidencia independiente de las propuestas. Los intercambios siguientes se recuperaron de la exportación textual de la conversación del trabajo 2. Los mensajes del usuario consistieron principalmente en salidas de terminal; se reproducen literalmente al final de esta sección, sin inventar preguntas. Se distingue un error de implementación confirmado, una afirmación de verificación insuficientemente acreditada y comprobaciones que no revelaron errores.

### 12.1. Hallazgo 1 — Código: agrupación inadecuada de moras

**Prompt literal:** mensaje de ejecución de `py preparar_datos.py` reproducido íntegramente en el registro A de la sección 12.4. A partir de este mensaje la IA propuso el análisis exploratorio.

**Respuesta relevante de la IA:** fragmento de la agrupación inicial, recuperado también de su explicación posterior en el paso 19:

```python
auxiliar["grupo"] = pd.qcut(
    auxiliar[variable],
    q=5,
    duplicates="drop"
)
```

**Sospecha:** al revisar la salida de la hipótesis H4 se observó un solo grupo, aunque la hipótesis exigía comparar diferentes cantidades de moras.

**Evidencia:** el intervalo `(-0.001, 29.0]` reunió 163.512 registros con tasa de 19,279319 %. La concentración de valores repetidos provocó la eliminación de límites de cuantiles. El programa terminó, pero la agrupación no permitía contrastar H4.

**Corrección:** se sustituyó la agrupación de `delinq_2yrs` por intervalos explícitos:

```python
auxiliar["grupo"] = pd.cut(
    auxiliar[variable],
    bins=[-np.inf, 0, 1, 2, np.inf],
    labels=["0", "1", "2", "3 o mas"]
)
```

Las tasas corregidas fueron 19,0574 %, 20,1419 %, 21,3855 % y 22,7193 %, respectivamente. La evidencia se conserva en `analisis_hipotesis.csv`, la Figura 2 y el commit `3a467f3`.

**Lección:** comprobar la cardinalidad efectiva y el tamaño de los grupos antes de interpretar cuantiles. Una ejecución sin excepciones no garantiza una metodología adecuada.

### 12.2. Hallazgo 2 — Datos del mundo real: verificación de fuente insuficientemente acreditada

**Prompt literal:** mensaje con el archivo `LCDataDictionary.xlsx` y las salidas de inspección y comprobación de dependencias, reproducido en el registro B de la sección 12.4.

**Respuesta literal de la IA:** «He revisado el archivo LCDataDictionary.xlsx, específicamente la hoja LoanStats.» Más adelante afirmó: «El diccionario confirma las siguientes definiciones:».

**Sospecha:** la salida de inspección mostraba solo las primeras cinco filas de cada hoja, no todas las definiciones utilizadas para LGD. Aunque el Excel sí estaba adjunto, la conversación no acredita una lectura completa en ese momento. Por ello no se puede afirmar que la IA no tuviera acceso al archivo ni que las definiciones fueran falsas.

**Evidencia y corrección:** se ejecutó posteriormente una consulta explícita de las filas pertinentes:

```text
py -c "import pandas as pd; d=pd.read_excel('datos/originales/LCDataDictionary.xlsx',sheet_name='LoanStats'); print(d[d.iloc[:,0].astype(str).str.strip().isin(['funded_amnt','total_rec_prncp','recoveries','collection_recovery_fee','loan_amnt','term','delinq_2yrs','loan_status','issue_d','earliest_cr_line'])].to_string(index=False))"
```

La consulta confirmó, entre otras, las definiciones literales `Principal received to date`, `post charge off gross recovery` y `post charge off collection fee`. La IA reconoció posteriormente: «Anteriormente afirmé haber revisado la hoja LoanStats del diccionario cuando todavía no disponía de todas las definiciones necesarias. Esa afirmación no estaba respaldada por una inspección completa.» El hallazgo se refiere a la acreditación de la consulta, no a una falsedad demostrada del significado de las variables.

**Lección:** consultar y conservar las filas originales antes de atribuir definiciones a una fuente. El diccionario tampoco garantiza que el principal recibido corresponda al instante de incumplimiento; la EAD histórica sigue siendo una aproximación.

### 12.3. Verificaciones adicionales y resultados

El enunciado permite documentar verificaciones cuando no se encuentran cinco hallazgos genuinos. Las siguientes comprobaciones no se contabilizan como errores de la IA:

- **Matemáticas — scorecard:** `py scorecard.py` verificó factor 72,13475204444818 y offset 383,9035952556319. Para PD de 10 %, el puntaje fue 542,3998; para PD de 90 %, 225,4073 sin recorte y 300 con recorte. Se comprobó la duplicación de odds, la inversión del puntaje sin recorte y un percentil de prueba de 70. Las pruebas finalizaron correctamente.
- **Matemáticas — pérdida esperada:** para PD de 0,2, LGD de 0,9 y EAD de 10.000, el producto es 1.800. La salida de la prueba fue 1800,0000000000002, diferencia atribuible a representación de punto flotante. No se detectó error en el producto.
- **Código — métricas:** `py metricas.py` produjo AUC, Gini y KS de 1, Brier de 0,025 y LogLoss de 0,164252 en el ejemplo de clasificación; en regresión exacta produjo MAE, RMSE y MSE de 0 y R² de 1. Estas pruebas son comprobaciones de casos particulares, no una garantía de corrección universal.
- **Código — preprocesamiento y persistencia:** se verificaron 44 entradas por tarea, ausencia de NaN e infinitos en las matrices transformadas y concordancia de predicciones después de recargar los modelos del piloto.
- **Conceptos y datos — disponibilidad temporal:** la consulta de `loan_amnt` confirmó que el monto registrado puede incorporar reducciones del departamento de crédito. La propuesta inicial ya mencionaba dichos ajustes; por tanto no se clasifica como una alucinación independiente. El caso de uso se restringió a condiciones propuestas y se explicitó la aproximación temporal en las secciones 2 y 3.

No se alcanzaron cinco errores genuinos demostrados. Se reporta un error confirmado y una deficiencia de acreditación de fuente, junto con verificaciones de matemáticas, código y conceptos, sin presentar las verificaciones exitosas como fallos.

### 12.4. Registro literal de los mensajes utilizados

Los siguientes bloques conservan los mensajes de entrada recuperados de la exportación textual. Los nombres de archivos y salidas de terminal son parte del intercambio original.

**Registro A — Entrada previa a la propuesta del análisis exploratorio.**

```text
(.venv) D:\Unal\trabajo_redes_tabulares>py preparar_datos.py
Registros originales: 887379

DATOS DE CLASIFICACION
Registros: 268530
pd_objetivo         0      1     All
particion                           
entrenamiento  132014  31527  163541
prueba          22984   7851   30835
validacion      54713  19441   74154
All            209711  58819  268530

Tasa de incumplimiento por particion:
particion
entrenamiento    0.192777
prueba           0.254613
validacion       0.262171
Name: pd_objetivo, dtype: float64

DATOS DE REGRESION
Registros iniciales: 46009
Registros validos: 46009
LGD fuera de rango antes del recorte: 38

Distribucion por particion:
particion
entrenamiento    29255
validacion       13981
prueba            2773
Name: count, dtype: int64

Estadisticas LGD:
count    46009.000000
mean         0.929627
std          0.098287
min          0.000000
25%          0.859686
50%          0.981310
75%          1.000000
max          1.000000
Name: lgd_objetivo, dtype: float64

LGD media por particion:
particion
entrenamiento    0.917363
prueba           0.980747
validacion       0.945151
Name: lgd_objetivo, dtype: float64

Valores faltantes PD:
loan_amnt                0.000
annual_inc               0.001
dti                      0.000
delinq_2yrs              0.011
inq_last_6mths           0.011
open_acc                 0.011
pub_rec                  0.011
revol_bal                0.000
revol_util               0.093
total_acc                0.011
term                     0.000
emp_length               3.992
home_ownership           0.000
purpose                  0.000
antiguedad_crediticia    0.011
dtype: float64

ARCHIVOS GENERADOS:
datos_lgd.csv.gz 1.78 MB
datos_pd.csv.gz 5.95 MB
metadatos.json 0.00 MB

PREPARACION FINALIZADA
```

**Registro B — Entrada previa a la afirmación sobre LoanStats.**

```text
LCDataDictionary.xlsx
Spreadsheet
(.venv) D:\Unal\trabajo_redes_tabulares>py inspeccionar_datos.py
======================================================================
INSPECCION INICIAL DEL CONJUNTO DE DATOS
======================================================================

Numero de variables: 74

COLUMNAS DISPONIBLES:
  1. id
  2. member_id
  3. loan_amnt
  4. funded_amnt
  5. funded_amnt_inv
  6. term
  7. int_rate
  8. installment
  9. grade
 10. sub_grade
 11. emp_title
 12. emp_length
 13. home_ownership
 14. annual_inc
 15. verification_status
 16. issue_d
 17. loan_status
 18. pymnt_plan
 19. url
 20. desc
 21. purpose
 22. title
 23. zip_code
 24. addr_state
 25. dti
 26. delinq_2yrs
 27. earliest_cr_line
 28. inq_last_6mths
 29. mths_since_last_delinq
 30. mths_since_last_record
 31. open_acc
 32. pub_rec
 33. revol_bal
 34. revol_util
 35. total_acc
 36. initial_list_status
 37. out_prncp
 38. out_prncp_inv
 39. total_pymnt
 40. total_pymnt_inv
 41. total_rec_prncp
 42. total_rec_int
 43. total_rec_late_fee
 44. recoveries
 45. collection_recovery_fee
 46. last_pymnt_d
 47. last_pymnt_amnt
 48. next_pymnt_d
 49. last_credit_pull_d
 50. collections_12_mths_ex_med
 51. mths_since_last_major_derog
 52. policy_code
 53. application_type
 54. annual_inc_joint
 55. dti_joint
 56. verification_status_joint
 57. acc_now_delinq
 58. tot_coll_amt
 59. tot_cur_bal
 60. open_acc_6m
 61. open_il_6m
 62. open_il_12m
 63. open_il_24m
 64. mths_since_rcnt_il
 65. total_bal_il
 66. il_util
 67. open_rv_12m
 68. open_rv_24m
 69. max_bal_bc
 70. all_util
 71. total_rev_hi_lim
 72. inq_fi
 73. total_cu_tl
 74. inq_last_12m

Procesando archivo por bloques...
Bloque 1: 50,000 registros acumulados
Bloque 2: 100,000 registros acumulados
Bloque 3: 150,000 registros acumulados
Bloque 4: 200,000 registros acumulados
Bloque 5: 250,000 registros acumulados
Bloque 6: 300,000 registros acumulados
Bloque 7: 350,000 registros acumulados
Bloque 8: 400,000 registros acumulados
Bloque 9: 450,000 registros acumulados
Bloque 10: 500,000 registros acumulados
Bloque 11: 550,000 registros acumulados
Bloque 12: 600,000 registros acumulados
Bloque 13: 650,000 registros acumulados
Bloque 14: 700,000 registros acumulados
Bloque 15: 750,000 registros acumulados
Bloque 16: 800,000 registros acumulados
Bloque 17: 850,000 registros acumulados
Bloque 18: 887,379 registros acumulados

TOTAL DE REGISTROS: 887379

DISTRIBUCION DE LOAN_STATUS:
loan_status
Current                                                601779
Fully Paid                                             207723
Charged Off                                             45248
Late (31-120 days)                                      11591
Issued                                                   8460
In Grace Period                                          6253
Late (16-30 days)                                        2357
Does not meet the credit policy. Status:Fully Paid       1988
Default                                                  1219
Does not meet the credit policy. Status:Charged Off       761

PERIODO DE ORIGINACION:
Primera fecha: 2007-06-01 00:00:00
Ultima fecha: 2015-12-01 00:00:00

20 VARIABLES CON MAS VALORES FALTANTES:
                   variable  faltantes  porcentaje_faltantes
                  dti_joint     886870             99.942640
           annual_inc_joint     886868             99.942415
  verification_status_joint     886868             99.942415
                    il_util     868762             97.902024
         mths_since_rcnt_il     866569             97.654892
                     inq_fi     866007             97.591559
                open_rv_24m     866007             97.591559
                open_acc_6m     866007             97.591559
                   all_util     866007             97.591559
               inq_last_12m     866007             97.591559
                total_cu_tl     866007             97.591559
                open_il_12m     866007             97.591559
                 max_bal_bc     866007             97.591559
                 open_il_6m     866007             97.591559
                open_il_24m     866007             97.591559
                open_rv_12m     866007             97.591559
               total_bal_il     866007             97.591559
                       desc     761353             85.797951
     mths_since_last_record     750326             84.555303
mths_since_last_major_derog     665676             75.015974

HOJAS DEL DICCIONARIO:
D:\Unal\trabajo_redes_tabulares\.venv\Lib\site-packages\openpyxl\worksheet\_reader.py:329: UserWarning: Unknown extension is not supported and will be removed
  warn(msg)

Hoja: LoanStats
Dimensiones: (80, 2)
Columnas: ['LoanStatNew', 'Description']
            LoanStatNew                                                                                          Description
             addr_state                                           The state provided by the borrower in the loan application
             annual_inc                        The self-reported annual income provided by the borrower during registration.
       annual_inc_joint            The combined self-reported annual income provided by the co-borrowers during registration
       application_type Indicates whether the loan is an individual application or a joint application with two co-borrowers
collection_recovery_fee                                                                       post charge off collection fee
D:\Unal\trabajo_redes_tabulares\.venv\Lib\site-packages\openpyxl\worksheet\_reader.py:329: UserWarning: Unknown extension is not supported and will be removed
  warn(msg)

Hoja: browseNotes
Dimensiones: (108, 2)
Columnas: ['BrowseNotesFile', 'Description']
  BrowseNotesFile                                                                               Description
          acceptD                                           The date which the borrower accepted  the offer
     accNowDelinq                           The number of accounts on which the borrower is now delinquent.
accOpenPast24Mths                                                Number of trades opened in past 24 months.
        addrState                                The state provided by the borrower in the loan application
 annual_inc_joint The combined self-reported annual income provided by the co-borrowers during registration
D:\Unal\trabajo_redes_tabulares\.venv\Lib\site-packages\openpyxl\worksheet\_reader.py:329: UserWarning: Unknown extension is not supported and will be removed
  warn(msg)

Hoja: RejectStats
Dimensiones: (9, 2)
Columnas: ['RejectStats File', 'Description']
    RejectStats File                                                                                                                                                                                              Description
    Amount Requested                                                                                                                                                               The total amount requested by the borrower
    Application Date                                                                                                                                                                     The date which the borrower applied 
          Loan Title                                                                                                                                                                  The loan title provided by the borrower
          Risk_Score                          For applications prior to November 5, 2013 the risk score is the borrower's FICO score. For applications after November 5, 2013 the risk score is the borrower's Vantage score.
Debt-To-Income Ratio A ratio calculated using the borrower’s total monthly debt payments on the total debt obligations, excluding mortgage and the requested LC loan, divided by the borrower’s self-reported monthly income.

Archivos generados en:
D:\Unal\trabajo_redes_tabulares\resultados\inspeccion

INSPECCION FINALIZADA CORRECTAMENTE

(.venv) D:\Unal\trabajo_redes_tabulares>d:\Unal\trabajo_redes_tabulares\.venv\Scripts\activate.bat

(.venv) D:\Unal\trabajo_redes_tabulares>py -m pip check
No broken requirements found.
```

## 13. Conclusiones

La MLP mejora las métricas seleccionadas frente a los modelos tradicionales en las particiones estudiadas, pero no alcanza evidencia suficiente para automatizar decisiones crediticias. La evaluación con 30 semillas muestra que la mejora debe juzgarse junto con variabilidad, presupuesto y calibración. El puntaje traduce el riesgo estimado a una escala comprensible; la aplicación permite examinar escenarios y pérdida esperada con advertencias explícitas. El proyecto es un prototipo académico reproducible localmente, no una herramienta financiera validada.

## Referencias

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3. https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010

Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research, 20*(177), 1–81. https://jmlr.org/papers/v20/18-760.html

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org/

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*. https://arxiv.org/abs/1412.6980

ranadeep. (s. f.). *Credit Risk Analysis* [Conjunto de datos y diccionario LCDataDictionary.xlsx]. Kaggle. https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
