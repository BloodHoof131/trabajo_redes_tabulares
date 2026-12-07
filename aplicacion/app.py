
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(BASE / "src")
)

from motor_crediticio import (
    evaluar_solicitud,
    generar_contrafactuales
)

st.set_page_config(
    page_title="CreditRisk AI",
    page_icon="📊",
    layout="wide"
)

st.title("CreditRisk AI")

st.subheader(
    "Evaluación de riesgo crediticio "
    "mediante redes neuronales"
)

st.caption(
    "Universidad Nacional de Colombia - "
    "Sede Medellín | "
    "Redes neuronales y algoritmos bioinspirados"
)

st.info(
    "Aplicación académica basada en datos "
    "históricos de Lending Club. "
    "No constituye una decisión real de crédito."
)

VIVIENDA = {
    "Arrendada": "RENT",
    "Propia": "OWN",
    "Hipotecada": "MORTGAGE",
    "Otra": "OTHER",
    "Ninguna": "NONE"
}

PROPOSITOS = {
    "Consolidación de deudas":
        "debt_consolidation",
    "Tarjeta de crédito":
        "credit_card",
    "Vehículo":
        "car",
    "Mejoramiento de vivienda":
        "home_improvement",
    "Compra importante":
        "major_purchase",
    "Negocio pequeño":
        "small_business",
    "Gastos médicos":
        "medical",
    "Mudanza":
        "moving",
    "Vacaciones":
        "vacation",
    "Boda":
        "wedding",
    "Vivienda":
        "house",
    "Educación":
        "educational",
    "Energía renovable":
        "renewable_energy",
    "Otro":
        "other"
}

EMPLEO = {
    "Menos de un año": "< 1 year",
    "1 año": "1 year",
    **{
        f"{i} años": f"{i} years"
        for i in range(2, 10)
    },
    "10 años o más": "10+ years",
    "Desconocido": "Desconocido"
}

with st.form("solicitud"):

    st.header("1. Perfil del solicitante")

    izquierda, derecha = st.columns(2)

    with izquierda:

        ingreso = st.number_input(
            "Ingreso anual (USD)",
            min_value=1.0,
            value=50000.0,
            step=1000.0
        )

        monto = st.number_input(
            "Monto solicitado (USD)",
            min_value=500.0,
            max_value=35000.0,
            value=10000.0,
            step=500.0
        )

        plazo = st.selectbox(
            "Plazo del préstamo",
            [36, 60]
        )

        empleo = st.selectbox(
            "Antigüedad laboral",
            list(EMPLEO),
            index=5
        )

        vivienda = st.selectbox(
            "Tipo de vivienda",
            list(VIVIENDA)
        )

        proposito = st.selectbox(
            "Propósito del préstamo",
            list(PROPOSITOS)
        )

        dti = st.number_input(
            "Relación deuda-ingreso (%)",
            min_value=0.0,
            max_value=100.0,
            value=18.0
        )

    with derecha:

        moras = st.number_input(
            "Moras de 30 días o más en 2 años",
            min_value=0,
            value=0
        )

        consultas = st.number_input(
            "Consultas crediticias en 6 meses",
            min_value=0,
            value=1
        )

        abiertas = st.number_input(
            "Cuentas abiertas",
            min_value=0,
            value=8
        )

        registros = st.number_input(
            "Registros públicos",
            min_value=0,
            value=0
        )

        saldo = st.number_input(
            "Saldo de crédito rotativo (USD)",
            min_value=0.0,
            value=5000.0
        )

        utilizacion = st.number_input(
            "Utilización de crédito rotativo (%)",
            min_value=0.0,
            value=40.0
        )

        cuentas = st.number_input(
            "Total de cuentas crediticias",
            min_value=0,
            value=15
        )

        antiguedad = st.number_input(
            "Antigüedad crediticia (meses)",
            min_value=0,
            value=120
        )

    enviado = st.form_submit_button(
        "Evaluar solicitud",
        type="primary",
        use_container_width=True
    )

if enviado:

    perfil = {
        "loan_amnt": monto,
        "annual_inc": ingreso,
        "dti": dti,
        "delinq_2yrs": moras,
        "inq_last_6mths": consultas,
        "open_acc": abiertas,
        "pub_rec": registros,
        "revol_bal": saldo,
        "revol_util": utilizacion,
        "total_acc": cuentas,
        "antiguedad_crediticia": antiguedad,
        "term": f"{plazo} months",
        "emp_length": EMPLEO[empleo],
        "home_ownership": VIVIENDA[vivienda],
        "purpose": PROPOSITOS[proposito]
    }

    try:

        resultado = evaluar_solicitud(
            perfil
        )

        escenarios = generar_contrafactuales(
            perfil
        )

        st.session_state["resultado"] = resultado
        st.session_state["escenarios"] = escenarios

    except Exception as error:

        st.session_state.pop(
            "resultado",
            None
        )

        st.session_state.pop(
            "escenarios",
            None
        )

        st.error(str(error))

if "resultado" in st.session_state:

    resultado = st.session_state[
        "resultado"
    ]

    escenarios = st.session_state[
        "escenarios"
    ]

    st.divider()

    st.header("2. Resultados de riesgo")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Puntaje crediticio",
        f"{resultado['score']:.0f} / 850"
    )

    c2.metric(
        "Probabilidad de incumplimiento",
        f"{resultado['pd']:.2%}"
    )

    c3.metric(
        "Pérdida dado el incumplimiento",
        f"{resultado['lgd']:.2%}"
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Percentil crediticio",
        f"{resultado['percentil']:.2f}"
    )

    c5.metric(
        "Exposición estimada",
        f"${resultado['ead']:,.2f}"
    )

    c6.metric(
        "Pérdida esperada",
        f"${resultado['el']:,.2f}"
    )

    st.progress(
        resultado["percentil"] / 100
    )

    st.caption(
        f"El puntaje se encuentra en el percentil "
        f"{resultado['percentil']:.2f} respecto "
        "a los 163.541 préstamos de referencia "
        "del conjunto de entrenamiento PD."
    )

    st.latex(
        r"EL=PD\times LGD\times EAD"
    )

    st.latex(
        rf"EL={resultado['pd']:.4f}"
        rf"\times {resultado['lgd']:.4f}"
        rf"\times {resultado['ead']:.2f}"
    )

    st.divider()

    st.header("3. Escenarios contrafactuales")

    st.write(
        "Se modifican determinadas características "
        "del perfil para observar cómo cambian "
        "las predicciones de los modelos."
    )

    filas = []

    for escenario in escenarios:

        filas.append({
            "Escenario": escenario["escenario"],
            "PD (%)": escenario["pd"] * 100,
            "LGD (%)": escenario["lgd"] * 100,
            "Score": escenario["score"],
            "Cambio PD (pp)":
                escenario["delta_pd"] * 100,
            "Cambio score sin recorte":
                escenario["delta_score"],
            "EL (USD)": escenario["el"],
            "Cambio EL (USD)":
                escenario["delta_el"]
        })

    if filas:

        tabla = pd.DataFrame(filas)

        st.dataframe(
            tabla.round(3),
            use_container_width=True,
            hide_index=True
        )

        grafica = pd.DataFrame({
            "Escenario": [
                "Perfil original",
                *[
                    e["escenario"]
                    for e in escenarios
                ]
            ],
            "PD (%)": [
                resultado["pd"] * 100,
                *[
                    e["pd"] * 100
                    for e in escenarios
                ]
            ]
        })

        st.bar_chart(
            grafica.set_index("Escenario")
        )

        for escenario in escenarios:

            with st.expander(
                escenario["escenario"]
            ):

                st.write(
                    "Variables modificadas:",
                    escenario["cambios"]
                )

                st.metric(
                    "Nuevo puntaje",
                    f"{escenario['score']:.0f}"
                )

                st.metric(
                    "Nueva PD",
                    f"{escenario['pd']:.2%}"
                )

                st.metric(
                    "Nueva pérdida esperada",
                    f"${escenario['el']:,.2f}"
                )

    else:

        st.write(
            "No hay escenarios disponibles "
            "para este perfil."
        )

    st.warning(
        "Los escenarios son simulaciones del modelo, "
        "no efectos causales ni recomendaciones "
        "financieras garantizadas. Los cambios "
        "pueden requerir ajustar otras variables "
        "del perfil."
    )

st.divider()

st.header("4. Información del modelo")

with st.expander(
    "Arquitecturas y resultados experimentales"
):

    st.write(
        "Ambas redes utilizan 44 entradas "
        "transformadas, dos capas ocultas "
        "de 64 y 32 neuronas, y 4.993 "
        "parámetros entrenables."
    )

    st.write(
        "PD: configuración C10, semilla 24."
    )

    st.write(
        "LGD: configuración C08, semilla 27."
    )

    st.table(
        pd.DataFrame({
            "Modelo": ["PD", "LGD"],
            "Métrica": ["AUC", "RMSE"],
            "Resultado en prueba": [
                0.679456,
                0.082804
            ]
        })
    )

with st.expander("Limitaciones"):

    st.markdown(
        """
        - Datos históricos de 2007 a 2015.
        - Capacidad discriminatoria moderada.
        - PD sin horizonte temporal fijo.
        - LGD construida mediante una aproximación.
        - EAD aproximada por el monto solicitado.
        - No se ha validado para decisiones reales.
        - Los perfiles extremos pueden estar fuera
          de la distribución de entrenamiento.
        - El monto registrado históricamente puede
          incluir ajustes del departamento de crédito.
        """
    )

st.subheader("Recursos del proyecto")

st.markdown(
    "[Blog del proyecto](https://bloodhoof131.github.io/trabajo_redes_tabulares/) | "
    "[Informe técnico](https://bloodhoof131.github.io/trabajo_redes_tabulares/informe/informe_tecnico.html) | "
    "[Aplicación pública](https://bloodhoof131.github.io/trabajo_redes_tabulares/aplicacion_web/) | "
    "[Repositorio](https://github.com/BloodHoof131/trabajo_redes_tabulares)"
)

st.caption("Video promocional: pendiente de publicación.")

st.markdown(
    "[Dataset Lending Club](https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset)"
)

st.caption(
    "Desarrollado por Brayan Laverde Florez | "
    "Universidad Nacional de Colombia | 2026"
)