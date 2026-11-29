from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st
from groq import APIError, Groq

st.set_page_config(page_title="Mantenimiento predictivo", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(Path(__file__).with_name("modelo_mantenimiento.pkl"))


def generar_dictamen(clave, lectura, estado, folio):
    cliente = Groq(api_key=clave, timeout=18, max_retries=1)
    modelos = sorted(
        (m.id for m in cliente.models.list().data
         if any(f in m.id.lower() for f in ("llama", "gpt-oss", "qwen"))
         and not any(f in m.id.lower() for f in ("guard", "safety", "embed"))),
        key=lambda nombre: ("llama" not in nombre.lower(), nombre),
    )
    formato = (
        "Escribe un dictamen breve de monitoreo de rutina." if estado == 0 else
        "Escribe una orden en Markdown con el folio indicado, diagnóstico, "
        "exactamente tres acciones técnicas y una sección de EPP. "
        "Para estado 2, indica paro conforme al protocolo de la planta y aviso "
        "inmediato al responsable. Reserva toda intervención a personal autorizado."
    )
    for modelo in modelos:
        try:
            respuesta = cliente.chat.completions.create(
                model=modelo,
                messages=[
                    {"role": "system", "content": "Eres el Jefe de Mantenimiento Industrial. "
                     "Redacta en español para una simulación académica. No inventes "
                     "causas confirmadas ni instrucciones para intervenir equipos energizados."},
                    {"role": "user", "content": f"{formato} Folio: {folio}. "
                     f"Estado ML: {estado}. Lecturas: {lectura}."},
                ],
                temperature=0.25,
            )
            informe = respuesta.choices[0].message.content
            if informe:
                return informe
        except APIError as error:
            if getattr(error, "status_code", None) not in (400, 404):
                raise
    raise ValueError("Sin modelo de chat compatible.")


st.title("Mantenimiento predictivo")
st.caption("Laboratorio de telemetría industrial · Datos simulados")
try:
    modelo = cargar_modelo()
except FileNotFoundError:
    st.error("Falta modelo_mantenimiento.pkl. Ejecuta python entrenar.py antes de iniciar.")
    st.stop()

sensores = [
    ("temperatura_c", "Temperatura", "°C", 60.0, 0.1),
    ("vibracion_mms", "Vibración", "mm/s", 1.5, 0.1),
    ("horas_operacion", "Operación", "h", 300, 1),
    ("presion_psi", "Presión", "PSI", 92.0, 0.1),
]
st.sidebar.header("Lecturas de sensores")
lectura = {}
for columna, (clave, nombre, unidad, inicial, paso) in zip(st.columns(4), sensores):
    valor = st.sidebar.number_input(f"{nombre} ({unidad})", value=inicial, step=paso)
    lectura[clave] = valor
    columna.metric(nombre, f"{valor:g} {unidad}")

muestra = pd.DataFrame([lectura])
estado = int(modelo.predict(muestra)[0])
probs = dict(zip(modelo.classes_, modelo.predict_proba(muestra)[0]))
etiquetas = ["Operación normal", "Mantenimiento preventivo", "Fallo crítico"]
(st.success, st.warning, st.error)[estado](f"{etiquetas[estado]} · Probabilidad del modelo {probs[estado]:.1%}")
firma = tuple(lectura.values())
if st.button("Generar dictamen" if estado == 0 else "Generar orden de trabajo"):
    st.session_state.pop("informe", None)
    try:
        clave = st.secrets["GROQ_API_KEY"]
        with st.spinner("Consultando a Groq…"):
            informe = generar_dictamen(clave, lectura, estado, "OT-" + uuid4().hex[:8].upper())
        st.session_state.informe = (firma, informe)
    except (FileNotFoundError, KeyError):
        st.info("Configura GROQ_API_KEY en los secretos de Streamlit para generar el documento.")
    except (APIError, ValueError):
        st.warning("Groq no pudo generar el documento. Revisa la clave o la cuota e inténtalo de nuevo.")
if "informe" in st.session_state and st.session_state.informe[0] == firma:
    st.markdown(st.session_state.informe[1])
