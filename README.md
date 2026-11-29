# Mantenimiento predictivo industrial

Con Python 3.11 o 3.12, desde esta carpeta:

```sh
python -m pip install -r requirements.txt
python entrenar.py
python -m streamlit run app.py
```

Guarda la captura de la terminal cuando aparezca el Accuracy. El entrenamiento usa 30 lecturas simuladas, 24 para entrenamiento y 6 para evaluación. La métrica describe este conjunto didáctico.

Para activar el informe configura `GROQ_API_KEY = "tu_clave"` en `.streamlit/secrets.toml` localmente, o en Secrets de la aplicación en Streamlit Community Cloud. Mantén la clave fuera del repositorio.

## Comprobaciones

| Temperatura °C | Vibración mm/s | Horas | Presión PSI | Resultado esperado |
|---:|---:|---:|---:|---|
|60|1.5|300|92|Verde y dictamen de rutina|
|80|4.5|2000|116|Amarillo y orden preventiva|
|98|8.8|4000|146|Rojo y orden urgente|

En el escenario preventivo o crítico, pulsa **Generar orden de trabajo** y captura el resultado de Groq. La interfaz lee el modelo exportado, de modo que puede iniciarse sin el CSV. Con una clave inválida, el diagnóstico debe permanecer visible después de solicitar el documento.

## Entrega

Sube los archivos del proyecto y el modelo obtenido a GitHub. En Streamlit Community Cloud selecciona ese repositorio, la rama correspondiente y `app.py`. Usa la misma versión de Python que durante el entrenamiento. Entrega ambos enlaces y las dos capturas.
