import plotly.express as px
import pandas as pd

# Organizamos tus datos
data = [
    dict(Evento="Covid Crash", Inicio='2020-02-01', Fin='2020-03-31', Tipo="Market Stress"),
    dict(Evento="2022 Bear Market", Inicio='2022-01-01', Fin='2022-10-31', Tipo="Market Stress"),
    dict(Evento="US-China Trade Tensions", Inicio='2019-05-01', Fin='2019-12-31', Tipo="Geopolitics"),
    dict(Evento="AI-driven Rally", Inicio='2023-05-01', Fin='2024-12-31', Tipo="Tech"),
    dict(Evento="SVB & Banking Crisis", Inicio='2023-03-01', Fin='2023-04-01', Tipo="Banking"),
    dict(Evento="Fed First Hike", Inicio='2022-03-15', Fin='2022-03-16', Tipo="Monetary"),
    dict(Evento="Elecciones 2024", Inicio='2024-11-05', Fin='2024-11-06', Tipo="Politics")
]

df = pd.DataFrame(data)

# Creamos el diagrama de Gantt/Timeline
fig = px.timeline(df, x_start="Inicio", x_end="Fin", y="Tipo", color="Tipo", hover_name="Evento")
fig.update_yaxes(autorange="reversed") 
fig.update_layout(title="Línea de Tiempo: Eventos Clave USA", xaxis_title="Año", yaxis_title="Categoría")
fig.show()