import streamlit as st
from data_analysis import AgenticAiAnalysis
from IPython.display import Image,display

bot = AgenticAiAnalysis()
app = bot()

st.write(display(Image(app.get_graph().draw_mermaid_png())))


