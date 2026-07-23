from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.env.task_generator import generate_tasks
from src.baseline.ortools_solver import solve

st.set_page_config(page_title="AstraFlow", page_icon="🛰️", layout="wide")
st.markdown("<style>.stApp{background:#08111f;color:#e7efff}.metric{background:#10203a}</style>",unsafe_allow_html=True)
st.title("🛰️ AstraFlow")
st.caption("Autonomous satellite scheduling — RL versus constraint optimization")
with st.sidebar:
    st.header("Scenario")
    count=st.slider("Number of tasks",5,60,20); battery=st.slider("Battery capacity",20,200,100); bandwidth=st.slider("Bandwidth capacity",20,200,100); difficulty=st.select_slider("Difficulty",options=["easy","medium","hard"],value="medium")
    run=st.button("Run OR-Tools",type="primary",use_container_width=True)
if run:
    tasks=generate_tasks(count,120,difficulty,42); result=solve(tasks,battery,bandwidth); schedule=result["schedule"]
    a,b,c=st.columns(3); a.metric("Priority reward",result["reward"]); b.metric("Runtime",f"{result['runtime']*1000:.1f} ms"); c.metric("Tasks scheduled",f"{len(schedule)}/{count}")
    frame=pd.DataFrame([t.as_dict() for t in schedule]);
    if not frame.empty:
        fig=px.timeline(frame,x_start="start",x_end="end",y="id",color="priority",title="Observation schedule"); fig.update_yaxes(autorange="reversed"); st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download schedule CSV",frame.to_csv(index=False),"schedule.csv","text/csv")
else: st.info("Set scenario constraints and run the OR-Tools baseline. Train PPO/DQN with the CLI, then use evaluation comparison.")
