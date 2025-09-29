import operator
from typing import Optional, Literal, Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph

class State(TypedDict):
    name: str
    age: int
    msg: Annotated[list[str], Optional, operator.add]  # Optional field with default None

def greet(state: State) -> State:
    state['msg'] = [f"Hello, {state['name']}! You are {state['age']} years old."]
    return state

def vote(state: State) -> State:
    state['msg'] = [f"{state['name']}, you are eligible to vote."]
    return state

def cant_vote(state: State) -> State:
    state['msg'] = [f"Sorry {state['name']}, you are not eligible to vote."]
    return state

def is_eligible_to_vote(state: State) -> Literal["yes", "no"]:
    if state['age'] >= 18:
        return "yes"
    else:
        return "no"

graph = StateGraph(State)

graph.add_node("greet", greet)
graph.add_node("vote", vote)
graph.add_node("cant_vote", cant_vote)

graph.add_edge(START, "greet")
graph.add_conditional_edges("greet", is_eligible_to_vote, {"yes": "vote", "no": "cant_vote"})
graph.add_edge("vote", END)
graph.add_edge("cant_vote", END)

graph_builder = graph.compile()

st.set_page_config(page_title="LangGraph Hello World", layout="wide")
st.title("LangGraph Hello World")
name = st.text_input("Enter your name", "Nitish")
age = st.number_input("Enter your age", min_value=0, max_value=120, value=18, step=1)

if st.button("Run Graph"):
    with st.spinner("Running the graph..."):
        res = graph_builder.invoke({"name": name, "age": age})
        st.markdown("### This is your graph:")
        components.html(get_graph(graph_builder), height=400)
    st.markdown(f"**{res['msg'][0]}**")
    if res['msg'][1].lower().startswith("sorry"):
        st.warning(res['msg'][1])
    else:
        st.success(res['msg'][1])
