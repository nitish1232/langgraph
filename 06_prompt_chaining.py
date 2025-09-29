from typing import Optional, Literal
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
import streamlit as st
from get_graph import get_graph
import streamlit.components.v1 as components


llm = ChatOpenAI(model="gpt-4o", api_key="your-key")
st.set_page_config(page_title="LangGraph Prompt Chaining", layout="wide")
st.title("LangGraph Prompt Chaining")

class State(BaseModel):
    topic: str
    story: Optional[str] = None
    improved: Optional[str] = None
    finalized: Optional[str] = None

def generate(state: State) -> State:
    story = llm.invoke(f"Write a one sentence story about the topic: {state.topic}")
    state.story = story.content
    st.markdown("### Generated Story:")
    st.write(state.story)
    return state

def improve(state: State) -> State:
    improved = llm.invoke(f"Improve the following story with little more details: {state.story}")
    state.improved = improved.content
    st.markdown("### With little improvising:")
    st.write(state.improved)
    return state

def finalize(state: State) -> State:
    finalized = llm.invoke(f"Make the following story more interesting with a surprising twist: {state.improved}")
    state.finalized = finalized.content
    st.markdown("## Final Story:")
    st.write(state.finalized)
    return state

def decide_pass_or_fail(state: State) -> Literal["pass", "fail"]:
    if "?" in state.story or "!" in state.story:
        return "fail"
    else:
        return "pass"

graph = StateGraph(State)
graph.add_node("generate", generate)
graph.add_node("improve", improve)
graph.add_node("finalize", finalize)

graph.add_edge(START, "generate")
graph.add_conditional_edges("generate", decide_pass_or_fail, {"pass": "improve", "fail": "generate"})
graph.add_edge("improve", "finalize")
graph.add_edge("finalize", END)

graph_builder = graph.compile()


st.markdown("### This is your graph:")
components.html(get_graph(graph_builder), height=600)

topic = st.text_input("Enter a topic for the story:")
if topic:
    story=graph_builder.invoke({"topic": topic})
