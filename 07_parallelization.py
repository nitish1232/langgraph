from typing import Optional
from langchain_openai import ChatOpenAI
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from pydantic import BaseModel
import streamlit as st
from get_graph import get_graph
import streamlit.components.v1 as components


llm = ChatOpenAI(model="gpt-4o", api_key="your-key")
st.set_page_config(page_title="LangGraph Parallelization", layout="wide")
st.title("LangGraph Parallelization")
class State(BaseModel):
    topic: str
    characters: Optional[str] = None
    setting: Optional[str] = None
    premise: Optional[str] = None
    story: Optional[str] = None

def generate_characters(state: State) -> State:
    characters = llm.invoke(f"Generate two main characters for a story about the topic: {state.topic}")
    return {"characters": characters.content}

def generate_setting(state: State) -> State:
    setting = llm.invoke(f"Generate a setting for a story about the topic: {state.topic}")
    return {"setting": setting.content}

def generate_premise(state: State) -> State:
    premise = llm.invoke(f"Generate a premise for a story about the topic: {state.topic}")
    return {"premise": premise.content}

def generate_story(state: State) -> State:
    story = llm.invoke(
        f"Write a complete story about the topic: {state.topic}, with characters: {state.characters}, setting: {state.setting}, and premise: {state.premise}."
        f" Make it engaging and creative.")
    return {"story": story.content}

graph = StateGraph(State)
graph.add_node("generate_characters", generate_characters)
graph.add_node("generate_setting", generate_setting)
graph.add_node("generate_premise", generate_premise)
graph.add_node("generate_story", generate_story)

graph.add_edge(START, "generate_characters")
graph.add_edge(START, "generate_setting")
graph.add_edge(START, "generate_premise")
graph.add_edge("generate_characters", "generate_story")
graph.add_edge("generate_setting", "generate_story")
graph.add_edge("generate_premise", "generate_story")
graph.add_edge("generate_story", END)

graph_builder = graph.compile()

st.markdown("### This is your graph:")
components.html(get_graph(graph_builder), height=350)
topic = st.text_input("Enter a topic for the story:")
if st.button("Generate Story"):
    with st.spinner("Generating story..."):
        result = graph_builder.invoke({"topic": topic})
        st.markdown("## Generated Characters:")
        st.write(result["characters"])

        st.markdown("## Generated Setting:")
        st.write(result["setting"])

        st.markdown("## Generated Premise:")
        st.write(result["premise"])

        st.markdown("## Final Story:")
        st.write(result["story"], unsafe_allow_html=True)
