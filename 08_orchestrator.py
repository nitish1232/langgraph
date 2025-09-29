import operator
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph


st.set_page_config(page_title="LangGraph Orchestrator", layout="wide")
st.title("LangGraph Orchestrator")

class Section(BaseModel):
    title: str = Field(description="Title of the section")
    description: str = Field(description="Brief description about the section")

class Sections(BaseModel):
    sections: list[Section] = Field(description="List of sections in the document")

llm = ChatOpenAI(model="gpt-4o", api_key="your-key")
planner = llm.with_structured_output(Sections)

class State(TypedDict):
    topic: str
    sections: list[Section]
    completed_sections: Annotated[list[str], operator.add]
    final_report: str

class WorkerState(TypedDict):
    section: Annotated[list[Section], operator.add]
    completed_sections: Annotated[list[str], operator.add]

def orchestrator(state: State) -> State:
    sections = planner.invoke(f"Generate sections for a document about {state['topic']}")
    state['sections'] = sections.sections
    st.markdown(f"### Generated Sections for '{state['topic']}':")
    for sec in state['sections']:
        st.markdown(f"#### {sec.title}\n\n{sec.description}")
    return state

def create_section_details(ws: WorkerState) -> WorkerState:
    details = llm.invoke(f"Write detailed content for the section titled '{ws['section'][-1].title}' with description '{ws['section'][-1].description}'.")
    ws['completed_sections'] = [details.content]
    return ws

def generator(state: State) -> State:
    final_report = "\n\n----\n\n".join(state['completed_sections'])
    state['final_report'] = final_report
    return state

def section_node_creator(state: State) -> list[WorkerState]:
    return [Send("create_section_details", {"section": [s]}) for s in state['sections']]

graph = StateGraph(State)

graph.add_node("orchestrator", orchestrator)
graph.add_node("create_section_details", create_section_details)
graph.add_node("generator", generator)

graph.add_edge(START, "orchestrator")
graph.add_conditional_edges("orchestrator", section_node_creator, ["create_section_details"])
graph.add_edge("create_section_details", "generator")
graph.add_edge("generator", END)

report_generator = graph.compile()

st.markdown("### This is your graph:")
components.html(get_graph(report_generator), height=400)
topic = st.text_input("Enter a topic for the document:")
if st.button("Generate Document"):
    with st.spinner("Generating document..."):
        result = report_generator.invoke({"topic": topic})
        st.markdown("## Generated Document:")
        st.write(result["final_report"])
