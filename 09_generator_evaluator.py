from typing import Literal, TypedDict
from langchain_openai import ChatOpenAI
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph

llm = ChatOpenAI(model="gpt-4o", api_key="your-key")
st.set_page_config(page_title="LangGraph Generator-Evaluator", layout="wide")
st.title("LangGraph Generator-Evaluator")

class Grade(BaseModel):
    grade: Literal["funny", "not_funny"] = Field(description="Decide if joke is funny or not")
    feedback: str = Field(description="Provide a feedback on the joke")

class State(TypedDict):
    joke: str
    topic: str
    feedback: str
    funny_or_not: str

evaluate = llm.with_structured_output(Grade)

def generate(state: State) -> State:
    if state.get("feedback", None):
        joke = llm.invoke(f"Write a funny joke about the topic: {state['topic']} and incorporate the following feedback to make it funnier: {state['feedback']}", temperature=0.8)
    else:
        joke = llm.invoke(f"Write a funny joke about the topic: {state['topic']}", temperature=0.8)
    state["joke"] = joke.content
    return state

def evaluate_joke(state: State) -> State:
    grade = evaluate.invoke(f"Evaluate the following joke and decide if it is funny or not: {state['joke']}. Respond with 'funny' or 'not_funny' and provide feedback to improve the joke.")
    state["funny_or_not"] = grade.grade
    state["feedback"] = grade.feedback
    return state

def conditional_route(state: State) -> Literal["funny", "not_funny"]:
    if state.get("funny_or_not", None) == "funny":
        return "funny"
    else:
        return "not_funny"

graph = StateGraph(State)
graph.add_node("generate", generate)
graph.add_node("evaluate_joke", evaluate_joke)

graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate_joke")
graph.add_conditional_edges("evaluate_joke", conditional_route, {"not_funny": "generate", "funny": END})

graph_builder = graph.compile()

st.markdown("### This is your graph:")
components.html(get_graph(graph_builder), height=400)
topic = st.text_input("Enter a topic for the joke:")
if st.button("Generate Joke"):
    with st.spinner("Generating joke..."):
        result = graph_builder.invoke({"topic": topic})
        st.markdown(f"### Here's your joke about '{topic}':\n\n{result['joke']}")
        if result.get("funny_or_not", None):
            st.markdown(f"**Feedback:** {result['feedback']}")
