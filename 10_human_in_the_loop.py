from typing import TypedDict
import streamlit as st
import streamlit.components.v1 as components
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import interrupt, Command
from get_graph import get_graph


llm = ChatOpenAI(model="gpt-4o", api_key="your-key")


class State(TypedDict):
    topic: str
    joke: str
    feedback: str
    is_funny: bool

def generate_joke(state: State) -> State:
    print("Generating joke with state:", state)
    if state.get("feedback", None):
        joke = llm.invoke(f"Write a funny joke about the topic: {state['topic']} and incorporate the following feedback to make it funnier: {state['feedback']}", temperature=0.8)
    else:
        joke = llm.invoke(f"Write a funny joke about the topic: {state['topic']}", temperature=0.8)
    state["joke"] = joke.content
    return state

def evaluate_joke(state: State):
    feedback = interrupt("Is this funny for you?")
    print("Feedback received:", feedback)
    state["is_funny"] = feedback.lower() == "yes"
    if not state["is_funny"]:
        state["feedback"] = "Add a twist and add one more sentence to it"
        return Command(goto="generate_joke", update=state)
    else:
        return Command(goto=END)

graph = StateGraph(State)

graph.add_node("generate_joke", generate_joke)
graph.add_node("evaluate_joke", evaluate_joke)

graph.add_edge(START, "generate_joke")
graph.add_edge("generate_joke", "evaluate_joke")

memory = MemorySaver()
config = {"configurable": {"thread_id": "1234"}}
compiled_graph = graph.compile(checkpointer=memory)

if "graph" not in st.session_state:
    st.session_state.graph = compiled_graph

if "joke_generated" not in st.session_state:
    st.session_state.joke_generated = False

if "joke" not in st.session_state:
    st.session_state.joke = ""

if "awaiting_feedback" not in st.session_state:
    st.session_state.awaiting_feedback = False

st.set_page_config(page_title="LangGraph Human-in-the-Loop", layout="wide")
st.title("LangGraph Human-in-the-Loop")
st.markdown("### This is your graph:")
components.html(get_graph(st.session_state.graph), height=400)
topic = st.text_input("Enter a topic for the joke:", value="technology")
state = {"topic": topic}
if st.button("Generate Joke"):
    with st.spinner("Generating joke..."):
        result = compiled_graph.invoke(state, config={"configurable": {"thread_id": "1234"}})
        st.session_state.joke = result['joke']
        st.session_state.joke_generated = True
        st.session_state.awaiting_feedback = True

if st.session_state.joke_generated:
    st.markdown("### Generated Joke:")
    st.write(st.session_state.joke)

if st.session_state.awaiting_feedback:
    feedback = st.radio("Is this funny?", ["Yes", "No"], key="feedback_radio")
    if st.button("Submit"):
        if feedback.lower() == "yes":
            state['is_funny'] = True
            compiled_graph.invoke(Command(resume="yes", update=state), config=config)
            st.success("Great! Have a laugh!")
            st.session_state.awaiting_feedback = False
        else:
            state['is_funny'] = False
            res = compiled_graph.invoke(Command(resume="no", update=state), config=config)
            st.session_state.joke_result = res['joke']
            st.markdown("### Here's an improved joke:")
            st.write(res['joke'])
