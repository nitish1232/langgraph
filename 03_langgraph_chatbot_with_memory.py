from typing import TypedDict, Annotated, List
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph, add_messages
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph

llm = ChatOpenAI(model="gpt-4o", api_key="your-key")

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

def call_llm(state):
    # response = llm.invoke(state["messages"][-1]['content'])
    state["messages"].append(llm.invoke(state["messages"]))
    return state

st.set_page_config(page_title="LangGraph Chatbot", layout="wide")
st.title("LangGraph Chatbot")
st.markdown("### This is your graph:")
if "messages" not in st.session_state:
    st.session_state.messages = []
if "config" not in st.session_state:
    st.session_state.config = {"configurable": {"thread_id": "1234"}}

if "compiled_graph" not in st.session_state:
    graph = StateGraph(State)
    memory = MemorySaver()
    graph.add_node("call_llm", call_llm)
    graph.add_edge(START, "call_llm")
    graph.add_edge("call_llm", END)
    st.session_state.compiled_graph = graph.compile(checkpointer=memory)

components.html(get_graph(st.session_state.compiled_graph), height=400)

for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

user_input = st.chat_input("Type your message here...")
if user_input:
    msg = HumanMessage(content=user_input, name="user")
    st.session_state.messages.append(msg)
    with st.chat_message("user"):
        st.markdown(user_input)
    with st.spinner("Getting response..."):
        res = st.session_state.compiled_graph.invoke({"messages": st.session_state.messages}, config=st.session_state.config)
        # st.write(res)
        st.session_state.messages.append(res["messages"][-1])
    with st.chat_message("assistant"):
        st.markdown(res["messages"][-1].content)
