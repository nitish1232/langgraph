from typing import TypedDict, Annotated, List
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.constants import START, END
from langgraph.graph import StateGraph, add_messages
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph

llm = ChatOpenAI(model="gpt-4o", api_key="your-key")

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

def call_llm(state):
    response = llm.invoke(state["messages"])
    state["messages"] = {"role": "assistant", "content": response.content}
    return state

graph = StateGraph(State)

graph.add_node("call_llm", call_llm)

graph.add_edge(START, "call_llm")
graph.add_edge("call_llm", END)  # Loop back to c

st.set_page_config(page_title="LangGraph Chatbot", layout="wide")
st.title("LangGraph Chatbot")
compiled_graph = graph.compile()
st.markdown("### This is your graph:")
components.html(get_graph(compiled_graph), height=400)


user_input = st.chat_input("Type your message here...")
if user_input:
    with st.spinner("Getting response..."):
        res = compiled_graph.invoke({"messages": [{"role": "user", "content": user_input}]})
    for message in res["messages"]:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(user_input)
        else:
            with st.chat_message("ai"):
                st.markdown(res["messages"][-1].content)
