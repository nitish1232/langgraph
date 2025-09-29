# Call is made to LLM and LLM decides if tool call is needed and then calls the tools.
# Response from tool call is again feeded back to LLM and final response is generated.
# This is called ReAct agent in LangGraph

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
import streamlit as st
from langgraph.prebuilt import tools_condition, ToolNode
from get_graph import get_graph
import streamlit.components.v1 as components


@tool
def addition(a, b):
    """Add two numbers."""
    print("Adding ", a, b)
    return a + b

@tool
def subtraction(a, b):
    """Subtract two numbers."""
    return a - b

@tool
def multiplication(a, b):
    """Multiply two numbers."""
    return a * b

@tool
def division(a, b):
    """Divide two numbers."""
    if b == 0:
        return "Error: Division by zero"
    return a // b

llm = ChatOpenAI(model="gpt-4o", api_key="your-key")

tools = [addition, subtraction, division, multiplication]

def call_llm(state: MessagesState):
    print("Calling LLM")
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

graph = StateGraph(MessagesState)

graph.add_node("call_llm", call_llm)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "call_llm")
graph.add_conditional_edges("call_llm", tools_condition)
graph.add_edge("tools", "call_llm")
graph.add_edge("call_llm", END)


compiled_graph = graph.compile()

st.set_page_config(page_title="LangGraph Chatbot with Tools (ReAct agent)", layout="wide")
st.title("LangGraph Chatbot with Tools(ReAct agent)")
st.markdown("### This is your graph:")
components.html(get_graph(compiled_graph), height=400)

user_input = st.text_input("Type your message here...")
if user_input:
    with st.spinner("Getting response..."):
        res = compiled_graph.invoke({"messages": [{"role": "user", "content": user_input}]})
        st.write(res['messages'][-1].content)
