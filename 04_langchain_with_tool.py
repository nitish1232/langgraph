from typing import Literal
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
import streamlit as st
from get_graph import get_graph
import streamlit.components.v1 as components


@tool
def addition(a, b):
    """Add two numbers."""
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
tools_by_name = {tool.name: tool for tool in tools}

def call_llm(state: MessagesState):
    print("Calling LLM")
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_call_tool(state: MessagesState) -> Literal["execute_tool", END]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "execute_tool"
    return END

def execute_tool(state: MessagesState):
    last_message = state["messages"][-1]
    result = []
    print("Executing tool calls:", last_message.tool_calls)
    for tool_call in last_message.tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

graph = StateGraph(MessagesState)

graph.add_node("call_llm", call_llm)
graph.add_node("execute_tool", execute_tool)

graph.add_edge(START, "call_llm")
graph.add_conditional_edges("call_llm", should_call_tool, {"execute_tool": "execute_tool", END: END})
graph.add_edge("execute_tool", "call_llm")

compiled_graph = graph.compile()
# res = compiled_graph.invoke({"messages": [{"role": "user", "content": "What is 10 + 5? divide result by 3"}]})
# print(res['messages'][-1].content)

st.set_page_config(page_title="LangGraph Chatbot with Tools", layout="wide")
st.title("LangGraph Chatbot with Tools")
st.markdown("### This is your graph:")
components.html(get_graph(compiled_graph), height=300)

user_input = st.text_input("Type your message here...")
if user_input:
    with st.spinner("Getting response..."):
        res = compiled_graph.invoke({"messages": [{"role": "user", "content": user_input}]})
        st.write(res['messages'][-1].content)
