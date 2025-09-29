from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.constants import END, START
from langgraph.graph import add_messages, StateGraph
from langgraph.prebuilt import ToolNode
from rag_sample_docs import get_retriever
from langchain.tools.retriever import create_retriever_tool
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph

st.set_page_config(page_title="RAG Agent with Tool", page_icon="🤖", layout="wide")
st.title("RAG Agent with Tool for Peak Performance Gym")


class State(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

retrieve_tool = create_retriever_tool(
    get_retriever(),
    name="retriever",
    description="Use this tool to answer questions about Peak Performance Gym. Input should be a question about the gym."
)

@tool
def off_topic(state: State):
    """
    Handles off-topic questions by providing a generic response.
    """
    return "Forbidden - I dont have information about that. I can only answer questions related to Peak Performance Gym."

tools = [retrieve_tool, off_topic]

def agent(state: State) -> State:
    llm = ChatOpenAI(temperature=0.8, model="gpt-4o", api_key="your-key")
    model = llm.bind_tools(tools)
    resopnse = model.invoke(state["messages"])
    return {"messages": [resopnse]}

def should_continue(state: State):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

if "graph" not in st.session_state:
    tool_node = ToolNode(tools)
    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("agent", END)
    compiled_graph = graph.compile()
    st.session_state.graph = compiled_graph
    components.html(get_graph(st.session_state.graph), width=400, height=300)

if "answered" not in st.session_state:
    st.session_state.answered = False

if "result" not in st.session_state:
    st.session_state.result = None


st.text_input("Enter your question about Peak Performance Gym:", key="question")
if st.button("Answer", key="ask"):
    with st.spinner("Getting answer..."):
        res = st.session_state.graph.invoke({"messages": [HumanMessage(content=st.session_state.question)]})
        st.session_state.answered = True
        st.session_state.result = res

if st.session_state.answered and st.session_state.result:
    st.markdown(f"**Answer:** {st.session_state.result['messages'][-1].content}")
