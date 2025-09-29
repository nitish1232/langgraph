from typing import TypedDict, Annotated, List, Literal
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.constants import START, END
from langgraph.graph import add_messages, StateGraph
from pydantic import BaseModel, Field
from rag_sample_docs import get_retriever
import streamlit as st
import streamlit.components.v1 as components
from get_graph import get_graph

st.set_page_config(page_title="RAG Agent", page_icon="🤖", layout="wide")
st.title("RAG Agent for Peak Performance Gym")

class Grader(BaseModel):
    grade: str = Field(description="Grades the question. returns yes if it is about the gym or else returns no.")

llm = ChatOpenAI(temperature=0.8, model="gpt-4o", api_key="your-key")
grader = llm.with_structured_output(Grader)

class State(TypedDict):
    messages: Annotated[List, add_messages]
    question: str
    grade: str
    docs: List[Document]

def evaluate_question(state: State) -> State:
    print("Evaluating question with state:", state)
    question = state["question"]
    system = """ You are a classifier that determines whether a user's question is about one of the following topics
    1. Gym History & Founder
    2. Operating Hours
    3. Membership Plans 
    4. Fitness Classes
    5. Personal Trainers
    6. Facilities & Equipment
    If the question IS about any of these topics, respond with 'Yes'. Otherwise, respond with 'No'.
    """
    prompt = ChatPromptTemplate(
        [
            ("system", system),
            ("human", f"User's question: {question}"),
        ]
    )
    chain = prompt | grader
    response = chain.invoke({"question": question})
    print(response)
    state["grade"] = response.grade
    return state

def router(state: State) -> Literal["retrieve", "final_answer"]:
    print(state)
    if state["grade"].lower() == "yes":
        return "retrieve"
    else:
        return "final_answer"

def retrieve(state: State) -> State:
    question = state["question"]
    retriever = get_retriever()
    docs = retriever.invoke(question)
    state['docs'] = docs
    return state

def answer(state: State) -> State:
    question = state["question"]
    docs = state["docs"]
    context = "\n\n".join([f"Source: {doc.metadata['source']}\nContent: {doc.page_content}" for doc in docs])
    system = """You are a helpful assistant that provides accurate information about Peak Performance Gym based on the provided context. 
    If the context does not contain relevant information, respond with "I'm sorry, I don't have that information."."""
    prompt = ChatPromptTemplate(
        [
            ("system", system),
            ("human", f"Context for the question:\n{context}\n\nUser's question: {question}"),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"question": question})
    state["messages"] = [{"role": "assistant", "content": response.content}]
    return state

def final_answer(state: State) -> State:
    state["messages"] = [{"role": "assistant", "content": "I'm sorry, I don't have that information."}]
    return state


if "graph" not in st.session_state:
    graph = StateGraph(State)
    graph.add_node("evaluate_question", evaluate_question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("final_answer", final_answer)
    graph.add_edge(START, "evaluate_question")
    graph.add_conditional_edges("evaluate_question", router)
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    graph.add_edge("final_answer", END)
    st.session_state.graph = graph.compile()
if "answered" not in st.session_state:
    st.session_state.answered = False

st.markdown("### Your graph:")
components.html(get_graph(st.session_state.graph), height=500, scrolling=True)

st.text_input("Ask a question about Peak Performance Gym:", key="question")

if st.button("Get Answer", key="get_answer"):
    print(st.session_state.question)
    if st.session_state.question:
        with st.spinner("Getting answer..."):
            state = {"question": st.session_state.question}
            result = st.session_state.graph.invoke(state)
            st.session_state.answered = True
            st.session_state.result = result

if st.session_state.answered:
    st.markdown(f"**Answer:** {st.session_state.result['messages'][-1].content}")
