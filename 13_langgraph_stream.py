from typing import Annotated, TypedDict
import asyncio
from langchain_community.tools import TavilySearchResults
from langchain_openai import ChatOpenAI
from langgraph.constants import END, START
from langgraph.graph import add_messages, StateGraph
from langgraph.prebuilt import ToolNode

tools = [TavilySearchResults(max_results=3, tavily_api_key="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")]

llm = ChatOpenAI(temperature=0.8, model="gpt-4o", api_key="your-key")
model = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def agent(state: State) -> State:
    response = model.invoke(state["messages"])
    return {"messages": [response]}

def tool_router(state: State) -> State:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

graph = StateGraph(State)

graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tool_router, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")
graph.add_edge("agent", END)

compiled_graph = graph.compile()

input = {"messages": ["What is current weather in Bangalore"]}

# events = compiled_graph.stream(input, stream_mode="values")
#
# for event in events:
#     print(event)

input = {"messages": ["What is current weather in Bangalore"]}

# events = compiled_graph.stream(input, stream_mode="updates")
#
# for event in events:
#     print(event)

async def main():
    events = compiled_graph.astream_events(input, version="v2")

    async for event in events:
        chunk = event["data"].get("chunk")
        if chunk:
            messages = chunk.get("messages", [])
            for message in messages:
                content = getattr(message, "content", None)
                if content:
                    print(content, end="", flush=True)

asyncio.run(main())