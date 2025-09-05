from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq

import os
from dotenv import load_dotenv

# 1. Load Environment

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY:
    raise Exception("GROQ_API_KEY environment variable not set")
if not TAVILY_API_KEY:
    raise Exception("TAVILY_API_KEY environment variable not set")


# 2. Define State

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)


# 3. LLM & Tool Setup

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0
)


def calculator( b:int,a:int)->int:
    """"Adds two numbers together and returns their sum"""
    return b + a


tavily_tool = TavilySearch(max_results=2).as_tool(
    name="tavily_search",
    description="Search the web. Use only with {query}, do not add extra fields."
)
tools = [tavily_tool, calculator]

# Bind tools to LLM so it can request them
llm_with_tools = llm.bind_tools(tools)


# 4. Node Definitions

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}



graph_builder.add_node("chatbot", chatbot)

tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)


# 5. Graph Edges


graph_builder.add_edge(START, "chatbot")


graph_builder.add_conditional_edges("chatbot", tools_condition)


graph_builder.add_edge("tools", "chatbot")

checkpoint = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpoint)



def stream_graph_updates(user_input: str):
    print("-" * 50)

    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]},config = {"configurable": {"thread_id": "1"}}):
        for node_name, value in event.items():
            if node_name == "chatbot":
                print(" Assistant:", value["messages"][-1].content)
            elif node_name == "tools":
                tool_message = value["messages"][-1]
                tool_name = getattr(tool_message, "name", "UnknownTool")
                print(f" Tool [{tool_name}]:", tool_message.content)

    print("-" * 50)

if __name__ == "__main__":
    while True:
        try:
            user_input = input("User: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break
            stream_graph_updates(user_input)
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(" Error:", e)
            break
