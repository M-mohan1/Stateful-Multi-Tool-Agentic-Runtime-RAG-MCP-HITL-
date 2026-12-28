from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import sqlite3
load_dotenv()

import os

llm = ChatOpenRouter(
    model="google/gemini-3.5-flash",
    temperature=0.5,
    api_key=os.getenv("OPEN_ROUTER_API_KEY"),
    max_tokens=512
)

# llm = ChatGoogleGenerativeAI(
#     model = 'gemini-3.5-flash',
#     temperature = 0.5
# )

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

# Checkpointer
conn = sqlite3.connect(database = 'chatbot.db' ,check_same_thread=False) # sqlite ka database banaya 
checkpointer = SqliteSaver(conn = conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# we get all unique threads(chats) present in our datbase 
#checkpointer.list(None) give all checkpoints from database , and we extract thread_id from them ..

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)
