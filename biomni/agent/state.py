from typing import Any, TypedDict, Annotated, List
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, AnyMessage

class State(TypedDict):
    scratchpad: Annotated[List[AnyMessage], add_messages]
    messages: Annotated[List[AnyMessage], add_messages]