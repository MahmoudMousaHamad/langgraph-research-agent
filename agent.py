import os
from typing import TypedDict, Annotated, List, Literal
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

# --- 1. CONFIGURATION & TOOLS ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
search_tool = TavilySearchResults(max_results=3)

# --- 2. STATE DEFINITION ---
class AgentState(TypedDict):
    """The state of our graph."""
    target_topic: str
    research_notes: str
    draft: str
    critique: str
    revision_count: int

# --- 3. NODE FUNCTIONS ---
def research_node(state: AgentState):
    """Searches the web for information based on the topic."""
    query = state["target_topic"]
    # If we are revising, we look at the critique to improve the search
    if state.get("critique"):
        query = f"{state['target_topic']} focus on: {state['critique']}"
    
    results = search_tool.invoke({"query": query})
    content = "\n".join([r["content"] for r in results])
    
    return {
        "research_notes": content,
        "revision_count": state.get("revision_count", 0) + 1
    }

def writer_node(state: AgentState):
    """Synthesizes research into a concise summary."""
    prompt = f"""You are an expert researcher. 
    Topic: {state['target_topic']}
    Research Data: {state['research_notes']}
    
    Write a comprehensive 2-paragraph summary. If this is a revision, 
    incorporate the following critique: {state.get('critique', 'None')}"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"draft": response.content}

def grader_node(state: AgentState):
    """Evaluates if the draft is sufficient."""
    prompt = f"""You are a strict editor. Evaluate the following draft for the topic '{state['target_topic']}'.
    Draft: {state['draft']}
    
    Is this draft comprehensive and accurate? 
    If yes, respond ONLY with the word 'CLEAR'. 
    If no, respond with a 1-sentence instruction on what is missing."""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"critique": response.content}

# --- 4. CONDITIONAL LOGIC ---

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    """Determines if we need more research or if we are done."""
    if "CLEAR" in state["critique"] or state["revision_count"] >= 3:
        return "end"
    return "continue"

# --- 5. GRAPH CONSTRUCTION ---

workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("researcher", research_node)
workflow.add_node("writer", writer_node)
workflow.add_node("grader", grader_node)

# Define Flow
workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "writer")
workflow.add_edge("writer", "grader")

# Add Conditional Loop
workflow.add_conditional_edges(
    "grader",
    should_continue,
    {
        "continue": "researcher",
        "end": END
    }
)

# Compile the Graph
app = workflow.compile()

# --- 6. EXECUTION (The Entry Point) ---
if __name__ == "__main__":
    initial_state = {
        "target_topic": "Current state of commercial fusion energy in 2026",
        "revision_count": 0
    }
    
    print("--- Starting Agentic Workflow ---")
    final_output = app.invoke(initial_state)
    
    print("\n--- FINAL REPORT ---")
    print(final_output["draft"])
    print(f"\nTotal Revisions: {final_output['revision_count']}")

    with open("graph_image.png", "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())