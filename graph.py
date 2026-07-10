from typing import TypedDict, Optional, List
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END

from config import llm
from database import retriever

# Tools
web_search_tool = TavilySearch(max_results=1)

# Pydantic Grader Output
class GradeResult(BaseModel):
    binary_score: str = Field(description="Is the document relevant to the user's dish query? Respond with exactly 'yes' or 'no'")

structured_grader = llm.with_structured_output(GradeResult)

graded_prompt_template = """You are an expert culinary data accuracy grader. Analyze the retrieved local database text context and determine if it contains historical information matching the requested user dish query. User query: {query} Retrieved context text: {context} """

# Graph State Typing
class AgentState(TypedDict):
    query: str
    local_docs: List[Document]
    route_action: str
    final_output: Optional[str]

# Graph Nodes
def retrieve_local(state: AgentState):
    user_query = state["query"]
    docs = retriever.invoke(user_query)
    return {"local_docs": docs}

def evaluate_retrieval(state: AgentState):
    user_query = state["query"]
    docs = state["local_docs"]
    
    if not docs:
        return {"route_action": "web_search"}
        
    formatted_prompt = graded_prompt_template.format(query=user_query, context=docs[0].page_content)
    result = structured_grader.invoke(formatted_prompt)
    verdict = result.binary_score.lower().strip()
    
    if verdict == "yes":
        return {"route_action": "generate"}
    return {"route_action": "web_search"}

def fallback_web_search(state: AgentState):
    user_query = state["query"]
    search_results = web_search_tool.invoke({"query": f"detailed historical culinary origin and background of {user_query}"})
    
    try:
        live_scraped_text = search_results["results"][0]["content"]
        source_url = search_results["results"][0].get("url", "live_web_search")
    except (IndexError, KeyError):
        live_scraped_text = "No public internet records found tracking this specific food item"
        source_url = "unknown"
        
    web_doc = Document(
        page_content=f"[Live Web Search Content] {live_scraped_text}",
        metadata={"source": source_url}
    )
    return {"local_docs": [web_doc]}

def generate_response(state: AgentState):
    user_query = state["query"]
    best_doc = state["local_docs"][0].page_content
    generation_prompt = (
        f"You are a professional culinary historian chatbot. Answer the user's query: '{user_query}' "
        f"using ONLY this verified historical context data:\n\n{best_doc}"
    )
    response = llm.invoke(generation_prompt)
    return {"final_output": response.content[0]["text"]}

def router_edge(state: AgentState):
    return state["route_action"]

# Flow Compilation
workflow = StateGraph(AgentState)
workflow.add_node("retrieve_local", retrieve_local)
workflow.add_node("evaluate_retrieval", evaluate_retrieval)
workflow.add_node("fallback_web_search", fallback_web_search)
workflow.add_node("generate_response", generate_response)

workflow.set_entry_point("retrieve_local")
workflow.add_edge("retrieve_local", "evaluate_retrieval")
workflow.add_conditional_edges(
    "evaluate_retrieval", 
    router_edge, 
    {
        "generate": "generate_response",
        "web_search": "fallback_web_search"
    }
)
workflow.add_edge("fallback_web_search", "generate_response")
workflow.add_edge("generate_response", END)

app = workflow.compile()
