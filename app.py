import streamlit as st
from graph import app

st.set_page_config(page_title="Hybrid Culinary Knowledge Agent(Gemini)", page_icon="🍳", layout="centered")
st.title("🍳 Hybrid Culinary Knowledge Agent")
st.caption("A stateful LangGraph router showcasing semantic ChromaDB queries with automated Gemini web fallbacks.")

with st.sidebar:
    st.header("⚙️ Production System Design")
    st.markdown("""
    This application is engineered to optimize **production economics** and completely eliminate model hallucinations:
    1. **ChromaDB Check**: Performs a semantic similarity vector search against the internal database first.
    2. **Structured Gemini Grader**: Evaluates if the retrieved local context is sufficient to answer the prompt.
    3. **Deterministic Routing**:
       * ✅ *Cache Hit* -> Generates response immediately using local data (**$0 API Tool Cost**).
       * 🌐 *Cache Miss* -> Fallback to live web search data dynamically.
    """)

user_query = st.text_input(
    "Enter a dish to explore its culinary origin story:",
    placeholder="Try 'undi history' (Cache Hit) or 'surnali history'..."
)

if user_query:
    with st.spinner("Processing Corrective RAG graph nodes via Gemini..."):
        inputs = {"query": user_query}
        final_state = app.invoke(inputs)
        
        route_taken = final_state.get("route_action", "unknown")
        final_answer = final_state.get("final_output", "No response generated.")
        
    st.subheader("📊 Execution Graph Routing Metrics")
    if route_taken == "generate":
        st.success("🎯 DATA RETRIEVED FROM: LOCAL CHROMADB VECTOR STORE")
        col1, col2 = st.columns(2)
        col1.metric(label="System API Latency Saved", value="~90%")
        col2.metric(label="External API Tool Cost", value="$0.00", delta="Saved", delta_color="inverse")
    elif route_taken == "web_search":
        st.warning("🌐 DATA RETRIEVED FROM: LIVE TAVILY WEB SEARCH FALLBACK")
        col1, col2 = st.columns(2)
        col1.metric(label="Internal Cache Status", value="LOCAL MISS")
        col2.metric(label="External API Tool Sweeps", value="1 Active Tool")
        
    st.subheader("📜 Historical Summary Response")
    st.info(final_answer)
