# 🍔 AI-Food-Agent-Corrective-RAG
This platform is a production-grade, stateful **Corrective Retrieval-Augmented Generation (CRAG)** system engineered to preserve, analyze, and process highly localized culinary history data. Built on top of a stateful **LangGraph** orchestration loop implementing a formal agentic pattern, the system replaces fragile, naive RAG workflows with a dynamic, multi-tier data retrieval engine designed to eliminate model hallucinations and automatically fill internal knowledge gaps through real-time web searches.

Powered by **Streamlit**, **LangChain**, **LangGraph** and **Google Gemini 3.1 flash lite**.

![LangGraph Agent Workflow](workflow_graph.png)


Open your terminal and type
python3 -m venv <your-environment-name>
source <your-environment-name>/bin/activate

We are using Google Gemni Model LLM(gemini-3.1-flash-lite) here.

Paste the api keys in the .env folder created at the root level of your project
1. Go to Google AI Studio and get the api key https://aistudio.google.com/api-keys
GOOGLE_API_KEY="<YOUR_API_KEY>"

2. Go to https://smith.langchain.com/ and get the API KEY
LANGCHAIN_API_KEY="<YOUR_API_KEY>"

### How to run Streamlit applications ?.
Open terminal and type:
```
streamlit run "<project-name>"
```