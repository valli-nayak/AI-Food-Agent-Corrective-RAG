import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Verify Credentials
if not os.getenv("GOOGLE_API_KEY"):
    st.error("❌ Missing GOOGLE_API_KEY in the environment setup.")
    st.stop()

if not os.getenv("LANG_CHAIN_API_KEY"):
    st.error("❌ Misiing LANG_CHAIN_API_KEY in the environment setup.")
    st.stop()    

if not os.getenv("TAVILY_API_KEY"):
    st.error("❌ Missing TAVILY_API_KEY in the environment setup.")
    st.stop()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
