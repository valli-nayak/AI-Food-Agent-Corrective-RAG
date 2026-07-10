from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import streamlit as st

@st.cache_resource
def initialize_vector_store():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")
    
    seeded_culinary_history = [
        Document(
            page_content=(
                "Undi (Steamed Rice Dumpling) is a traditional breakfast staple across the Konkan belt. "
                "It consists of small rice rava and coconut balls formed with a signature indentation "
                "in the center, traditionally steamed and served hot alongside pungent garlic chutney "
                "or cardamom-infused warm jaggery syrup."
            ),
            metadata={"dish": "undi", "course": "breakfast", "page": 17}
        ),
        Document(
            page_content=(
                "Surnali (Sweet Rice Pancake) is a celebratory, fermented breakfast crepe famously prepared "
                "during the auspicious Hindu festival of Tulasi Puja in GSB households. Made from raw rice, "
                "poha, and jaggery, it is uniquely fried on only one side to maintain a porous, fluffy texture "
                "and served dolloped with fresh homemade butter."
            ),
            metadata={"dish": "surnali", "course": "breakfast", "page": 18}
        ),
        Document(
            page_content=(
                "Hittu (Dumpling Steamed in Leaf Basket), also widely known as Khotto among Mangalore GSBs, "
                "is an iconic festive breakfast delicacy. An idli-style black gram lentil and rice rava batter "
                "is poured into handmade geometric baskets woven from four jackfruit leaves pinned together "
                "with toothpicks, infusing the steamed dumpling with a distinct woody aroma."
            ),
            metadata={"dish": "hittu", "course": "breakfast", "page": 20}
        ),
        Document(
            page_content=(
                "Patharvodo (Colocasia Leaf Roll) is an esteemed GSB side dish that carries a passionate cult "
                "following within the Konkani community. Prepared primarily for grand family gatherings and special "
                "occasions, it features layers of fresh colocasia leaves smeared with a spiced, savory lentil paste, "
                "which are then tightly rolled, sliced into wheels, and steamed."
            ),
            metadata={"dish": "patharvodo", "course": "side_dish", "page": 44}
        )
    ]
    
    vector_store = Chroma.from_documents(
        documents=seeded_culinary_history, 
        embedding=embeddings, 
        collection_name="dish_history_cache_gemini"
    )
    return vector_store.as_retriever(search_kwargs={"k": 1})

retriever = initialize_vector_store()
