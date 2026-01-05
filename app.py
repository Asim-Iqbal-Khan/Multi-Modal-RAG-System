import streamlit as st
import os
import base64
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma # <--- UPDATED IMPORT
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate # <--- UPDATED IMPORT

# --- 1. LOAD SECRETS ---
load_dotenv()

# CONFIGURATION
DB_PATH = "./chroma_db"
# Ensure API Key is loaded
if not os.getenv("OPENAI_API_KEY"):
    st.error("Error: OPENAI_API_KEY not found in .env file.")
    st.stop()

st.set_page_config(page_title="Multimodal RAG System", layout="wide")

# --- LOAD RESOURCES ---
@st.cache_resource
def load_resources():
    embedding_function = OpenAIEmbeddings(model="text-embedding-3-small")
    # Load the DB created by ingest.py
    # Note: If ingest.py hasn't finished successfully yet, this line will fail.
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    
    # Using GPT-4o-mini to save cost
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3) 
    return retriever, llm

# Initialize only if DB exists
if os.path.exists(DB_PATH):
    retriever, llm = load_resources()
else:
    st.warning("Database not found. Please run `ingest.py` successfully first.")
    st.stop()

# --- HELPER FUNCTIONS ---
def analyze_user_image(uploaded_file):
    """If user uploads an image query, describe it to search text db."""
    bytes_data = uploaded_file.getvalue()
    b64_img = base64.b64encode(bytes_data).decode('utf-8')
    
    # Ask GPT to convert this image query into a text search query
    vision_llm = ChatOpenAI(model="gpt-4o-mini")
    msg = [
        {
            "role": "user", 
            "content": [
                {"type": "text", "text": "The user uploaded this image as a search query. Describe the key elements, text, or visual patterns in this image to use as a database search query."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
            ]
        }
    ]
    return vision_llm.invoke(msg).content

# --- CHAIN OF THOUGHT PROMPT ---
cot_system_prompt = """
You are an expert financial and technical analyst AI. You have access to retrieved context which includes text and descriptions of charts/images.

Your Task: Answer the user's question based strictly on the context provided.

Instructions:
1. **Analyze**: First, think step-by-step (Chain of Thought). Break down the user's query.
2. **Correlate**: Look for matches between the text data and the visual summaries.
3. **Synthesize**: Formulate a comprehensive answer.
4. **Cite**: Mention which document the info came from (e.g., [Source: file.pdf]).

If the answer is not in the context, say "I cannot find this information in the documents."
"""

# --- UI LAYOUT ---
st.title("🤖 Multimodal RAG System")
st.markdown("Ask questions about your PDF financial statements and charts.")

# Sidebar for Inputs
with st.sidebar:
    st.header("Input Mechanism")
    query_mode = st.radio("Query Mode:", ["Text Query", "Image Query"])
    
    user_input = ""
    if query_mode == "Text Query":
        user_input = st.text_input("Enter your question:")
    else:
        uploaded_file = st.file_uploader("Upload an image to search similar content:", type=["png", "jpg", "jpeg"])
        if uploaded_file:
            st.image(uploaded_file, caption="Your Query Image")
            with st.spinner("Analyzing image..."):
                user_input = analyze_user_image(uploaded_file)
            st.write(f"**Generated Search Query:** {user_input}")

# Main Chat Logic
if st.button("Generate Response") or (user_input and query_mode == "Text Query"):
    
    if not user_input:
        st.warning("Please enter a question.")
    else:
        # 1. RETRIEVAL
        with st.spinner("Retrieving context..."):
            docs = retriever.invoke(user_input)
        
        # 2. CONTEXT PREPARATION
        text_context = ""
        retrieved_images = []
        
        for doc in docs:
            source = doc.metadata.get("source_file", "Unknown")
            # Safe access to page content
            content = doc.page_content
            doc_type = doc.metadata.get("type", "text")
            
            text_context += f"\n[Source: {source} | Type: {doc_type}]: {content}\n"
            
            # If we retrieved an image summary, keep track of the actual image path for the UI
            if doc_type == "image":
                retrieved_images.append(doc.metadata.get("image_path"))

        # 3. GENERATION (Prompt Engineering)
        messages = [
            ("system", cot_system_prompt),
            ("human", f"Context:\n{text_context}\n\nQuestion: {user_input}")
        ]
        
        with st.spinner("Reasoning..."):
            response = llm.invoke(messages)
        
        # 4. DISPLAY RESULTS
        st.markdown("### 💡 AI Response")
        st.write(response.content)
        
        st.markdown("---")
        st.markdown("### 🔍 Retrieved Evidence")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Text/Summary Context")
            st.text_area("Raw Context", text_context, height=300)
            
        with col2:
            st.subheader("Visual Context")
            if retrieved_images:
                for img_path in retrieved_images:
                    if os.path.exists(img_path):
                        st.image(img_path, caption="Retrieved Chart/Graph", width=300)
            else:
                st.info("No visual documents were highly relevant to this query.")