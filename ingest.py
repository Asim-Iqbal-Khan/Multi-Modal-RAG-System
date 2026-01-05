import os
import base64
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
# --- NEW IMPORT ---
from langchain_community.vectorstores.utils import filter_complex_metadata

# --- 1. LOAD SECRETS ---
load_dotenv()

# Check if key exists
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found. Make sure your .env file is created and saved!")

# CONFIGURATION
DATA_FOLDER = "./data" 
DB_PATH = "./chroma_db"

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def summarize_image(image_path):
    """Uses GPT-4o-mini to describe charts/graphs for indexing."""
    base64_image = encode_image(image_path)
    
    llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=300) 
    
    msg = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in detail. If it is a chart or graph, capture the specific data points, axis labels, and trends. This description will be used for retrieval."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
            ]
        }
    ]
    response = llm.invoke(msg)
    return response.content

def process_pdfs():
    print("--- Starting Ingestion ---")
    
    output_path = "./extracted_images"
    os.makedirs(output_path, exist_ok=True)

    all_documents = []
    
    if not os.path.exists(DATA_FOLDER):
        print(f"Error: Directory '{DATA_FOLDER}' not found. Please create it and add PDFs.")
        return

    for pdf_file in os.listdir(DATA_FOLDER):
        if pdf_file.endswith(".pdf"):
            print(f"Processing {pdf_file}...")
            try:
                loader = UnstructuredPDFLoader(
                    os.path.join(DATA_FOLDER, pdf_file),
                    mode="elements",
                    strategy="hi_res",
                    extract_images_in_pdf=True,
                    image_output_dir_path=output_path
                )
                docs = loader.load()
                
                for doc in docs:
                    doc.metadata["source_file"] = pdf_file
                    
                    if doc.metadata.get("category") == "Image":
                        image_path = doc.metadata.get("image_path")
                        if image_path:
                            print(f"Summarizing Image: {image_path}")
                            try:
                                summary = summarize_image(image_path)
                                new_doc = Document(
                                    page_content=summary,
                                    metadata={
                                        "source_file": pdf_file,
                                        "type": "image",
                                        "image_path": image_path,
                                        "page": doc.metadata.get("page_number", 0)
                                    }
                                )
                                all_documents.append(new_doc)
                            except Exception as e:
                                print(f"Failed to summarize {image_path}: {e}")
                    else:
                        doc.metadata["type"] = "text"
                        # Ensure page number is safe
                        doc.metadata["page"] = doc.metadata.get("page_number", 0)
                        all_documents.append(doc)
            except Exception as e:
                print(f"Error processing {pdf_file}: {e}")

    print(f"Total chunks processed: {len(all_documents)}")

    if len(all_documents) == 0:
        print("No documents found to ingest.")
        return

    # --- CRITICAL FIX: CLEAN METADATA ---
    print("Cleaning metadata for ChromaDB...")
    all_documents = filter_complex_metadata(all_documents)

    # Create Embeddings & Vector Store
    embedding_function = OpenAIEmbeddings(model="text-embedding-3-small")
    
    vectorstore = Chroma.from_documents(
        documents=all_documents,
        embedding=embedding_function,
        persist_directory=DB_PATH
    )
    print("--- Ingestion Complete. Vector DB Saved. ---")

if __name__ == "__main__":
    process_pdfs()