import os
import time
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Securely load your free Google API Key
load_dotenv()

def build_vector_store():
    print("Loading Gemini Embedding Model...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    
    print("Reading Gita Dataset...")
    df = pd.read_csv("gita_dataset.csv")
    
    documents = []
    
    # 2. Iterate through the dataset and structure the Documents
    for index, row in df.iterrows():
        english_text = str(row['english'])
        
        metadata = {
            "chapter": int(row['chapter']),
            "verse": int(row['verse']),
            "sanskrit_shloka": str(row['sanskrit'])
        }
        
        doc = Document(page_content=english_text, metadata=metadata)
        documents.append(doc)
    
    print(f"Successfully formatted {len(documents)} verses.")
    print("Ingesting into ChromaDB in batches to respect free-tier API limits...")
    
    # 3. Initialize an empty local database
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory="./chroma_db",
        collection_name="bhagavad_gita"
    )
    
    # 4. The Fix: Batching and Sleep Timers
    batch_size = 80  # Stay safely under the 100 requests/minute limit
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        print(f"Ingesting verses {i} to {i + len(batch)}...")
        
        # Add this specific batch to the database
        vectorstore.add_documents(batch)
        
        # If there are still more verses to go, tell Python to sleep for 60 seconds
        if i + batch_size < len(documents):
            print("Batch complete. Waiting 60 seconds for API quota to reset...")
            time.sleep(60) 
            
    print("Database built successfully! The RAG backend is ready.")

if __name__ == "__main__":
    build_vector_store()