from fastapi import FastAPI, HTTPException
import os
import requests
import faiss
from pypdf2 import PdfReader
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
import json

app = FastAPI()

# Configuration
GITHUB_RAW_URL = "https://raw.githubusercontent.com/YOUR_GITHUB_USERNAME/Corporate-Policies/main/CorporatePolicies/"
HF_TOKEN = os.environ.get("HF_TOKEN")
model = SentenceTransformer('all-MiniLM-L6-v2')
faiss_index = None
doc_metadata = []

# Initialize Hugging Face client
client = InferenceClient(token=HF_TOKEN)

# Function to download PDFs from GitHub
def download_pdf_from_github(corp_name, filename):
    url = f"{GITHUB_RAW_URL}{corp_name}/{filename}"
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Save the content to a temporary file
        temp_file_path = f"/tmp/{filename}"
        with open(temp_file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return temp_file_path
    except requests.exceptions.RequestException as e:
        print(f"Error downloading {filename}: {e}")
        return None

# Function to process PDFs and build the FAISS index
def build_index():
    global faiss_index, doc_metadata
    
    docs = []
    metadata = []
    
    corporates = ["ZS", "Cenora"]  # Add more corporates here as needed
    for corp in corporates:
        # NOTE: In a real-world scenario, you would list files from GitHub
        # For simplicity, we assume you know the filenames
        # e.g., using GitHub's API to get repo contents
        filenames = ["policy_terms.pdf", "coverage.pdf"] 
        
        for filename in filenames:
            file_path = download_pdf_from_github(corp, filename)
            if not file_path:
                continue
                
            reader = PdfReader(file_path)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    docs.append(text)
                    metadata.append({"corporate": corp, "file": filename, "page": reader.pages.index(page) + 1})
    
    if docs:
        embeddings = model.encode(docs)
        doc_metadata = metadata
        faiss_index = faiss.IndexFlatL2(embeddings.shape[1])
        faiss_index.add(embeddings)
        print("FAISS index built successfully.")

# Initial index build on startup
build_index()

# API endpoint for the chatbot
@app.post("/query")
async def handle_query(query_data: dict):
    user_query = query_data.get("query")
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    # Simple corporate name extraction
    user_query_lower = user_query.lower()
    found_corp = None
    corporates = {"zs": "ZS", "cenora": "Cenora"}
    for corp_keyword, corp_name in corporates.items():
        if corp_keyword in user_query_lower:
            found_corp = corp_name
            break
            
    if not found_corp:
        return {"answer": "Please specify a corporate name in your query (e.g., ZS, Cenora)."}
    
    # Retrieve relevant documents from the index
    query_embedding = model.encode([user_query])
    D, I = faiss_index.search(query_embedding, k=3) # Retrieve top 3 documents

    context = ""
    for idx in I[0]:
        doc_info = doc_metadata[idx]
        if doc_info["corporate"] == found_corp:
            context += f"Document: {doc_info['file']} (Page {doc_info['page']})\nContent: {doc_info['text']}\n\n"
            
    if not context:
        return {"answer": f"I could not find relevant information for {found_corp} in the provided documents."}
        
    # Generate the answer using the LLM
    prompt_template = f"""You are a helpful assistant that answers questions based on the provided corporate policy documents.
    Provided documents:
    {context}
    
    User question:
    {user_query}
    
    Answer:
    """
    
    try:
        # Use Hugging Face Inference API
        completion = client.text_generation(prompt=prompt_template, max_new_tokens=250)
        
        # NOTE: You'll need to select a suitable model from Hugging Face for text generation
        # e.g., 'mistralai/Mistral-7B-Instruct-v0.2', 'google/gemma-7b'
        # The line above uses a default client. You'll specify the model in a later step.
        
        return {"answer": completion}
    except Exception as e:
        return {"answer": f"An error occurred while generating the answer. Error: {e}"}