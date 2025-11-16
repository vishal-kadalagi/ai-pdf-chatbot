# ingestion.py
import os
import torch
from utils import extract_text_from_pdf_bytes, chunk_text
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def ingest_pdf_bytes(file_bytes_list, persist_dir="./db", chunk_size=1000, chunk_overlap=200):
    os.makedirs(persist_dir, exist_ok=True)

    all_docs = []

    for name, file_bytes in file_bytes_list:
        raw_text = extract_text_from_pdf_bytes(file_bytes)
        docs = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Add metadata
        for d in docs:
            d.metadata = {"source": name}

        all_docs.extend(docs)

    # Initialize embeddings with proper device configuration
    embeddings = None
    
    # Primary path: Try with explicit device configuration
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"device": "cpu"}
        )
    except Exception as e1:
        # Secondary path: Fallback without device specification
        try:
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        except Exception as e2:
            # Tertiary path: Try with trust_remote_code
            try:
                embeddings = HuggingFaceEmbeddings(
                    model_name="all-MiniLM-L6-v2",
                    model_kwargs={"trust_remote_code": True}
                )
            except Exception as e3:
                # Final path: Try a different model with explicit CPU device
                try:
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2",
                        model_kwargs={"device": "cpu"}
                    )
                except Exception as e4:
                    # Last resort: Try with minimal configuration and different model
                    try:
                        from sentence_transformers import SentenceTransformer
                        # Try to directly initialize the model to see if it works
                        model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
                        # If successful, create embeddings with the working model
                        embeddings = HuggingFaceEmbeddings(
                            model_name="all-MiniLM-L6-v2",
                            model_kwargs={"device": "cpu", "trust_remote_code": True}
                        )
                    except Exception as e5:
                        # If all else fails, provide a clear error message
                        raise Exception(f"Failed to initialize embeddings model. Please check your installation and internet connection. Common solutions: 1) Check internet connection 2) Reinstall sentence-transformers: pip install --force-reinstall sentence-transformers 3) Use a different model. Errors: {str(e1)[:50]}...")

    # Check if FAISS already exists
    faiss_index_path = os.path.join(persist_dir, "index.faiss")
    if os.path.exists(faiss_index_path):
        vectorstore = FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)
        vectorstore.add_documents(all_docs)
    else:
        vectorstore = FAISS.from_documents(all_docs, embeddings)
        vectorstore.save_local(persist_dir)

    return vectorstore
