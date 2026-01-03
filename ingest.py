import os
import pymupdf4llm
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_experimental.text_splitter import SemanticChunker

load_dotenv()

def ingest():
    # 1. Convert PDF to Markdown to keep "Structure" (Strategy, Risk, etc.)
    print("Converting PDF to Markdown (Structure-Aware)...")
    # This extracts text but keeps headers as # Header
    md_text = pymupdf4llm.to_markdown("mgplc-annual-report-and-accounts-2024.pdf") 
    
    # 2. Split by Headers (The "Section-Aware" part)
    # We tell it: "Every time you see a header, that's a new section."
    headers_to_split_on = [
        ("#", "Section"),          # Big headers (e.g., "Strategic Report")
        ("##", "Sub-Section"),     # Smaller headers (e.g., "Risk Management")
        ("###", "Topic"),          # Specifics
    ]
    
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    md_header_splits = markdown_splitter.split_text(md_text)

    print(f"Found {len(md_header_splits)} logical sections based on headers.")

    # 3. Add Metadata (Year, Report Type) - Hardcoded for now, or extracted via LLM
    print("Enriching Metadata...")
    for doc in md_header_splits:
        doc.metadata["year"] = "2024"
        doc.metadata["doc_type"] = "Annual Report"
        # The 'Section' and 'Sub-Section' are ALREADY added to metadata 
        # automatically by MarkdownHeaderTextSplitter!
        
    # 4. Semantic Chunking (Refinement)
    # Inside those big sections, we still might need to split huge text.
    # We use 'SemanticChunker' which splits when the topic changes (using embeddings).
    print("Applying Semantic Chunking to large sections...")
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    semantic_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    
    final_documents = semantic_splitter.split_documents(md_header_splits)
    
    print(f"Final Count: {len(final_documents)} semantic chunks.")
    
    # 5. Save to Vector Store
    print("Saving to FAISS Vector DB...")
    vectorstore = FAISS.from_documents(final_documents, embeddings)
    vectorstore.save_local("faiss_index_advanced")
    print("Done! Index saved to 'faiss_index_advanced'.")

    # Debug: Check the metadata of a random chunk
    print("\n--- Metadata Example ---")
    print(final_documents[5].metadata)

if __name__ == "__main__":
    ingest()