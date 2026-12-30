from pathlib import Path
from langchain_community.vectorstores import FAISS
from RAG.embedding_model import get_embeddings



# ************************ Configuration ************************

DB_FOLDER = "faiss_db"


# ************************ Document Retrieval ************************

def search_documents(question, thread_id):

    # Get current conversation's database path
    db_path = Path(DB_FOLDER) / thread_id


    # Check whether vector database exists
    if not (db_path / "index.faiss").exists():

        return (
            "No PDF documents are available "
            "in this conversation."
        )


    # Initialize same embedding model used during ingestion
    embeddings = get_embeddings()


    # Load existing FAISS database
    vector_store = FAISS.load_local(
        folder_path=str(db_path),
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )


    # Retrieve top 4 relevant chunks
    documents = vector_store.similarity_search(
        question,
        k=7
    )


    # Handle empty retrieval result
    if not documents:

        return "No relevant document chunks found."


    # Prepare context with source information
    context = []


    for document in documents:

        source = document.metadata.get(
            "source",
            "Unknown"
        )

        # PDF page index starts from 0
        page = document.metadata.get("page", 0) + 1


        context.append(
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )


    # Return retrieved chunks as a single string
    return "\n\n".join(context)