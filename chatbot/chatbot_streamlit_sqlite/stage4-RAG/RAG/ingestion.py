import os
import json
import hashlib
import tempfile

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from RAG.embedding_model import get_embeddings

# ************************ Configuration ************************

DB_FOLDER = "faiss_db"

# ************************ Document Ingestion ************************

def process_documents(uploaded_files, thread_id):

    # Define paths without creating the thread folder
    db_path = Path(DB_FOLDER) / thread_id

    manifest_path = db_path / "processed_files.json"

    index_path = db_path / "index.faiss"

    pkl_path = db_path / "index.pkl"


    # Load previously processed file hashes
    if manifest_path.exists():

        with open(manifest_path, "r", encoding="utf-8") as file:

            processed_files = json.load(file)

    else:

        processed_files = {}


    # Create text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )


    all_chunks = []

    new_files = {}

    skipped_files = []


    # Temporary folder for loading uploaded PDFs
    with tempfile.TemporaryDirectory() as temp_dir:

        for uploaded_file in uploaded_files:

            # Read PDF content
            file_content = uploaded_file.getvalue()


            # Generate unique hash based on PDF content
            file_hash = hashlib.sha256(
                file_content
            ).hexdigest()


            # Skip already processed or duplicate PDFs
            if (
                file_hash in processed_files
                or file_hash in new_files
            ):

                skipped_files.append(uploaded_file.name)

                continue


            # Save uploaded PDF temporarily
            pdf_path = Path(temp_dir) / Path(uploaded_file.name).name

            with open(pdf_path, "wb") as file:

                file.write(file_content)


            # Load PDF
            loader = PyPDFLoader(str(pdf_path))

            documents = loader.load()


            # Add useful metadata to every page
            for document in documents:

                document.metadata["source"] = uploaded_file.name

                document.metadata["thread_id"] = thread_id


            # Split documents into smaller chunks
            chunks = splitter.split_documents(documents)


            # Remove empty chunks
            chunks = [
                chunk for chunk in chunks
                if chunk.page_content.strip()
            ]


            if not chunks:

                raise ValueError(
                    f"No readable text found in {uploaded_file.name}"
                )


            all_chunks.extend(chunks)

            new_files[file_hash] = uploaded_file.name


    # If all uploaded PDFs were duplicates
    if not all_chunks:

        return {
            "status": "skipped",
            "message": "All documents were already processed.",
            "skipped_files": skipped_files
        }


    # Initialize embedding model
    embeddings = get_embeddings()


    # Check whether FAISS database already exists
    if index_path.exists():

        # Check whether FAISS database is complete
        if not pkl_path.exists():

            raise ValueError(
                "FAISS database is incomplete."
            )


        # Load existing vector database
        vector_store = FAISS.load_local(
            folder_path=str(db_path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )


        # Generate embeddings and add only new chunks
        vector_store.add_documents(all_chunks)


    else:

        # Generate embeddings and create new FAISS database
        vector_store = FAISS.from_documents(
            documents=all_chunks,
            embedding=embeddings
        )


    # Create thread folder only after successful embedding generation
    db_path.mkdir(parents=True, exist_ok=True)


    # Save FAISS database permanently
    vector_store.save_local(str(db_path))


    # Update processed file records
    processed_files.update(new_files)


    # Write manifest temporarily before replacing the original
    temporary_manifest = manifest_path.with_suffix(".tmp")

    with open(
        temporary_manifest,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            processed_files,
            file,
            indent=4
        )


    # Replace manifest only after successful writing
    os.replace(
        temporary_manifest,
        manifest_path
    )


    return {
        "status": "success",
        "processed_files": list(new_files.values()),
        "skipped_files": skipped_files,
        "total_chunks": len(all_chunks)
    }