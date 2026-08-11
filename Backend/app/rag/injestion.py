from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.vector_store import get_vector_store

def injest_pdf(file_path : str):
    loader = PyPDFLoader(file_path)
    doc = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 500, overlap = 50)

    chunks = splitter.spilt_documents(doc)

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)

    return{
        "pages" : len(doc),
        "chunks" : len(chunks)
    }



