# chroma_utils.py
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Embedding Model (Free Local Model)
embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Vector Store Setup
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_function
)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_split_document(file_path: str):
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.docx'):
        loader = Docx2txtLoader(file_path)
    else:
        return []
    return text_splitter.split_documents(loader.load())

def index_document_to_chroma(file_path: str, file_id: int):
    splits = load_and_split_document(file_path)
    if not splits:
        return False
    
    for split in splits:
        split.metadata['file_id'] = file_id
    
    vectorstore.add_documents(splits)
    return True

def delete_doc_from_chroma(file_id: int):
    # Chroma se delete karne ka logic
    docs = vectorstore.get(where={"file_id": file_id})
    if docs['ids']:
        vectorstore.delete(ids=docs['ids'])
        return True
    return False