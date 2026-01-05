import shutil
import os
from enum import Enum
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional

# --- UPDATED IMPORTS ---
# get_all_documents (List ke liye) aur delete_doc_from_chroma (Delete ke liye) add kiya hai
from db_utils import insert_chat_history, get_chat_history, insert_document_record, delete_document_record, get_all_documents
from chroma_utils import index_document_to_chroma, delete_doc_from_chroma
from langgraph_agent import agent
from langchain_core.messages import HumanMessage, AIMessage

app = FastAPI()

# --- 1. Strategy Options ---
class RetrievalStrategy(str, Enum):
    MULTI_QUERY = "multi_query"
    HYDE = "hyde"
    STEP_BACK = "step_back"
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    DOMAIN_TEMPLATE = "domain_template"
    BASIC = "basic"

# --- 2. Input Models ---
class QueryInput(BaseModel):
    question: str
    session_id: str = "default_session"
    model: str = "gpt-4o"

class QueryResponse(BaseModel):
    answer: str
    session_id: str

# Delete ke liye Input Model
class DeleteFileRequest(BaseModel):
    file_id: int

# --- API Endpoints ---

@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(
    query: QueryInput,
    strategy: RetrievalStrategy = Query(
        RetrievalStrategy.MULTI_QUERY, 
        description="Select the retrieval technique to use"
    )
):
    # 1. Load History
    history_records = get_chat_history(query.session_id)
    
    # 2. Convert History
    messages = []
    for record in history_records:
        if record['role'] == 'human':
            messages.append(HumanMessage(content=record['content']))
        else:
            messages.append(AIMessage(content=record['content']))
            
    # 3. Add Current Question
    messages.append(HumanMessage(content=query.question))
    
    # 4. Run Agent
    try:
        result = agent.invoke({
            "messages": messages,
            "model": query.model,
            "strategy": strategy.value  
        })
        bot_answer = result["messages"][-1].content
        
        # 5. Save History
        insert_chat_history(query.session_id, query.question, bot_answer, query.model)
        
        return {"answer": bot_answer, "session_id": query.session_id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-doc")
def upload_document(file: UploadFile = File(...)):
    temp_filename = f"temp_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        file_id = insert_document_record(file.filename)
        success = index_document_to_chroma(temp_filename, file_id)
        
        if success:
            return {"message": "File uploaded and indexed", "file_id": file_id}
        else:
            # Agar vector store mein fail hua to DB se bhi hatao
            delete_document_record(file_id)
            raise HTTPException(status_code=500, detail="Indexing failed")
            
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

# --- NEW ENDPOINTS (JO AAPNE MANGE THE) ---

@app.get("/list-docs")
def list_documents():
    """Uploaded files ki list dekhne ke liye"""
    return get_all_documents()

@app.post("/delete-doc")
def delete_document(request: DeleteFileRequest):
    """File ko database aur vector store dono se delete karne ke liye"""
    
    # 1. Pehle ChromaDB (Vectors) se delete karein
    chroma_delete_success = delete_doc_from_chroma(request.file_id)
    
    if chroma_delete_success:
        # 2. Agar wahan se delete ho gaya, to SQLite se bhi uda dein
        db_delete_success = delete_document_record(request.file_id)
        
        if db_delete_success:
            return {"message": f"File ID {request.file_id} deleted successfully"}
        else:
            return {"message": "Deleted from Vector DB but failed to delete from SQL DB"}
    else:
        raise HTTPException(status_code=404, detail="File not found in Vector DB")