# shared.py
import os
from dotenv import load_dotenv  # <--- Ye line zaroori hai
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
import operator
from langchain_openai import ChatOpenAI

# 1. Environment Variables Load karein (Force Load)
load_dotenv()

# 2. State Define karein
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    context: str
    model: str
    route: str
    strategy: str  # <--- Ye line add karein (selection ke liye)

# 3. Model Selector
def get_llm(model_name: str = "google/gemini-2.0-flash-001"):
    # Ab ye zaroor load hoga
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    

    return ChatOpenAI(
        model=model_name,
        api_key=openrouter_api_key,  # type: ignore
        base_url="https://openrouter.ai/api/v1",
        temperature=0
    )