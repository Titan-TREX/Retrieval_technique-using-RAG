from langchain_core.messages import SystemMessage, HumanMessage
from shared import AgentState, get_llm
from chroma_utils import vectorstore

# --- Helper Function ---
def retrieve_documents(queries):
    unique_docs = {}
    for q in queries:
        results = vectorstore.similarity_search(q, k=2)
        for doc in results:
            if doc.page_content not in unique_docs:
                unique_docs[doc.page_content] = doc
    return list(unique_docs.values())

# --- NOTE: ROUTER NODE DELETE KAR DIYA HAI ---
# Kyunke hum chahte hain har sawal pehle PDF mein check ho.

# --- 2. RAG Node (Retrieval Strategies) ---
def rag_node(state: AgentState):
    messages = state["messages"]
    question = messages[-1].content
    llm = get_llm(state.get("model"))
    
    # Strategy fetch karein (Default: multi_query)
    strategy = state.get("strategy", "multi_query")
    
    search_queries = []

    # --- DEBUG START ---
    print("\n" + "="*60)
    print(f" STRATEGY SELECTED: {strategy.upper()}")
    print(f" Original User Question: \"{question}\"")
    print("-" * 60)

    if strategy == "multi_query":
        print(" Generating variations using LLM...")
        prompt = f"""Generate 3 different versions of this question to improve retrieval. 
        Original: {question}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        variations = [line.strip() for line in response.content.split('\n') if line.strip()]
        search_queries = variations + [question]

    elif strategy == "hyde":
        print("Generating Hypothetical Answer (HyDE)...")
        prompt = f"""Write a hypothetical passage that answers this question. 
        Question: {question}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        search_queries = [response.content]

    elif strategy == "step_back":
        print("🔙 Generating Step-Back (Abstract) Question...")
        prompt = f"""Step back and paraphrase the user's question to a more generic, high-level question.
        Original: {question}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        search_queries = [question, response.content]

    elif strategy == "semantic":
        print(" Reformulating Query (Semantic Adjustment)...")
        prompt = f"""Rewrite the following user question to use precise, semantic, and technical terminology. 
        Remove unnecessary noise words. Return ONLY the reformulated question.
        Original: {question}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        search_queries = [response.content.strip()]

    elif strategy == "keyword":
        print(" Performing Keyword Extraction & Expansion...")
        prompt = f"""Extract important keywords and synonyms from the question. 
        Return a SINGLE string of keywords separated by spaces.
        Original Question: {question}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        search_queries = [response.content.strip()]

    elif strategy == "domain_template":
        print("Applying Domain-Specific Template...")
        prompt = f"""Map the user's question to this template:
        'Context: [Field] | Topic: [Subject] | Query: [Keywords]'
        Original Question: {question}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        search_queries = [response.content.strip()]

    else: # Basic
        print("🔍 Using Basic Search...")
        search_queries = [question]

    # --- FINAL DEBUGGING ---
    print("\n📋 [FINAL QUERY LIST] These queries will be sent to Vector DB:")
    for idx, q in enumerate(search_queries, 1):
        print(f"   {idx}. {q.replace(chr(10), ' ')[:100]}...") # Limit display length

    # Retrieve Docs
    final_docs = retrieve_documents(search_queries)
    context_text = "\n\n".join([doc.page_content for doc in final_docs])
    
    # State update
    return {"context": context_text}


# --- 3. Answer Node (Hybrid Logic) ---
def answer_node(state: AgentState):
    messages = state["messages"]
    context = state.get("context", "")
    llm = get_llm(state.get("model"))
    
    # Hybrid Prompt: Pehle PDF, phir apni knowledge
    system_text = f"""You are a helpful and intelligent assistant.
    
    INSTRUCTIONS:
    1. First, analyze the provided 'Context' (retrieved from uploaded documents) below.
    2. If the answer to the user's question is present in the Context, answer ONLY using the Context.
    3. If the Context is empty OR does not contain the relevant answer, then ignore the Context and answer using your own internal knowledge.
    4. Start your response by stating source: " (From PDF)" or " (General Knowledge)".

    ----------------
    Context from PDF:
    {context if context else "No relevant documents found."}
    ----------------
    """

    prompt = [SystemMessage(content=system_text)] + messages
    response = llm.invoke(prompt)
    return {"messages": [response]}