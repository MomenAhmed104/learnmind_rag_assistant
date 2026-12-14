"""
RAG Chatbot Module
This module implements a Retrieval-Augmented Generation (RAG) chatbot using Langgraph and FAISS
"""

from core import settings
from prompt import get_prompt, get_redefined_question
from semantic_chuncking import SemanticChunkingService
from faiss_index import FAISSIndexService
import os
import asyncio
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

# Set environment variables for LANGSMITH and OpenAI API key
os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGCHAIN_TRACING_V2
os.environ["LANGSMITH_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY


# Define the RAGChatbot class
# This class is responsible for initializing the RAG chatbot, processing documents, and creating/loading the FAISS index.
class RAGChatbot:
    def __init__(self):
        """
        Initialize a new instance of the RAG Chatbot.
        This constructor sets up the necessary services and configurations required 
        for the chatbot's retrieval-augmented generation (RAG) functionality. It:
            - Initializes the semantic chunking service for text processing.
            - Initializes the FAISS service for managing the vector index.
            - Creates two instances of the ChatOpenAI model:
                • One for standard conversational interactions (with a temperature of 0.5).
                • Another for refined query generation (with a temperature of 0.2).
            - Sets the vector_store attribute to None, to be initialized later as needed.
        """
        
        self.semantic_service = SemanticChunkingService()
        self.faiss_service = FAISSIndexService()
        self.vector_store = None
        
        # Create two instances of the ChatOpenAI model with different temperatures.
        self.llm_refined_query = ChatOpenAI(
            model_name=settings.MODEL_NAME,
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=0.2
        )
        self.llm = ChatOpenAI(
            model_name=settings.MODEL_NAME,
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=0.5
        )

    async def setup_vector_store(self, directory_path: str):
        """Process documents, create/load the FAISS index, and initialize retrieval."""
        if not os.path.exists(settings.FAISS_INDEX_PATH):
            print("🛠️ Creating FAISS index...")
            documents = await self.semantic_service.process_directory(directory_path)
            if not documents:
                print(" No documents found! ⚠️")
                return
            self.semantic_service.save_documents_to_json(documents, directory_path + ".json")
            await self.faiss_service.create_faiss_index(documents)
            self.vector_store = self.faiss_service.vector_store
        else:
            print("📥 Loading FAISS index...")
            self.vector_store = self.faiss_service.load_index()
        print("🔍 FAISS index initialized successfully!")


# Instantiate the RAGChatbot class
global_rag_chatbot = RAGChatbot()



# Define the RAGChatbotState 
class RAGChatbotState(TypedDict):
    question: str
    redifined_question: Optional[str]
    context: List[Document]  # List of retrieved Document objects.
    answer: Optional[str]
    chat_history: List[dict]    # RAG-specific conversation history.
    educational_material: Optional[List[str]]  # material filter field



# Define the Node function to generate a refined query
async def get_context_query(state: RAGChatbotState) -> str:
    """
    Generates a refined query from state asynchronously.
    Builds a prompt using chat history, question, and educational material,
    then invokes llm_refined_query.invoke and updates state['redifined_question'].
    Returns the refined query.
    """
    if not state.get("chat_history"):
        history_str = "لا يوجد سجل محادثة سابق."
    else:
        history_str = "\n".join(f'{msg["role"]}: {msg["content"]}' for msg in state["chat_history"])
    
    prompt = get_redefined_question(history_str, state['question'], state.get("educational_material"))

    response = await asyncio.to_thread(global_rag_chatbot.llm_refined_query.invoke, prompt)
    refined = response.content.strip()
    state['redifined_question'] = refined
    return refined


# Define the Node function to retrieve context from the vector store
async def retrieve_context(state: RAGChatbotState) -> RAGChatbotState:
    """
    Asynchronously retrieves and refines the context for a given RAGChatbotState.

    The function checks whether a global vector store is available:
        - If not, the state's "context" is set to an empty list.
        - If available, it obtains a refined search query via get_context_query, then
          performs a similarity search on the vector store to retrieve up to 10 documents.
          
    If the state includes an "educational_material" key, the function filters the retrieved
    documents by comparing each document's "educational_material" metadata with the provided
    materials list. The state's "context" is set to the filtered results if any match is found,
    or to the full retrieved set otherwise.

    Parameters:
        state (RAGChatbotState): The state object containing context and optional educational
                                 material information, which will be updated with the search context.

    Returns:
        RAGChatbotState: The updated state object with the "context" key populated with the relevant
                          documents retrieved from the vector store.
    """
    if global_rag_chatbot.vector_store is None:
        state["context"] = []
    else:
        refined_query = await get_context_query(state)
        docs_retrieved = global_rag_chatbot.vector_store.similarity_search(refined_query, k=10)
        if state.get("educational_material"):
            selected_materials = [x.strip() for x in state["educational_material"]]
            filtered_docs = []
            for doc in docs_retrieved:
                doc_material = doc.metadata.get("educational_material", "").strip()
                if doc_material in selected_materials:
                    filtered_docs.append(doc)
            state["context"] = filtered_docs if filtered_docs else docs_retrieved
        else:
            state["context"] = docs_retrieved
    return state

# Define the Node function to generate an answer using the retrieved contex
async def generate_answer(state: RAGChatbotState) -> RAGChatbotState:
    if state.get("context"):
        docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    else:
        docs_content = "لم يتم استرجاع سياق."
    if state.get("chat_history"):
        history_str = "\n".join(f'{msg["role"]}: {msg["content"]}' for msg in state["chat_history"])
    else:
        history_str = "لا يوجد سجل محادثة سابق."
    prompt_text = get_prompt(
        state['question'],
        docs_content,
        history_str,
        state.get('redifined_question', ''),
        state.get("educational_material")
    )
    state["full_prompt"] = prompt_text
    response = await asyncio.to_thread(global_rag_chatbot.llm.invoke, [HumanMessage(content=prompt_text)])
    if isinstance(response, list):
        response_content = response[0].content
    else:
        response_content = getattr(response, "content", "")
    
    state["answer"] = response_content
    state["chat_history"].append({"role": "ai", "content": response_content})
    return state


# Define the function to compile the RAG chatbot graph
# This function creates a state graph for the RAG chatbot, defining the sequence of operations.

def compile_graph() -> StateGraph:
    """
    Compile the state graph for the RAG chatbot.
    This function constructs a state graph using the RAGChatbotState and adds the necessary
    nodes and edges to define the chatbot's workflow. It adds the "retrieve_context" and 
    "generate_answer" nodes with their corresponding functions and sets "retrieve_context" as 
    the entry point. An edge is created from "retrieve_context" to "generate_answer", and 
    finally, an edge is added from "generate_answer" to the END state.
    """

    graph = StateGraph(RAGChatbotState)
    graph.add_node("retrieve_context", retrieve_context)
    graph.add_node("generate_answer", generate_answer)
    graph.set_entry_point("retrieve_context")
    graph.add_edge("retrieve_context", "generate_answer")
    graph.add_edge("generate_answer", END)
    return graph.compile()


# Define the RAGChatbotGraph class
class RAGChatbotGraph:
    def __init__(self):
        self.compiled_graph = compile_graph()

    async def run(self, state: RAGChatbotState) -> RAGChatbotState:
        outputs = [output async for output in self.compiled_graph.astream(state)]
        return outputs[-1] if outputs else state

# Define the sync_rag_interface function
def sync_rag_interface(question: str, user_id: str, history: Optional[List[dict]] = None, educational_material: Optional[List[str]] = None):
    # Construct the initial state. The UI should be responsible for updating chat_history.
    state: RAGChatbotState = {
        "question": question,
        "redifined_question": None,
        "context": [],
        "answer": None,
        "chat_history": history if history else [],
        "educational_material": educational_material if educational_material else []
    }
    final_state = asyncio.run(RAGChatbotGraph().run(state))
     # Check if the final state contains the answer at the top-level
    if "answer" in final_state and final_state["answer"]:
        answer = final_state["answer"]
    # Otherwise, check if it is nested under "generate_answer"
    elif "generate_answer" in final_state and "answer" in final_state["generate_answer"]:
        answer = final_state["generate_answer"]["answer"]
    else:
        answer = "لم يتم توليد رد."

    return {
        "text": answer,
        "chat_history": final_state.get("chat_history", []),
        "full_prompt": final_state.get("full_prompt", None),
        "context": final_state.get("context", [])
    }


async def initialize_rag():
    await global_rag_chatbot.setup_vector_store(settings.SOURCE_DATA)
    print("RAG chatbot is Ready 🚀")

asyncio.run(initialize_rag())


