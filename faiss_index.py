"""
FAISS Index Service Module
This module provides a service for creating and loading FAISS indexes using the Langchain library.
"""
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from core import settings
class FAISSIndexService:
    """Service for creating and loading FAISS indexes."""
    def __init__(self):
        self.vector_store = None
        self.embeddings_model = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY, model=settings.EMBEDDING_MODEL)

    async def create_faiss_index(self, documents):
        """
        Creates a FAISS index asynchronously from a list of document objects and saves it locally.

        This method extracts text content and metadata from each document in the provided list,
        builds a FAISS vector store using the texts and metadata, and then saves the vector store to
        a local path defined by settings.FAISS_INDEX_PATH.
        """
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        self.vector_store = await FAISS.afrom_texts(texts=texts, embedding=self.embeddings_model, metadatas=metadatas) 
        self.vector_store.save_local(settings.FAISS_INDEX_PATH)
        print(f"📚 FAISS Data created and saved")

    def load_index(self):
        """
        Loads the FAISS index from a local file if it exists.

        This method checks whether the index file at the path specified by 
        settings.FAISS_INDEX_PATH exists. If it does, it loads the FAISS index 
        using the provided embeddings_model and enables dangerous deserialization. 
        The loaded index is stored in self.vector_store.
        """
        if os.path.exists(settings.FAISS_INDEX_PATH):
            self.vector_store = FAISS.load_local(settings.FAISS_INDEX_PATH, self.embeddings_model,allow_dangerous_deserialization=True)            
        return self.vector_store
    

  





















  
