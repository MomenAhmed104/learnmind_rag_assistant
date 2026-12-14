"""
This module provides a service for semantic chunking of Arabic text files.
to retrieve relevant context from educational materials.
"""
import os
import re
import json
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import OpenAIEmbeddings
from core import settings
import asyncio
from langchain_openai import OpenAIEmbeddings
from PyPDF2 import PdfReader

# Extract text from the PDF files using Pypdf2

# Extract text from PDF using PyPDF2
def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file using PyPDF2."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        raise RuntimeError(f"Error extracting text from PDF: {e}")



#Define the SemanticChunkingService class
# This class is responsible for chunking Arabic text files semantically.
class SemanticChunkingService:
    def __init__(self):
        self.embeddings_model = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY, model=settings.EMBEDDING_MODEL)
        self.chunker = SemanticChunker(self.embeddings_model, 
                                       breakpoint_threshold_type="gradient", 
                                       breakpoint_threshold_amount=settings.TEMPERATURE_THRESHOLD,
                                       number_of_chunks=None,
                                       min_chunk_size=settings.CHUNK_SIZE)

    def normalize_arabic(self, text):
        """
        Normalize Arabic text:
        - Remove diacritics.
        - Normalize different forms of alif.
        - Optionally convert taa marbuta to ha (if desired).
        """
        # Remove Arabic diacritics (تشكيل)
        text = re.sub(r'[\u064B-\u0652]', '', text)
        # Normalize various forms of alif to a bare alif
        text = re.sub(r'[إأآا]', 'ا', text)
        return text

    def clean_text(self, text):
        """
        Clean Arabic text by:
        - Removing non-printable characters.
        - Normalizing Arabic letters and removing diacritics.
        - Removing stray backticks.
        - Normalizing whitespace.
        """
        # Remove non-printable characters
        text = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', text)
        # Normalize Arabic text (remove diacritics, normalize alif, etc.)
        text = self.normalize_arabic(text)
        # Remove stray backticks and similar artifacts
        text = text.replace("`", "")
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def process_file(self, filepath):
            """
            Processes a file by reading its contents, chunking the text, cleaning each chunk, and attaching metadata.
            This method opens the file at the given filepath, reads all lines, and joins them into a single string.
            It then calculates the number of chunks based on an average chunk size (default is 120 words) and updates the
            chunker's configuration accordingly. The file's basename (without extension) is used to add metadata (key: "educational_material")
            to each generated document. Finally, each document's content is cleaned before the list of documents is returned.
            Args:
                filepath (str): The path to the file to be processed.
            Returns:
                List[Document]: A list of document objects, each containing a cleaned chunk of the file's text and associated metadata.
            Raises:
                IOError: If the file cannot be opened or read.
            """
            
            with open(filepath, "r", encoding="utf-8") as f:
                docs = f.readlines()
            # join docs into a single string
            file_text = "".join(docs)

            word_count = len(file_text.split())
            avg_chunk_size = 120  # words
            number_of_chunks = max(1, word_count // avg_chunk_size)

            self.chunker.number_of_chunks = number_of_chunks
            filename = os.path.basename(filepath).split(".")[0]
            documents = self.chunker.create_documents([file_text], metadatas=[{"educational_material": filename}])
            for doc in documents:
                doc.page_content = self.clean_text(doc.page_content)
            return documents

    async def process_directory(self, directory):
        """
        Asynchronously processes all text (.txt) files in the given directory.
        The function scans the specified directory for files ending with ".txt", processes each file in a separate thread using the `process_file` method, and gathers the results asynchronously. Each file's processing should return a list of documents, and all these lists are flattened into a single summary list.
        Parameters:
            directory (str): The path to the directory containing text files.
        Returns:
            list: A flattened list of documents obtained from processing all valid text files in the directory.
        """

        tasks = [
            asyncio.to_thread(self.process_file, os.path.join(directory, filename))
            for filename in os.listdir(directory) if filename.lower().endswith('.txt')
        ]
        documents_lists = await asyncio.gather(*tasks)
        # Flatten the list of document lists
        all_documents = [doc for sublist in documents_lists for doc in sublist]
        return all_documents

    def save_documents_to_json(self, documents, filename):
        """
        Save a list of document objects to a JSON file.
        This method converts each document in the `documents` list into a dictionary 
        with 'content' (derived from the document's `page_content`) and 'metadata' 
        (from the document's `metadata`). It then writes the list of dictionaries
        into the specified JSON file with UTF-8 encoding.
        Parameters:
            documents (List[Document]): A list of document objects. Each document
                is expected to have the attributes `page_content` (for content) and 
                `metadata` (for additional information).
            filename (str): The file path or name where the JSON output will be saved.
        Returns:
            None
        """

        docs_dict = [{'content': doc.page_content, 'metadata': doc.metadata} for doc in documents]
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(docs_dict, f, indent=4, ensure_ascii=False)



#--- Example usage ---

# Extract text from PDF files in the directory "LearnMind\services\data"
#directory = r"LearnMind\services\data"
#pdf_files = [f for f in os.listdir(directory) if f.endswith('.pdf')]
#for pdf_file in pdf_files:
#    pdf_path = os.path.join(directory, pdf_file)
#    text = extract_text_from_pdf(pdf_path)
#    text_file_path = os.path.splitext(pdf_path)[0] + ".txt"
#    with open(text_file_path, "w", encoding="utf-8") as text_file:
#        text_file.write(text)

#test semantic chunking with data "LearnMind\services\data"

#chunking_service = SemanticChunkingService()

# Define the directory containing the PDF files
#directory = r"LearnMind\data\text_data"
# Process the directory and save documents to JSON
#documents = asyncio.run(chunking_service.process_directory(directory))
#chunking_service.save_documents_to_json(documents, os.path.join(directory, "processed_documents_text.json"))         