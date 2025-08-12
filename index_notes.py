# index_notes.py
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# ============================
# Load environment variables
# ============================
load_dotenv()  # Reads .env file and sets environment variables
# Now OPENAI_API_KEY is available from os.environ

# ============================
# Load documents from notes/
# ============================
loaders = [
    DirectoryLoader("notes", glob="*.txt"),
    DirectoryLoader("notes", glob="*.pdf", loader_cls=PyPDFLoader)
]
docs = []
for loader in loaders:
    try:
        docs.extend(loader.load())
    except Exception as e:
        print(f"Error loading documents with {loader}: {e}")

print(f"📄 Loaded {len(docs)} documents from notes folder.")

# ============================
# Split documents into chunks
# ============================
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = splitter.split_documents(docs)

# ============================
# Embed and store in Chroma
# ============================
vectorstore = Chroma.from_documents(
    splits,
    OpenAIEmbeddings(),
    persist_directory="vectorstore"
)
vectorstore.persist()

print("✅ Notes have been indexed and stored in vectorstore/")
