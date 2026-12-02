from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_community.vectorstores import FAISS
import os

file_path = os.path.join(
    os.path.dirname(__file__),
    'documents',
    'tcs_clean.pdf'
)
loader = PyPDFLoader(file_path)
documents = loader.load() 
print('total pages are..', len(documents))

splitter = RecursiveCharacterTextSplitter(chunk_size=2000,
                                          chunk_overlap=500,)
mychunks = splitter. split_documents(documents) 
print('total chunks..are..', len(mychunks))


embeddings = HuggingFaceEmbeddings(model='sentence-transformers/all-mpnet-base-v2')


vector_store = FAISS.from_documents(
    documents=mychunks,
    embedding=embeddings
)

vector_store.save_local('faiss_index') #this is our database name 
print('successfully saved pdf into faiss db ... ')