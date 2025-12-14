import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import tempfile
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="PDF Chat Assistant", page_icon="📄", layout="wide")

st.title("📄 PDF Chat Assistant")
st.markdown("*Built by Asfand Yar | ML Engineer*")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("📁 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file:
        with st.spinner("Processing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(documents)
            
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.vectorstore = Chroma.from_documents(splits, embeddings)
            
            os.unlink(tmp_path)
            st.success(f"✅ Loaded {len(splits)} chunks from PDF")

if st.session_state.vectorstore:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    
    if prompt := st.chat_input("Ask about your PDF..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
                docs = retriever.invoke(prompt)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)
                
                system_prompt = f"""Answer based on this context:
                
{context}

If the answer is not in the context, say "I don't have information about that in the document."
"""
                messages = [
                    ("system", system_prompt),
                    ("human", prompt)
                ]
                
                response = llm.invoke(messages)
                answer = response.content
                st.write(answer)
        
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("👈 Upload a PDF to start chatting!")
    st.markdown("""
    ### How it works:
    1. **Upload** any PDF document
    2. **Ask** questions in natural language
    3. **Get** accurate answers from your document
    
    *Powered by LangChain, Groq (Llama 3.1), and ChromaDB*
    """)
