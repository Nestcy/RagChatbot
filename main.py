import os
import shutil
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_classic.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# ── Secrets come from environment variables. Set these in your host's
# "Variables"/"Secrets" tab. Never hardcode them here or commit them to git.
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
HF_TOKEN = os.environ["HF_TOKEN"]  # required: embeddings now run via the HF Inference API


class RAGChatbot:
    def __init__(self, persist_dir: str = "./chroma_db", model_name: str = "qwen/qwen3.6-27b"):
        self.persist_dir = persist_dir
        # Calls the hosted HF Inference API instead of loading the model + torch
        # locally — this is what keeps the app's own RAM footprint small.
        self.embeddings = HuggingFaceEndpointEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2",
            huggingfacehub_api_token=HF_TOKEN,
        )
        self.llm = ChatGroq(
            model=model_name,
            temperature=0.3,
            max_tokens=1024,
            reasoning_format="hidden",
        )
        self.vectorstore = None
        self.retriever = None
        self.chain = None

    def ingest_documents(self, file_paths: List[str]) -> str:
        all_docs = []
        for path in file_paths:
            if path.endswith(".pdf"):
                loader = PyPDFLoader(path)
                all_docs.extend(loader.load())
            else:
                with open(path, "r", encoding="utf-8") as f:
                    all_docs.append(Document(page_content=f.read(), metadata={"source": path}))

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(all_docs)

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 6})
        self._build_chain()
        return f"Ingested {len(splits)} chunks from {len(file_paths)} documents."

    def _build_chain(self):
        system_prompt = (
            "You are a helpful assistant. Answer the question using only the provided context. "
            "If the answer is not in the context, say 'I don't have enough information.'\n\n"
            "Context: {context}"
        )
        prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        self.chain = create_retrieval_chain(self.retriever, question_answer_chain)

    def chat(self, query: str) -> str:
        if not self.chain:
            return "Please ingest documents first."
        response = self.chain.invoke({"input": query})
        return response["answer"]


# ── Single in-memory chatbot instance — fine for a solo demo/portfolio project.
# For multi-user use later, swap this for a dict keyed by session/user id.
chatbot = RAGChatbot()

app = FastAPI(title="RAG Chatbot API")

# ── CORS: allows your Lovable frontend's domain to call this API from the browser.
# Replace "*" with your actual Lovable domain once you have it deployed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    saved_paths = []
    for file in files:
        dest = os.path.join(UPLOAD_DIR, file.filename)
        with open(dest, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_paths.append(dest)

    try:
        status = chatbot.ingest_documents(saved_paths)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"status": status}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    try:
        reply = chatbot.chat(req.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return ChatResponse(reply=reply)
