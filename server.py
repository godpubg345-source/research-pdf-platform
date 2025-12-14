from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
import tempfile
import os
import json
import uuid
import re
from datetime import datetime
from dotenv import load_dotenv
from fpdf import FPDF

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI(title="Research PDF Platform", version="2.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_credentials=True,allow_methods=["*"],allow_headers=["*"])

# Mount uploads directory for serving PDFs
os.makedirs("uploads", exist_ok=True)

@app.get("/view-pdf/{doc_id}")
async def view_pdf(doc_id: str):
    pdf_path = f"uploads/{doc_id}.pdf"
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="PDF not found")
    return FileResponse(
        pdf_path, 
        media_type="application/pdf",
        headers={"Content-Disposition": "inline"}
    )

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
documents_store = {}
vectorstores = {}
current_doc_id = None

SESSIONS_FILE = "chat_sessions.json"
DOCS_FILE = "documents.json"

def load_json(file):
    if os.path.exists(file):
        with open(file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_json(file, data):
    with open(file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)

class ChatRequest(BaseModel):
    message: str
    session_id: str = None
    doc_id: str = None

class SummaryRequest(BaseModel):
    doc_id: str
    mode: str = "tldr"

class TemplateRequest(BaseModel):
    doc_id: str
    template: str

@app.get("/")
async def root():
    return FileResponse("premium-ui.html")

# Create uploads directory
os.makedirs("uploads", exist_ok=True)

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global current_doc_id
    doc_id = str(uuid.uuid4())[:8]
    
    # Save PDF permanently
    pdf_path = f"uploads/{doc_id}.pdf"
    content = await file.read()
    with open(pdf_path, "wb") as f:
        f.write(content)
    
    # Also create temp file for processing
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    full_text = "\n".join([doc.page_content for doc in documents])
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(documents)
    
    vectorstores[doc_id] = Chroma.from_documents(splits, embeddings)
    
    citations = extract_citations(full_text)
    
    documents_store[doc_id] = {
        "id": doc_id,
        "filename": file.filename,
        "chunks": len(splits),
        "pages": len(documents),
        "text": full_text[:50000],
        "citations": citations,
        "uploaded": datetime.now().isoformat(),
        "pdf_path": f"/uploads/{doc_id}.pdf"
    }
    
    current_doc_id = doc_id
    os.unlink(tmp_path)
    
    docs_data = load_json(DOCS_FILE)
    docs_data[doc_id] = {"filename": file.filename, "chunks": len(splits), "pages": len(documents)}
    save_json(DOCS_FILE, docs_data)
    
    return {
        "status": "success",
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks": len(splits),
        "pages": len(documents),
        "citations_found": len(citations)
    }


def extract_citations(text):
    references = []
    lines = text.split('\n')
    in_ref_section = False
    
    for line in lines:
        line = line.strip()
        if re.match(r'^(references|bibliography|works cited|citations)\s*$', line.lower()):
            in_ref_section = True
            continue
        if in_ref_section and line:
            if re.match(r'^\d+\.?\s+|^\[\d+\]|^•|^-', line):
                clean = re.sub(r'^\d+\.?\s*|^\[\d+\]\s*|^•\s*|^-\s*', '', line)
                if len(clean) > 20:
                    references.append(clean[:200])
            elif len(line) > 30 and any(c.isdigit() for c in line):
                references.append(line[:200])
    
    if not references:
        patterns = [
            r'([A-Z][a-z]+(?:,?\s+[A-Z]\.?)+(?:\s+(?:et\s+al\.?|\&|and)\s+[A-Z][a-z]+(?:,?\s+[A-Z]\.?)+)*\s*\(\d{4}\)[^.]*\.)',
            r'([A-Z][a-z]+,\s+[A-Z]\.[^.]+\(\d{4}\)[^.]*\.)',
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for m in matches:
                if len(m) > 30:
                    references.append(m[:200])
    
    seen = set()
    unique = []
    for r in references:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    
    return unique[:30]

@app.get("/documents")
async def get_documents():
    return {"documents": list(documents_store.values())}

@app.get("/document/{doc_id}")
async def get_document(doc_id: str):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"document": documents_store[doc_id]}

@app.delete("/document/{doc_id}")
async def delete_document(doc_id: str):
    if doc_id in documents_store:
        del documents_store[doc_id]
    if doc_id in vectorstores:
        del vectorstores[doc_id]
    return {"status": "deleted"}

@app.post("/summary")
async def generate_summary(req: SummaryRequest):
    if req.doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[req.doc_id]
    text = doc["text"][:15000]
    llm = get_llm()
    
    prompts = {
        "tldr": f"""Provide a concise TL;DR summary of this document in exactly this format:

## 📌 TL;DR
[2-3 sentences summarizing the main point]

## 🎯 Key Takeaway
[One sentence with the most important insight]

Document:
{text}""",
        "executive": f"""Create a professional executive summary with this exact structure:

## 📋 Executive Summary
[Brief overview paragraph]

## 🔑 Key Points
1. **[Point Title]**: [Explanation]
2. **[Point Title]**: [Explanation]
3. **[Point Title]**: [Explanation]
(Continue up to 8-10 points)

## 💡 Main Conclusion
[Final takeaway]

Document:
{text}""",
        "full": f"""Provide a comprehensive research analysis with this exact structure:

## 📖 Overview
[What is this document about?]

## 🎯 Purpose & Objectives
[What are the main goals?]

## 🔬 Methodology
[What approach or methods were used?]

## 📊 Key Findings
1. **Finding 1**: [Details]
2. **Finding 2**: [Details]
3. **Finding 3**: [Details]

## 💡 Conclusions
[What are the main conclusions?]

## ⚠️ Limitations
[What are the gaps or weaknesses?]

## 🚀 Future Directions
[What next steps are suggested?]

Document:
{text}"""
    }
    
    prompt = prompts.get(req.mode, prompts["tldr"])
    response = llm.invoke([("human", prompt)])
    
    return {"summary": response.content, "mode": req.mode}

@app.delete("/document/{doc_id}")
async def delete_document(doc_id: str):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Remove from documents store
    del documents_store[doc_id]
    
    # Remove from vector store if exists
    if doc_id in vector_stores:
        del vector_stores[doc_id]
    
    return {"message": "Document deleted", "doc_id": doc_id}

@app.get("/citations/{doc_id}")
async def get_citations(doc_id: str):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"citations": documents_store[doc_id].get("citations", [])}

@app.post("/template")
async def run_template(req: TemplateRequest):
    if req.doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[req.doc_id]
    text = doc["text"][:10000]
    llm = get_llm()
    
    templates = {
        "hypothesis": "What is the main hypothesis or research question of this document?",
        "methodology": "What research methodology or approach was used in this study?",
        "findings": "What are the key findings or results of this research?",
        "limitations": "What are the limitations or weaknesses mentioned in this document?",
        "future": "What future work or recommendations does this document suggest?",
        "contribution": "What is the main contribution or novelty of this work?"
    }
    
    question = templates.get(req.template, req.template)
    prompt = f"Based on this document, answer: {question}\n\nDocument:\n{text}"
    response = llm.invoke([("human", prompt)])
    
    return {"question": question, "answer": response.content}

@app.get("/export/{doc_id}")
async def export_document(doc_id: str, format: str = "pdf"):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[doc_id]
    filename_clean = doc['filename'].replace('.pdf', '').replace(' ', '_')
    
    if format == "pdf":
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        pdf.set_font('Helvetica', 'B', 20)
        pdf.cell(0, 15, 'Research Notes', ln=True, align='C')
        
        pdf.set_font('Helvetica', '', 12)
        pdf.cell(0, 8, doc['filename'], ln=True, align='C')
        
        pdf.set_font('Helvetica', 'I', 10)
        pdf.cell(0, 8, f"Generated by Research PDF Platform | Built by Asfand Yar", ln=True, align='C')
        pdf.ln(10)
        
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, 'Document Information', ln=True)
        pdf.set_font('Helvetica', '', 11)
        pdf.cell(0, 7, f"Filename: {doc['filename']}", ln=True)
        pdf.cell(0, 7, f"Pages: {doc['pages']}", ln=True)
        pdf.cell(0, 7, f"Chunks: {doc['chunks']}", ln=True)
        pdf.cell(0, 7, f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
        pdf.ln(10)
        
        citations = doc.get('citations', [])
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, f'Citations Found ({len(citations)})', ln=True)
        pdf.set_font('Helvetica', '', 10)
        
        for i, c in enumerate(citations, 1):
            text = f"{i}. {c}"
            pdf.multi_cell(0, 6, text)
            pdf.ln(2)
        
        if not citations:
            pdf.set_font('Helvetica', 'I', 10)
            pdf.cell(0, 7, 'No citations found in this document', ln=True)
        
        pdf.ln(10)
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, 'Notes', ln=True)
        pdf.set_font('Helvetica', 'I', 10)
        pdf.cell(0, 7, 'Add your notes here...', ln=True)
        
        pdf_path = f"exports/{filename_clean}_notes.pdf"
        os.makedirs("exports", exist_ok=True)
        pdf.output(pdf_path)
        
        return FileResponse(pdf_path, filename=f"{filename_clean}_notes.pdf", media_type="application/pdf")
    
    elif format == "markdown":
        md = f"""# Research Notes: {doc['filename']}

> Generated by Research PDF Platform | Built by Asfand Yar

---

## Document Information

| Property | Value |
|----------|-------|
| **Filename** | {doc['filename']} |
| **Pages** | {doc['pages']} |
| **Chunks** | {doc['chunks']} |
| **Exported** | {datetime.now().strftime('%Y-%m-%d %H:%M')} |

---

## Citations Found ({len(doc.get('citations', []))})

"""
        for i, c in enumerate(doc.get("citations", []), 1):
            md += f"{i}. {c}\n"
        
        md += "\n---\n\n## Notes\n\n*Add your notes here...*\n\n---\n\n*Exported from Research PDF Platform*\n"
        
        return JSONResponse(content={"markdown": md, "filename": f"{filename_clean}_notes.md"})
    
    return {
        "document": {"filename": doc["filename"], "pages": doc["pages"], "chunks": doc["chunks"]},
        "citations": doc.get("citations", []),
        "exported_at": datetime.now().isoformat()
    }

@app.post("/session/new")
async def create_session():
    sessions = load_json(SESSIONS_FILE)
    if "sessions" not in sessions:
        sessions["sessions"] = []
    session = {"id": str(uuid.uuid4()), "title": "New Chat", "created": datetime.now().isoformat(), "messages": []}
    sessions["sessions"].insert(0, session)
    save_json(SESSIONS_FILE, sessions)
    return {"session": session}

@app.get("/sessions")
async def get_sessions():
    sessions = load_json(SESSIONS_FILE)
    return {"sessions": sessions.get("sessions", [])}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    sessions = load_json(SESSIONS_FILE)
    for s in sessions.get("sessions", []):
        if s["id"] == session_id:
            return {"session": s}
    raise HTTPException(status_code=404, detail="Session not found")

@app.post("/chat")
async def chat(request: ChatRequest):
    doc_id = request.doc_id or current_doc_id
    
    if not doc_id or doc_id not in vectorstores:
        raise HTTPException(status_code=400, detail="Please upload a PDF first")
    
    vectorstore = vectorstores[doc_id]
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(request.message)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    sessions = load_json(SESSIONS_FILE)
    session = None
    if request.session_id:
        for s in sessions.get("sessions", []):
            if s["id"] == request.session_id:
                session = s
                break
    
    history = ""
    if session and session["messages"]:
        recent = session["messages"][-6:]
        history = "\n".join([f"{m['role']}: {m['content']}" for m in recent])
    
    llm = get_llm()
    
    system = f"""You are a research assistant analyzing academic documents.
Previous conversation:
{history}

Context from document:
{context}

Provide detailed, well-structured answers. Use markdown formatting with headings, bullet points, and bold text for clarity. If information is not in the context, say so."""
    
    response = llm.invoke([("system", system), ("human", request.message)])
    answer = response.content
    
    if session:
        session["messages"].append({"role": "user", "content": request.message, "time": datetime.now().isoformat()})
        session["messages"].append({"role": "assistant", "content": answer, "time": datetime.now().isoformat()})
        if len(session["messages"]) == 2:
            session["title"] = request.message[:40] + "..." if len(request.message) > 40 else request.message
        save_json(SESSIONS_FILE, sessions)
    
    sources = [{"text": d.page_content[:150], "page": d.metadata.get("page", 0)} for d in docs[:3]]
    
    return {"response": answer, "sources": sources, "doc_id": doc_id}

class CompareRequest(BaseModel):
    doc_ids: list
    aspect: str = "findings"

@app.post("/compare")
async def compare_documents(req: CompareRequest):
    if len(req.doc_ids) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 documents to compare")
    
    docs_text = []
    for doc_id in req.doc_ids:
        if doc_id in documents_store:
            doc = documents_store[doc_id]
            docs_text.append(f"Document: {doc['filename']}\n{doc['text'][:5000]}")
    
    if len(docs_text) < 2:
        raise HTTPException(status_code=404, detail="Documents not found")
    
    llm = get_llm()
    
    aspects = {
        "findings": "key findings and results",
        "methodology": "research methodology and approach",
        "conclusions": "conclusions and recommendations",
        "all": "main topics, findings, methodology, and conclusions"
    }
    
    aspect_text = aspects.get(req.aspect, aspects["findings"])
    
    prompt = f"""Compare these documents focusing on {aspect_text}. 
Provide a structured comparison with:

## 📊 Comparison Summary
[Overview of similarities and differences]

## 🔄 Similarities
- [Point 1]
- [Point 2]

## ⚡ Differences
| Aspect | Document 1 | Document 2 |
|--------|------------|------------|
| [Topic] | [Finding] | [Finding] |

## 💡 Key Insights
[What can we learn from comparing these?]

Documents:
{chr(10).join(docs_text)}"""
    
    response = llm.invoke([("human", prompt)])
    return {"comparison": response.content, "documents": req.doc_ids}

@app.get("/mindmap/{doc_id}")
async def generate_mindmap(doc_id: str):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[doc_id]
    text = doc["text"][:8000]
    llm = get_llm()
    
    prompt = f"""Analyze this document and create a mind map structure in Mermaid.js format.
The mind map should show the main topic in the center with branches for key concepts.

Format your response EXACTLY like this (use simple text, no special characters):
```mermaid
mindmap
  root((Main Topic))
    Branch1
      Sub1
      Sub2
    Branch2
      Sub3
      Sub4
    Branch3
      Sub5
```

Document:
{text}"""
    
    response = llm.invoke([("human", prompt)])
    content = response.content
    
    mermaid_match = re.search(r'```mermaid\s*([\s\S]*?)```', content)
    if mermaid_match:
        mermaid_code = mermaid_match.group(1).strip()
    else:
        mermaid_code = content
    
    return {"mindmap": mermaid_code, "filename": doc["filename"]}

@app.get("/bibliography/{doc_id}")
async def generate_bibliography(doc_id: str, style: str = "apa"):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[doc_id]
    citations = doc.get("citations", [])
    
    if not citations:
        return {"bibliography": [], "style": style, "message": "No citations found"}
    
    llm = get_llm()
    
    styles = {
        "apa": "APA 7th edition format",
        "mla": "MLA 9th edition format", 
        "chicago": "Chicago Manual of Style format",
        "harvard": "Harvard referencing format",
        "ieee": "IEEE citation format"
    }
    
    style_text = styles.get(style, styles["apa"])
    
    prompt = f"""Convert these citations to proper {style_text}. 
For each citation, provide the formatted reference.
If information is missing, use reasonable placeholders like [n.d.] for no date.

Citations to format:
{chr(10).join([f'{i+1}. {c}' for i, c in enumerate(citations[:20])])}

Return ONLY the formatted bibliography as a numbered list."""
    
    response = llm.invoke([("human", prompt)])
    
    formatted = response.content.strip().split('\n')
    formatted = [f.strip() for f in formatted if f.strip()]
    
    return {"bibliography": formatted, "style": style, "count": len(formatted)}

@app.get("/slides/{doc_id}")
async def generate_slides(doc_id: str, num_slides: int = 5):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[doc_id]
    text = doc["text"][:10000]
    llm = get_llm()
    
    prompt = f"""Create a {num_slides}-slide presentation outline from this document.
For each slide provide:

## Slide 1: [Title]
**Key Points:**
- Point 1
- Point 2
- Point 3

**Speaker Notes:** [What to say]

---

Continue this format for all {num_slides} slides.
Include: Title slide, Introduction, Main content slides, Conclusion.

Document:
{text}"""
    
    response = llm.invoke([("human", prompt)])
    
    slides_content = response.content
    slides = []
    current_slide = {"title": "", "points": [], "notes": ""}
    
    for line in slides_content.split('\n'):
        if line.startswith('## Slide'):
            if current_slide["title"]:
                slides.append(current_slide)
            title_match = re.search(r'Slide \d+:\s*(.+)', line)
            current_slide = {
                "title": title_match.group(1) if title_match else line,
                "points": [],
                "notes": ""
            }
        elif line.startswith('- '):
            current_slide["points"].append(line[2:])
        elif 'Speaker Notes:' in line:
            current_slide["notes"] = line.replace('**Speaker Notes:**', '').strip()
    
    if current_slide["title"]:
        slides.append(current_slide)
    
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    for i, slide in enumerate(slides):
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 24)
        pdf.cell(0, 20, f"Slide {i+1}", ln=True, align='C')
        pdf.set_font('Helvetica', 'B', 18)
        pdf.multi_cell(0, 12, slide["title"])
        pdf.ln(10)
        
        pdf.set_font('Helvetica', '', 14)
        for point in slide["points"][:5]:
            pdf.multi_cell(0, 8, f"  * {point}")
        
        if slide["notes"]:
            pdf.ln(10)
            pdf.set_font('Helvetica', 'I', 10)
            pdf.multi_cell(0, 6, f"Notes: {slide['notes']}")
    
    filename_clean = doc['filename'].replace('.pdf', '').replace(' ', '_')
    pdf_path = f"exports/{filename_clean}_slides.pdf"
    os.makedirs("exports", exist_ok=True)
    pdf.output(pdf_path)
    
    return {
        "slides": slides,
        "pdf_path": f"/download/slides/{doc_id}",
        "count": len(slides)
    }

@app.get("/download/slides/{doc_id}")
async def download_slides(doc_id: str):
    if doc_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_store[doc_id]
    filename_clean = doc['filename'].replace('.pdf', '').replace(' ', '_')
    pdf_path = f"exports/{filename_clean}_slides.pdf"
    
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="Generate slides first")
    
    return FileResponse(pdf_path, filename=f"{filename_clean}_slides.pdf", media_type="application/pdf")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
