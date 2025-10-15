import os
from fastapi import FastAPI, Request, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import google.generativeai as genai
from dotenv import load_dotenv

# ------------------------------
# Load environment variables
# ------------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ------------------------------
# App setup
# ------------------------------
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Store uploaded docs in memory for QA
DOCUMENTS = {}

# ------------------------------
# Routes
# ------------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/documents/upload")
async def upload_document(file: UploadFile):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Read text
        text = ""
        if file.filename.endswith(".txt"):
            text = open(file_path, "r", encoding="utf-8").read()
        elif file.filename.endswith(".pdf"):
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
        else:
            text = "Unsupported file type."

        DOCUMENTS[file.filename] = text
        return {"message": f"✅ {file.filename} uploaded successfully!"}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/documents")
async def list_documents():
    return {"documents": list(DOCUMENTS.keys())}


@app.post("/query")
async def query_document(question: str = Form(...)):
    try:
        if not DOCUMENTS:
            return {"error": "No documents uploaded yet!"}

        # Combine all document text for context
        context = "\n\n".join([f"Document: {k}\n\n{k} Content:\n{v}" for k, v in DOCUMENTS.items()])

        prompt = f"""
You are an intelligent assistant that answers based only on the provided documents.

### Context:
{context}

### Task:
Answer the question clearly and directly using only the above content. 
If the answer cannot be found, reply: "The answer is not present in the uploaded document."

### Question:
{question}
"""

        model = genai.GenerativeModel("gemini-1.5-pro")

        response = model.generate_content(prompt)

        # ✅ safer extraction of answer
        if hasattr(response, "text") and response.text:
            answer = response.text.strip()
        elif hasattr(response, "candidates") and response.candidates:
            answer = response.candidates[0].content.parts[0].text.strip()
        else:
            answer = "No answer generated."

        return {"answer": answer}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    try:
        if filename in DOCUMENTS:
            del DOCUMENTS[filename]
            file_path = os.path.join(UPLOAD_DIR, filename)
            if os.path.exists(file_path):
                os.remove(file_path)
            return {"message": f"{filename} deleted successfully."}
        return {"error": "Document not found."}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
