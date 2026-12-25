from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from langchain_core.messages import HumanMessage
from rag_system import workflow

app = FastAPI(title="Rag System")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*']
)
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent

@app.get("/ui")
def serve_ui():
    return FileResponse(BASE_DIR / "index.html")
@app.get("/")
def home():
    return {"message":"Welcome to Rag System"}
@app.get("/chat")
def chat_route(query: str):
    try:
        response = workflow.invoke({"messages":[HumanMessage(content=query)]})
        last_msg = response["messages"][-1]
        if isinstance(last_msg.content, list):
            text = last_msg.content[0]["text"]
        else:
            text = last_msg.content
        return {
            "data":text,
            "message":"sccuessfully",
            "status":"ok"
        }
    except Exception as e:
        return {
            "data":None,
            "message":str(e),
            "status":"error"
        }