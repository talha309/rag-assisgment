from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import tool
from langgraph.graph import StateGraph,START,END,MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
import os 

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")

google_model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=google_api_key)
groq_model = ChatGroq(model="groq-llm", api_key=groq_api_key)

