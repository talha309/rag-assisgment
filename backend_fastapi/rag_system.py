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

google_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=google_api_key)
groq_llm = ChatGroq(model="groq-llm", api_key=groq_api_key)


doc = Document(
    page_content="""
    Sir Mudaser - CS-513 Web Development Course

    Sir Mudaser is a very kind, supportive, and knowledgeable
    teacher who teaches the CS-513 Web Development course
    at the University of Agriculture Faisalabad (UAF),
    PARS Campus.

    He teaches web development concepts in a simple and
    understandable way. His teaching approach helps students
    understand both theoretical and practical concepts.

    Course Topics:
    1. Introduction to Web Development
    2. HTML (HyperText Markup Language)
    3. CSS (Cascading Style Sheets)
    4. JavaScript Fundamentals
    5. Frontend Web Development
    6. Website Structure and Design
    7. Practical Web Development Projects

    Sir Mudaser encourages students to practice coding,
    improve their programming skills, and build real-world
    websites.

    He is considered a great teacher by his students because
    of his friendly behavior, dedication, and helpful nature.

    Course Code: CS-513
    Course Name: Web Development
    Teacher: Sir Mudaser
    University: University of Agriculture Faisalabad (UAF)
    Campus: PARS Campus
    """,

    metadata={
        "teacher": "Sir Mudaser",
        "course_code": "CS-513",
        "course_name": "Web Development",
        "university": "University of Agriculture Faisalabad",
        "campus": "PARS Campus",
        "document_type": "teacher_information",
        "subject": "Web Development"
    }
)
# print(type(doc))
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitters = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20,separators=["\n\n", "\n", " ", ""])
chunks = splitters.split_documents([doc])
# print(len(chunks))


embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",api_key=google_api_key)

vector_store= FAISS.from_documents(
    documents=chunks,
    embedding=embedding
)
vector_store.save_local("faiss_index")

new_vector = FAISS.load_local(
    "faiss_index",
    embedding,
    allow_dangerous_deserialization=True
)

@tool
def retrieval(query: str) -> dict | str:
    """
    Retrieve the top 2 relevant documents from the FAISS vector database.
    Args:
        query: Search query string.
    Returns:
        A dict with 'query', 'content' (combined text), and 'metadata' (source list).
    """
    results = vector_store.similarity_search(query, k=2)

    if not results:
        return "No relevant documents found."

    content = "\n\n".join(doc.page_content for doc in results)
    metadata = [doc.metadata for doc in results]

    return {
        "query": query,
        "content": content,
        "metadata": metadata,
    }
tools = [retrieval]

llm_tool = google_llm.bind_tools(tools)

sys_msg = SystemMessage(content=
        "You are a helpful AI assistant for a RAG system. "
        "Use the `retrieval` tool whenever you need context from the knowledge base to answer the user's question. "
        "Answer clearly, concisely, and strictly based on the retrieved documents. "
        "If the information is not found, say so politely.")

def chat_node(state:MessagesState):
    query = state['messages']
    return {
        "messages": [llm_tool.invoke([sys_msg] + query)]
    }

graph = StateGraph(MessagesState)
graph.add_node("chat",chat_node)
graph.add_node("tools",ToolNode(tools=tools))

graph.add_edge(START,"chat")
graph.add_conditional_edges("chat",tools_condition)
graph.add_edge("tools","chat")

workflow = graph.compile()

query = input("ask here: ")
response = workflow.invoke({"messages":[HumanMessage(content=query)]})
last_msg = response["messages"][-1]

if isinstance(last_msg.content, list):
    text = last_msg.content[0]["text"]
else:
    text = last_msg.content

print(text)


# AoA, CS-513 ka teacher kaun hai?