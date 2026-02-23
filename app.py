import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pymongo import MongoClient
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

app = FastAPI()

# Load keys
groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGO_URI")

# Connect MongoDB
client = MongoClient(mongo_uri)
db = client["study_bot"]
collection = db["chat_history"]

# Connect LLM
llm = ChatGroq(
    api_key=groq_api_key,
    model="llama-3.1-8b-instant"
)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a Study Bot. Answer only study-related questions clearly and simply."),
    ("user", "{question}")
])

@app.get("/chat")
def chat(question: str):

    # Get last 5 chats
    previous_chats = collection.find().sort("_id", -1).limit(5)

    history = ""
    for chat in previous_chats:
        history += f"User: {chat['question']}\nBot: {chat['response']}\n"

    # Generate response
    chain = prompt | llm
    response = chain.invoke({
        "question": history + "\nUser: " + question
    })

    # Store in MongoDB
    collection.insert_one({
        "question": question,
        "response": response.content
    })

    return {"response": response.content}