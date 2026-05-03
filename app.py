import os
import chainlit as cl
from dotenv import load_dotenv

# Langchain imports
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Import our custom RAG setup
from utils.rag_pipeline import get_retriever

# Load environment variables (OPENROUTER_API_KEY)
load_dotenv()

# We will use Groq as our incredibly fast and stable LLM provider
# The user wants meta-llama/llama-3.3-70b-versatile
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
BASE_URL = "https://api.groq.com/openai/v1"
MODEL_NAME = "llama-3.3-70b-versatile"

# Phase 2: Crisis Guardrail Keywords
CRISIS_KEYWORDS = [
    "suicide", "kill myself", "harm myself", "end my life", 
    "die", "hurt myself", "cut myself", "don't want to live"
]

def is_crisis(text: str) -> bool:
    text_lower = text.lower()
    for kw in CRISIS_KEYWORDS:
        if kw in text_lower:
            return True
    return False

@cl.on_chat_start
async def on_chat_start():
    # Show a loading message while initializing the pipeline
    msg = cl.Message(content="Initializing Mental Health Support Bot... 🧠\nLoading knowledge base...")
    await msg.send()

    # Get the retriever (loads docs and initializes vector DB if needed)
    retriever = get_retriever()
    if not retriever:
        msg.content = "Failed to load the knowledge base. Please check the `data/` folder."
        await msg.update()
        return

    # Check if API key is properly set
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        msg.content = "⚠️ **Final Pivot! OpenRouter Failed Us!**\n\nOpenRouter's free network is totally down. Let's switch to **Groq**, which is 100x faster and absolutely bulletproof.\n\n1. Go to [Groq Console](https://console.groq.com/keys), sign in, and click 'Create API Key'.\n2. Open your `.env` file, add a new line: `GROQ_API_KEY=your_key_here` and paste your key.\n3. Save the `.env` file and refresh this page!"
        await msg.update()
        return

    # Initialize the LLM via Groq interface (Using OpenAI Python library compatibility)
    llm = ChatOpenAI(
        model=MODEL_NAME,
        temperature=0.7,
        api_key=GROQ_API_KEY,
        base_url=BASE_URL,
        streaming=True,
    )

    # Step 7: Prompt Template (Updated to be highly conversational and natural)
    template = """You are a warm, highly empathetic, and conversational mental health support assistant.
You should talk to the user like a caring, professional therapist or a very supportive friend.

YOUR INSTRUCTIONS:
- Read the user's input and respond naturally. 
- Use the ENCYCLOPEDIA/THERAPY CONTEXT below only if it contains helpful psychological insights or coping mechanisms relevant to the user's situation. Do NOT copy-paste from it. Just use the ideas to inform your advice.
- Never sound robotic or repetitive. Use a varied, natural vocabulary. 
- You do NOT need to remind them to see a doctor in every single message. Only suggest professional help if it feels natural to the conversation.
- Do not provide medical diagnoses.
- Keep your answers grounded, human-like, and conversational.

CHAT HISTORY:
{chat_history}

ENCYCLOPEDIA/THERAPY CONTEXT:
{context}

USER'S MESSAGE:
{question}
"""
    prompt = ChatPromptTemplate.from_template(template)

    # Step 8: LangChain Pipeline
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Build the conversational RAG Chain
    # We update it to expect a dictionary with "question" and "chat_history"
    from operator import itemgetter
    
    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs, 
            "question": itemgetter("question"),
            "chat_history": itemgetter("chat_history")
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # Store the chain and an empty history array in the user session
    cl.user_session.set("rag_chain", rag_chain)
    cl.user_session.set("history", [])

    msg.content = "All set! 😊 I am your Mental Health Support Assistant. How are you feeling today?"
    await msg.update()

@cl.on_message
async def on_message(message: cl.Message):
    # Phase 2: Crisis Guardrail Check
    if is_crisis(message.content):
        emergency_msg = (
            "⚠️ **EMERGENCY ASSISTANCE**\n\n"
            "It sounds like you are going through an incredibly difficult time right now, and your safety is the most important thing. "
            "Please reach out to someone who can help immediately.\n\n"
            "📞 **US:** Call or text **988** to reach the Suicide & Crisis Lifeline.\n"
            "📞 **UK:** Call **111** or **999**.\n"
            "📞 **International:** Please visit [findahelpline.com](https://findahelpline.com) to find free, confidential support in your country right now.\n\n"
            "You do not have to go through this alone."
        )
        await cl.Message(content=emergency_msg).send()
        return

    # Retrieve the chain and history from session
    rag_chain = cl.user_session.get("rag_chain")
    history = cl.user_session.get("history", [])
    
    if not rag_chain:
        await cl.Message(content="Error: The system was not initialized properly.").send()
        return

    # Format history into a string
    history_str = "\n".join([f"{msg[0]}: {msg[1]}" for msg in history])

    # Set up our final response message object to stream
    msg = cl.Message(content="")

    # Stream the final response to Chainlit UI (Removed LangchainCallbackHandler to hide intermediate steps)
    async for chunk in rag_chain.astream(
        {"question": message.content, "chat_history": history_str}
    ):
        await msg.stream_token(chunk)

    await msg.send()
    
    # Save this interaction to history
    history.append(("User", message.content))
    history.append(("AI", msg.content))
    # Keep only the last 10 messages (5 exchanges) to prevent memory overload
    if len(history) > 10:
        history = history[-10:]
    cl.user_session.set("history", history)
