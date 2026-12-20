import streamlit as st
import os
import time
import traceback
import httpx
from google.genai import Client
from google.genai import types
from dotenv import load_dotenv
load_dotenv() 

 
from core.retriever import CollegeKnowledgeRetriever
from core.classifier import collegeChunkClassifier


st.set_page_config(
    page_title=" Gl bajaj College Intelligent Assistant",
    page_icon="🎓",
    layout="centered"
)

st.markdown("""
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1.1rem; color: #4B5563; margin-bottom: 2rem; }
    .context-box { background-color: #F3F4F6; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #1E3A8A; margin-bottom: 1rem; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🎓 GL Bajaj College Smart RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Instant, verified answers regarding courses, admissions, and campus regulations.</div>', unsafe_allow_html=True)

def _is_connection_reset_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, httpx.TransportError)):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (104, 110, 32):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("connection reset by peer", "errno 104", "server disconnected", "broken pipe")
    )

@st.cache_resource
def initialize_core_components():
    """Initializes the Gemini Client and RAG modules once and caches them."""

    api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        st.error("❌ Critical Error: GEMINI_API_KEY not found in Streamlit Secrets or Environment.")
        st.stop()
   
    genai_client = Client(api_key=api_key)
    

    retriever = CollegeKnowledgeRetriever()
    classifier = collegeChunkClassifier(client=genai_client)
    
    return genai_client, api_key, retriever, classifier

try:
    client, gemini_api_key, retriever, classifier = initialize_core_components()
except Exception as e:
    st.error(f"Failed to load core database or models: {str(e)}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your AI campus guide. How can I assist you with college updates today?"}
    ]


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_query := st.chat_input("Ask about admissions, fees, courses, or timings..."):

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        with st.spinner("Analyzing campus knowledge base..."):
            current_step = "Query classification"
            try:
                
                query_intent = classifier.predict_category(user_query)
                
                current_step = "Qdrant vector search"
                retrieved_docs = retriever.search_knowledge_base(user_query, target_category=query_intent)
                context_str = "\n\n".join(retrieved_docs) if retrieved_docs else "No specific context found."
        
                system_instruction = (
                   "You are an official, supportive AI Chatbot representing the college administration.\n"
                  "Analyze the verified context provided below to formulate a professional, complete answer.\n"
                  "Provide full details or lists where requested by the user, without cutting off information midway.\n"
                  "If the answer cannot be found within the provided context chunks, politely inform the user..."
                )
                
                user_content = f"Context Material:\n{context_str}\n\nUser Question: {user_query}"
                
                current_step = "Gemini response generation"
                active_client = client
                response = None
                for attempt in range(1, 4):
                    try:
                        response = active_client.models.generate_content(
                            model='gemini-3.5-flash-lite',
                            contents=user_content,
                            config=types.GenerateContentConfig(
                                system_instruction=system_instruction,
                                temperature=0.3, 
                                max_output_tokens=2000
                            )
                        )
                        break
                    except Exception as api_error:
                        if attempt < 3 and _is_connection_reset_error(api_error):
                            print(f"Gemini connection reset (attempt {attempt}/3): {api_error}. Retrying with fresh client...")
                            time.sleep(attempt)
                            active_client = Client(api_key=gemini_api_key)
                            continue
                        raise
                
                assistant_response = response.text
                response_placeholder.markdown(assistant_response)
                

           
                st.session_state.messages.append({"role": "assistant", "content": assistant_response})
                
            except Exception as error:
                traceback.print_exc()
                error_msg = f"An execution boundary error occurred during **{current_step}**: {str(error)}"
                response_placeholder.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})