
import os
import requests
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

# FastAPI URL
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/") + "/ask"

# Sidebar
with st.sidebar:
    st.title("📚 Knowledge Assistant")
    st.write("AI-powered document question answering.")
    st.divider()

    st.subheader("Technology Stack")
    st.write("""
    - Python
    - Streamlit
    - FastAPI
    - LangChain
    - ChromaDB
    - Ollama
    - Llama 3.2:3B
    """)

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main heading
st.title("Enterprise AI Knowledge Assistant")
st.caption("Ask questions about your uploaded documents.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get user question
user_question = st.chat_input("Ask a question about your documents...")

# Process question only after user submits it
if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:
                response = requests.post(
                    API_URL,
                    json={"question": user_question},
                    timeout=120
                )

                response.raise_for_status()

                data = response.json()
                answer = data.get(
                    "answer",
                    "No answer received from the backend."
                )

            except requests.exceptions.ConnectionError:
                answer = "Cannot connect to the backend. Please check your API server."

            except requests.exceptions.Timeout:
                answer = "Request timed out. Please try again."

            except requests.exceptions.RequestException as e:
                answer = f"API error: {str(e)}"

            except ValueError:
                answer = "Invalid response received from the backend."

        st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
