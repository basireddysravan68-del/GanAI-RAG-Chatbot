
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="🤖",
    layout="wide"
)


# Custom CSS
st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #f5f7fb;
    color: #1f2937;
}

/* Main heading */
.main-title {
    text-align: center;
    font-size: 35px;
    font-weight: bold;
    color: #172554;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #64748b;
    margin-bottom: 30px;
}

/* Chat message cards */
.stChatMessage {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 15px;
}

/* Chat message text */
.stChatMessage p,
.stChatMessage li,
.stChatMessage [data-testid="stMarkdownContainer"] {
    color: #1e293b !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #ffffff;
}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #1e293b;
}

/* Input area */
.stChatInput {
    background-color: #ffffff;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #ffffff;
    border: 1px solid #dbe3ef;
    border-radius: 10px;
    color: #1e293b;
}

[data-testid="stExpander"] p {
    color: #1e293b !important;
}

</style>
""", unsafe_allow_html=True)


# Load FAISS and LLM only once
@st.cache_resource
def load_components():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    vector_store = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in your .env file")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        groq_api_key=api_key
    )

    return vector_store, llm


# Prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful PDF AI assistant.

Use the conversation history to understand follow-up questions.

Answer only using the given PDF context.
If information is unavailable, say:
"I could not find this information in the PDF."

Conversation History:
{history}

PDF Context:
{context}

Question:
{question}

Answer:
""")


# Sidebar
with st.sidebar:
    st.title("🤖 PDF Assistant")
    st.write("Your personal document chatbot.")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### Features")
    st.write("📄 PDF Question Answering")
    st.write("🔍 Semantic Search")
    st.write("🧠 Conversation Memory")
    st.write("⚡ Groq AI")

    st.divider()
    st.caption("Built with Python + LangChain + FAISS")


# Main heading
st.markdown(
    '<div class="main-title">🤖 PDF AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask anything about your uploaded PDF document</div>',
    unsafe_allow_html=True
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚 View PDF Sources"):
                for page in message["sources"]:
                    st.write(f"PDF Page: {page}")


# Chat input
user_question = st.chat_input("Ask a question about your PDF...")


if user_question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching PDF and generating answer..."):

            try:
                vector_store, llm = load_components()

                # Retrieve relevant documents
                docs = vector_store.similarity_search(
                    user_question,
                    k=3
                )

                context = "\n\n".join(
                    doc.page_content for doc in docs
                )

                # Get previous conversation
                previous_messages = st.session_state.messages[:-1]

                history = "\n".join(
                    f"{msg['role']}: {msg['content']}"
                    for msg in previous_messages[-10:]
                )

                # Generate answer
                chain = prompt | llm

                response = chain.invoke({
                    "history": history or "No previous conversation.",
                    "context": context,
                    "question": user_question
                })

                answer = response.content

                st.markdown(answer)

                # Get PDF page numbers
                sources = sorted(set(
                    doc.metadata["page"] + 1
                    for doc in docs
                    if "page" in doc.metadata
                ))

                with st.expander("📚 View PDF Sources"):
                    for page in sources:
                        st.write(f"PDF Page: {page}")

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                error_message = f"Something went wrong: {str(e)}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })



# streamlit run app.py                
