import streamlit as st

from backend import (
    save_conversation,
    workflow,
    get_all_conversations
)

from langchain_core.messages import (
    AIMessageChunk,
    HumanMessage,
    AIMessage,
    ToolMessage
)

# RAG ingestion function
from RAG.ingestion import process_documents

import uuid


# ********************************** Utilities *****************************

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id, chat_name="empty chat"):

    if thread_id not in st.session_state["chat_threads"]:

        # Save conversation details in SQLite
        save_conversation(thread_id, chat_name)

        st.session_state['chat_threads'] = {
               thread_id : chat_name,
               **st.session_state['chat_threads']
          }

def new_chat():

    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id

    st.session_state["message_history"] = []


def load_conversations(thread_id):

    state = workflow.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


# ********************************* Page Configuration *************************

st.set_page_config(
    page_title="AI Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ********************************* Session Setup ******************************

if "message_history" not in st.session_state:

    st.session_state["message_history"] = []


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


if "chat_threads" not in st.session_state:

    st.session_state["chat_threads"] = get_all_conversations()


# ********************************* Sidebar ************************************

st.sidebar.title("AI Workspace")

st.sidebar.caption("Your intelligent assistant")


if st.sidebar.button(
    "+ New Chat",
    width="stretch",
    type="primary"
):

    new_chat()


st.sidebar.divider()

st.sidebar.subheader("Recent Conversations")


if not st.session_state["chat_threads"]:

    st.sidebar.caption("No conversations yet.")


for thread_id, chat_name in st.session_state["chat_threads"].items():

    if st.sidebar.button(
        chat_name,
        width="stretch",
        key=f"thread_{thread_id}"
    ):

        st.session_state["message_history"] = load_conversations(
            thread_id
        )

        st.session_state["thread_id"] = thread_id


st.sidebar.divider()

st.sidebar.caption(
    "Powered by LangGraph • Groq • SQLite"
)


# ********************************* Main UI ************************************

if not st.session_state["message_history"]:

    st.title("How can I help you?")

    st.caption(
        "Your AI assistant for learning, calculations, "
        "documents and real-time information."
    )


# Display conversation history
for msg in st.session_state["message_history"]:

    if isinstance(msg, HumanMessage):

        with st.chat_message("user"):

            st.write(msg.content)


    elif (
        isinstance(msg, AIMessage)
        and not msg.tool_calls
        and msg.content
    ):

        with st.chat_message("assistant"):

            st.write(msg.content)


# ********************************* Chat Input *********************************

user_input = st.chat_input(
    "Enter your question or upload PDF documents",
    accept_file="multiple",
    file_type=["pdf"]
)


# ********************************* Handle User Input ***************************

if user_input:

    user_question = user_input.text

    uploaded_files = user_input.files

    thread_id = st.session_state["thread_id"]

    is_new_chat = (
        thread_id not in st.session_state["chat_threads"]
    )


    # ***************************** Process Documents ***************************

    if uploaded_files:

        with st.status(
            "Processing documents...",
            expanded=True
        ) as upload_status:

            for file in uploaded_files:

                st.write(f"Reading: {file.name}")

            try:

                # Process PDFs and associate them with current thread
                process_documents(
                    uploaded_files,
                    thread_id
                )

            except Exception as error:

                upload_status.update(
                    label="Document processing failed",
                    state="error"
                )

                st.error(str(error))

                st.stop()


            # Create conversation if this is a new chat
            if is_new_chat:

                if user_question:

                    chat_name = user_question[:30]

                else:

                    # Use first PDF name as conversation name
                    chat_name = uploaded_files[0].name[:30]

                add_thread(thread_id, chat_name)


            upload_status.update(
                label="Documents processed successfully!",
                state="complete",
                expanded=False
            )


    # ***************************** Process Question ****************************

    if user_question:

        with st.chat_message("user"):

            st.write(user_question)


        # Create conversation if not already created
        if thread_id not in st.session_state["chat_threads"]:

            chat_name = user_question[:30]

            add_thread(thread_id, chat_name)


        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }


        with st.chat_message("assistant"):

            status = st.status(
                "Thinking...",
                expanded=False
            )


            # Stream chatbot response
            def get_AI_chunks():

                for message_chunk, metadata in workflow.stream(
                    {
                        "messages": [
                            HumanMessage(content=user_question)
                        ]
                    },
                    config=config,
                    stream_mode="messages"
                ):

                    # Tool response received
                    if isinstance(message_chunk, ToolMessage):

                        status.update(
                            label=f"Used tool: {message_chunk.name}"
                        )


                    # Stream AI response
                    elif (
                        isinstance(message_chunk, AIMessageChunk)
                        and not message_chunk.tool_calls
                        and message_chunk.content
                    ):

                        status.update(
                            label="Generating response..."
                        )

                        yield message_chunk.content


            ai_message = st.write_stream(get_AI_chunks())


            status.update(
                label="Response completed",
                state="complete",
                expanded=False
            )

        st.session_state['message_history'].extend([HumanMessage(content= user_question),AIMessage(content = ai_message)])



    # Refresh sidebar when a new conversation is created
    if is_new_chat:

        st.rerun()