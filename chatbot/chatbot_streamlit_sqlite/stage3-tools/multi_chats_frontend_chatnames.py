import streamlit as st
from backend import save_conversation, workflow, get_all_conversations
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid


# ********************************** Utilities *****************************
def generate_thread_id():
     return str(uuid.uuid4())

def add_thread(thread_id,chat_name = 'empty chat'):
     if thread_id not in st.session_state['chat_threads']:
          save_conversation(thread_id, chat_name)
          st.session_state['chat_threads'] = {
               thread_id : chat_name,
               **st.session_state['chat_threads']
          }

def new_chat():
     thread_id = generate_thread_id()
     st.session_state['thread_id'] = thread_id
     st.session_state['message_history'] = []

def load_conversations(thread_id):
     state = workflow.get_state(config = {'configurable' : {'thread_id' : thread_id}})

     return state.values.get('messages',[])



st.set_page_config(
    page_title="AI Assistant",
    layout="wide",
    initial_sidebar_state='expanded'
)

# ********************************* Session Set up (Page-Load)*************************
if "message_history" not in st.session_state:
         st.session_state['message_history'] = []

if "thread_id" not in st.session_state:
         st.session_state['thread_id'] = generate_thread_id()

if "chat_threads" not in st.session_state:
     st.session_state['chat_threads'] = get_all_conversations()


# ******************************* Sidebar **********************************

st.sidebar.title("AI Workspace")

st.sidebar.caption(
    "Your intelligent assistant"
)

if st.sidebar.button('+ New Chat',width='stretch',type='primary'):
     new_chat()

st.sidebar.divider()

st.sidebar.subheader("Recent Conversations")


if not st.session_state['chat_threads']:

    st.sidebar.caption("No conversations yet.")


for thread_id,chat_name in st.session_state['chat_threads'].items():
     
     if st.sidebar.button(chat_name,width='stretch'):
          st.session_state['message_history'] = load_conversations(thread_id)
          st.session_state['thread_id'] = thread_id

st.sidebar.divider()

st.sidebar.caption(
    "Powered by LangGraph • Groq • SQLite"
)


# ********************************* MAIN UI *********************************

if not st.session_state['message_history']:

    st.title("How can I help you?")

    st.caption(
        "Your AI assistant for learning, calculations "
        "and real-time information."
    )

for msg in st.session_state['message_history']:
    if isinstance(msg,HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)

    elif isinstance(msg,AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)        


user_question = st.chat_input("Enter your question")


if user_question:
    with st.chat_message("user"):
        st.write(user_question)


    thread_id = st.session_state["thread_id"]
    is_new_chat =  thread_id not in st.session_state['chat_threads']
    
    if is_new_chat:
         chat_name = user_question[:30]
         add_thread(thread_id,chat_name)
    

    config = {'configurable' : {'thread_id' : thread_id}}

    with st.chat_message("assistant"):
         status = st.status(
           "Thinking...",
            expanded=False
          ) 

         def get_AI_chunks():
              for message_chunk, metadata in workflow.stream({"messages" : [HumanMessage(content=user_question)]},config=config,stream_mode= 'messages'):
                   
               if isinstance(message_chunk, ToolMessage):

                    status.update(label=f"Using tool: {message_chunk.name}...")
                    
               elif (isinstance(message_chunk, AIMessage) and message_chunk.content):
                    
                    status.update(label="Generating response...")
                    yield message_chunk.content
         
         ai_message = st.write_stream(get_AI_chunks())
         
         
         
         status.update(
          label="Response completed",
          state="complete",
          expanded=False
         )       
    st.session_state['message_history'].extend([HumanMessage(content= user_question),AIMessage(content = ai_message)])

    if is_new_chat:
         st.rerun()