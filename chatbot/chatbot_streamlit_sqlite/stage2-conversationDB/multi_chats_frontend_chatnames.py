import streamlit as st
from backend import save_conversation, workflow, get_all_conversations
from langchain_core.messages import HumanMessage, AIMessage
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



# ********************************* Session Set up (Page-Load)*************************
if "message_history" not in st.session_state:
         st.session_state['message_history'] = []

if "thread_id" not in st.session_state:
         st.session_state['thread_id'] = generate_thread_id()

if "chat_threads" not in st.session_state:
     st.session_state['chat_threads'] = get_all_conversations()


# ******************************* Sidebar **********************************

st.sidebar.title('LangGraph-Chatbot')


if st.sidebar.button('+ New Chat'):
     new_chat()


st.sidebar.header('My Conversations')


for thread_id,chat_name in st.session_state['chat_threads'].items():
     
     if st.sidebar.button(chat_name):
          st.session_state['message_history'] = load_conversations(thread_id)
          st.session_state['thread_id'] = thread_id




# ********************************* MAIN UI *********************************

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
         ai_message = st.write_stream(  message_chunk.content  for message_chunk, metadata in workflow.stream(
                           {"messages" : [HumanMessage(content=user_question)]},
                           config=config,
                           stream_mode= 'messages'))
    
    st.session_state['message_history'].extend([HumanMessage(content= user_question),AIMessage(content = ai_message)])

    if is_new_chat:
         st.rerun()