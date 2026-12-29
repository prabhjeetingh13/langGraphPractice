import streamlit as st
from backend import workflow
from langchain_core.messages import HumanMessage, AIMessage

# To track the conversations between User & AI
# Use session_state : on asking the question, streamlit app re-runs the static message_history list becomes empty

if "message_history" not in st.session_state:
         st.session_state['message_history'] = []

for msg in st.session_state['message_history']:
    if isinstance(msg,HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)

    elif isinstance(msg,AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)        


user_question = st.chat_input("Enter your question")

thread_id = '1'

if user_question:
    with st.chat_message("user"):
        st.write(user_question)

    config = {'configurable' : {'thread_id' : thread_id}}

    with st.chat_message("assistant"):
         ai_message = st.write_stream(  message_chunk.content  for message_chunk, metadata in workflow.stream(
                           {"messages" : [HumanMessage(content=user_question)]},
                           config=config,
                           stream_mode= 'messages'))
    
    st.session_state['message_history'].extend([HumanMessage(content= user_question),AIMessage(content = ai_message)])