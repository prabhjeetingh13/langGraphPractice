from langgraph.graph import StateGraph,START,END, add_messages
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
#checkpointer
from langgraph.checkpoint.memory import MemorySaver 

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

class ChatbotState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]

def chat_node(state: ChatbotState):

    systemPrompt = [SystemMessage(content="Act as a scientist who researches regaring the planets and their resources.")]

    messages = state['messages']

    response = model.invoke(systemPrompt + messages)

    return {"messages" : [response]}

checkpointer = MemorySaver()



graph = StateGraph(ChatbotState)
graph.add_node("chat_node",chat_node)

graph.add_edge(START,"chat_node")
graph.add_edge("chat_node",END)

workflow = graph.compile(checkpointer=checkpointer)

# streaming
# for msg_chunk , metadata in workflow.stream({'messages': HumanMessage(content = '10 points on water')},config = {'configurable' : {'thread_id' : 'thread-1'}},stream_mode='messages'):
#     if msg_chunk.content: 
#         print(msg_chunk.content,end = '',flash = True)

# load conversation as per thread
# res = workflow.invoke({'messages' : HumanMessage(content = '1 line on water')},config={'configurable' : {'thread_id' : 'th1'}})

# print(res)

# s = workflow.get_state(config={'configurable' : {'thread_id' : 'th1'}}).values['messages']
# print(s)

