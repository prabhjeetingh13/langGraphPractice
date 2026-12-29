# start_node -> chat_node -> end_node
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


# whenever workflow.invoke execute previous state object empty untill we we use persistence
# output = workflow.invoke({"messages" : [HumanMessage(content="2 lines only on water.")]})
# print(output['messages'][-1].content)  # ask AI and get response ; app finishes
# for chatbot we should have continuous chats

# THIS LOOP/chatbot doesn't have persistence/memory
# while True:
#     user = input("User: ")
    
#     if user.strip().lower() in ["exit","bye","quit"]:
#         break
    
#     output = workflow.invoke({"messages" : [HumanMessage(content=user)]})
#     print("AI: ", output['messages'][-1].content)



# THIS LOOP/chatbot is having a persistence/memory for each thread.

thread_id = '1'

while True:
    user = input("User: ")
    
    if user.strip().lower() in ["exit","bye","quit"]:
        break

    config = {'configurable' : {'thread_id' : thread_id}}

    output = workflow.invoke({"messages" : [HumanMessage(content=user)]},config=config)
    print("AI: ", output['messages'][-1].content)




