from langgraph.graph import StateGraph,START,END, add_messages
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
#checkpointer
from langgraph.checkpoint.sqlite import SqliteSaver 
import sqlite3
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

class ChatbotState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]


@tool
def calculator(a: float, b: float, x: str) -> float:
    """
    Perform mathematical operations.
    Supported operators: +, -, *, /, %
    """

    match x:
        case '+':
            return a + b

        case '-':
            return a - b

        case '*':
            return a * b

        case '/':
            if b == 0:
                raise ValueError("Cannot divide by zero.")
            return a / b

        case '%':
            if b == 0:
                raise ValueError("Cannot perform modulo by zero.")
            return a % b

        case _:
            raise ValueError("Unsupported operator.")

SearchTool = DuckDuckGoSearchRun()

tools = [calculator,SearchTool]

model_with_tools = model.bind_tools(tools)

tool_node = ToolNode(tools,handle_tool_errors=True)

conn = sqlite3.connect(database='conversation.db',check_same_thread=False)

checkpointer = SqliteSaver(conn = conn)



def chat_node(state: ChatbotState):

    systemPrompt = [SystemMessage(content="""
            Act as a scientist who researches planets
            and their resources.

            You have access to the following tools:

            1. calculator:
               Use for mathematical calculations.

            2. duckduckgo_search:
               Use whenever the user asks for current,
               latest, or recent information.

            Examples where search is required:
            - Latest political news
            - Bollywood news
            - Recent crime news
            - Latest cricket scores
            - Current events
            - Recent technology updates

            Do not assume current information from
            your training knowledge.

            If search results are insufficient, tell
            the user clearly.

            Answer in simple and clear language.
            
            """)]

    messages = state['messages']

    response = model_with_tools.invoke(systemPrompt + messages)

    return {"messages" : [response]}




graph = StateGraph(ChatbotState)
graph.add_node("chat_node",chat_node)
graph.add_node("tool_node", tool_node)


graph.add_edge(START,"chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition,
    {
        "tools": "tool_node",
        END: END
    }
)

graph.add_edge("tool_node", "chat_node")

workflow = graph.compile(checkpointer=checkpointer)

def get_all_conversations():

    cursor = conn.execute("""
        SELECT thread_id, chat_name
        FROM conversations
        ORDER BY created_at DESC, rowid DESC
    """)

    return dict(cursor.fetchall())

def save_conversation(thread_id, chat_name):

    conn.execute("""
        INSERT OR IGNORE INTO conversations
        (thread_id, chat_name)
        VALUES (?, ?)
    """, (thread_id, chat_name))

    conn.commit()




# streaming
# for msg_chunk , metadata in workflow.stream({'messages': HumanMessage(content = '10 points on water')},config = {'configurable' : {'thread_id' : 'thread-1'}},stream_mode='messages'):
#     if msg_chunk.content: 
#         print(msg_chunk.content,end = '',flash = True)

# load conversation as per thread
# res = workflow.invoke({'messages' : HumanMessage(content = 'Hi prabh here')},config={'configurable' : {'thread_id' : 'th1'}})

# print(res)

# s = workflow.get_state(config={'configurable' : {'thread_id' : 'th1'}}).values['messages']
# print(s)

# all_threads = set()
# for checkpoint in checkpointer.list(None):
#     all_threads.add(checkpoint.config['configurable']['thread_id'])



# print(list(all_threads))
