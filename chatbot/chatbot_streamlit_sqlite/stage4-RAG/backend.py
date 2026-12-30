from langgraph.graph import StateGraph, START, END, add_messages
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langchain_groq import ChatGroq
from dotenv import load_dotenv

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_community.tools import DuckDuckGoSearchRun

import sqlite3

# RAG retrieval function
from RAG.retrieval import search_documents


load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b"
)


# ************************ State ************************

class ChatbotState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


# ************************ Calculator Tool ************************

@tool
def calculator(a: float, b: float, x: str) -> float:
    """
    Perform mathematical operations.
    Supported operators: +, -, *, /, %
    """

    match x:

        case "+":
            return a + b

        case "-":
            return a - b

        case "*":
            return a * b

        case "/":

            if b == 0:
                raise ValueError("Cannot divide by zero.")

            return a / b

        case "%":

            if b == 0:
                raise ValueError("Cannot perform modulo by zero.")

            return a % b

        case _:
            raise ValueError("Unsupported operator.")


# ************************ Search Tool ************************

SearchTool = DuckDuckGoSearchRun()


# ************************ RAG Tool ************************

@tool
def retrieve_documents(
    question: str,
    config: RunnableConfig
) -> str:
    """
    Retrieve relevant information from PDF documents
    uploaded in the current conversation.

    Use this tool when the user asks questions
    about uploaded documents.
    """

    # Get thread_id automatically from LangGraph config
    thread_id = config["configurable"]["thread_id"]

    # Search only the current thread's documents
    return search_documents(
        question,
        thread_id
    )


# ************************ Tools ************************

tools = [
    calculator,
    SearchTool,
    retrieve_documents
]

model_with_tools = model.bind_tools(tools)

tool_node = ToolNode(
    tools,
    handle_tool_errors=True
)


# ************************ Checkpointer ************************

conn = sqlite3.connect(
    database="conversation.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn=conn)


# ************************ Chat Node ************************

def chat_node(state: ChatbotState):

    try:

        systemPrompt = [
            SystemMessage(content="""

            You are an intelligent AI assistant.

            You have access to the following tools:

            1. calculator:
            Use for mathematical calculations.

            2. duckduckgo_search:
            Use for current, latest or recent information.

            Do not assume current information from
            your training knowledge.

            3. retrieve_documents:
            Use when the user asks questions about
            uploaded PDF documents.

            Answer document-related questions using
            the retrieved information.

            Do not assume that information exists in
            uploaded documents without retrieving it.

            If the documents do not contain sufficient
            information, tell the user clearly.

            You may use multiple tools when required.

            Use conversation history to understand
            follow-up questions.

            Answer in simple and clear language.

            """)
        ]

        messages = state["messages"]

        response = model_with_tools.invoke(
            systemPrompt + messages
        )

        return {
            "messages": [response]
        }
    except:
        return {
            "messages": [
                AIMessage(
                    content="Sorry, I encountered an error while generating your response. Please try again."
                )
            ]
        }

# ************************ Graph ************************

graph = StateGraph(ChatbotState)

graph.add_node("chat_node", chat_node)

graph.add_node("tool_node", tool_node)


graph.add_edge(
    START,
    "chat_node"
)


graph.add_conditional_edges(
    "chat_node",
    tools_condition,
    {
        "tools": "tool_node",
        END: END
    }
)


graph.add_edge(
    "tool_node",
    "chat_node"
)


workflow = graph.compile(
    checkpointer=checkpointer
)


# ************************ Conversation Management ************************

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