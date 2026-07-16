import os
import gradio as gr
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# from langchain.agents import AgentExecutor, create_tool_calling_agent

# from langchain.agents.agent import AgentExecutor
# from langchain.agents import create_tool_calling_agent

# from langchain_classic.agents import AgentExecutor
# from langchain.agents import create_tool_calling_agent

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool

# from langchain_community.tools.retriever import create_retriever_tool
from langchain_core.tools.retriever import create_retriever_tool

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1. Setup API Keys
os.environ["OPENAI_API_KEY"] = os.getenv("Open_API_Key")
os.environ["TAVILY_API_KEY"] = os.getenv("Tavily_API_Key")

# 2. Load Vectorstore
embeddings = OpenAIEmbeddings()
vector = FAISS.load_local("./faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = vector.as_retriever()

# 3. Define Tools
@tool
def amazon_product_search(query: str):
    """Search for information about Amazon products."""
    retriever_tool = create_retriever_tool(
        retriever,
        name="amazon_search",
        description="Search for information about Amazon products."
    )
    return retriever_tool.invoke(query)

@tool
def search_tavily(query: str):
    """Executes a web search."""
    search_tool = TavilySearchResults(max_results=5)
    return search_tool.invoke(query)

tools = [search_tavily, amazon_product_search]

# 4. Define Agent with Modern Tool Calling
llm = ChatOpenAI(model='gpt-4o-mini', temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the provided tools to answer questions."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 5. Setup Memory
session_memory = {}

def get_memory(session_id):
    if session_id not in session_memory:
        session_memory[session_id] = ChatMessageHistory()
    return session_memory[session_id]

agent_with_chat_history = RunnableWithMessageHistory(
    agent_executor,
    get_memory,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# 6. Gradio UI
def chat_with_agent(user_input, session_id):
    response = agent_with_chat_history.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    )
    return response["output"]

with gr.Blocks() as app:
    gr.Markdown("# 🤖 Review Genie - Native Tool Calling")
    session_id = gr.Textbox(value="default_user", label="Session ID")
    input_box = gr.Textbox(label="Enter your query:")
    output_box = gr.Textbox(label="Response:", lines=10)
    submit_button = gr.Button("Submit")
    submit_button.click(chat_with_agent, inputs=[input_box, session_id], outputs=output_box)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.launch(server_name="0.0.0.0", server_port=port)
