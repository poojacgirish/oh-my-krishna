import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.prebuilt import create_react_agent 
from langchain_core.messages import HumanMessage, SystemMessage

# 1. Secure Setup
load_dotenv()

# 2. Connect to our newly built Database (Read-Only Mode)
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = Chroma(
    persist_directory="./chroma_db", 
    embedding_function=embeddings,
    collection_name="bhagavad_gita"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Define the Tool (The Agent's Hands)
@tool
def search_gita(query: str) -> str:
    """
    Use this tool to search the Bhagavad Gita for verses relevant to the user's situation.
    Input a clear, conceptual search query based on their emotional state or problem.
    """
    docs = retriever.invoke(query)
    
    results = []
    for doc in docs:
        chapter = doc.metadata.get("chapter", "?")
        verse = doc.metadata.get("verse", "?")
        sanskrit = doc.metadata.get("sanskrit_shloka", "")
        english = doc.page_content
        
        results.append(f"Chapter {chapter}, Verse {verse}\nSanskrit:\n{sanskrit}\nEnglish Translation:\n{english}")
    
    return "\n\n---\n\n".join(results)

# 4. Initialize the LLM (The Agent's Brain)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4)


# 5. Compile the LangGraph Agent (No fragile modifiers!)
agent_executor = create_react_agent(
    model=llm,
    tools=[search_gita]
)

# 6. Terminal Chat Loop (For Local Testing)
def chat_loop():
    print("🙏 The Gita Agent is ready. Tell it what is on your mind. (Type 'exit' to quit)")
    
    # 7. The Fix: We inject the persona directly into the memory log!
    system_prompt = """You are an empathetic, modern guide who uses the wisdom of the Bhagavad Gita to help users navigate their personal and professional lives. 
When a user shares a problem, YOU MUST ALWAYS use the 'search_gita' tool to find relevant verses. 
Do not recite verses from memory; rely strictly on the tool's output.
Once you receive the tool's output, acknowledge the user's modern struggle, quote the relevant verse (including the Sanskrit and English), and explain how that ancient philosophy applies practically to their specific situation."""
    
    # Start the history with the invisible system rules
    chat_history = [SystemMessage(content=system_prompt)]
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
            
        chat_history.append(HumanMessage(content=user_input))
        
        # Run the agent graph
        response = agent_executor.invoke({"messages": chat_history})
        
        # Extract the final AI message from the state
        raw_content = response["messages"][-1].content
        
        # If Gemini returns a list of dictionary blocks instead of a string, extract just the text
        if isinstance(raw_content, list):
            final_message = "".join([block.get("text", "") for block in raw_content if isinstance(block, dict)])
        else:
            final_message = raw_content
            
        print(f"\nGuide: {final_message}")
        
        # Save the AI's response to history
        chat_history.append(response["messages"][-1])

if __name__ == "__main__":
    chat_loop()