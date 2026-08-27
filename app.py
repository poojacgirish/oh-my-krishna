import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.prebuilt import create_react_agent 
from langchain_core.messages import HumanMessage, SystemMessage

# 1. Page Configuration
st.set_page_config(page_title="Oh My Krishna!", page_icon="peacock.png", layout="centered")

import streamlit.components.v1 as components

def inject_ga():
    """Inject Google Analytics quietly into the Streamlit app."""
    # Fetch the ID securely from secrets
    ga_id = st.secrets.get("GA_MEASUREMENT_ID", "")
    
    if not ga_id:
        return # Skip if the ID isn't set
        
    # The Google Analytics tracking script
    ga_script = f"""
    <!-- Google tag (gtag.js) -->
    <script async src="https://www.googletagmanager.com/gtag/js?id={ga_id}"></script>
    <script>
      window.dataLayer = window.dataLayer || [];
      function gtag(){{dataLayer.push(arguments);}}
      gtag('js', new Date());
      gtag('config', '{ga_id}');
    </script>
    """
    
    # Inject the script into the app (height/width 0 makes it invisible)
    components.html(ga_script, height=0, width=0)

# Call the function to activate tracking
inject_ga()

# 2. Secure Setup
load_dotenv()

# 3. Cache the RAG Backend 
@st.cache_resource
def setup_agent():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory="./chroma_db", 
        embedding_function=embeddings,
        collection_name="bhagavad_gita"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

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
            results.append(f"**Chapter {chapter}, Verse {verse}**\n\n**Sanskrit:**\n{sanskrit}\n\n**Translation:**\n{english}")
        return "\n\n---\n\n".join(results)

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4)
    return create_react_agent(model=llm, tools=[search_gita])

agent_executor = setup_agent()

# 4. Initialize Session States
if "page" not in st.session_state:
    st.session_state.page = "landing"

system_prompt = """You are an empathetic, modern guide who uses the wisdom of the Bhagavad Gita to help users navigate their personal and professional lives. 
When a user shares a problem, YOU MUST ALWAYS use the 'search_gita' tool to find relevant verses. 
Do not recite verses from memory; rely strictly on the tool's output.
Once you receive the tool's output, acknowledge the user's modern struggle, quote the relevant verse (including the Sanskrit and English), and explain how that ancient philosophy applies practically to their specific situation."""

if "messages" not in st.session_state:
    st.session_state.messages = [SystemMessage(content=system_prompt)]
    st.session_state.ui_messages = [{"role": "assistant", "content": "Dear Friend, I am here to listen. What is on your mind today?"}]

# ==========================================
# SIDEBAR: CREATOR'S NOTE
# ==========================================
with st.sidebar:
    st.image("lotus.png", width=40)
    st.markdown("### Built with devotion & code")
    st.markdown("""
    Thank you for stepping into the Gita Verse. 
    
    I built this space to bridge ancient wisdom with modern technology, hoping to offer a quiet harbor for seekers navigating the chaos of modern life. 
    
    Whether you are here for clarity, peace, or simple curiosity—I am grateful you stopped by. 
    
    May you find harmony at the Lotus feet of Shri Krishna.

    """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #d97706;'>श्रीकृष्णार्पणमस्तु</h3>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 14px; font-style: italic; opacity: 0.7;'>Offered to Lord Shri Krishna</p>", unsafe_allow_html=True)

    st.divider()
    st.markdown("**- PCG**")
    st.markdown("[Connect on LinkedIn](https://www.linkedin.com/in/pcg2109/) | [View Source on GitHub](https://github.com/poojacgirish)")

# The Feedback Link
    st.markdown("<br><p style='text-align: center; font-size: 14px;'>💌 <a href='mailto:poojacgirish@gmail.com' target='_blank'>Share your feedback or experience</a></p>", unsafe_allow_html=True)
# ==========================================
# PAGE ROUTER: LANDING PAGE
# ==========================================
if st.session_state.page == "landing":
    
    # Title Grid Layout
    col1, col2 = st.columns([1, 8])
    with col1:
        st.image("peacock.png", width=60)
    with col2:
        st.title("Oh My Krishna!")
        
    st.markdown("### *Into The Gita Verse*")
    
    # Ensure you have 'hero_image.jpg' downloaded in your folder!
    st.image("landing_image.png", use_container_width=True)
    
    st.markdown("""
    **The Genesis of the Gita** Over 5,000 years ago on the battlefield of Kurukshetra, a warrior named Arjuna collapsed in a state of profound grief and confusion. He was paralyzed by the weight of his duties, his moral dilemmas, and his anxiety about the future. 
    
    In that moment of total breakdown, his charioteer Lord Krishna spoke the Divine Song of the *Bhagavad Gita*. 
    
    The resulting 700 verses of the *Bhagavad Gita* are not just a religious manuscript; they are humanity's oldest and most profound psychological guide. **It is a universal manual for Life.** This wisdom transcends all boundaries. It is here for any seeker seeking clarity, regardless of caste, creed, race, gender, orientation, or theology. It addresses the exact same career anxieties, relationship struggles, and existential dread that we face today.
    
    Step into the verse. Share your modern struggle, and let ancient wisdom guide you.
    """)
    
    st.divider()
    
    if st.button("Speak with Krishna", type="primary", use_container_width=True):
        st.session_state.page = "chat"
        st.rerun()

# ==========================================
# PAGE ROUTER: CHAT INTERFACE
# ==========================================
elif st.session_state.page == "chat":
    
    # Title Grid Layout
    col1, col2 = st.columns([1, 8])
    with col1:
        st.image("peacock.png", width=60)
    with col2:
        st.title("Oh My Krishna!")
        
    st.caption("*Into The Gita Verse*")
    st.divider()

    # Define custom avatars
    avatar_map = {
        "assistant": "peacock.png", 
        "user": "lotus.png"
    }

    # Render the Chat History
    for msg in st.session_state.ui_messages:
        with st.chat_message(msg["role"], avatar=avatar_map.get(msg["role"])):
            st.markdown(msg["content"])

    # Chat Input & Processing Loop
    if user_input := st.chat_input("Share your thoughts here..."):
        
        st.session_state.ui_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar=avatar_map["user"]):
            st.markdown(user_input)
        
        st.session_state.messages.append(HumanMessage(content=user_input))
        
        with st.spinner("Reflecting on the Gita..."):
            response = agent_executor.invoke({"messages": st.session_state.messages})
            
            raw_content = response["messages"][-1].content
            if isinstance(raw_content, list):
                final_message = "".join([block.get("text", "") for block in raw_content if isinstance(block, dict)])
            else:
                final_message = raw_content
                
            st.session_state.messages.append(response["messages"][-1])
            st.session_state.ui_messages.append({"role": "assistant", "content": final_message})
            
        st.rerun()