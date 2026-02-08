import streamlit as st
import time
import json
# Import the logic from your existing file
from d3 import run_agentic_tax_assistant, planner_agent, planner_task, safe_run, Crew

# ===============================
# UI CONFIGURATION
# ===============================
st.set_page_config(page_title="TaxBot AI", page_icon="💰", layout="wide")

# Custom CSS for the Agent Badges
st.markdown("""
    <style>
    .agent-label {
        background-color: #f0f2f6;
        border-radius: 5px;
        padding: 5px 10px;
        font-size: 12px;
        font-weight: bold;
        color: #0e1117;
        border: 1px solid #d1d5db;
    }
    .main { background-color: #ffffff; }
    </style>
""", unsafe_allow_html=True)

st.title("⚖️ Indian Tax Agentic Assistant")
st.info("Directly connected to the Agentic Workflow (Planner → Executor → Auditor)")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# ===============================
# SIDEBAR INFO
# ===============================
with st.sidebar:
    st.header("Active Agents")
    st.write("🤖 **Planner:** Routing Query")
    st.write("🔢 **Calculator:** Math & Slabs")
    st.write("🔍 **Search:** Real-time 2025 Laws")
    st.write("🕵️ **Auditor:** Final Review")
    st.divider()
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# ===============================
# CHAT INTERFACE
# ===============================
# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if "agent_name" in message:
            st.markdown(f"<span class='agent-label'>Sent by: {message['agent_name']}</span>", unsafe_allow_html=True)
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ex: Calculate tax for 15L salary or ask about Budget 2025"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant Response logic
    with st.chat_message("assistant"):
        # 1. Show the "Thinking" process using a Status container
        with st.status("🤖 Agents are working...", expanded=True) as status:
            
            # --- STEP A: ROUTING ---
            st.write("Planner is deciding the best route...")
            planner_crew = Crew(agents=[planner_agent], tasks=[planner_task])
            decision_raw = safe_run(planner_crew, inputs={"user_query": prompt})
            
            # Parse decision
            clean_json = str(decision_raw).strip().replace("```json", "").replace("```", "").strip()
            decision = json.loads(clean_json)
            selected_agent = decision["agent"]
            st.write(f"✅ Planner routed this to: **{selected_agent.upper()} AGENT**")
            
            # --- STEP B: EXECUTION ---
            st.write(f"Contacting {selected_agent} and Senior Auditor...")
            final_answer = run_agentic_tax_assistant(prompt)
            
            status.update(label="Process Complete!", state="complete", expanded=False)

        # 2. Display the final answer with the specific Agent Badge
        st.markdown(f"<span class='agent-label'>Final Source: {selected_agent.capitalize()} Agent + Auditor Review</span>", unsafe_allow_html=True)
        st.markdown(final_answer)

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": str(final_answer),
        "agent_name": f"{selected_agent.capitalize()} Agent"
    })