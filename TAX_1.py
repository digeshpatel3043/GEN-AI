import json
import time
from typing import Dict, Any, List
from pydantic import BaseModel, Field

from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool
from crewai_tools import TavilySearchTool
import litellm

# ===============================
# LITELLM SAFETY (CRITICAL)
# ===============================
litellm.drop_params = True
litellm.allowed_providers = ["groq", "gemini"]

# ===============================
# API KEYS (USE ENVIRONMENT VARIABLES IN PRODUCTION)
# ===============================
GROQ_API_KEY = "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"
GEMINI_API_KEY = "AIzaSyDPgzdezs3du47nZGHuJgzAmHJcl0At9Xg"
TAVILY_API_KEY = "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"

# ===============================
# LLMs
# ===============================
groq_llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    temperature=0
)

gemini_llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=GEMINI_API_KEY,
    temperature=0.2,
    max_tokens=4000
)

search_tool = TavilySearchTool(api_key=TAVILY_API_KEY)

# ===============================
# DETERMINISTIC TOOL
# ===============================
@tool("IndianIncomeTaxCalculator")
def tax_calculator(income: float) -> Dict[str, float]:
    """
    Calculates Indian income tax under NEW regime (FY 2024–25).
    """
    slabs = [
        (0, 300000, 0.0),
        (300000, 600000, 0.05),
        (600000, 900000, 0.10),
        (900000, 1200000, 0.15),
        (1200000, 1500000, 0.20),
        (1500000, float("inf"), 0.30),
    ]

    tax = 0.0
    for lower, upper, rate in slabs:
        if income > lower:
            taxable = min(income, upper) - lower
            tax += taxable * rate

    cess = tax * 0.04
    return {
        "base_tax": round(tax, 2),
        "cess": round(cess, 2),
        "total_tax": round(tax + cess, 2)
    }

# ===============================
# 1️⃣ PLANNER / ROUTER AGENT
# ===============================
planner_agent = Agent(
    role="Planner Agent",
    goal="Decide which agent should answer the user query. Return STRICT JSON only.",
    backstory="You are a routing agent. You NEVER answer questions. You ONLY decide which agent should run.",
    llm=groq_llm
)

planner_task = Task(
    description=(
        "Classify the user query and return JSON ONLY.\n\n"
        "RULES FOR ROUTING:\n"
        "1. If the query mentions a specific YEAR (e.g., 2025, 2026) or a GOVERNMENT SCHEME/POLICY (e.g., 'PM-Dhan', 'Budget rules'), "
        "   you MUST route to 'search' to verify the latest live facts.\n"
        "2. If the query is purely about theoretical concepts (e.g., 'What is 80C?'), route to 'knowledge'.\n"
        "3. If the query is purely about salary/numeric calculation (e.g., 'Tax on 15 LPA'), route to 'calculator'.\n\n"
        "Agent options:\n"
        "- knowledge  → conceptual tax questions\n"
        "- calculator → salary / numeric tax calculation\n"
        "- search     → latest rules, gold tax, slab changes, 2025/26 updates\n\n"
        "JSON FORMAT:\n"
        "{\n"
        '  "agent": "knowledge | calculator | search",\n'
        '  "inputs": { "query": "..." }\n'
        "}\n\n"
        "User Query: {user_query}"
    ),
    expected_output="Strict JSON routing decision.",
    agent=planner_agent
)

# ===============================
# 2️⃣ EXECUTOR AGENTS
# ===============================
knowledge_agent = Agent(
    role="Knowledge Agent",
    goal="Answer Indian tax questions briefly and clearly.",
    backstory="Tax assistant focused on theoretical concepts.",
    llm=gemini_llm,
    max_rpm=10,         # Limit to 10 requests per minute (safe for free tiers)
    max_iter=3,          # Stop agent if it loops tool calls more than 5 times
    allow_delegation=False
)

calculator_agent = Agent(
    role="Calculator Agent",
    goal="Compute tax using tools ONLY.",
    backstory="Never guesses math. Uses calculator tool for every digit.",
    tools=[tax_calculator],
    llm=gemini_llm
)

search_agent = Agent(
    role="Real-time Tax Researcher",
    goal="Find and verify the latest Indian tax laws and schemes from 2025/2026.",
    backstory=(
        "You are an elite researcher. If a user asks about a 2025 scheme like PM-Dhan-Dhaanya, "
        "you search for 'Budget 2025 official release' and 'PIB India' to find the truth. "
        "Never say a scheme doesn't exist until you have searched multiple sources."
    ),
    tools=[search_tool],
    llm=gemini_llm # Gemini is better at reading long search results than Groq
)

reviewer_agent = Agent(
    role="Senior Tax Auditor",
    goal="Verify accuracy without altering deterministic math.",
    backstory=(
        "You are a meticulous auditor. IMPORTANT: If the Calculator Agent provides "
        "numerical results, YOU MUST NOT CHANGE THEM. Your job is to ensure the "
        "formatting is clean and the explanation matches the numbers provided by the tool."
    ),
    llm=groq_llm
)

# ===============================
# SAFE EXECUTION HELPER
# ===============================
def safe_run(crew: Crew, inputs: dict, retries=5, wait=60): # Increased retries and wait
    for i in range(retries):
        try:
            return crew.kickoff(inputs=inputs)
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "rate limit" in error_msg:
                print(f"⚠️ Rate limit hit. Retrying in {wait}s... (Attempt {i+1}/{retries})")
                time.sleep(wait)
            else:
                raise e
    raise RuntimeError("Rate limit exceeded repeatedly. Please check your API quota.")

# ===============================
# MAIN CONTROLLER
# ===============================
def run_agentic_tax_assistant(user_query: str):
    # ---- PHASE 1: PLANNING ----
    planner_crew = Crew(agents=[planner_agent], tasks=[planner_task])
    
    decision_raw = safe_run(planner_crew, inputs={"user_query": user_query})
    
    # SAFETY: Clean common LLM formatting issues before parsing JSON
    clean_json = str(decision_raw).strip().replace("```json", "").replace("```", "").strip()
    decision = json.loads(clean_json)

    agent_type = decision["agent"]
    extracted_inputs = decision.get("inputs", {})

    # ---- PHASE 2: EXECUTION + REVIEW ----
    agent_map = {
        "knowledge": knowledge_agent,
        "calculator": calculator_agent,
        "search": search_agent
    }

    exec_agent = agent_map[agent_type]

    # Task 1: Generate Initial Draft
    exec_task = Task(
        description=f"Address this user query: {user_query}. Context: {extracted_inputs}",
        expected_output="A complete initial response.",
        agent=exec_agent
    )

    # Task 2: Review and Refine
    review_task = Task(
        description=f"Review the draft for: {user_query}. Ensure accuracy and FY 2024-25 compliance.",
        expected_output="The final, audited, and polished answer for the user.",
        agent=reviewer_agent,
        context=[exec_task]  # Links to the Task object, not the Agent!
    )

    # Run them sequentially
    exec_crew = Crew(
        agents=[exec_agent, reviewer_agent],
        tasks=[exec_task, review_task],
        process="sequential",
        max_rpm=15, # Global cap to prevent "Rate limit exceeded"
        cache=True
    )

    result = safe_run(exec_crew, inputs=extracted_inputs)
    return result

# ===============================
# CLI
# ===============================
if __name__ == "__main__":
    print("Agentic Tax Assistant Ready.")
    while True:
        q = input("\nYou: ")
        if q.lower() == "exit": break
        print("\nAssistant:", run_agentic_tax_assistant(q))