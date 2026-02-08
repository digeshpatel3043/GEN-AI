# ============================================================
# AGENTIC HR SALARY ANOMALY DETECTOR (CREWAI + GEMINI)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import os

# 🔒 Force CrewAI to NOT use OpenAI
os.environ["OPENAI_API_KEY"] = "disabled"


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="Agentic HR Salary Anomaly Detector",
    page_icon="🕵️",
    layout="wide"
)

st.markdown("""
<style>
body { background-color:#0E1117; color:#E0E0E0; }
.metric-card {
    background:#262730; padding:20px; border-radius:12px;
    border-left:5px solid #4e8cff;
}
.metric-card h2 { color:white; margin:0; }
.metric-card h4 { color:#A0A0A0; margin:0; }
.anomaly-high { color:#FF4B4B; }
.anomaly-ok { color:#00CC96; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Control Panel")
gemini_key = st.sidebar.text_input("Gemini API Key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
contamination = st.sidebar.slider("Sensitivity", 0.01, 0.2, 0.05)

st.sidebar.markdown("---")
sender_email = st.sidebar.text_input("Gmail")
app_password = st.sidebar.text_input("App Password", type="password")

# ============================================================
# CREWAI + GEMINI SETUP
# ============================================================

llm = None

if gemini_key:
    llm = LLM(
        provider="google",
        model="gemini-3-flash-preview",
        api_key=gemini_key,
        temperature=0.2
    )

# ============================================================
# CREWAI TOOLS
# ============================================================

@tool("salary_deviation_tool")
def salary_deviation_tool(salary: float, dept_avg: float) -> str:
    """
    Analyze whether an employee salary significantly deviates
    from the department average.

    Args:
        salary (float): Employee salary
        dept_avg (float): Department average salary

    Returns:
        str: Deviation assessment result
    """
    diff = salary - dept_avg
    if abs(diff) < 0.1 * dept_avg:
        return "Normal variation"
    return "Significant deviation"
@tool("hr_summary_tool")
def hr_summary_tool(total: int, anomalies: int, high: int, low: int) -> str:
    """
    Generate a structured executive HR summary
    based on anomaly statistics.

    Args:
        total (int): Total employees
        anomalies (int): Total anomalies
        high (int): High salary outliers
        low (int): Low salary outliers

    Returns:
        str: Executive HR summary text
    """
    return f"""
Executive HR Summary:
Total Employees: {total}
Total Anomalies: {anomalies}
High Outliers: {high}
Low Outliers: {low}
"""


# ============================================================
# CREWAI AGENTS
# ============================================================
auditor_agent = None
reporter_agent = None

if llm:
    auditor_agent = Agent(
        role="Senior HR Auditor",
        goal="Verify salary anomalies",
        backstory="Expert in compensation audits",
        tools=[salary_deviation_tool],
        llm=llm,
        verbose=False
    )

    reporter_agent = Agent(
        role="HR Executive Reporter",
        goal="Generate HR summaries",
        backstory="Writes professional HR audit reports",
        tools=[hr_summary_tool],
        llm=llm,
        verbose=False
    )


# ============================================================
# AGENTIC FUNCTIONS
# ============================================================
def run_anomaly_audit(row):
    """
    Strict HR audit.
    Uses ONLY numeric facts from the dataset.
    No assumptions, no hallucination.
    """

    task = Task(
        description=f"""
You are a Senior HR Auditor.

STRICT RULES (DO NOT BREAK):
- Use ONLY the data provided below
- Do NOT assume performance, skills, location, or tenure quality
- Do NOT invent reasons
- Do NOT mention external benchmarks

EMPLOYEE FACTS:
- Role: {row['JobTitle']}
- Department: {row['Department']}
- Experience: {row['Experience']} years
- Salary: ₹{row['Salary']:,.0f}
- Department Average Salary: ₹{row['dept_mean']:,.0f}
- ML Classification: {row['Anomaly_Type']}

TASK:
1. State whether the salary deviation is:
   - Mathematically significant OR
   - Within normal variation
2. Explain WHY using only numeric comparison
3. Final decision:
   - VERIFIED (needs HR review)
   - DISMISS (acceptable variation)

OUTPUT FORMAT (STRICT):
- Decision: VERIFIED / DISMISS
- Reasoning:
  • Bullet 1 (numeric comparison)
  • Bullet 2 (experience vs salary context)
""",
        agent=auditor_agent,
        expected_output="Structured HR audit decision"
    )

    crew = Crew(agents=[auditor_agent], tasks=[task])
    result = crew.kickoff()

    # ✅ SAFE STRING OUTPUT
    return result.raw or result.output or str(result)
def generate_summary(df_anomalies, total):
    """
    Executive HR report.
    Aggregated, factual, board-safe.
    """

    high = len(df_anomalies[df_anomalies["Anomaly_Type"] == "High Outlier"])
    low = len(df_anomalies[df_anomalies["Anomaly_Type"] == "Low Outlier"])

    task = Task(
        description=f"""
You are preparing an Executive HR Audit Report.

STRICT RULES:
- Use ONLY the statistics provided
- Do NOT invent causes, intent, or performance factors
- Do NOT reference past periods or trends
- Do NOT suggest actions beyond review

FACTS:
- Total Employees Reviewed: {total}
- Total Anomalies Detected: {len(df_anomalies)}
- High Salary Outliers: {high}
- Low Salary Outliers: {low}

TASK:
Create a detailed executive summary with:
1. Overview of analysis scope
2. Distribution of anomalies
3. Financial consistency observations
4. Risk statement (data-based, not speculative)

FORMAT:
### Executive HR Salary Audit Summary
- Bullet points only
- Professional tone
- No assumptions
""",
        agent=reporter_agent,
        expected_output="Executive HR summary"
    )

    crew = Crew(agents=[reporter_agent], tasks=[task])
    result = crew.kickoff()

    return result.raw or result.output or str(result)

# ============================================================
# ML DETECTION (UNCHANGED)
# ============================================================

def detect_anomalies(df):
    df = df.copy()
    df["Experience"] = pd.to_numeric(df["Experience"], errors="coerce").fillna(0)
    df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce").fillna(df["Salary"].mean())
    df["Salary_Per_Exp"] = df["Salary"] / df["Experience"].replace(0,1)

    scaler = StandardScaler()
    model = IsolationForest(contamination=contamination, random_state=42)

    features = scaler.fit_transform(df[["Salary","Experience","Salary_Per_Exp"]])
    df["is_anomaly"] = model.fit_predict(features) == -1

    df["dept_mean"] = df.groupby("Department")["Salary"].transform("mean")

    def label(row):
        if not row["is_anomaly"]:
            return "Normal"
        return "High Outlier" if row["Salary"] > row["dept_mean"] else "Low Outlier"

    df["Anomaly_Type"] = df.apply(label, axis=1)
    return df

# ============================================================
# MAIN APP
# ============================================================
st.title("🛡️ Agentic Salary Anomaly Detector")

if uploaded_file:
    df_raw = pd.read_csv(uploaded_file)

    cols = df_raw.columns

    # ------------------------------------------------------------
    # SAFE & ROBUST COLUMN DISCOVERY (FIXED)
    # ------------------------------------------------------------
    col_salary = next(
        (c for c in cols if "salary" in c.lower()), None
    )

    col_exp = next(
        (c for c in cols if "exp" in c.lower() or "year" in c.lower()), None
    )

    # 🔥 FIX: Industry is treated as Department
    col_dept = next(
        (
            c for c in cols
            if "dept" in c.lower()
            or "department" in c.lower()
            or "team" in c.lower()
            or "industry" in c.lower()   # ✅ IMPORTANT FIX
        ),
        None
    )

    col_title = next(
        (c for c in cols if "title" in c.lower() or "role" in c.lower() or "position" in c.lower()),
        None
    )

    # ------------------------------------------------------------
    # HARD FAIL IF MANDATORY COLUMNS ARE MISSING
    # ------------------------------------------------------------
    missing = []
    if not col_salary:
        missing.append("Salary")
    if not col_exp:
        missing.append("Experience")
    if not col_dept:
        missing.append("Department / Industry")

    if missing:
        st.error(f"❌ Missing required columns: {', '.join(missing)}")
        st.stop()

    # ------------------------------------------------------------
    # SAFE RENAME
    # ------------------------------------------------------------
    rename_map = {
        col_salary: "Salary",
        col_exp: "Experience",
        col_dept: "Department"
    }

    df = df_raw.rename(columns=rename_map)

    # ------------------------------------------------------------
    # OPTIONAL / DERIVED COLUMNS
    # ------------------------------------------------------------
    if "EmployeeID" not in df.columns:
        df["EmployeeID"] = [f"EMP_{i+1:03d}" for i in range(len(df))]

    if col_title:
        df["JobTitle"] = df_raw[col_title]
    else:
        df["JobTitle"] = "Employee"

    # ------------------------------------------------------------
    # RUN ML (UNCHANGED)
    # ------------------------------------------------------------
    df = detect_anomalies(df)

    st.session_state["data"] = df
def send_audit_email(
    sender_email,
    app_password,
    receiver_email,
    subject,
    body
):
    """
    Sends audit email via Gmail SMTP.
    """
    try:
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = receiver_email
        msg["Subject"] = subject

        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, app_password)
        server.send_message(msg)
        server.quit()

        return True, "Email sent successfully"

    except Exception as e:
        return False, str(e)

# ============================================================
# DASHBOARD
# ============================================================

if "data" in st.session_state:
    df = st.session_state["data"]
    # ------------------------------------------------------------
# FILTERS (Department & Job Title) – RESTORED
# ------------------------------------------------------------
    st.markdown("---")
    st.subheader("🔎 View Filters")

    dept_options = ["All Departments"] + sorted(df["Department"].unique().tolist())
    selected_dept = st.selectbox("Select Department", dept_options)

    df_step1 = df if selected_dept == "All Departments" else df[df["Department"] == selected_dept]

    job_options = ["All Roles"] + sorted(df_step1["JobTitle"].unique().tolist())
    selected_job = st.selectbox("Select Job Title", job_options)

    df_view = df_step1 if selected_job == "All Roles" else df_step1[df_step1["JobTitle"] == selected_job]

    anomalies = df_view[df_view["is_anomaly"]]

    anomalies = df_view[df_view["is_anomaly"]]


    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f"<div class='metric-card'><h4>Staff</h4><h2>{len(df_view)}</h2></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-card'><h4>Avg Salary</h4><h2>₹{df_view['Salary'].mean():,.0f}</h2></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'><h4>Anomalies</h4><h2>{len(anomalies)}</h2></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric-card'><h4>Rate</h4><h2>{(len(anomalies)/len(df_view)*100 if len(df_view)>0 else 0):.1f}%</h2></div>", unsafe_allow_html=True)


    t1,t2,t3 = st.tabs(["📊 Distribution","📈 Scatter","🥧 Anomalies"])

    with t1:
        st.plotly_chart(
            px.histogram(
                df_view,
                x="Salary",
                color="Anomaly_Type",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    with t2:
        st.plotly_chart(
            px.scatter(
                df_view,
                x="Experience",
                y="Salary",
                color="Anomaly_Type",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    with t3:
        pie = df_view["Anomaly_Type"].value_counts().reset_index()
        pie.columns = ["Type", "Count"]

        st.plotly_chart(
            px.pie(
                pie,
                names="Type",
                values="Count",
                hole=0.4,
                template="plotly_dark"
            ),
            use_container_width=True
        )

    st.markdown("### 🚨 Anomaly Review")
    st.dataframe(anomalies[["EmployeeID","JobTitle","Department","Salary","Experience","Anomaly_Type"]])

    if not anomalies.empty and llm:
        sel = st.selectbox("Select Employee", anomalies["EmployeeID"])

        hr_email = st.text_input(
            "HR Email (audit + summary will be sent)",
            placeholder="hr@company.com"
        )

        if st.button("Run AI Audit"):
            # -----------------------------
            # 1. Employee-level AI audit
            # -----------------------------
            row = anomalies[anomalies["EmployeeID"] == sel].iloc[0]

            if auditor_agent:
                employee_audit = run_anomaly_audit(row)
                st.warning(employee_audit)
            else:
                st.info("Gemini API key not provided. AI audit disabled.")
                employee_audit = None

            # -----------------------------
            # 2. Overall HR anomalies report
            # (FILTER-AWARE, NO HALLUCINATION)
            # -----------------------------
            if reporter_agent:
                hr_summary = generate_summary(anomalies, len(df_view))
                st.markdown(hr_summary)
            else:
                hr_summary = None

            # -----------------------------
            # 3. Send SINGLE email to HR
            # -----------------------------
            if (
                employee_audit
                and hr_summary
                and hr_email
                and sender_email
                and app_password
            ):
                subject = f"HR Salary Audit – {row['EmployeeID']} | Executive Summary"

                email_body = f"""
    HR SALARY ANOMALY AUDIT REPORT
    Generated On: {datetime.now().strftime('%d-%b-%Y %H:%M')}

    =================================
    EMPLOYEE-LEVEL AI AUDIT
    =================================
    Employee ID: {row['EmployeeID']}
    Role: {row['JobTitle']}
    Department: {row['Department']}
    Experience: {row['Experience']} years
    Salary: ₹{row['Salary']:,.0f}

    --- AI Audit Decision ---
    {employee_audit}

    =================================
    OVERALL HR ANOMALY SUMMARY
    (Filter: {selected_dept} | {selected_job})
    =================================
    {hr_summary}

    ---------------------------------
    Notes:
    • Analysis based strictly on numeric data
    • No assumptions or performance judgments
    • Intended for HR governance review only
    """

                success, msg = send_audit_email(
                    sender_email,
                    app_password,
                    hr_email,
                    subject,
                    email_body
                )

                if success:
                    st.success("📧 Employee audit + HR summary emailed successfully")
                else:
                    st.error(f"❌ Email failed: {msg}")
            else:
                st.info("ℹ️ Provide HR email and Gmail credentials to send report")
