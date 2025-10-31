# ================================================================
# 💼 AI Resume Screening + Email Notification (LangChain + Gemini)
# ================================================================
import streamlit as st
import pdfplumber
import re
from bs4 import BeautifulSoup
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import smtplib
from email.message import EmailMessage

# ================================================================
# 🔧 Load Environment Variables
# ================================================================
load_dotenv()

# ================================================================
# 📧 EMAIL HELPER FUNCTIONS
# ================================================================
def send_email(receiver_email: str, subject: str, body: str) -> None:
    """Send an email using SMTP."""
    sender = os.getenv("EMAIL_SENDER")
    password = os.getenv("EMAIL_PASSWORD")
    smtp_host = os.getenv("EMAIL_SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("EMAIL_SMTP_PORT", 465))

    if not sender or not password:
        raise RuntimeError("⚠ Email credentials not set in .env file.")

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = receiver_email
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP_SSL(smtp_host, smtp_port) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)

# ================================================================
# 🧩 Helper Functions
# ================================================================
def extract_text_from_pdf(uploaded_file):
    """Extract text from PDF file."""
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
    return text

def clean_text(text):
    """Clean HTML tags and non-alphanumeric characters."""
    soup = BeautifulSoup(text, "html.parser")
    cleaned = soup.get_text(separator=" ")
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower()

# ================================================================
# 🧠 LangChain Prompt
# ================================================================
# ================================================================
# 🧠 LangChain Prompt (Fixed)
# ================================================================
template = """
You are an AI HR Assistant.
Compare the following candidate resume with the job description and the role title.

Analyze and return:
1. Match Percentage (0–100)
2. Matched Skills
3. Missing or Weak Skills
4. One-line Recommendation for this candidate.

Resume:
{resume_text}

Job Description:
{job_description}

Role Title:
{role_title}

Answer in this structured format:
Match: <number>%
Matched Skills: <skills>
Missing Skills: <skills>
Recommendation: <sentence>
"""

prompt = PromptTemplate(
    input_variables=["resume_text", "job_description", "role_title"],
    template=template
)

# ================================================================
# 🧠 LLM Setup (Gemini)
# ================================================================
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Chain prompt + model
chain = prompt | model

# ================================================================
# 🧠 Parsing Functions
# ================================================================
def parse_match_score(text: str) -> int:
    """Extract Match Percentage from AI output."""
    m = re.search(r"Match\s*:\s*(\d{1,3})", text)
    return int(m.group(1)) if m else 0

def parse_missing_skills(text: str) -> str:
    """Extract Missing Skills from AI output."""
    m = re.search(r"Missing\s*Skills\s*:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""

# ================================================================
# 📧 Email Templates
# ================================================================
def build_shortlist_email(name: str, score: int, role: str):
    subject = f"✅ {role} - Your CV has been shortlisted"
    body = f"""Hello {name or 'Candidate'},

Congratulations! Your application for the role of {role} has been shortlisted.

Match Score: {score}%

Our HR team will contact you soon to schedule the next steps.

Best regards,
Recruitment Team
"""
    return subject, body

def build_rejection_email(name: str, score: int, role: str, missing: str):
    subject = f"Application Update – {role}"
    body = f"""Hello {name or 'Candidate'},

Thank you for applying for the role of {role}. After analysis, your match score is {score}%.

Missing Skills or Areas to Improve:
{missing or 'Please review job requirements and update your skills accordingly.'}

We appreciate your effort and encourage you to reapply once you strengthen these skills.

Best wishes,
Recruitment Team
"""
    return subject, body

# ================================================================
# 🚀 Streamlit Interface
# ================================================================
st.set_page_config(page_title="AI Resume Screening", page_icon="🤖", layout="wide")
st.title("💼 AI Resume Screening ")
st.write("Upload your resume and paste a job description. The AI will analyze and optionally email the result automatically.")

uploaded_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("🧾 Paste Job Description", height=180)
candidate_email = st.text_input("📧 Candidate Email (to send result)")
candidate_name = st.text_input("🙋 Candidate Name (optional)")
role_options = [
    "Data Scientist",
    "AI/ML Engineer",
    "Web Developer",
    "Backend Developer",
    "Frontend Developer",
    "Full Stack Developer",
    "Data Analyst",
    "Software Engineer",
    "DevOps Engineer",
    "Cloud Engineer"
]
role_title = st.selectbox("💼 Select Role Title", role_options, index=0)
auto_send = st.checkbox("Automatically send email after analysis", value=True)

if st.button("🔍 Analyze Resume with AI"):
    if uploaded_file is not None and job_description.strip():
        with st.spinner("Analyzing resume with Gemini AI... please wait ⏳"):
            resume_text = clean_text(extract_text_from_pdf(uploaded_file))
            jd_text = clean_text(job_description)
            result = chain.invoke({"resume_text": resume_text, "job_description": jd_text,"role_title":role_title})

        result_text = result.content if hasattr(result, "content") else str(result)
        st.subheader("📊 AI Resume Analysis Result")
        st.text(result_text)

        match_score = parse_match_score(result_text)
        missing_skills = parse_missing_skills(result_text)

        if candidate_email:
            try:
                if match_score >= 80:
                    subject, body = build_shortlist_email(candidate_name, match_score, role_title)
                else:
                    subject, body = build_rejection_email(candidate_name, match_score, role_title, missing_skills)

                if auto_send:
                    send_email(candidate_email, subject, body)
                    st.success(f"📩 Email sent successfully to {candidate_email}")
                else:
                    st.info("📧 Preview (not sent):")
                    st.markdown(f"*Subject:* {subject}")
                    st.text(body)
                    if st.button("Send Email Now"):
                        send_email(candidate_email, subject, body)
                        st.success(f"📩 Email sent successfully to {candidate_email}")

            except Exception as e:
                st.error(f"❌ Failed to send email: {e}")
        else:
            st.warning("⚠ Candidate email not provided — skipping email notification.")
    else:
        st.warning("⚠ Please upload a resume and paste a job description before analyzing.")
