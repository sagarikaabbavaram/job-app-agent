
---

## FILE 2: app.py

```python
import streamlit as st
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import operator
import json
import os
from dotenv import load_dotenv

load_dotenv()

# State definition
class ApplicationState(TypedDict):
    job_description: str
    resume: str
    job_requirements: dict
    resume_skills: List[str]
    match_score: int
    matched_skills: List[str]
    gap_skills: List[str]
    cover_letter: str
    interview_questions: List[str]
    tips: List[str]
    messages: Annotated[List[str], operator.add]

# Initialize LLM
def get_llm():
    return ChatOpenAI(
        model="gpt-4",
        temperature=0.3,
        api_key=os.getenv("OPENAI_API_KEY")
    )

# Agent nodes
def analyze_job(state: ApplicationState) -> ApplicationState:
    """Extract requirements from job description"""
    llm = get_llm()
    
    prompt = f"""Analyze this job description and extract key information.

Job Description:
{state['job_description']}

Return a JSON object with:
{{
    "title": "job title",
    "company": "company name if mentioned",
    "required_skills": ["skill1", "skill2"],
    "preferred_skills": ["skill1", "skill2"],
    "experience_years": "X years or entry-level",
    "education": "required education",
    "key_responsibilities": ["resp1", "resp2"],
    "keywords": ["important", "keywords"]
}}

Return ONLY valid JSON."""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        requirements = json.loads(response.content)
    except:
        requirements = {
            "title": "Unknown",
            "required_skills": [],
            "preferred_skills": [],
            "experience_years": "Not specified",
            "education": "Not specified",
            "key_responsibilities": [],
            "keywords": []
        }
    
    state["job_requirements"] = requirements
    state["messages"] = [f"✅ Analyzed job: {requirements.get('title', 'Unknown Position')}"]
    return state

def analyze_resume(state: ApplicationState) -> ApplicationState:
    """Extract skills from resume"""
    llm = get_llm()
    
    prompt = f"""Extract all skills, technologies, and qualifications from this resume.

Resume:
{state['resume']}

Return a JSON object with:
{{
    "technical_skills": ["skill1", "skill2"],
    "soft_skills": ["skill1", "skill2"],
    "tools": ["tool1", "tool2"],
    "certifications": ["cert1", "cert2"],
    "experience_years": "X years",
    "education": "highest education"
}}

Return ONLY valid JSON."""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        resume_data = json.loads(response.content)
        all_skills = (
            resume_data.get("technical_skills", []) +
            resume_data.get("soft_skills", []) +
            resume_data.get("tools", []) +
            resume_data.get("certifications", [])
        )
        state["resume_skills"] = all_skills
    except:
        state["resume_skills"] = []
    
    state["messages"] = [f"✅ Extracted {len(state['resume_skills'])} skills from resume"]
    return state

def match_skills(state: ApplicationState) -> ApplicationState:
    """Match resume skills against job requirements"""
    llm = get_llm()
    
    job_skills = (
        state["job_requirements"].get("required_skills", []) +
        state["job_requirements"].get("preferred_skills", [])
    )
    
    prompt = f"""Compare these job requirements against the candidate's skills.

Job Required/Preferred Skills:
{json.dumps(job_skills)}

Candidate's Skills:
{json.dumps(state['resume_skills'])}

Return a JSON object with:
{{
    "match_score": 75,
    "matched_skills": ["skills the candidate has that match"],
    "gap_skills": ["required skills the candidate is missing"],
    "partial_matches": ["skills that partially match"]
}}

Be thorough - consider synonyms and related skills. Return ONLY valid JSON."""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        match_data = json.loads(response.content)
        state["match_score"] = match_data.get("match_score", 0)
        state["matched_skills"] = match_data.get("matched_skills", [])
        state["gap_skills"] = match_data.get("gap_skills", [])
    except:
        state["match_score"] = 0
        state["matched_skills"] = []
        state["gap_skills"] = job_skills
    
    state["messages"] = [f"✅ Match score: {state['match_score']}%"]
    return state

def generate_cover_letter(state: ApplicationState) -> ApplicationState:
    """Generate tailored cover letter"""
    llm = get_llm()
    
    prompt = f"""Write a compelling cover letter for this job application.

Job Title: {state['job_requirements'].get('title', 'the position')}
Company: {state['job_requirements'].get('company', 'your company')}
Key Requirements: {json.dumps(state['job_requirements'].get('required_skills', [])[:5])}
Key Responsibilities: {json.dumps(state['job_requirements'].get('key_responsibilities', [])[:3])}

Candidate's Relevant Skills: {json.dumps(state['matched_skills'][:5])}

Resume Summary:
{state['resume'][:1500]}

Write a professional, engaging cover letter that:
1. Opens with enthusiasm for the specific role
2. Highlights 2-3 most relevant experiences/skills
3. Shows knowledge of the role requirements
4. Ends with a strong call to action

Keep it under 350 words. Do not use placeholder brackets like [Company] - use actual info or generic terms."""

    response = llm.invoke([HumanMessage(content=prompt)])
    state["cover_letter"] = response.content
    state["messages"] = ["✅ Generated cover letter"]
    return state

def generate_interview_prep(state: ApplicationState) -> ApplicationState:
    """Generate likely interview questions"""
    llm = get_llm()
    
    prompt = f"""Generate interview preparation materials for this job.

Job Title: {state['job_requirements'].get('title', 'the position')}
Required Skills: {json.dumps(state['job_requirements'].get('required_skills', []))}
Responsibilities: {json.dumps(state['job_requirements'].get('key_responsibilities', []))}
Candidate's Gap Skills: {json.dumps(state['gap_skills'][:5])}

Generate a JSON object with:
{{
    "technical_questions": ["5 technical questions they might ask"],
    "behavioral_questions": ["5 behavioral questions"],
    "questions_to_ask": ["3 good questions candidate should ask"],
    "gap_preparation": ["how to address skill gaps in interview"]
}}

Return ONLY valid JSON."""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        prep_data = json.loads(response.content)
        state["interview_questions"] = (
            prep_data.get("technical_questions", []) +
            prep_data.get("behavioral_questions", [])
        )
        state["tips"] = (
            prep_data.get("questions_to_ask", []) +
            prep_data.get("gap_preparation", [])
        )
    except:
        state["interview_questions"] = []
        state["tips"] = []
    
    state["messages"] = [f"✅ Generated {len(state['interview_questions'])} interview questions"]
    return state

# Build graph
def create_application_graph():
    workflow = StateGraph(ApplicationState)
    
    workflow.add_node("analyze_job", analyze_job)
    workflow.add_node("analyze_resume", analyze_resume)
    workflow.add_node("match_skills", match_skills)
    workflow.add_node("generate_cover_letter", generate_cover_letter)
    workflow.add_node("generate_interview_prep", generate_interview_prep)
    
    workflow.set_entry_point("analyze_job")
    workflow.add_edge("analyze_job", "analyze_resume")
    workflow.add_edge("analyze_resume", "match_skills")
    workflow.add_edge("match_skills", "generate_cover_letter")
    workflow.add_edge("generate_cover_letter", "generate_interview_prep")
    workflow.add_edge("generate_interview_prep", END)
    
    return workflow.compile()

# Streamlit UI
st.set_page_config(page_title="AI Job Application Agent", page_icon="🎯", layout="wide")
st.title("🎯 AI Job Application Agent")
st.markdown("Analyze jobs, match your skills, and generate application materials")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

# Main content
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Job Description")
    job_description = st.text_area(
        "Paste the job description",
        height=300,
        placeholder="Paste the full job description here..."
    )

with col2:
    st.subheader("📄 Your Resume")
    resume = st.text_area(
        "Paste your resume",
        height=300,
        placeholder="Paste your resume content here..."
    )

if st.button("🚀 Analyze & Generate", type="primary", use_container_width=True):
    if not job_description.strip() or not resume.strip():
        st.error("Please provide both job description and resume")
    elif not os.getenv("OPENAI_API_KEY"):
        st.error("Please provide your OpenAI API key in the sidebar")
    else:
        with st.spinner("Analyzing your application..."):
            graph = create_application_graph()
            
            initial_state = {
                "job_description": job_description,
                "resume": resume,
                "job_requirements": {},
                "resume_skills": [],
                "match_score": 0,
                "matched_skills": [],
                "gap_skills": [],
                "cover_letter": "",
                "interview_questions": [],
                "tips": [],
                "messages": []
            }
            
            result = graph.invoke(initial_state)
        
        # Display results
        st.markdown("---")
        
        # Match Score
        score = result["match_score"]
        score_color = "green" if score >= 70 else "orange" if score >= 50 else "red"
        st.markdown(f"## 📊 Match Score: :{score_color}[{score}%]")
        
        # Skills Analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ✅ Matched Skills")
            for skill in result["matched_skills"]:
                st.markdown(f"- {skill}")
        
        with col2:
            st.markdown("### ❌ Gap Skills")
            for skill in result["gap_skills"]:
                st.markdown(f"- {skill}")
        
        # Cover Letter
        st.markdown("---")
        st.markdown("### 📝 Generated Cover Letter")
        st.text_area("Cover Letter", result["cover_letter"], height=300)
        st.download_button(
            "📥 Download Cover Letter",
            result["cover_letter"],
            file_name="cover_letter.txt",
            mime="text/plain"
        )
        
        # Interview Prep
        st.markdown("---")
        st.markdown("### ❓ Interview Questions to Prepare")
        for i, q in enumerate(result["interview_questions"], 1):
            st.markdown(f"{i}. {q}")
        
        # Tips
        st.markdown("---")
        st.markdown("### 💡 Application Tips")
        for tip in result["tips"]:
            st.info(tip)
