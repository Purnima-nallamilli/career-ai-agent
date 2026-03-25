from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import MessageGraph, END
from tavily import TavilyClient

# -------- LOAD KEYS --------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# -------- MODEL --------
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_API_KEY
)

tavily = TavilyClient(api_key=TAVILY_API_KEY)

# -------- FUNCTIONS --------

def parse_resume(text):
    prompt = f"""
    Extract:
    - Role
    - Skills
    - Years of experience

    From:
    {text}
    """
    return model.invoke([HumanMessage(content=prompt)]).content


def search_jobs_tavily(query):
    results = tavily.search(query=query, max_results=5)

    jobs = []

    for r in results.get("results", []):
        jobs.append({
            "title": r.get("title"),
            "url": r.get("url"),
            "content": r.get("content")
        })

    if not jobs:
        jobs = [{"title": "No jobs found", "url": "-", "content": "-"}]

    return jobs


# -------- NODES --------

def profile_node(state):
    resume = state[-1].content
    profile = parse_resume(resume)
    return state + [AIMessage(content=profile)]


def job_node(state):
    profile = state[-1].content

    query = model.invoke([
        HumanMessage(content=f"""
        From this profile, generate a job search query.
        Example: "Frontend Developer jobs in India"

        Profile:
        {profile}
        """)
    ])

    jobs = search_jobs_tavily(query.content)

    return state + [AIMessage(content=str(jobs))]


def matcher_node(state):
    profile = state[-2].content
    jobs = state[-1].content

    prompt = f"""
    Profile:
    {profile}

    Jobs:
    {jobs}

    Select top 3 relevant jobs.

    Give:
    - Job title
    - Match score (out of 100)
    - Reason
    """

    result = model.invoke([HumanMessage(content=prompt)])
    return state + [result]


def cover_node(state):
    profile = state[-3].content
    best_job = state[-1].content

    prompt = f"""
    Profile:
    {profile}

    Job:
    {best_job}

    Write a professional cover letter.
    """

    result = model.invoke([HumanMessage(content=prompt)])
    return state + [result]


# -------- GRAPH --------

graph = MessageGraph()

graph.add_node("profile", profile_node)
graph.add_node("job", job_node)
graph.add_node("matcher", matcher_node)
graph.add_node("cover", cover_node)

graph.set_entry_point("profile")

graph.add_edge("profile", "job")
graph.add_edge("job", "matcher")
graph.add_edge("matcher", "cover")
graph.add_edge("cover", END)

app = graph.compile()


# -------- RUN FUNCTION --------

def run_agent(user_input):
    input_msg = HumanMessage(content=user_input)
    result = app.invoke([input_msg])

    return {
        "profile": result[1].content,
        "jobs": result[2].content,
        "match": result[3].content,
        "cover": result[4].content
    }