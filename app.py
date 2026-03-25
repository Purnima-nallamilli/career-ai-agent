import streamlit as st
from agent import run_agent

st.set_page_config(page_title="Career AI Agent", layout="wide")

st.title("🚀 Career AI Agent")

resume = st.text_area("Paste your resume or profile")

if st.button("Analyze"):
    if resume:
        with st.spinner("Processing..."):
            result = run_agent(resume)

        st.subheader("📊 Extracted Profile")
        st.write(result["profile"])

        st.subheader("💼 Jobs")
        st.write(result["jobs"])

        st.subheader("🎯 Match Analysis")
        st.write(result["match"])

        st.subheader("✉️ Cover Letter")
        st.write(result["cover"])