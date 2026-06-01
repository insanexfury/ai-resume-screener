import streamlit as st
import requests
import pandas as pd
import os
st.set_page_config(page_title="AI Resume Screener", layout="wide")
st.title("AI Resume Screener")

#sidebar for uploading resumes and entering job description
st.sidebar.header("Upload and Filter")
jd_input = st.sidebar.text_area("Enter the job description here:", height=200)
uploaded_files = st.sidebar.file_uploader(
    "Upload candidate resumes:",
    type=["pdf","docx"],
    accept_multiple_files=True
)
min_score = st.sidebar.slider("Minimum Score Threshold", 0.0, 10.0, 0.0, 0.1)
skill_filter = st.sidebar.text_input("Filter by Skill (comma separated):")
candidate_name_filter = st.sidebar.text_input("Search by Candidate Name:")

unique_files = {}
for file in uploaded_files:
    unique_files[file.name] = file

uploaded_files = list(unique_files.values())
#Process button
if st.sidebar.button("Process Resumes"):
    if not jd_input:
        st.sidebar.error("Please enter a job description.")
    elif not uploaded_files:
        st.sidebar.error("Please upload at least one resume.")
    else:
        with st.spinner("Processing resumes..."):
            try:
                response = requests.post(
                    "http://localhost:8000/upload_resume",
                    data={"jd": jd_input},
                    files=[("files", (file.name, file, file.type)) for file in uploaded_files]
                )
                if response.status_code == 200:
                    st.session_state["results"] = response.json()
                    st.session_state["jd"] = jd_input 
                    st.success("Resumes processed successfully!")
                else:
                    st.error(f"Error processing resumes: {response.text}")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

#display candidate details when a row is clicked
if "results" in st.session_state:
    df = pd.DataFrame(
        st.session_state["results"]
    )
    if df.empty:

        st.warning("No results available.")

        st.stop()

    if "final_score" not in df.columns:

        st.error("final_score column missing.")

        st.write(df)

        st.stop()
    #filters
    df=df[df["final_score"] >= min_score]
    if skill_filter:

        skills = [
        skill.strip().lower()
        for skill in skill_filter.split(",")
        ]

        df = df[
        df["skills"].apply(
            lambda x: any(
                skill in str(x).lower()
                for skill in skills
            )
        )
        ]
    if candidate_name_filter:
        df=df[df["name"].astype(str).str.contains(candidate_name_filter, case=False)]
        
    #sorting
    df=df.sort_values(by="final_score", ascending=False)
    st.subheader(f"Showing {len(df)} candidates")   
     
    #compact view
    display_df=df[["name", "phone", "final_score","skill_match_percent"]]
    st.dataframe(display_df)
    st.divider()
    
    #Expandable details
    st.subheader("Candidate Details")
    if df.empty:
        st.info("No candidates match the current filters.")
    else:
        for i in range(len(df)):
            candidate = df.iloc[i]
            with st.expander(f"{candidate['name']} - Final Score: {round(candidate['final_score'], 2)}"):
                #metrics
                col1, col2, col3 ,col4, col5 = st.columns(5)
                with col1:
                    st.metric("Skill Match %", f"{round(candidate['skill_match_percent'], 3)}%")
                with col2:
                    st.metric("Embedding Score%", f"{round(candidate['embedding_score'], 3)}%")
                with col3:
                    st.metric("Final Score %", f"{round(candidate['final_score'], 2)}%")
                with col4:
                    st.metric("Soft Skill Score%",f"{round(candidate['soft_skill_score'], 3)}%")
                with col5:
                    st.metric("Experience Score",f"{round(candidate['experience_score'], 3)}%")
                st.divider()
                
                #contact info
                st.write(f"**Email:** {candidate['email']}")
                st.write(f"**Phone:** {candidate['phone']}")
                
                #skills
                st.write("**Matched Skills:**")
                if candidate["matched_skills"]:
                    st.success(", ".join(candidate["matched_skills"]))
                else:
                    st.warning("No skills matched with the job description.")
                st.write("**All Skills:**")
                st.info(candidate["skills"])
                
                #ai integration
                st.write("**AI Analysis:**")
                analysis_key = f"analysis_{candidate['candidate_id']}"
                if st.button(
                    "Generate AI Analysis",
                    key=f"ai_{candidate['candidate_id']}"
                ):

                    with st.spinner("Analyzing candidate..."):

                        response = requests.post(
                            f"http://localhost:8000/analyze_candidate/{candidate['candidate_id']}",
                            json={
                                "jd": st.session_state["jd"]
                            }
                        )
                        st.session_state[analysis_key] = response.json()
                if analysis_key in st.session_state:
                    analysis = st.session_state[analysis_key]
                    st.subheader("AI Candidate Summary")
                    st.write(
                        analysis.get(
                            "candidate_summary",
                            "No summary available"
                        )
                    )
                    st.subheader("Strengths")
                    for strength in analysis.get(
                        "strengths",
                        []
                    ):
                        st.success(strength)
                    st.subheader("Weaknesses")
                    for weakness in analysis.get(
                        "weaknesses",
                        []
                    ):
                        st.warning(weakness)
                    st.subheader("Match Explanation")
                    st.write(
                        analysis.get(
                            "match_explanation",
                            "No explanation available"
                        )
                    )
                    st.subheader("Recommendation")
                    recommendation = analysis.get(
                        "recommendation",
                        "No recommendation"
                    )
                    st.info(recommendation)
                st.divider()
                
                #Resume Path
                resume_path = candidate["resume_path"]
                if os.path.exists(resume_path):
                    with open(resume_path,"rb") as pdf_file:
                        st.download_button(
                            label="Download Resume",
                            data=pdf_file,
                            file_name=f"{candidate['name']}.pdf",
                            mime="application/pdf",
                        key=f"resume_{i}"
                        )
                else:
                    st.error("Resume file not found.")    
                   