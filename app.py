import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import zipfile
import json
from datetime import datetime

from resume_parser import ResumeParser
from ml_scorer import MLScorer
from utils import create_download_link, export_to_csv, format_score

# Initialize session state
if 'resumes_data' not in st.session_state:
    st.session_state.resumes_data = []
if 'job_requirements' not in st.session_state:
    st.session_state.job_requirements = ""
if 'scoring_results' not in st.session_state:
    st.session_state.scoring_results = None

st.set_page_config(
    page_title="Resume Shortlisting Tool",
    page_icon="📄",
    layout="wide"
)

st.title("🎯 ML-Powered Resume Shortlisting Tool")
st.markdown("Upload resumes and define job requirements to automatically score and rank candidates using machine learning.")

# Sidebar for job requirements
with st.sidebar:
    st.header("📋 Job Requirements")
    
    job_title = st.text_input("Job Title", placeholder="e.g., Senior Software Engineer")
    
    job_requirements = st.text_area(
        "Job Description & Requirements",
        height=200,
        placeholder="Enter detailed job requirements, skills needed, experience level, etc.\n\nExample:\n- 5+ years Python development\n- Experience with machine learning\n- Strong communication skills\n- Bachelor's degree in Computer Science"
    )
    
    st.subheader("Scoring Weights")
    skills_weight = st.slider("Skills Match Weight", 0.0, 1.0, 0.4, 0.1)
    experience_weight = st.slider("Experience Weight", 0.0, 1.0, 0.3, 0.1)
    education_weight = st.slider("Education Weight", 0.0, 1.0, 0.2, 0.1)
    keywords_weight = st.slider("Keywords Weight", 0.0, 1.0, 0.1, 0.1)
    
    # Normalize weights
    total_weight = skills_weight + experience_weight + education_weight + keywords_weight
    if total_weight > 0:
        skills_weight /= total_weight
        experience_weight /= total_weight
        education_weight /= total_weight
        keywords_weight /= total_weight
    
    st.session_state.job_requirements = job_requirements

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📁 Upload Resumes")
    
    uploaded_files = st.file_uploader(
        "Choose resume files",
        type=['pdf', 'docx'],
        accept_multiple_files=True,
        help="Upload PDF or DOCX files containing candidate resumes"
    )
    
    if uploaded_files:
        st.info(f"📄 {len(uploaded_files)} file(s) uploaded")
        
        if st.button("🔍 Parse Resumes", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            parser = ResumeParser()
            parsed_resumes = []
            
            for i, file in enumerate(uploaded_files):
                status_text.text(f"Parsing {file.name}...")
                progress_bar.progress((i + 1) / len(uploaded_files))
                
                try:
                    resume_data = parser.parse_resume(file)
                    if resume_data:
                        parsed_resumes.append(resume_data)
                except Exception as e:
                    st.error(f"Error parsing {file.name}: {str(e)}")
            
            st.session_state.resumes_data = parsed_resumes
            status_text.text("✅ Parsing complete!")
            st.success(f"Successfully parsed {len(parsed_resumes)} resumes")

with col2:
    st.header("🎯 Score & Rank")
    
    if st.session_state.resumes_data and job_requirements:
        if st.button("📊 Calculate Scores", type="primary"):
            with st.spinner("Calculating ML scores..."):
                scorer = MLScorer(
                    skills_weight=skills_weight,
                    experience_weight=experience_weight,
                    education_weight=education_weight,
                    keywords_weight=keywords_weight
                )
                
                results = scorer.score_resumes(
                    st.session_state.resumes_data,
                    job_requirements,
                    job_title
                )
                
                st.session_state.scoring_results = results
                st.success("✅ Scoring complete!")
    
    elif not st.session_state.resumes_data:
        st.info("Please upload and parse resumes first")
    elif not job_requirements:
        st.info("Please enter job requirements in the sidebar")

# Display results
if st.session_state.scoring_results:
    st.header("📈 Results")
    
    results_df = pd.DataFrame(st.session_state.scoring_results)
    results_df = results_df.sort_values('overall_score', ascending=False).reset_index(drop=True)
    results_df['rank'] = results_df.index + 1
    
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        min_score = st.slider("Minimum Score", 0.0, 1.0, 0.0, 0.01)
    with col2:
        max_candidates = st.selectbox("Show Top N Candidates", [10, 20, 50, 100, "All"], index=0)
    with col3:
        sort_by = st.selectbox("Sort By", ["Overall Score", "Skills Score", "Experience Score", "Education Score"])
    
    # Apply filters
    filtered_df = results_df[results_df['overall_score'] >= min_score]
    
    if max_candidates != "All":
        filtered_df = filtered_df.head(max_candidates)
    
    # Sort results
    sort_column_map = {
        "Overall Score": "overall_score",
        "Skills Score": "skills_score", 
        "Experience Score": "experience_score",
        "Education Score": "education_score"
    }
    if sort_by != "Overall Score":
        filtered_df = filtered_df.sort_values(sort_column_map[sort_by], ascending=False)
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Candidates", len(results_df))
    with col2:
        st.metric("Average Score", f"{results_df['overall_score'].mean():.2f}")
    with col3:
        st.metric("Top Score", f"{results_df['overall_score'].max():.2f}")
    with col4:
        st.metric("Qualified (>60%)", len(results_df[results_df['overall_score'] > 0.6]))
    
    # Score distribution chart
    fig = px.histogram(
        results_df, 
        x='overall_score', 
        nbins=20,
        title="Score Distribution",
        labels={'overall_score': 'Overall Score', 'count': 'Number of Candidates'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results table
    st.subheader("📋 Candidate Rankings")
    
    # Format the dataframe for display
    display_df = filtered_df.copy()
    display_df['Overall Score'] = display_df['overall_score'].apply(lambda x: f"{x:.1%}")
    display_df['Skills Score'] = display_df['skills_score'].apply(lambda x: f"{x:.1%}")
    display_df['Experience Score'] = display_df['experience_score'].apply(lambda x: f"{x:.1%}")
    display_df['Education Score'] = display_df['education_score'].apply(lambda x: f"{x:.1%}")
    
    columns_to_show = ['rank', 'filename', 'Overall Score', 'Skills Score', 'Experience Score', 'Education Score']
    st.dataframe(
        display_df[columns_to_show],
        use_container_width=True,
        hide_index=True
    )
    
    # Detailed candidate view
    st.subheader("🔍 Candidate Details")
    
    selected_candidate = st.selectbox(
        "Select a candidate to view details:",
        options=filtered_df['filename'].tolist(),
        format_func=lambda x: f"{filtered_df[filtered_df['filename']==x]['rank'].iloc[0]}. {x}"
    )
    
    if selected_candidate:
        candidate_data = filtered_df[filtered_df['filename'] == selected_candidate].iloc[0]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**📊 Scores:**")
            st.write(f"Overall Score: {candidate_data['overall_score']:.1%}")
            st.write(f"Skills Score: {candidate_data['skills_score']:.1%}")
            st.write(f"Experience Score: {candidate_data['experience_score']:.1%}")
            st.write(f"Education Score: {candidate_data['education_score']:.1%}")
            
        with col2:
            st.write("**📝 Extracted Information:**")
            if 'skills' in candidate_data and candidate_data['skills']:
                st.write(f"**Skills:** {', '.join(candidate_data['skills'][:10])}")
            if 'experience_years' in candidate_data:
                st.write(f"**Experience:** {candidate_data['experience_years']} years")
            if 'education' in candidate_data and candidate_data['education']:
                st.write(f"**Education:** {candidate_data['education']}")
        
        # Show resume text preview
        if 'text' in candidate_data:
            with st.expander("📄 Resume Text Preview"):
                st.text_area("Resume Content", candidate_data['text'][:1000] + "...", height=200, disabled=True)
    
    # Export functionality
    st.subheader("📤 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        csv_data = export_to_csv(filtered_df)
        st.download_button(
            label="📊 Download CSV",
            data=csv_data,
            file_name=f"resume_rankings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with col2:
        json_data = filtered_df.to_json(orient='records', indent=2)
        st.download_button(
            label="📋 Download JSON",
            data=json_data,
            file_name=f"resume_rankings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

# Help section
with st.expander("❓ How it works"):
    st.markdown("""
    ### ML-Powered Resume Scoring
    
    This tool uses machine learning to automatically score and rank resumes based on job requirements:
    
    1. **Text Extraction**: Parses PDF and DOCX files to extract text content
    2. **Feature Extraction**: Uses TF-IDF vectorization to convert text to numerical features
    3. **Similarity Scoring**: Calculates cosine similarity between resume content and job requirements
    4. **Multi-factor Scoring**: Combines multiple factors with configurable weights:
       - Skills matching
       - Experience level
       - Education background
       - Keyword relevance
    5. **Ranking**: Sorts candidates by overall score for easy shortlisting
    
    ### Tips for Better Results:
    - Provide detailed job requirements with specific skills and qualifications
    - Adjust scoring weights based on role importance
    - Review top candidates manually for final selection
    - Use consistent resume formats for better parsing
    """)
