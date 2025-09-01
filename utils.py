import pandas as pd
import streamlit as st
from io import StringIO
import base64
import json
from datetime import datetime

def format_score(score):
    """Format score as percentage"""
    return f"{score:.1%}"

def create_download_link(data, filename, mime_type="text/plain"):
    """Create a download link for data"""
    b64 = base64.b64encode(data.encode()).decode()
    href = f'<a href="data:{mime_type};base64,{b64}" download="{filename}">Download {filename}</a>'
    return href

def export_to_csv(results_df):
    """Export results to CSV format"""
    # Create a copy for export
    export_df = results_df.copy()
    
    # Format scores as percentages
    score_columns = ['overall_score', 'skills_score', 'experience_score', 'education_score']
    for col in score_columns:
        if col in export_df.columns:
            export_df[col] = export_df[col].apply(lambda x: f"{x:.1%}")
    
    # Convert lists to strings for CSV
    if 'skills' in export_df.columns:
        export_df['skills'] = export_df['skills'].apply(lambda x: ', '.join(x) if isinstance(x, list) else str(x))
    
    if 'education' in export_df.columns:
        export_df['education'] = export_df['education'].apply(lambda x: ', '.join(x) if isinstance(x, list) else str(x))
    
    # Convert contact info dict to string
    if 'contact_info' in export_df.columns:
        export_df['contact_info'] = export_df['contact_info'].apply(
            lambda x: json.dumps(x) if isinstance(x, dict) else str(x)
        )
    
    # Remove text column for cleaner export
    columns_to_exclude = ['text', 'cleaned_text']
    export_columns = [col for col in export_df.columns if col not in columns_to_exclude]
    
    return export_df[export_columns].to_csv(index=False)

def export_to_json(results_df):
    """Export results to JSON format"""
    # Convert DataFrame to JSON
    return results_df.to_json(orient='records', indent=2)

def calculate_statistics(results_df):
    """Calculate summary statistics for the results"""
    if results_df.empty:
        return {}
    
    stats = {
        'total_candidates': len(results_df),
        'average_score': results_df['overall_score'].mean(),
        'median_score': results_df['overall_score'].median(),
        'max_score': results_df['overall_score'].max(),
        'min_score': results_df['overall_score'].min(),
        'std_score': results_df['overall_score'].std(),
        'qualified_candidates': len(results_df[results_df['overall_score'] > 0.6]),
        'highly_qualified': len(results_df[results_df['overall_score'] > 0.8])
    }
    
    return stats

def validate_resume_data(resume_data):
    """Validate resume data structure"""
    required_fields = ['filename', 'text']
    
    for field in required_fields:
        if field not in resume_data:
            return False, f"Missing required field: {field}"
    
    if not resume_data['text'].strip():
        return False, "Resume text is empty"
    
    return True, "Valid"

def clean_filename(filename):
    """Clean filename for safe file operations"""
    import re
    # Remove or replace unsafe characters
    safe_filename = re.sub(r'[^\w\s\-_\.]', '', filename)
    return safe_filename.strip()

def get_file_extension(filename):
    """Get file extension from filename"""
    return filename.lower().split('.')[-1] if '.' in filename else ''

def format_contact_info(contact_info):
    """Format contact information for display"""
    if not contact_info:
        return "Not available"
    
    formatted = []
    if 'email' in contact_info:
        formatted.append(f"Email: {contact_info['email']}")
    if 'phone' in contact_info:
        formatted.append(f"Phone: {contact_info['phone']}")
    
    return ' | '.join(formatted) if formatted else "Not available"

def truncate_text(text, max_length=100):
    """Truncate text to specified length"""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."

def highlight_keywords(text, keywords):
    """Highlight keywords in text (basic implementation)"""
    if not keywords:
        return text
    
    highlighted_text = text
    for keyword in keywords:
        highlighted_text = highlighted_text.replace(
            keyword, 
            f"**{keyword}**"
        )
    
    return highlighted_text

def validate_job_requirements(job_description):
    """Validate job requirements input"""
    if not job_description or not job_description.strip():
        return False, "Job description cannot be empty"
    
    if len(job_description.strip()) < 10:
        return False, "Job description is too short. Please provide more details."
    
    return True, "Valid"

def generate_summary_report(results_df, job_title=""):
    """Generate a summary report of the screening results"""
    if results_df.empty:
        return "No candidates to analyze."
    
    stats = calculate_statistics(results_df)
    
    report = f"""
    # Resume Screening Summary Report
    
    **Job Title:** {job_title or 'Not specified'}
    **Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    
    ## Overview
    - **Total Candidates:** {stats['total_candidates']}
    - **Average Score:** {stats['average_score']:.1%}
    - **Top Score:** {stats['max_score']:.1%}
    - **Qualified Candidates (>60%):** {stats['qualified_candidates']}
    - **Highly Qualified (>80%):** {stats['highly_qualified']}
    
    ## Top 5 Candidates
    """
    
    top_candidates = results_df.head(5)
    for idx, row in top_candidates.iterrows():
        report += f"\n{idx + 1}. **{row['filename']}** - {row['overall_score']:.1%}"
    
    return report

def create_scoring_explanation():
    """Create explanation of the scoring methodology"""
    return """
    ## Scoring Methodology
    
    Each resume is scored on a scale of 0-100% based on four key factors:
    
    ### 1. Skills Match (Default: 40% weight)
    - Matches candidate skills against required job skills
    - Uses pattern matching and keyword extraction
    - Bonus points for additional relevant skills
    
    ### 2. Experience Level (Default: 30% weight)
    - Compares candidate experience years to job requirements
    - Higher scores for meeting or exceeding requirements
    - Partial credit for relevant but insufficient experience
    
    ### 3. Education Background (Default: 20% weight)
    - Matches educational qualifications to job requirements
    - Considers degree levels and relevant fields of study
    - Flexible matching for related disciplines
    
    ### 4. Keyword Relevance (Default: 10% weight)
    - Uses TF-IDF vectorization and cosine similarity
    - Measures overall text similarity between resume and job description
    - Captures contextual relevance beyond specific keywords
    
    The weights can be adjusted based on the importance of each factor for your specific role.
    """
