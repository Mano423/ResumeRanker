import os
import io
import re
import csv
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_file, flash, jsonify
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from pdfminer.high_level import extract_text
from docx import Document
import json
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("spaCy English model not found. Please install it using: python -m spacy download en_core_web_sm")

# Initialize NLTK components
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Company specific rules
COMPANY_RULES = {
    'TCS': {
        'requires_10th_12th': True,
        'min_similarity': 0.6,
        'description': 'Requires 10th & 12th marks'
    },
    'Zoho': {
        'requires_projects': True,
        'min_similarity': 0.65,
        'description': 'Requires project details'
    },
    'Infosys': {
        'min_similarity': 0.7,
        'description': 'Minimum similarity threshold of 0.7'
    },
    'Accenture': {
        'min_similarity': 0.7,
        'description': 'Minimum similarity threshold of 0.7'
    },
    'Wipro': {
        'min_similarity': 0.6,
        'description': 'Standard evaluation criteria'
    },
    'Cognizant': {
        'min_similarity': 0.65,
        'description': 'Standard evaluation with moderate threshold'
    }
}

def extract_text_from_pdf(file_path):
    """Extract text from PDF file"""
    try:
        text = extract_text(file_path)
        return text
    except Exception as e:
        print(f"Error extracting PDF text: {e}")
        return ""

def extract_text_from_docx(file_path):
    """Extract text from Word document"""
    try:
        doc = Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        print(f"Error extracting DOCX text: {e}")
        return ""

def preprocess_text(text):
    """Preprocess text: tokenization, lemmatization, stopword removal"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Remove stopwords and lemmatize
    processed_tokens = [
        lemmatizer.lemmatize(token) 
        for token in tokens 
        if token not in stop_words and len(token) > 2
    ]
    
    return ' '.join(processed_tokens)

def extract_candidate_info(text):
    """Extract candidate information using NER and regex patterns"""
    doc = nlp(text)
    
    # Extract name (first PERSON entity found)
    name = "Unknown"
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            name = ent.text
            break
    
    # Extract email
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    email_match = re.search(email_pattern, text)
    email = email_match.group() if email_match else "Not found"
    
    # Extract skills (common tech skills)
    skills_patterns = [
        'python', 'java', 'javascript', 'html', 'css', 'sql', 'mysql', 'postgresql',
        'react', 'angular', 'vue', 'node', 'express', 'django', 'flask', 'spring',
        'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'git', 'linux', 'windows',
        'machine learning', 'data science', 'artificial intelligence', 'deep learning',
        'tensorflow', 'pytorch', 'scikit-learn', 'pandas', 'numpy', 'matplotlib'
    ]
    
    found_skills = []
    text_lower = text.lower()
    for skill in skills_patterns:
        if skill in text_lower:
            found_skills.append(skill.title())
    
    skills = ", ".join(found_skills) if found_skills else "Not specified"
    
    # Extract education
    education_patterns = [
        r'(?i)(?:bachelor|master|phd|doctorate|diploma|degree).*?(?:engineering|science|arts|commerce|technology|computer|information)',
        r'(?i)(?:b\.?tech|m\.?tech|b\.?sc|m\.?sc|b\.?com|m\.?com|b\.?ca|m\.?ca|mba)',
        r'(?i)(?:engineering|computer science|information technology|electronics|mechanical|civil)'
    ]
    
    education = "Not specified"
    for pattern in education_patterns:
        match = re.search(pattern, text)
        if match:
            education = match.group()
            break
    
    # Extract experience (look for years of experience)
    exp_patterns = [
        r'(?i)(\d+)[\s-]*(?:years?|yrs?)[\s-]*(?:of[\s-]*)?experience',
        r'(?i)experience[\s:]*(\d+)[\s-]*(?:years?|yrs?)',
        r'(?i)(\d+)\+?[\s-]*(?:years?|yrs?)[\s-]*(?:exp|experience)'
    ]
    
    experience_years = 0
    for pattern in exp_patterns:
        match = re.search(pattern, text)
        if match:
            experience_years = int(match.group(1))
            break
    
    experience = f"{experience_years} years" if experience_years > 0 else "Not specified"
    
    # Check for 10th/12th marks (for TCS)
    marks_pattern = r'(?i)(?:10th|12th|ssc|hsc).*?(\d{1,3}(?:\.\d{1,2})?)\s*(?:%|percent|marks?)'
    has_marks = bool(re.search(marks_pattern, text))
    
    # Check for projects (for Zoho)
    project_keywords = ['project', 'developed', 'built', 'created', 'implemented', 'designed']
    has_projects = any(keyword in text.lower() for keyword in project_keywords)
    
    return {
        'name': name,
        'email': email,
        'skills': skills,
        'education': education,
        'experience': experience,
        'experience_years': experience_years,
        'has_marks': has_marks,
        'has_projects': has_projects
    }

def calculate_similarity_score(resume_text, job_description):
    """Calculate similarity score using TF-IDF and cosine similarity"""
    # Preprocess texts
    processed_resume = preprocess_text(resume_text)
    processed_job = preprocess_text(job_description)
    
    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    
    try:
        tfidf_matrix = vectorizer.fit_transform([processed_resume, processed_job])
        
        # Calculate cosine similarity
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return similarity
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0.0

def apply_company_rules(candidate_info, company, similarity_score):
    """Apply company-specific rules"""
    rules = COMPANY_RULES.get(company, {})
    
    # Check company-specific requirements
    if company == 'TCS' and rules.get('requires_10th_12th'):
        if not candidate_info['has_marks']:
            return False, "Missing 10th/12th marks requirement"
    
    if company == 'Zoho' and rules.get('requires_projects'):
        if not candidate_info['has_projects']:
            return False, "Missing project details requirement"
    
    # Check minimum similarity threshold
    min_similarity = rules.get('min_similarity', 0.5)
    if similarity_score < min_similarity:
        return False, f"Similarity score ({similarity_score:.2f}) below threshold ({min_similarity})"
    
    return True, "Meets all requirements"

def classify_resume(features):
    """Classify resume using Logistic Regression"""
    # Create a simple model based on similarity score and experience
    # In a real application, this would be trained on historical data
    
    # For demo purposes, create rules-based classification
    similarity_score = features.get('similarity_score', 0)
    experience_years = features.get('experience_years', 0)
    
    # Simple scoring logic
    score = similarity_score * 0.7 + min(experience_years / 10, 1) * 0.3
    
    return "Selected" if score > 0.6 else "Rejected"

@app.route('/')
def index():
    """Main page with upload form"""
    companies = list(COMPANY_RULES.keys())
    return render_template('index.html', companies=companies)

@app.route('/process', methods=['POST'])
def process_resumes():
    """Process uploaded resumes and job description"""
    if 'resumes' not in request.files or 'job_description' not in request.files:
        flash('Please upload both resumes and job description')
        return redirect(url_for('index'))
    
    resume_files = request.files.getlist('resumes')
    job_file = request.files['job_description']
    company = request.form.get('company')
    
    if not resume_files or not job_file or not company:
        flash('Please fill all required fields')
        return redirect(url_for('index'))
    
    # Extract job description text
    job_filename = secure_filename(job_file.filename)
    job_path = os.path.join(app.config['UPLOAD_FOLDER'], job_filename)
    job_file.save(job_path)
    
    if job_filename.lower().endswith('.pdf'):
        job_text = extract_text_from_pdf(job_path)
    elif job_filename.lower().endswith(('.doc', '.docx')):
        job_text = extract_text_from_docx(job_path)
    else:
        flash('Job description must be PDF or Word document')
        return redirect(url_for('index'))
    
    results = []
    
    # Process each resume
    for i, resume_file in enumerate(resume_files):
        if resume_file.filename == '':
            continue
            
        filename = secure_filename(resume_file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        resume_file.save(file_path)
        
        # Extract text from resume
        if filename.lower().endswith('.pdf'):
            resume_text = extract_text_from_pdf(file_path)
        elif filename.lower().endswith(('.doc', '.docx')):
            resume_text = extract_text_from_docx(file_path)
        else:
            continue
        
        # Extract candidate information
        candidate_info = extract_candidate_info(resume_text)
        
        # Calculate similarity score
        similarity_score = calculate_similarity_score(resume_text, job_text)
        
        # Apply company-specific rules
        meets_rules, rule_message = apply_company_rules(candidate_info, company, similarity_score)
        
        # Classify resume
        features = {
            'similarity_score': similarity_score,
            'experience_years': candidate_info['experience_years']
        }
        classification = classify_resume(features) if meets_rules else "Rejected"
        
        result = {
            'candidate_name': candidate_info['name'],
            'skills': candidate_info['skills'],
            'education': candidate_info['education'],
            'experience': candidate_info['experience'],
            'match_score': round(similarity_score * 100, 2),  # Convert to percentage
            'selection_status': classification,
            'rule_message': rule_message,
            'rank': 0  # Will be assigned after sorting
        }
        
        results.append(result)
        
        # Clean up uploaded file
        os.remove(file_path)
    
    # Clean up job description file
    os.remove(job_path)
    
    # Sort results by match score (descending) and assign ranks
    results.sort(key=lambda x: x['match_score'], reverse=True)
    for i, result in enumerate(results):
        result['rank'] = i + 1
    
    # Store results in session for CSV download
    session_results = {
        'results': results,
        'company': company,
        'timestamp': datetime.now().isoformat()
    }
    
    # Save to temporary file for download
    with open('temp_results.json', 'w') as f:
        json.dump(session_results, f)
    
    return render_template('results.html', results=results, company=company)

@app.route('/download_csv')
def download_csv():
    """Download results as CSV file"""
    try:
        with open('temp_results.json', 'r') as f:
            data = json.load(f)
        
        results = data['results']
        company = data['company']
        
        # Create CSV in memory
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=[
            'Rank', 'Candidate Name', 'Skills', 'Education', 
            'Experience', 'Match Score (%)', 'Selection Status'
        ])
        
        writer.writeheader()
        for result in results:
            writer.writerow({
                'Rank': result['rank'],
                'Candidate Name': result['candidate_name'],
                'Skills': result['skills'],
                'Education': result['education'],
                'Experience': result['experience'],
                'Match Score (%)': result['match_score'],
                'Selection Status': result['selection_status']
            })
        
        # Create file-like object for download
        mem = io.BytesIO()
        mem.write(output.getvalue().encode('utf-8'))
        mem.seek(0)
        
        filename = f"resume_results_{company}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        return send_file(
            mem,
            mimetype='text/csv',
            as_attachment=True,
            download_name=filename
        )
        
    except Exception as e:
        flash(f'Error generating CSV: {e}')
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)