import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import re
from collections import Counter

class MLScorer:
    def __init__(self, skills_weight=0.4, experience_weight=0.3, education_weight=0.2, keywords_weight=0.1):
        self.skills_weight = skills_weight
        self.experience_weight = experience_weight
        self.education_weight = education_weight
        self.keywords_weight = keywords_weight
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9
        )
        
        self.scaler = MinMaxScaler()

    def extract_job_requirements_features(self, job_description, job_title=""):
        """Extract key features from job description"""
        text = (job_title + " " + job_description).lower()
        
        # Extract required skills
        skills_patterns = [
            r'\b(?:python|java|javascript|c\+\+|c#|php|ruby|swift|kotlin|scala|go|rust)\b',
            r'\b(?:html|css|react|angular|vue|node\.js|django|flask|spring|laravel)\b',
            r'\b(?:sql|mysql|postgresql|mongodb|redis|elasticsearch|sqlite)\b',
            r'\b(?:aws|azure|gcp|docker|kubernetes|jenkins|git|linux|windows)\b',
            r'\b(?:machine learning|deep learning|ai|nlp|computer vision|data science)\b',
            r'\b(?:agile|scrum|devops|ci/cd|microservices|api|rest|graphql)\b'
        ]
        
        required_skills = set()
        for pattern in skills_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            required_skills.update(matches)
        
        # Extract experience requirements
        experience_pattern = r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)'
        experience_matches = re.findall(experience_pattern, text)
        required_experience = max([int(match) for match in experience_matches]) if experience_matches else 0
        
        # Extract education requirements
        education_patterns = [
            r'\b(?:bachelor|master|phd|doctorate|degree)\b',
            r'\b(?:computer science|software engineering|information technology|engineering)\b'
        ]
        
        required_education = []
        for pattern in education_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            required_education.extend(matches)
        
        return {
            'required_skills': list(required_skills),
            'required_experience': required_experience,
            'required_education': required_education,
            'text': text
        }

    def calculate_skills_score(self, resume_skills, required_skills):
        """Calculate skills matching score"""
        if not required_skills:
            return 0.5  # Neutral score if no specific skills required
        
        if not resume_skills:
            return 0.0
        
        # Convert to lowercase for comparison
        resume_skills_lower = [skill.lower() for skill in resume_skills]
        required_skills_lower = [skill.lower() for skill in required_skills]
        
        # Calculate intersection
        matched_skills = set(resume_skills_lower) & set(required_skills_lower)
        
        # Calculate score based on percentage of required skills matched
        if required_skills_lower:
            exact_match_score = len(matched_skills) / len(required_skills_lower)
        else:
            exact_match_score = 0
        
        # Bonus for having additional relevant skills
        additional_skills_bonus = min(0.2, len(resume_skills) * 0.01)
        
        return min(1.0, exact_match_score + additional_skills_bonus)

    def calculate_experience_score(self, resume_experience, required_experience):
        """Calculate experience matching score"""
        if required_experience == 0:
            return 0.5  # Neutral score if no specific experience required
        
        if resume_experience == 0:
            return 0.1  # Low but not zero score for no experience
        
        # Score based on how close the experience is to requirements
        if resume_experience >= required_experience:
            # Meet or exceed requirements
            excess_years = resume_experience - required_experience
            return min(1.0, 0.8 + (excess_years * 0.05))  # Cap at 1.0
        else:
            # Below requirements
            ratio = resume_experience / required_experience
            return max(0.1, ratio * 0.7)  # Scale down but give some credit

    def calculate_education_score(self, resume_education, required_education):
        """Calculate education matching score"""
        if not required_education:
            return 0.5  # Neutral score if no specific education required
        
        if not resume_education:
            return 0.2  # Low score for no education info
        
        # Convert to lowercase for comparison
        resume_edu_lower = [edu.lower() for edu in resume_education]
        required_edu_lower = [edu.lower() for edu in required_education]
        
        # Check for matches
        matches = 0
        for req_edu in required_edu_lower:
            for res_edu in resume_edu_lower:
                if req_edu in res_edu or res_edu in req_edu:
                    matches += 1
                    break
        
        if required_edu_lower:
            return min(1.0, matches / len(required_edu_lower))
        return 0.5

    def calculate_text_similarity_score(self, resume_text, job_text):
        """Calculate text similarity using TF-IDF and cosine similarity"""
        try:
            # Combine texts for vectorization
            texts = [resume_text, job_text]
            
            # Fit and transform texts
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            
            # Calculate cosine similarity
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # Return similarity between resume and job description
            return similarity_matrix[0][1]
        except:
            return 0.0

    def score_single_resume(self, resume_data, job_requirements):
        """Score a single resume against job requirements"""
        # Extract job requirements features
        job_features = self.extract_job_requirements_features(
            job_requirements['text'], 
            job_requirements.get('job_title', '')
        )
        
        # Calculate individual scores
        skills_score = self.calculate_skills_score(
            resume_data.get('skills', []),
            job_features['required_skills']
        )
        
        experience_score = self.calculate_experience_score(
            resume_data.get('experience_years', 0),
            job_features['required_experience']
        )
        
        education_score = self.calculate_education_score(
            resume_data.get('education', []),
            job_features['required_education']
        )
        
        # Text similarity score (keywords)
        keywords_score = self.calculate_text_similarity_score(
            resume_data.get('cleaned_text', ''),
            job_features['text']
        )
        
        # Calculate weighted overall score
        overall_score = (
            self.skills_weight * skills_score +
            self.experience_weight * experience_score +
            self.education_weight * education_score +
            self.keywords_weight * keywords_score
        )
        
        return {
            'filename': resume_data['filename'],
            'overall_score': overall_score,
            'skills_score': skills_score,
            'experience_score': experience_score,
            'education_score': education_score,
            'keywords_score': keywords_score,
            'skills': resume_data.get('skills', []),
            'experience_years': resume_data.get('experience_years', 0),
            'education': resume_data.get('education', []),
            'contact_info': resume_data.get('contact_info', {}),
            'text': resume_data.get('text', '')
        }

    def score_resumes(self, resumes_data, job_description, job_title=""):
        """Score multiple resumes against job requirements"""
        if not resumes_data:
            return []
        
        job_requirements = {
            'text': job_description,
            'job_title': job_title
        }
        
        scored_resumes = []
        for resume_data in resumes_data:
            try:
                score_result = self.score_single_resume(resume_data, job_requirements)
                scored_resumes.append(score_result)
            except Exception as e:
                # Handle individual resume scoring errors
                error_result = {
                    'filename': resume_data.get('filename', 'Unknown'),
                    'overall_score': 0.0,
                    'skills_score': 0.0,
                    'experience_score': 0.0,
                    'education_score': 0.0,
                    'keywords_score': 0.0,
                    'skills': [],
                    'experience_years': 0,
                    'education': [],
                    'contact_info': {},
                    'text': '',
                    'error': str(e)
                }
                scored_resumes.append(error_result)
        
        return scored_resumes

    def get_feature_importance(self):
        """Return the current feature weights"""
        return {
            'skills_weight': self.skills_weight,
            'experience_weight': self.experience_weight,
            'education_weight': self.education_weight,
            'keywords_weight': self.keywords_weight
        }

    def update_weights(self, skills_weight=None, experience_weight=None, 
                      education_weight=None, keywords_weight=None):
        """Update scoring weights"""
        if skills_weight is not None:
            self.skills_weight = skills_weight
        if experience_weight is not None:
            self.experience_weight = experience_weight
        if education_weight is not None:
            self.education_weight = education_weight
        if keywords_weight is not None:
            self.keywords_weight = keywords_weight
        
        # Normalize weights
        total = self.skills_weight + self.experience_weight + self.education_weight + self.keywords_weight
        if total > 0:
            self.skills_weight /= total
            self.experience_weight /= total
            self.education_weight /= total
            self.keywords_weight /= total
