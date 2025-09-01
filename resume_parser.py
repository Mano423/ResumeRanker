import streamlit as st
import PyPDF2
import docx
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import spacy
from io import BytesIO

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

# Load spaCy model
@st.cache_resource
def load_spacy_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        st.warning("spaCy model 'en_core_web_sm' not found. Installing...")
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        return spacy.load("en_core_web_sm")

class ResumeParser:
    def __init__(self):
        self.nlp = None
        try:
            self.nlp = load_spacy_model()
        except:
            st.warning("Could not load spaCy model. Some features may be limited.")
        
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Common skills patterns
        self.skills_patterns = [
            r'\b(?:python|java|javascript|c\+\+|c#|php|ruby|swift|kotlin|scala|go|rust)\b',
            r'\b(?:html|css|react|angular|vue|node\.js|django|flask|spring|laravel)\b',
            r'\b(?:sql|mysql|postgresql|mongodb|redis|elasticsearch|sqlite)\b',
            r'\b(?:aws|azure|gcp|docker|kubernetes|jenkins|git|linux|windows)\b',
            r'\b(?:machine learning|deep learning|ai|nlp|computer vision|data science)\b',
            r'\b(?:agile|scrum|devops|ci/cd|microservices|api|rest|graphql)\b'
        ]
        
        # Education patterns
        self.education_patterns = [
            r'\b(?:bachelor|master|phd|doctorate|diploma|certificate)\b',
            r'\b(?:computer science|software engineering|information technology)\b',
            r'\b(?:engineering|mathematics|statistics|physics|chemistry)\b',
            r'\b(?:business|management|finance|economics|marketing)\b'
        ]
        
        # Experience patterns
        self.experience_patterns = [
            r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)',
            r'(\d+)\+?\s*(?:years?|yrs?)',
            r'(?:experience|exp).*?(\d+)\+?\s*(?:years?|yrs?)'
        ]

    def extract_text_from_pdf(self, file):
        """Extract text from PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(file.read()))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")

    def extract_text_from_docx(self, file):
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(BytesIO(file.read()))
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")

    def extract_skills(self, text):
        """Extract skills from resume text"""
        skills = set()
        text_lower = text.lower()
        
        for pattern in self.skills_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            skills.update(matches)
        
        # Additional skill extraction using spaCy if available
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ["ORG", "PRODUCT", "TECH"]:  # Technology-related entities
                    skills.add(ent.text.lower())
        
        return list(skills)

    def extract_education(self, text):
        """Extract education information from resume text"""
        education_info = []
        text_lower = text.lower()
        
        for pattern in self.education_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            education_info.extend(matches)
        
        # Look for degree mentions
        degree_pattern = r'\b(?:bachelor|master|phd|doctorate|b\.?s\.?|m\.?s\.?|m\.?a\.?|ph\.?d\.?)\b'
        degrees = re.findall(degree_pattern, text_lower, re.IGNORECASE)
        education_info.extend(degrees)
        
        return list(set(education_info))

    def extract_experience_years(self, text):
        """Extract years of experience from resume text"""
        text_lower = text.lower()
        years = []
        
        for pattern in self.experience_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    years.extend([int(m) for m in match if m.isdigit()])
                elif match.isdigit():
                    years.append(int(match))
        
        return max(years) if years else 0

    def extract_contact_info(self, text):
        """Extract contact information from resume text"""
        contact_info = {}
        
        # Email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        if emails:
            contact_info['email'] = emails[0]
        
        # Phone pattern
        phone_pattern = r'\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b'
        phones = re.findall(phone_pattern, text)
        if phones:
            contact_info['phone'] = phones[0]
        
        return contact_info

    def clean_text(self, text):
        """Clean and preprocess text"""
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\+\#\.]', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove stopwords and lemmatize
        cleaned_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                cleaned_tokens.append(self.lemmatizer.lemmatize(token))
        
        return ' '.join(cleaned_tokens)

    def parse_resume(self, file):
        """Main function to parse resume and extract all information"""
        try:
            # Reset file pointer
            file.seek(0)
            
            # Extract text based on file type
            if file.name.lower().endswith('.pdf'):
                raw_text = self.extract_text_from_pdf(file)
            elif file.name.lower().endswith('.docx'):
                raw_text = self.extract_text_from_docx(file)
            else:
                raise Exception("Unsupported file format")
            
            if not raw_text.strip():
                raise Exception("No text could be extracted from the file")
            
            # Extract information
            skills = self.extract_skills(raw_text)
            education = self.extract_education(raw_text)
            experience_years = self.extract_experience_years(raw_text)
            contact_info = self.extract_contact_info(raw_text)
            cleaned_text = self.clean_text(raw_text)
            
            # Prepare result
            resume_data = {
                'filename': file.name,
                'text': raw_text,
                'cleaned_text': cleaned_text,
                'skills': skills,
                'education': education,
                'experience_years': experience_years,
                'contact_info': contact_info,
                'file_size': len(raw_text)
            }
            
            return resume_data
            
        except Exception as e:
            raise Exception(f"Error parsing resume {file.name}: {str(e)}")
