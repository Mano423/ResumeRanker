# Resume Shortlisting Tool

## Overview

This is an ML-powered resume shortlisting application built with Streamlit that automatically scores and ranks job candidates based on their resumes. The system uses machine learning techniques including TF-IDF vectorization and cosine similarity to match candidates against job requirements. Users can upload multiple resume files (PDF/DOCX), define job requirements with custom scoring weights, and receive ranked candidates with detailed scoring breakdowns across skills, experience, education, and keyword matching.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application providing an interactive user interface
- **Layout**: Wide layout with sidebar for job requirements and main area for resume upload and results
- **State Management**: Uses Streamlit session state to persist resume data, job requirements, and scoring results across interactions
- **Data Visualization**: Plotly integration for interactive charts and scoring visualizations

### Backend Architecture
- **Modular Design**: Split into specialized components:
  - `ResumeParser`: Handles document parsing and text extraction from PDF/DOCX files
  - `MLScorer`: Implements machine learning scoring algorithms
  - `utils`: Provides utility functions for data export and formatting
- **Text Processing Pipeline**: 
  - Uses NLTK for natural language processing tasks (tokenization, stopwords, lemmatization)
  - spaCy for advanced NLP features and named entity recognition
  - PyPDF2 for PDF text extraction
  - python-docx for Word document processing

### Machine Learning Components
- **Scoring Algorithm**: Weighted scoring system with four main components:
  - Skills matching (40% default weight)
  - Experience evaluation (30% default weight)  
  - Education assessment (20% default weight)
  - Keywords matching (10% default weight)
- **Text Similarity**: TF-IDF vectorization with cosine similarity for semantic matching
- **Feature Extraction**: Regex-based pattern matching for skills, experience years, and education levels
- **Normalization**: MinMaxScaler for score standardization across different metrics

### Data Processing
- **Resume Parsing**: Extracts structured data from unstructured resume text including:
  - Contact information (email, phone, LinkedIn)
  - Skills and technologies
  - Work experience duration
  - Education background
- **Job Requirements Analysis**: Parses job descriptions to extract required skills, experience levels, and education requirements
- **Export Capabilities**: Supports CSV and JSON export formats with formatted scoring data

## External Dependencies

### Core Libraries
- **streamlit**: Web application framework for the user interface
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing operations
- **scikit-learn**: Machine learning algorithms (TF-IDF, cosine similarity, MinMaxScaler)

### Natural Language Processing
- **nltk**: Text preprocessing, tokenization, and stopwords removal
- **spacy**: Advanced NLP features and named entity recognition (requires en_core_web_sm model)

### Document Processing  
- **PyPDF2**: PDF text extraction and parsing
- **python-docx**: Microsoft Word document processing

### Data Visualization and Export
- **plotly**: Interactive data visualization and charting
- **io, zipfile, json**: File handling and data serialization for export functionality

### Runtime Dependencies
- **datetime**: Timestamp generation for exports
- **re**: Regular expression pattern matching for skills and experience extraction
- **base64**: Data encoding for download links
- **collections**: Data structure utilities (Counter for frequency analysis)