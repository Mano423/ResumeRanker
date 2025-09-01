# Simple Streamlit File Upload App

A beginner-friendly Python web application built with Streamlit that demonstrates file uploads, data display, and interactive features.

## What This App Does

- **Home Page**: Welcome message with interactive elements
- **Upload Page**: Upload PDF/DOCX files and see file information
- **Results Page**: Display sample data with charts and download options

## Requirements

- Python 3.11 or newer
- VS Code (recommended editor)

## Step-by-Step Setup Instructions

### Step 1: Download the Project

1. Download or clone this project to your computer
2. Open VS Code
3. Go to `File` → `Open Folder` and select the project folder

### Step 2: Create a Virtual Environment

1. Open the terminal in VS Code (`Terminal` → `New Terminal`)
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

### Step 3: Activate the Virtual Environment

**On Windows:**
```bash
venv\Scripts\activate
```

**On Mac/Linux:**
```bash
source venv/bin/activate
```

You should see `(venv)` at the beginning of your terminal prompt.

### Step 4: Install Dependencies

```bash
pip install -r requirements_vscode.txt
```

### Step 5: Run the App

```bash
streamlit run app.py
```

The app will automatically open in your web browser at `http://localhost:8501`

## How to Use the App

1. **Home Page**: Read the welcome message and try the interactive features
2. **Upload Page**: Use the sidebar to navigate to "Upload" and try uploading PDF or DOCX files
3. **Results Page**: View sample data, charts, and download a CSV file

## Troubleshooting

### If you get "command not found" errors:
- Make sure Python is installed: `python --version`
- Make sure you activated the virtual environment (see Step 3)

### If the app doesn't open automatically:
- Look for the URL in the terminal (usually `http://localhost:8501`)
- Copy and paste it into your web browser

### If you get import errors:
- Make sure you installed the requirements: `pip install -r requirements_vscode.txt`
- Make sure your virtual environment is activated

## Project Structure

```
├── app.py                    # Main application file
├── requirements_vscode.txt   # Required Python packages
└── README.md                # This file
```

## What You'll Learn

This project demonstrates:
- Creating a web app with Streamlit
- File uploads and processing
- Creating multiple pages
- Displaying data and charts
- Interactive user interface elements
- Virtual environments and package management

## Next Steps

Once you have this working, you can:
- Modify the sample data in the Results page
- Add new pages to the sidebar navigation
- Experiment with different Streamlit components
- Add file processing functionality to actually read uploaded files

## Need Help?

- Check the [Streamlit documentation](https://docs.streamlit.io/)
- Make sure your virtual environment is activated
- Ensure you're running the command from the correct folder
- Check that all dependencies are installed correctly