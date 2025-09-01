import streamlit as st
import pandas as pd
from io import BytesIO

# Configure the page
st.set_page_config(
    page_title="Simple File Upload App",
    page_icon="📁",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page:", ["Home", "Upload", "Results"])

# Home Page
if page == "Home":
    st.title("Welcome to Your First Streamlit App! 🎉")
    st.markdown("""
    ### Hello and welcome!
    
    This is a simple web application built with Python and Streamlit. 
    
    **What can you do here?**
    - 🏠 **Home**: You're here! This welcome page
    - 📁 **Upload**: Upload PDF or DOCX files 
    - 📊 **Results**: View sample data and results
    
    **How to navigate:**
    Use the dropdown menu in the sidebar on the left to switch between pages.
    
    ---
    
    ### About this app
    This app demonstrates basic Streamlit features:
    - Multiple pages
    - File uploads
    - Data display
    - Interactive elements
    
    Ready to explore? Choose "Upload" from the sidebar to get started!
    """)
    
    # Add some interactive elements
    st.subheader("Try these interactive features:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        name = st.text_input("What's your name?", placeholder="Enter your name here")
        if name:
            st.success(f"Hello, {name}! Nice to meet you! 👋")
    
    with col2:
        favorite_color = st.selectbox("What's your favorite color?", 
                                    ["Red", "Blue", "Green", "Yellow", "Purple", "Orange"])
        st.info(f"Great choice! {favorite_color} is a wonderful color! 🌈")

# Upload Page
elif page == "Upload":
    st.title("📁 File Upload")
    st.markdown("Upload your PDF or DOCX files here!")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=['pdf', 'docx'],
        accept_multiple_files=True,
        help="You can upload PDF or DOCX files. Multiple files are supported!"
    )
    
    if uploaded_files:
        st.success(f"Successfully uploaded {len(uploaded_files)} file(s)!")
        
        st.subheader("📋 Uploaded Files:")
        
        for i, file in enumerate(uploaded_files, 1):
            with st.expander(f"File {i}: {file.name}"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write(f"**Filename:** {file.name}")
                
                with col2:
                    st.write(f"**File size:** {file.size:,} bytes")
                
                with col3:
                    file_type = file.name.split('.')[-1].upper()
                    st.write(f"**Type:** {file_type}")
                
                # Show file preview info
                st.write("✅ File uploaded successfully and ready for processing!")
        
        # Add a button for processing
        if st.button("🔄 Process Files", type="primary"):
            with st.spinner("Processing files..."):
                import time
                time.sleep(2)  # Simulate processing time
            st.balloons()
            st.success("Files processed successfully! Go to the Results page to see the output.")
    
    else:
        st.info("👆 Please upload some files using the file uploader above.")
        
        # Show example of what files look like
        st.subheader("📖 Example:")
        st.markdown("""
        When you upload files, you'll see information like:
        - File name
        - File size
        - File type
        - Processing status
        """)

# Results Page
elif page == "Results":
    st.title("📊 Results")
    st.markdown("Here you can view sample data and results!")
    
    # Sample data
    st.subheader("📈 Sample Data Table")
    
    # Create sample data
    sample_data = {
        'Name': ['Alice Johnson', 'Bob Smith', 'Carol Davis', 'David Wilson', 'Eva Brown'],
        'Age': [28, 34, 29, 42, 31],
        'Department': ['Engineering', 'Marketing', 'Sales', 'Engineering', 'HR'],
        'Score': [95, 87, 92, 88, 94],
        'Status': ['Active', 'Active', 'Pending', 'Active', 'Active']
    }
    
    df = pd.DataFrame(sample_data)
    
    # Display the table
    st.dataframe(df, use_container_width=True)
    
    # Add some metrics
    st.subheader("📊 Summary Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(df))
    
    with col2:
        st.metric("Average Age", f"{df['Age'].mean():.1f}")
    
    with col3:
        st.metric("Average Score", f"{df['Score'].mean():.1f}")
    
    with col4:
        st.metric("Active Users", len(df[df['Status'] == 'Active']))
    
    # Add a chart
    st.subheader("📊 Score Distribution")
    st.bar_chart(df.set_index('Name')['Score'])
    
    # Download button for the data
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Data as CSV",
        data=csv,
        file_name="sample_data.csv",
        mime="text/csv"
    )
    
    # Additional info
    st.info("💡 This is sample data for demonstration. In a real app, this would show results from your uploaded files!")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Built with ❤️ using Streamlit")
st.sidebar.markdown("Perfect for beginners! 🚀")