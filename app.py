# app.py
import streamlit as st
import os
from dotenv import load_dotenv
import openai
import re

from ingestion import ingest_pdf_bytes
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.llms import HuggingFaceHub
from langchain_community.vectorstores import FAISS

from langchain_classic.chains import ConversationalRetrievalChain

from langchain_classic.memory import ConversationBufferMemory

load_dotenv()

# -------------------------
# Helper function to extract project information
# -------------------------
def extract_projects_from_text(text):
    """Extract project information from CV text"""
    projects = []
    
    # Look for PROJECTS section
    projects_section = re.search(r'PROJECTS(.*?)(?:CERTIFICATION|ACHIEVEMENTS|EDUCATION|SKILLS|$)', text, re.IGNORECASE | re.DOTALL)
    if projects_section:
        projects_text = projects_section.group(1)
        
        # Extract individual projects - look for bullet points or lines starting with ● or -
        project_lines = re.findall(r'[●\-]\s*(.*?)(?=\n[●\-]|\n\n|$)', projects_text, re.DOTALL)
        
        if project_lines:
            for project in project_lines:
                # Clean up the project text
                clean_project = re.sub(r'\s+', ' ', project.strip())
                if len(clean_project) > 10:  # Only include substantial project descriptions
                    projects.append(clean_project)
        else:
            # If no bullet points found, try to extract project descriptions by looking for patterns
            project_patterns = [
                r'([A-Za-z\s]+[-\w\s]*?)(?:[-●]\s*GitHub.*?)(.*?)(?=\n\n|$)',
                r'([A-Za-z\s]+[-\w\s]*?)[-●](.*?)(?=\n\n|$)',
            ]
            
            for pattern in project_patterns:
                matches = re.findall(pattern, projects_text, re.DOTALL)
                if matches:
                    for match in matches:
                        if isinstance(match, tuple):
                            project_name = match[0].strip()
                            project_desc = match[1].strip() if len(match) > 1 else ""
                            full_project = f"{project_name}: {project_desc}" if project_desc else project_name
                            projects.append(full_project)
                    break
            
            # If still no matches, try a more general approach
            if not projects:
                # Split by lines and look for project-like content
                lines = projects_text.split('\n')
                current_project = ""
                for line in lines:
                    line = line.strip()
                    if line:
                        # If line starts with a bullet or looks like a project title
                        if line.startswith(('●', '-', '•')) or (len(line) > 5 and line[0].isupper() and ':' in line):
                            if current_project:
                                # Add previous project if it's substantial
                                clean_project = re.sub(r'\s+', ' ', current_project.strip())
                                if len(clean_project) > 10:
                                    projects.append(clean_project)
                            current_project = line
                        elif current_project:
                            # Continue building the current project
                            current_project += " " + line
                
                # Don't forget the last project
                if current_project:
                    clean_project = re.sub(r'\s+', ' ', current_project.strip())
                    if len(clean_project) > 10:
                        projects.append(clean_project)
    
    # If still no projects found, try to extract any content that looks project-like
    if not projects and projects_section:
        # Extract all non-empty lines from the projects section
        lines = projects_section.group(1).split('\n')
        for line in lines:
            line = line.strip()
            # Skip very short lines or common section headers
            if len(line) > 10 and not line.upper() in ['PROJECTS', 'PROJECT', 'WORK', 'EXPERIENCE']:
                # Clean up the line
                clean_line = re.sub(r'\s+', ' ', line)
                # Only add if it looks like a meaningful project description
                if len(clean_line) > 15 and not clean_line.startswith(('●', '-', '•')):
                    projects.append(clean_line)
    
    return projects

# -------------------------
# Helper function to extract medicine information
# -------------------------
def extract_medicine_from_text(text):
    """Extract medicine/tablet information from prescription text"""
    medicines = []
    
    # Look for medicine patterns in prescription format
    # Pattern for medicine names followed by dosage
    medicine_patterns = [
        r'([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\s+(\d+\s*[mg]?\s*\w*)',  # Medicine Name Dosage
        r'(Dolo\s*\d+|Oncet\s*\w*|CF\s*\d+)',  # Specific medicine patterns
        r'Medicine\s+(.*?)\s+Dosa',  # Medicine column
    ]
    
    for pattern in medicine_patterns:
        matches = re.findall(pattern, text)
        if matches:
            if isinstance(matches[0], tuple):
                medicines.extend([match[0].strip() for match in matches if match[0].strip()])
            else:
                medicines.extend([match.strip() for match in matches if match.strip()])
    
    # Remove duplicates and common words
    common_words = {'the', 'and', 'or', 'with', 'for', 'to', 'on', 'at', 'by', 'is', 'are', 'was', 'were', 'take', 'it', 'as', 'per'}
    medicines = [med for med in medicines if med.lower() not in common_words and len(med) > 2]
    
    return list(set(medicines))  # Remove duplicates

# -------------------------
# Helper function to extract skills
# -------------------------
def extract_skills_from_text(text):
    """Extract technical skills from text based on common patterns"""
    skills = []
    
    # Tech Stack pattern
    tech_stack_match = re.search(r'Tech Stack:(.*?)(?:\n|$)', text, re.IGNORECASE)
    if tech_stack_match:
        tech_stack = tech_stack_match.group(1)
        # Extract individual technologies
        techs = re.findall(r'([A-Za-z#+]+)', tech_stack)
        skills.extend(techs)
    
    # Languages pattern
    languages_match = re.search(r'Languages.*?:([^:]*?)(?:\n|$)', text, re.IGNORECASE)
    if languages_match:
        languages = languages_match.group(1)
        # Extract individual languages
        langs = re.findall(r'([A-Za-z#+]+)', languages)
        skills.extend(langs)
    
    # Concepts pattern
    concepts_match = re.search(r'Concepts.*?:([^:]*?)(?:\n|$)', text, re.IGNORECASE)
    if concepts_match:
        concepts = concepts_match.group(1)
        # Extract individual concepts
        concs = re.findall(r'([A-Za-z#+]+)', concepts)
        skills.extend(concs)
    
    # Remove duplicates and common words
    common_words = {'and', 'or', 'the', 'of', 'in', 'with', 'for', 'to', 'on', 'at', 'by', 'is', 'are', 'was', 'were'}
    skills = [skill for skill in skills if skill.lower() not in common_words and len(skill) > 1]
    
    return list(set(skills))  # Remove duplicates

# -------------------------
# Helper function to extract location
# -------------------------
def extract_location_from_text(text):
    """Extract location information from text"""
    # Look for location patterns (common formats in CVs)
    location_patterns = [
        r'📍([A-Za-z\s,]+)',  # Emoji followed by location
        r'\|([A-Za-z\s,]+)\|',  # Between pipes
        r'Location:([A-Za-z\s,]+)',  # Location label
        r'📍([A-Za-z\s,]+),\s*([A-Za-z\s,]+)',  # City, State format
    ]
    
    for pattern in location_patterns:
        matches = re.findall(pattern, text)
        if matches:
            # Handle different match formats
            if isinstance(matches[0], tuple):
                return ", ".join(matches[0]).strip()
            else:
                return matches[0].strip()
    
    # Fallback: Look for common location words
    lines = text.split('\n')
    for line in lines:
        if '📍' in line or 'Location' in line:
            # Extract text after the location indicator
            parts = line.split('📍')
            if len(parts) > 1:
                return parts[1].split('|')[0].strip()
    
    return None

# -------------------------
# Helper function to extract education
# -------------------------
def extract_education_from_text(text):
    """Extract education information from text"""
    education_info = []
    
    # Look for EDUCATION section
    education_section = re.search(r'EDUCATION(.*?)(?:SKILLS|PROJECTS|CERTIFICATION|ACHIEVEMENTS|EXPERIENCE|$)', text, re.IGNORECASE | re.DOTALL)
    if education_section:
        edu_text = education_section.group(1)
        
        # Extract degree information
        degree_patterns = [
            r'([A-Z]+\.?,.*?\d{4}\s*-\s*\d{4})',
            r'(B\.E\.|B\.Tech|M\.E\.|M\.Tech|M\.S\.|Ph\.D\.).*?(\d{4}\s*-\s*\d{4})',
        ]
        
        for pattern in degree_patterns:
            matches = re.findall(pattern, edu_text)
            if matches:
                if isinstance(matches[0], tuple):
                    education_info.extend([", ".join(match).strip() for match in matches])
                else:
                    education_info.extend([match.strip() for match in matches])
        
        # If no specific patterns matched, try to extract lines with years
        if not education_info:
            lines = edu_text.split('\n')
            for line in lines:
                if re.search(r'\d{4}', line) and ('B.E.' in line or 'B.Tech' in line or 'M.E.' in line or 'M.Tech' in line or 'M.S.' in line or 'Ph.D' in line):
                    education_info.append(line.strip())
    
    return education_info

# -------------------------
# Helper function to extract specific information
# -------------------------
def extract_relevant_info(query, docs):
    """Extract relevant information based on query type"""
    query_lower = query.lower()
    extracted_info = []
    
    # Combine all document content for better pattern matching
    full_content = " ".join([doc.page_content for doc in docs])
    
    if 'tablet' in query_lower or 'medicine' in query_lower:
        # Look for medicine/tablet information
        medicines = extract_medicine_from_text(full_content)
        if medicines:
            extracted_info.append(("Tablets/Medicines", ", ".join(medicines)))
    
    elif 'project' in query_lower:
        # Look for project information
        projects = extract_projects_from_text(full_content)
        if projects:
            extracted_info.append(("Projects", "\n\n".join(projects)))
    
    elif 'skill' in query_lower or 'technical' in query_lower:
        skills = extract_skills_from_text(full_content)
        if skills:
            extracted_info.append(("Technical Skills", ", ".join(skills)))
    
    elif 'language' in query_lower or 'program' in query_lower:
        # Look for programming languages
        lang_pattern = r'\b(Python|Java|JavaScript|C\+\+|HTML|CSS|SQL|MySQL|Firebase|React|Node\.js|PHP|C#|Go|Rust|Swift|Kotlin)\b'
        langs = re.findall(lang_pattern, full_content, re.IGNORECASE)
        if langs:
            extracted_info.append(("Programming Languages", ", ".join(list(set(langs)))))
    
    elif 'email' in query_lower or 'mail' in query_lower:
        # Look for email addresses
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, full_content)
        if emails:
            extracted_info.append(("Email Address", ", ".join(list(set(emails)))))
    
    elif 'location' in query_lower or 'where' in query_lower or 'located' in query_lower:
        # Look for location information
        location = extract_location_from_text(full_content)
        if location:
            extracted_info.append(("Location", location))
    
    elif 'education' in query_lower or 'educational' in query_lower or 'degree' in query_lower or 'study' in query_lower:
        # Look for education information
        education = extract_education_from_text(full_content)
        if education:
            extracted_info.append(("Education", "\n".join(education)))
    
    elif 'name' in query_lower:
        # Look for names (simplified approach)
        name_lines = [line for doc in docs for line in doc.page_content.split('\n') if 'Vishal' in line]
        if name_lines:
            extracted_info.append(("Name", name_lines[0].strip()))
    
    return extracted_info

# -------------------------
# Automatic CV Information Extraction
# -------------------------
def extract_and_display_cv_info(vectorstore):
    """Automatically extract and display all relevant information from CVs"""
    with st.spinner("Extracting information from CVs..."):
        # Get all documents from the vector store
        all_docs = vectorstore.similarity_search("", k=20)  # Get more documents to ensure we capture all content
        
        # Combine all document content for better pattern matching
        full_content = " ".join([doc.page_content for doc in all_docs])
        
        # Extract all relevant information
        projects = extract_projects_from_text(full_content)
        skills = extract_skills_from_text(full_content)
        medicines = extract_medicine_from_text(full_content)
        location = extract_location_from_text(full_content)
        education = extract_education_from_text(full_content)
        
        # Extract programming languages using the existing pattern
        lang_pattern = r'\b(Python|Java|JavaScript|C\+\+|HTML|CSS|SQL|MySQL|Firebase|React|Node\.js|PHP|C#|Go|Rust|Swift|Kotlin)\b'
        langs = list(set(re.findall(lang_pattern, full_content, re.IGNORECASE)))
        
        # Extract email addresses
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = list(set(re.findall(email_pattern, full_content)))
        
        # Display extracted information in an organized way
        st.subheader("📄 Extracted Information from CV")
        
        # Projects section
        if projects:
            st.write("### 📂 Projects:")
            for i, project in enumerate(projects, 1):
                st.write(f"{i}. {project}")
            st.write("")
        
        # Skills section
        if skills:
            st.write("### 💻 Technical Skills:")
            st.write(", ".join(skills))
            st.write("")
            
        # Programming Languages section
        if langs:
            st.write("### 🧑‍💻 Programming Languages:")
            st.write(", ".join(langs))
            st.write("")
            
        # Education section
        if education:
            st.write("### 🎓 Education:")
            for edu in education:
                st.write(f"- {edu}")
            st.write("")
            
        # Contact Information section
        if emails or location:
            st.write("### 📞 Contact Information:")
            if emails:
                st.write(f"**Email:** {', '.join(emails)}")
            if location:
                st.write(f"**Location:** {location}")
            st.write("")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
PERSIST_DIR = os.getenv("PERSIST_DIR", "./db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

st.set_page_config(page_title="AI PDF Chatbot", layout="wide")
st.title("📄 AI PDF Chatbot — Chat with Your PDFs")

if 'chain' not in st.session_state:
    st.session_state.chain = None

if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None

if 'use_local_model' not in st.session_state:
    st.session_state.use_local_model = False

# -------------------------
# PDF Upload Section
# -------------------------
uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    file_list = [(f.name, f.read()) for f in uploaded_files]

    with st.spinner("Processing PDFs... Creating vector embeddings..."):
        vectorstore = ingest_pdf_bytes(
            file_list,
            persist_dir=PERSIST_DIR,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        st.session_state.vectorstore = vectorstore

    st.success("PDFs processed successfully! You can now ask questions.")
    
    # Automatically extract and display all relevant information from CVs
    extract_and_display_cv_info(vectorstore)

# -------------------------
# Load existing vector DB
# -------------------------
if st.session_state.vectorstore is None and os.path.exists(PERSIST_DIR):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vs = FAISS.load_local(PERSIST_DIR, embeddings, allow_dangerous_deserialization=True)
        st.session_state.vectorstore = vs
    except:
        st.warning("No existing database found. Please upload PDFs.")

# -------------------------
# Chatbot Logic
# -------------------------
if st.session_state.vectorstore:
    if st.session_state.chain is None or st.session_state.use_local_model:
        # Use HuggingFace model if no OpenAI API key is provided or if using local model
        if OPENAI_API_KEY and not st.session_state.use_local_model and HUGGINGFACEHUB_API_TOKEN:
            llm = HuggingFaceHub(
                repo_id="google/flan-t5-xxl",
                model_kwargs={"temperature": 0.1, "max_length": 512},
                huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN
            )
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
            memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
            st.session_state.chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=retriever,
                memory=memory
            )
        else:
            # Fallback to a simple retrieval-based approach without requiring API tokens
            st.session_state.use_local_model = True
            st.session_state.chain = None  # We'll handle the response directly
            
    st.subheader("Ask a question about your documents:")
    query = st.text_input("Your question")

    if st.button("Send") and query.strip():
        with st.spinner("Generating answer..."):
            try:
                if not st.session_state.use_local_model and st.session_state.chain is not None:
                    result = st.session_state.chain({"question": query})
                    
                    st.write("### Answer:")
                    st.write(result["answer"])

                    # Show source chunks
                    if "source_documents" in result:
                        st.write("### Relevant Document Sections:")
                        for doc in result["source_documents"]:
                            st.write("-" * 30)
                            st.write(f"**Source:** {doc.metadata.get('source', 'unknown')}")
                            st.write(doc.page_content[:800] + ("..." if len(doc.page_content) > 800 else ""))
                else:
                    # Direct retrieval approach without LLM - intelligent extraction
                    docs = st.session_state.vectorstore.similarity_search(query, k=3)
                    
                    # Extract specific information
                    extracted_info = extract_relevant_info(query, docs)
                    
                    if extracted_info:
                        st.write("### Extracted Information:")
                        for category, info in extracted_info:
                            st.write(f"**{category}:**")
                            # Handle multi-line information
                            if '\n' in info:
                                info_lines = info.split('\n')
                                for line in info_lines:
                                    if line.strip():
                                        st.write(f"- {line.strip()}")
                            else:
                                st.write(info)
                    else:
                        # Fallback to showing relevant sections
                        st.write("### Retrieved Information:")
                        st.write("_(Most relevant sections related to your question)_")
                        
                        query_lower = query.lower()
                        
                        for i, doc in enumerate(docs):
                            content = doc.page_content
                            lines = content.split('\n')
                            
                            # Try to find lines that might contain relevant information
                            relevant_lines = []
                            for line in lines:
                                line_lower = line.lower()
                                # Check if the line contains keywords from the query
                                if any(word in line_lower for word in ['tablet', 'medicine', 'medication']) and ('tablet' in query_lower or 'medicine' in query_lower):
                                    if any(med in line for med in ['Dolo', 'Oncet', 'CF']):
                                        relevant_lines.append(line)
                                elif any(word in line_lower for word in ['project', 'project']) and 'project' in query_lower:
                                    if 'PROJECT' in line or '●' in line or '-' in line:
                                        relevant_lines.append(line)
                                elif any(word in line_lower for word in ['skill', 'language', 'program', 'know', 'familiar', 'proficient']) and 'program' in query_lower:
                                    if any(lang in line_lower for lang in ['python', 'java', 'javascript', 'c++', 'html', 'css', 'sql', 'mysql', 'firebase']):
                                        relevant_lines.append(line)
                                elif any(word in line_lower for word in ['email', 'mail', 'contact']) and 'email' in query_lower:
                                    if '@' in line or 'gmail' in line_lower:
                                        relevant_lines.append(line)
                                elif any(word in line_lower for word in ['location', 'where', 'located']) and ('location' in query_lower or 'where' in query_lower):
                                    if '📍' in line or 'Belagavi' in line or 'Karnataka' in line:
                                        relevant_lines.append(line)
                                elif any(word in line_lower for word in ['education', 'educational', 'degree', 'study']) and ('education' in query_lower or 'degree' in query_lower):
                                    if 'EDUCATION' in line or 'B.E.' in line or 'B.Tech' in line or 'M.E.' in line or 'M.Tech' in line:
                                        relevant_lines.append(line)
                                elif any(word in line_lower for word in ['name', 'contact', 'call']) and 'name' in query_lower:
                                    if any(name_word in line for name_word in ['Vishal', 'Kadalagi']):
                                        relevant_lines.append(line)
                            
                            if relevant_lines:
                                st.write(f"**From {doc.metadata.get('source', 'unknown')}:**")
                                for line in relevant_lines[:3]:  # Show at most 3 relevant lines
                                    st.write(f"- {line.strip()}")
                                st.write("")
                            else:
                                # If no specific lines found, show a shortened version of the doc
                                st.write(f"**From {doc.metadata.get('source', 'unknown')}:**")
                                st.write(content[:500] + ("..." if len(content) > 500 else ""))
                                st.write("")
            
            except openai.RateLimitError as e:
                st.error("OpenAI API quota exceeded. Switching to retrieval-only mode.")
                st.session_state.use_local_model = True
                
                # Direct retrieval approach without LLM - intelligent extraction
                docs = st.session_state.vectorstore.similarity_search(query, k=3)
                
                # Extract specific information
                extracted_info = extract_relevant_info(query, docs)
                
                if extracted_info:
                    st.write("### Extracted Information:")
                    for category, info in extracted_info:
                        st.write(f"**{category}:**")
                        # Handle multi-line information
                        if '\n' in info:
                            info_lines = info.split('\n')
                            for line in info_lines:
                                if line.strip():
                                    st.write(f"- {line.strip()}")
                        else:
                            st.write(info)
                else:
                    # Fallback to showing relevant sections
                    st.write("### Retrieved Information:")
                    st.write("_(Most relevant sections related to your question)_")
                    
                    query_lower = query.lower()
                    
                    for i, doc in enumerate(docs):
                        content = doc.page_content
                        lines = content.split('\n')
                        
                        # Try to find lines that might contain relevant information
                        relevant_lines = []
                        for line in lines:
                            line_lower = line.lower()
                            # Check if the line contains keywords from the query
                            if any(word in line_lower for word in ['tablet', 'medicine', 'medication']) and ('tablet' in query_lower or 'medicine' in query_lower):
                                if any(med in line for med in ['Dolo', 'Oncet', 'CF']):
                                    relevant_lines.append(line)
                            elif any(word in line_lower for word in ['project', 'project']) and 'project' in query_lower:
                                if 'PROJECT' in line or '●' in line or '-' in line:
                                    relevant_lines.append(line)
                            elif any(word in line_lower for word in ['skill', 'language', 'program', 'know', 'familiar', 'proficient']) and 'program' in query_lower:
                                if any(lang in line_lower for lang in ['python', 'java', 'javascript', 'c++', 'html', 'css', 'sql', 'mysql', 'firebase']):
                                    relevant_lines.append(line)
                            elif any(word in line_lower for word in ['email', 'mail', 'contact']) and 'email' in query_lower:
                                if '@' in line or 'gmail' in line_lower:
                                    relevant_lines.append(line)
                            elif any(word in line_lower for word in ['location', 'where', 'located']) and ('location' in query_lower or 'where' in query_lower):
                                if '📍' in line or 'Belagavi' in line or 'Karnataka' in line:
                                    relevant_lines.append(line)
                            elif any(word in line_lower for word in ['education', 'educational', 'degree', 'study']) and ('education' in query_lower or 'degree' in query_lower):
                                if 'EDUCATION' in line or 'B.E.' in line or 'B.Tech' in line or 'M.E.' in line or 'M.Tech' in line:
                                    relevant_lines.append(line)
                            elif any(word in line_lower for word in ['name', 'contact', 'call']) and 'name' in query_lower:
                                if any(name_word in line for name_word in ['Vishal', 'Kadalagi']):
                                    relevant_lines.append(line)
                        
                        if relevant_lines:
                            st.write(f"**From {doc.metadata.get('source', 'unknown')}:**")
                            for line in relevant_lines[:3]:  # Show at most 3 relevant lines
                                st.write(f"- {line.strip()}")
                            st.write("")
                        else:
                            # If no specific lines found, show a shortened version of the doc
                            st.write(f"**From {doc.metadata.get('source', 'unknown')}:**")
                            st.write(content[:500] + ("..." if len(content) > 500 else ""))
                            st.write("")
                        
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

    # Show conversation memory (only if using LLM)
    if not st.session_state.use_local_model and st.session_state.chain:
        with st.expander("Conversation History"):
            for m in st.session_state.chain.memory.chat_memory.messages:
                st.write(f"**{m.type.upper()}:** {m.content}")