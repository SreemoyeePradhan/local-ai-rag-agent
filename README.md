# AI Agentic Tutor: TutoAI

## 📖 Overview

**AI Agentic Tutor: TutoAI** is an intelligent educational assistant that transforms PDF documents into an interactive knowledge base using **Retrieval-Augmented Generation (RAG)**. The system enables users to upload study materials, research papers, notes, or reports and interact with them through natural language questions.

The application combines **semantic search**, **vector databases**, and **Large Language Models (LLMs)** to provide accurate, context-aware answers grounded in the uploaded documents. It also supports **automatic quiz generation**, allowing users to create Multiple Choice Questions (MCQs) and descriptive questions for self-assessment and learning.

---

## ✨ Key Features

- 📄 Upload and process PDF documents
- 🔍 Semantic search using vector embeddings
- 🤖 AI-powered question answering
- 📚 Citation-aware responses with page references
- 📝 Automatic MCQ generation
- 📖 Automatic descriptive question generation
- ☁️ Google Gemini integration
- 💻 Ollama (Llama 3) local model support
- 🗄️ ChromaDB vector database
- 🎓 Educational and research-oriented application

---

## 🏗️ Technology Stack

| Category | Technology |
|-----------|------------|
| Programming Language | Python 3.9+ |
| Frontend | Streamlit |
| PDF Processing | PyPDF |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Framework | Sentence Transformers |
| Vector Database | ChromaDB |
| Cloud LLM | Google Gemini |
| Local LLM | Ollama (Llama 3) |
| Environment Management | python-dotenv |
| API Communication | Requests |

---

## ⚙️ System Workflow

1. User uploads one or more PDF documents.
2. Text is extracted from the PDFs.
3. Documents are divided into chunks.
4. Semantic embeddings are generated using Sentence Transformers.
5. Embeddings are stored in ChromaDB.
6. User submits a question.
7. Relevant document chunks are retrieved using semantic similarity.
8. Retrieved context is sent to Gemini or Ollama.
9. The LLM generates a context-aware response.
10. Source citations and page references are displayed.
11. Users can also generate MCQs and descriptive questions from the uploaded content.

---

## 📂 Project Structure

```text
AI-Agentic-Tutor-TutoAI/
│
├── app.py
├── rag_engine.py
├── requirements.txt
├── README.md
├── .env
│
├── KB/
│   └── Uploaded PDF Documents
│
├── chroma_db/
│   └── ChromaDB Storage
│
└── assets/
    └── Images and Screenshots
```

---

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/AI-Agentic-Tutor-TutoAI.git
cd AI-Agentic-Tutor-TutoAI
```

### Step 2: Create a Virtual Environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4: Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

---

### Step 5: Install and Run Ollama (Optional)

Download and install Ollama from:

https://ollama.com

Pull the Llama 3 model:

```bash
ollama pull llama3
```

Start Ollama:

```bash
ollama serve
```

---

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will launch in your browser.

---

## 📋 Usage

1. Launch the application.
2. Upload one or more PDF documents.
3. Build the knowledge base.
4. Ask questions related to the uploaded documents.
5. View answers along with citations and page references.
6. Generate MCQs or descriptive questions for revision and assessment.
7. Reset the knowledge base whenever required.

---

## 🎯 Applications

### Education
- Smart study assistant
- Quiz generation
- Revision support

### Research
- Research paper querying
- Literature review assistance
- Technical document exploration

### Organizations
- Knowledge management
- Internal documentation search
- Policy and report retrieval

---

## 📈 Advantages

- Semantic retrieval instead of keyword matching
- Reduced hallucination through RAG
- Citation-aware and explainable responses
- Supports both cloud and local AI models
- Automated assessment generation
- User-friendly interface
- Scalable architecture

---

## ⚠️ Current Limitations

- OCR support for scanned PDFs is not included
- Retrieval quality depends on document quality
- Large document collections may require advanced indexing
- Local LLM execution requires adequate hardware resources

---

## 🔮 Future Enhancements

- OCR support using Tesseract
- Voice-based interaction
- Multi-document summarization
- PDF highlighting for cited content
- User authentication and access control
- Advanced quiz evaluation and scoring
- Support for additional vector databases

---

## 👨‍💻 Developed As

**Final Year B.Tech Project**

### Project Title
**AI Agentic Tutor: TutoAI**

### Department
Computer Science & Engineering

### Institution
St. Thomas' College of Engineering and Technology

### Project Domain
Artificial Intelligence | Natural Language Processing | Retrieval-Augmented Generation (RAG)

---

## 📜 License

This project is developed for academic and educational purposes as part of a B.Tech Final Year Project.
