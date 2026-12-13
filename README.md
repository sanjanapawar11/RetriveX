# 🚀 Enterprise RAG System

### AI-Powered Document Question Answering System

## 📌 Project Overview

Enterprise RAG System is an AI-powered application that allows users to interact with documents and retrieve relevant information through natural language queries.

The project uses Retrieval-Augmented Generation (RAG) to combine document retrieval with Large Language Models (LLMs), helping users get context-aware answers based on document content.

The application also maintains conversation history to provide a better user experience.

## ✨ Key Features

- **Document-Based Question Answering:** Ask questions and retrieve information from documents.
- **Retrieval-Augmented Generation:** Combines document retrieval with LLM-generated responses.
- **Context-Aware Responses:** Generates answers using relevant retrieved information.
- **AI-Powered Chatbot:** Interact with documents using natural language.
- **Chat History:** Stores previous conversations using SQLite.
- **Interactive Application:** Provides a user-friendly interface for interacting with the system.

## 🛠️ Technologies Used

- Python
- Generative AI
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- SQLite
- Streamlit (if used in the application)

## 🏗️ Project Workflow

1. User interacts with the application.
2. Documents are processed to extract relevant information.
3. Extracted content is used for information retrieval.
4. User submits a question.
5. The RAG pipeline retrieves relevant context.
6. The retrieved context is used to generate an AI response.
7. The response is displayed to the user.
8. Conversation history is stored in the SQLite database.

## 📂 Project Structure

```text
Enterprise-RAG-System/
│
├── .gitignore
├── README.md
├── app.py
├── chat_history.db
└── requirements.txt
```

### File Description

| File | Description |
|---|---|
| app.py | Main Python application |
| chat_history.db | Stores conversation history |
| requirements.txt | Project dependencies |
| .gitignore | Excludes unnecessary and sensitive files |
| README.md | Project documentation |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Enterprise-RAG-System.git
```

### 2. Navigate to the Project

```bash
cd Enterprise-RAG-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

If the application is built using Streamlit:

```bash
streamlit run app.py
```

## 🎯 Applications

- Enterprise document search.
- Knowledge management.
- Document-based question answering.
- Research and information retrieval.
- AI-powered document assistance.

## 🔮 Future Enhancements

- Support for multiple document formats.
- Advanced semantic search.
- Hybrid search implementation.
- Improved document retrieval accuracy.
- Source citations for generated answers.
- Cloud deployment using AWS.
- User authentication and document management.

## 📚 Key Learning Outcomes

- Understanding Retrieval-Augmented Generation (RAG).
- Working with Large Language Models.
- Building AI-powered applications using Python.
- Understanding document-based information retrieval.
- Managing conversation history using SQLite.
- Developing interactive AI applications.

## 👩‍💻 Author

**Sanjana Pawar**

Computer Science Engineering | Generative AI Enthusiast

Interested in Generative AI, LLMs, RAG Systems and Agentic AI.

---

⭐ If you find this project interesting, feel free to star the repository!
