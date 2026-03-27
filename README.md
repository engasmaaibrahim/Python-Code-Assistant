# Python Code Assistant (RAG + LangGraph)

## Overview

This project is an AI-powered assistant that generates and explains Python code using a **Retrieval-Augmented Generation (RAG)** pipeline combined with **LangGraph workflow orchestration**.

It retrieves similar programming tasks from a dataset, enriches prompts with relevant context, and generates high-quality Python code using LLMs.

---

## Features

* **Code Generation**
  Provide a Python task, and the system generates the corresponding function.

* **Code Explanation**
  Paste code with the keyword "explain", and the system returns a clear explanation.

* **RAG Pipeline**
  Uses similar programming examples from the `openai_humaneval` dataset.

* **Embeddings**
  Uses `microsoft/codebert-base` for semantic understanding of code.

* **Vector Store (Qdrant Cloud)**
  Efficient similarity search using a cloud-based vector database.

* **LangGraph Workflow**
  Controls routing between generation and explanation using graph-based logic.

---

## Architecture

1. User inputs a request
2. LangGraph routes the request:

   * Generate code → RAG pipeline
   * Explain code → LLM

3. Retrieve similar tasks using embeddings
4. Construct prompt with examples
5. Generate final output

---

## Tech Stack

* Python
* Streamlit
* LangChain
* LangGraph
* Qdrant (Vector Database)
* HuggingFace (CodeBERT embeddings)
* Gemini API (via OpenAI SDK)

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/engasmaaibrahim/Python-Code-Assistant.git
cd Python-Code-Assistant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set environment variables

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key
QDRANT_API_KEY=your_api_key
```

### 4. Run the application

```bash
streamlit run app.py
```

---

## Screenshots

### Code Generation

![Code Generation](assets/Generatation.png)

### Code Explanation

![Code Explanation](assets/Explaination.png)

---

## Notes

* The vector database is created automatically on the first run
* Cached for faster performance
* Requires valid API keys for full functionality

---

## 👩‍💻 Author

**Asmaa Ibrahim Moussa**
AI & Machine Learning Engineer
