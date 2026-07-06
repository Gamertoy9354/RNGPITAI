# 🎓 RNGPIT AI

<p align="center">
  <img src="static/RNGPIT.png" width="180" alt="RNGPIT AI Logo">
</p>

<p align="center">
  <strong>An AI-powered campus assistant built to provide intelligent, context-aware support for students, faculty, and visitors through Retrieval-Augmented Generation (RAG), semantic search, and modern AI technologies.</strong>
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue?logo=docker)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-success)
![RAG](https://img.shields.io/badge/AI-RAG-orange)
![Production](https://img.shields.io/badge/Status-Live-success)
![Self Hosted](https://img.shields.io/badge/Hosting-Self--Hosted-red)

</p>

---

# 🌐 Live Production Deployment

## 🚀 Production Status

**RNGPIT AI is a fully operational production system serving real users.**

Unlike a prototype or demonstration project, RNGPIT AI is actively deployed and maintained on **my own self-hosted production infrastructure**. Rather than relying on cloud platforms like Vercel, Render, Railway, or Heroku, I host and manage the complete stack myself, giving me full control over the infrastructure, deployment pipeline, AI services, security, and updates.

### 🔗 Live Website

**https://rngpitai.com**

---

# 📖 Overview

RNGPIT AI is an AI-powered virtual campus assistant developed for **RNG Patel Institute of Technology (RNGPIT)**.

The system enables students, faculty members, and visitors to obtain instant answers about the institution using natural language conversations. Instead of relying on simple keyword matching, RNGPIT AI leverages **Retrieval-Augmented Generation (RAG)** and semantic search to understand user intent and generate accurate responses from institution-specific documentation.

The project combines modern AI models, vector databases, embeddings, cloud authentication, and self-hosted infrastructure into a production-ready intelligent assistant.

---

# ✨ Features

* 🤖 AI-powered campus assistant
* 📚 Retrieval-Augmented Generation (RAG)
* 🔎 Semantic document search
* 🧠 Sentence Transformer embeddings
* 🗂️ ChromaDB vector database
* 💬 Real-time conversational interface
* 🔊 Natural text-to-speech responses
* ⚡ Fast Flask backend
* ☁️ Supabase authentication
* 🔐 Secure login system
* 📄 Markdown-based institutional knowledge base
* 🚀 Self-hosted production deployment
* 🐳 Docker containerization
* 📦 Docker Compose orchestration
* 🌐 HTTPS secured custom domain

---

# 🏗️ Production Infrastructure

RNGPIT AI is not simply deployed online—it is operated as a complete production service using infrastructure that I personally maintain.

## Infrastructure

* 🌐 Custom domain (https://rngpitai.com)
* 🖥️ Self-hosted Linux server
* 🔒 HTTPS / SSL secured
* 🐳 Docker containers
* 📦 Docker Compose deployment
* ⚙️ Self-managed updates
* 🔄 Continuous maintenance
* 📈 Production monitoring

## AI Pipeline

* 🤖 Retrieval-Augmented Generation (RAG)
* 🧠 Sentence Transformer embeddings
* 📚 Semantic search
* 🗂️ ChromaDB vector database
* 📄 Markdown knowledge base
* 🔄 Persistent embedding cache
* ⚡ Context-aware AI responses

## Voice System

* 🔊 Edge TTS voice synthesis
* 💬 Natural conversational responses
* ⚡ Low-latency response generation

## Backend

* ☁️ Supabase Authentication
* ☁️ Supabase Database
* 🔐 Session Management
* 🗃️ Persistent knowledge storage

---

# 🛠️ Tech Stack

## Backend

* Python
* Flask
* Flask-CORS

## Artificial Intelligence

* OpenAI Compatible APIs
* Sentence Transformers
* HuggingFace Transformers
* PyTorch

## Retrieval System

* Retrieval-Augmented Generation (RAG)
* ChromaDB
* Embedding Cache

## Database

* Supabase

## Voice

* Microsoft Edge TTS

## Frontend

* HTML5
* CSS3
* JavaScript

## Deployment

* Docker
* Docker Compose
* Self-Hosted Linux Server
* Nginx Reverse Proxy
* HTTPS (SSL)

---

# 📂 Project Structure

```text
RNGPITAI/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── embedding_cache.db
│
├── data/
│   ├── main_data.md
│   ├── md-data/
│   └── knowledge files
│
├── static/
│   ├── images/
│   ├── icons/
│   ├── css/
│   └── js/
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── admin.html
│   └── ...
│
└── README.md
```

---

# 🧠 System Architecture

```text
                    Users
                      │
                      ▼
               Flask Web Server
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
   Authentication            AI Pipeline
    (Supabase)                 (RAG)
                                    │
                        Sentence Transformers
                                    │
                              ChromaDB
                                    │
                     Institution Knowledge Base
                                    │
                          AI Response Generation
                                    │
                         Edge TTS Voice Output
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/RNGPITAI.git

cd RNGPITAI
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Environment Variables

Create a `.env` file.

```env
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key

OPENAI_API_KEY=your_api_key

MODEL_NAME=your_model_name
```

---

## Run the Application

```bash
python app.py
```

Open your browser:

```
http://127.0.0.1:5000
```

---

# 🎯 Future Improvements

* 🎙️ Real-time voice conversations
* 🧠 Long-term conversational memory
* 🤝 Multi-agent collaboration
* 📊 Administrative analytics dashboard
* 📈 Usage statistics
* 🔄 Automatic knowledge synchronization
* 🌍 Multi-language support
* 🖼️ OCR document ingestion
* 📱 Mobile application
* ⚡ Streaming AI responses

---

# 💡 Why Self-Hosting?

Rather than deploying on managed cloud platforms, I chose to operate RNGPIT AI on infrastructure that I maintain personally.

This provides:

* Complete ownership of the deployment
* Full control over the software stack
* Flexible AI model integration
* Better understanding of production DevOps
* Independent infrastructure management
* End-to-end responsibility for uptime, monitoring, maintenance, and updates

This project demonstrates not only AI development, but also the ability to deploy, operate, and maintain a real-world production system.

---

# 📄 License

This project is licensed under the **MIT License**.

---

# 👨‍💻 Author

**Shis Maheta**

🏆 National-Level Hackathon Winner
🤖 AI Developer
💻 Full Stack Developer
☁️ Self-Hosted Infrastructure Enthusiast

---

# ⭐ Support

If you found this project useful or interesting, consider giving it a **⭐ Star** on GitHub. It helps others discover the project and supports continued development.

---

> **Note:** This repository showcases both AI engineering and production infrastructure management. From developing the RAG pipeline and semantic search system to deploying and maintaining the application on self-hosted hardware, every stage of the software lifecycle has been designed and managed independently.
