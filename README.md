# 🔬 Research PDF Platform

> **AI-Powered Multi-Document Research Assistant** — Upload PDFs, Chat with AI, Compare Papers, Generate Summaries & More!

![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-121212?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq_Llama_3.3-F55036?style=for-the-badge)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Multi-PDF Upload** | Upload multiple research papers |
| 💬 **AI Chat** | Chat with your documents using Llama 3.3 |
| 📊 **Smart Summaries** | TL;DR, Executive, Full Analysis modes |
| 🔄 **Compare Documents** | Side-by-side paper comparison |
| 📚 **Citation Extraction** | Auto-extract references |
| 📖 **APA Bibliography** | Generate formatted citations |
| 🧠 **Mind Maps** | Visual concept mapping |
| 📽️ **Slide Generation** | Create presentations from papers |
| 📥 **PDF Export** | Export notes as PDF |

---

## 🛠️ Tech Stack

- **Backend:** FastAPI, Python 3.10+
- **AI/ML:** LangChain, Groq (Llama 3.3 70B)
- **Vector DB:** ChromaDB
- **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
- **Frontend:** Vanilla HTML/CSS/JS (Premium UI)
- **PDF Processing:** PyPDF, FPDF2

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/asfand-yar/research-pdf-platform.git
cd research-pdf-platform

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
# Add your GROQ_API_KEY in .env

# Run the server
python server.py
```

Open **http://localhost:8000** in your browser!

---

## 📸 Screenshots

> *Coming soon*

---

## 🔑 Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Your Groq API key ([Get free key](https://console.groq.com)) |

---

## 📁 Project Structure

```
research-pdf-platform/
├── server.py           # FastAPI backend
├── premium-ui.html     # Frontend UI
├── requirements.txt    # Dependencies
├── .env.example        # Environment template
└── uploads/            # Uploaded PDFs (gitignored)
```

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 👨‍💻 Author

**Asfand Yar** — ML Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/asfand-yar)
[![GitHub](https://img.shields.io/badge/GitHub-171515?style=flat&logo=github&logoColor=white)](https://github.com/asfand-yar)

---

## 📄 License

MIT License — feel free to use this project!
