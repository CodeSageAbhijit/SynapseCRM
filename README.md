# SynapseCRM

SynapseCRM is an AI-powered Customer Relationship Management (CRM) assistant designed specifically for medical sales representatives. Instead of manually filling out tedious forms, sales reps can simply chat with the SynapseCRM Assistant in natural language to log their meetings, calls, and emails with Healthcare Professionals (HCPs). 

The AI intelligently classifies the user's intent, understands conversation history, and automatically extracts structured CRM data (such as HCP Name, Date, Interaction Type, Topics Discussed, Sentiment, and Follow-up Actions) from free-flowing text.

## Features

- **Natural Language Logging:** Describe your meetings conversationally and let the AI fill out the CRM fields.
- **Context-Aware Chat:** The assistant remembers previous messages in the current session, allowing for multi-turn conversations and corrections.
- **Intent Classification:** The AI accurately distinguishes between general chat ("How do I use this?"), help requests, and actual interaction logging.
- **Auto-Extraction:** Automatically extracts fields like HCP Name, Date, Time, Attendees, Topics, Materials Shared, Samples Distributed, Sentiment, and Outcomes.
- **Easy Reset:** Intuitive UI with a "Clear Chat" functionality to start fresh interactions.

---

## Prerequisites

Before you begin, ensure you have the following installed:
- **Node.js** (v18 or higher) for the frontend.
- **Python** (v3.9 or higher) for the backend.
- **Groq API Key**: This application uses ChatGroq (LLaMA 3.1) for intelligent processing. You can get an API key from [Groq](https://wow.groq.com/).

---

## Installation & Setup

### 1. Backend Setup (FastAPI & LangGraph)

1. Open a terminal and navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment:
   - **Windows:**
     ```bash
     .venv\Scripts\activate
     ```
   - **Mac/Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure your requirements include `fastapi`, `uvicorn`, `langgraph`, `langchain-groq`, `pydantic`, etc.)*

5. Set up your Environment Variables:
   Create a `.env` file in the `backend` directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=llama-3.1-8b-instant
   ```

6. Start the FastAPI server:
   ```bash
   python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```

### 2. Frontend Setup (React + Vite)

1. Open a new terminal and navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Install the necessary NPM packages:
   ```bash
   npm install
   ```

3. Set up Frontend Environment Variables (Optional but recommended):
   If you have a `.env` file in your frontend, ensure it points to the backend URL (e.g., `VITE_API_URL=http://localhost:8000`).

4. Start the frontend development server:
   ```bash
   npm run dev
   ```

---

## How to Use

1. **Open the App:** Navigate to `http://localhost:5175` (or the port specified by Vite) in your web browser.
2. **General Help:** In the chat window, you can ask general questions like *"How do I use this app?"* to get familiar with the system.
3. **Log an Interaction:** Type a natural summary of your meeting. For example:
   > *"I had a meeting with Dr. Smith this morning. We discussed the efficacy of Product X and I left him some brochures. The tone was very positive and we agreed to follow up next week."*
4. **Review Extracted Data:** The AI will respond confirming the input, and the extracted data fields will populate in the CRM data panel.
5. **Add Context:** If you forgot to mention something (e.g., *"I also gave him 5 samples"*), just send another message. The AI remembers the context and will update the fields accordingly.
6. **Clear Chat:** Once you are done logging a specific event, use the "Clear Chat" button to reset the context and start logging your next interaction.

---

## Technology Stack

- **Frontend:** React, Redux Toolkit, TypeScript, Vite, TailwindCSS
- **Backend:** Python, FastAPI, Uvicorn
- **AI / LLM:** LangGraph, LangChain, ChatGroq (`llama-3.1-8b-instant`), Pydantic (for structured data extraction)
