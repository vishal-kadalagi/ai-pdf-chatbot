# AI PDF Chatbot

A lightweight RAG (Retrieval-Augmented Generation) application that ingests PDF documents and enables querying via LLMs.

## Free Usage Instructions

To use this application without incurring OpenAI costs:

1. Get a free HuggingFace account at [huggingface.co](https://huggingface.co)
2. Create an API token in your HuggingFace account settings
3. Copy `.env.example` to `.env`:
   ```
   cp .env.example .env
   ```
4. Add your HuggingFace API token to the `.env` file:
   ```
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_token_here
   ```

## Optional OpenAI Usage

If you prefer to use OpenAI (requires API key and may incur costs):

1. Get an OpenAI API key from [platform.openai.com](https://platform.openai.com)
2. Add your OpenAI API key to the `.env` file:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

## How It Works

1. Upload PDF documents
2. The app extracts text and creates embeddings using free models
3. Ask questions about your documents
4. Get AI-powered answers based on your PDF content