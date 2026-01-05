# Multi-Modal RAG System

A sophisticated Retrieval Augmented Generation (RAG) system that processes both text and images from PDF documents, enabling intelligent question-answering over multimodal content.

## 🚀 Features

- **Multimodal Document Processing**: Extracts and processes both text and images from PDF documents
- **Semantic Chunking**: Uses ML-based layout detection (`hi_res` strategy) to intelligently chunk documents by semantic elements
- **Image Understanding**: Automatically summarizes charts, graphs, and images using GPT-4o-mini vision capabilities
- **Dual Query Modes**: 
  - Text-based queries
  - Image-based queries (upload an image to find similar content)
- **Vector Search**: Leverages ChromaDB with OpenAI embeddings for efficient semantic search
- **Comprehensive Evaluation**: Built-in evaluation framework with BLEU, ROUGE, and cosine similarity metrics
- **Interactive UI**: Streamlit-based web interface for easy interaction

## 📋 Prerequisites

- Python 3.8+
- OpenAI API key
- Required system dependencies for PDF processing (see installation)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Asim-Iqbal-Khan/Multi-Modal-RAG-System.git
   cd Multi-Modal-RAG-System
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

5. **Prepare your documents**
   - Create a `data/` directory
   - Place your PDF files in the `data/` directory

## 📖 Usage

### 1. Ingest Documents

Process PDFs and create the vector database:

```bash
python ingest.py
```

This will:
- Extract text and images from PDFs in the `data/` directory
- Generate semantic summaries of images using GPT-4o-mini
- Create embeddings and store them in ChromaDB
- Save the vector database to `chroma_db/`

### 2. Run the Web Interface

Launch the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### 3. Evaluate the System

Run the evaluation script to assess system performance:

```bash
python evaluate_detailed.py
```

This evaluates the system on predefined test cases and reports:
- Mean latency
- Retrieval precision
- BLEU scores
- ROUGE-L scores
- Semantic similarity (cosine similarity)

## 🏗️ Architecture

### Document Processing Pipeline

1. **PDF Loading**: Uses `UnstructuredPDFLoader` with `hi_res` strategy for advanced layout detection
2. **Semantic Chunking**: Documents are split into semantic elements (titles, paragraphs, tables, images)
3. **Image Processing**: Images are extracted and summarized using vision models
4. **Embedding Generation**: Text and image summaries are embedded using `text-embedding-3-small` (1536 dimensions)
5. **Vector Storage**: Embeddings are stored in ChromaDB for efficient retrieval

### Retrieval & Generation

1. **Query Processing**: User queries (text or image) are processed
2. **Semantic Search**: Top-k relevant chunks are retrieved using cosine similarity
3. **Context Assembly**: Retrieved chunks are assembled with metadata
4. **Answer Generation**: GPT-4o-mini generates answers based on retrieved context

## 📊 Technical Details

- **Embedding Model**: `text-embedding-3-small` (1536 dimensions)
- **LLM**: GPT-4o-mini (for cost efficiency)
- **Chunking Strategy**: Semantic element detection (variable chunk sizes)
- **Vector Database**: ChromaDB
- **Retrieval**: Top-k retrieval (default k=10 for app, k=4 for evaluation)

## 📁 Project Structure

```
Multi-Modal-RAG-System/
├── app.py                 # Streamlit web interface
├── ingest.py              # Document ingestion script
├── evaluate_detailed.py   # Evaluation framework
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── README.md             # This file
├── data/                  # PDF documents (not included in repo)
├── chroma_db/            # Vector database (generated, not included)
├── extracted_images/     # Extracted images (generated, not included)
└── figures/              # Processed figures (generated, not included)
```

## 🔧 Configuration

Key configuration options in the code:

- **DB_PATH**: Location of ChromaDB (default: `./chroma_db`)
- **DATA_FOLDER**: Location of PDF files (default: `./data`)
- **Retrieval k**: Number of chunks to retrieve (default: 10 in app, 4 in evaluation)
- **Embedding Model**: `text-embedding-3-small`
- **LLM Model**: `gpt-4o-mini`

## 📝 Notes

- The system uses semantic element detection rather than fixed-size chunking, preserving document structure
- Image summaries are generated using GPT-4o-mini's vision capabilities
- The evaluation framework includes ground truth data for testing
- ChromaDB metadata is filtered to ensure compatibility

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Built with [LangChain](https://www.langchain.com/)
- Uses [ChromaDB](https://www.trychroma.com/) for vector storage
- Powered by [OpenAI](https://openai.com/) embeddings and models
- PDF processing via [Unstructured](https://www.unstructured.io/)

