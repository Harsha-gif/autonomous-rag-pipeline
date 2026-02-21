# Autonomous RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) system that autonomously scrapes unstructured web data, processes it into a local vector database, and uses a quantized Small Language Model (SLM) to extract targeted business insights. This project was built to demonstrate a complete, cost-effective Data Science workflow for handling unstructured data without relying on expensive, closed-source APIs (like OpenAI). It handles the entire lifecycle: from raw HTML extraction to semantic search and localized LLM inference.

# Tech Stack
* **ETL & Web Scraping:** `LangChain`, `BeautifulSoup4`
* **Embeddings:** `Sentence-Transformers` (`all-MiniLM-L6-v2`)
* **Vector Database:** `FAISS` (CPU-optimized local vector store)
* **Language Model (SLM):** `Qwen2.5-3B-Instruct`
* **Optimization:** `bitsandbytes`, `accelerate` (4-bit Quantization for low-VRAM environments)

# Core Features
1. **Unstructured Data Ingestion (ETL):** Targets specific web URLs, parses the DOM to extract meaningful paragraph text, and filters out UI noise.
2. **Semantic Chunking:** Uses recursive character splitting to maintain context boundaries in the text.
3. **Local Vectorization:** Embeds text chunks locally, ensuring data privacy and zero API latency.
4. **Quantized Inference:** Runs a 3-billion parameter model on a free-tier GPU (15GB VRAM) using 4-bit quantization, proving the viability of edge-capable AI.
5. **Grounded Generation:** Employs strict system prompting within a LangChain pipeline to prevent model hallucination, forcing answers to rely strictly on the retrieved context.

# How to Run (Google Colab)
This project is designed to be executed in a Google Colab environment using a free T4 GPU.
1. Open the `web_rag_pipeline.ipynb` notebook in Google Colab.
2. Change the Runtime type to **T4 GPU**.
3. Run all cells sequentially. The script will install dependencies, scrape the target URL, build the FAISS index, and execute the test query.

# Future Improvements
* **Multi-Source Ingestion:** Expand the `WebBaseLoader` to handle PDFs and internal documentation.
* **Agentic Routing:** Implement `LangGraph` or `SmolAgents` to allow the system to decide *which* vector store to search based on the user's query.
* **Output Parsing:** Integrate `Pydantic` to force the SLM to return data in strict JSON formats for downstream database integration.
