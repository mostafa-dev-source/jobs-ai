# Jobs AI — Arabic Job Search RAG

An Arabic-first Retrieval-Augmented Generation (RAG) system that enables users to search job postings through natural language questions and receive grounded answers with verifiable source references.

Developed as part of a Research Assistant assignment for the Arabic Language Technologies Group at Qatar Computing Research Institute (QCRI).

## Overview

Jobs AI processes real-world job postings collected from [Sabbar](https://sabbar.com/ar/jobs/) and combines multilingual semantic search, metadata filtering, cross-encoder reranking, and local language model generation.

The system supports Arabic and English queries without requiring paid APIs or external LLM services.

## Key Features

- Automated job data collection from Sabbar.
- Arabic text cleaning and normalization.
- Structured metadata extraction.
- Salary recovery from unstructured descriptions.
- Multilingual semantic search.
- Metadata-based filtering.
- Cross-encoder reranking.
- Natural language answer generation using a local LLM.
- Source citation validation.
- Interactive Streamlit interface.
- Automated testing and retrieval evaluation.

## System Architecture

```mermaid
flowchart TD
    A[Sabbar Website] --> B[Data Collection]
    B --> C[Data Cleaning]
    C --> D[Metadata Extraction]
    D --> E[Text Chunking]
    E --> F[Multilingual Embeddings]
    F --> G[FAISS Vector Store]
    H[User Query] --> I[Query Processing]
    I --> J[Retrieval and Metadata Filtering]
    G --> J
    J --> K[Cross-Encoder Reranking]
    K --> L[Context Construction]
    L --> M[Local LLM - Ollama]
    M --> N[Citation Validation]
    N --> O[Answer and Source References]
```

## Dataset

The dataset was collected from publicly accessible job postings on Sabbar.

| Metric                             | Value |
| ---------------------------------- | ----: |
| Job postings collected             |   199 |
| Failed collection requests         |     1 |
| Generated text chunks              |   711 |
| Embedding dimensions               |   768 |
| Extracted metadata fields          |    23 |
| Jobs with extracted salary amounts |    68 |

The dataset contains Arabic and English job descriptions across multiple professional fields and locations in Saudi Arabia.

## Data Collection

Job URLs are discovered through the website's XML sitemap.

Information is extracted from two complementary sources:

- Structured JSON-LD job postings.
- Additional information available in the HTML job pages.

Raw data is preserved separately from processed data to maintain traceability and support reproducibility.

Each job record includes its original source URL.

## Data Cleaning and Metadata Extraction

The preprocessing pipeline performs:

- HTML tag removal.
- Whitespace normalization.
- Missing-value analysis.
- Duplicate detection.
- Nested JSON flattening.
- Arabic numerical normalization.
- Metadata consolidation across different source fields.
- Salary extraction from explicit textual mentions.

Missing information is preserved rather than replaced with unsupported assumptions.

The extracted metadata includes:

| Category        | Extracted information                                                                      |
| --------------- | ------------------------------------------------------------------------------------------ |
| Job information | Title, description, identifier                                                             |
| Organization    | Company name, company description                                                          |
| Location        | Country, city, location                                                                    |
| Employment      | Contract type, workplace type                                                              |
| Compensation    | Salary amount, currency, period, source                                                    |
| Experience      | Minimum and maximum experience                                                             |
| Requirements    | Nationality restrictions, English proficiency, social insurance and workplace requirements |
| Dates           | Publication and expiration dates                                                           |
| References      | Original job URL                                                                           |

## Retrieval-Augmented Generation

### Chunking

Job descriptions are divided using `RecursiveCharacterTextSplitter`.

- Chunk size: 800 characters
- Chunk overlap: 100 characters
- Total chunks: 711

Each chunk retains its associated job metadata and unique identifier.

### Embeddings

The system uses `intfloat/multilingual-e5-base` to generate normalized, 768-dimensional embeddings for Arabic and English text.

### Vector Search

FAISS provides efficient similarity-based retrieval across the indexed job descriptions.

### Query Processing

Natural language queries are analyzed to identify the main search subject and relevant constraints, including:

- Location
- Employment type
- Remote or on-site work
- Salary requirements
- Experience requirements

Structured filters are applied alongside semantic retrieval.

### Reranking

The `BAAI/bge-reranker-v2-m3` cross-encoder reranks retrieved candidates to improve contextual relevance.

Duplicate job results are removed, and insufficiently relevant candidates are rejected.

### Answer Generation

The system uses `Qwen2.5:3B` through Ollama for local answer generation.

Answers are generated from retrieved job context rather than unrestricted model knowledge.

Citation validation and a retrieval-based fallback help ensure that users receive source-backed results when reliable generation is unsuccessful.

## User Interface

The Streamlit interface allows users to:

- Search using natural Arabic or English questions.
- View generated answers.
- Review structured job information.
- Explore job descriptions and requirements.
- Verify answers through original job posting references.

## Example Queries

- أبحث عن وظيفة مهندس برمجيات في الرياض
- هل توجد وظائف عن بعد؟
- أبحث عن وظيفة بدون خبرة
- أريد وظيفة براتب أكثر من ١٠٠٠٠ ريال
- أبحث عن عمل في مجال الهندسة المعمارية في الرياض
- ما المؤهلات المطلوبة لوظيفة مساعد طبيب جراحي؟

## Evaluation

The retrieval system was evaluated using 30 queries covering exact job titles, cross-lingual searches, semantic searches, location constraints, and unsupported requests.

| Metric                         |            Result |
| ------------------------------ | ----------------: |
| Evaluation queries             |                30 |
| Known-target queries           |                26 |
| Successfully retrieved targets |                23 |
| Hit\@5                         |             88.5% |
| MRR\@5                         |             0.885 |
| No-match rejection             |        100% (4/4) |
| Metadata validation            | 100% (3/3 checks) |

Hit\@5 measures whether the expected job appears among the first five retrieved results.

MRR\@5 measures how highly the expected job is ranked.

These results represent performance on the selected evaluation dataset rather than general accuracy across all possible job queries.

## Testing

Automated tests cover:

- Arabic text normalization.
- Arabic numerical handling.
- Complex natural language queries.
- Metadata filtering.
- Salary and experience constraints.
- Retrieval relevance and duplicate prevention.
- Citation consistency.
- Invalid model responses.
- Missing information handling.

Run the tests using:

```bash
python -m pytest tests/ -v
```

## Technology Stack

| Component            | Technology               |
| -------------------- | ------------------------ |
| Programming language | Python                   |
| Data collection      | Requests, BeautifulSoup  |
| Data processing      | Pandas, NumPy            |
| Chunking             | LangChain Text Splitters |
| Embeddings           | Multilingual E5 Base     |
| Vector indexing      | FAISS                    |
| Reranking            | BGE Reranker v2 M3       |
| Language model       | Qwen2.5:3B               |
| Local inference      | Ollama                   |
| User interface       | Streamlit                |
| Testing              | Pytest                   |
| Experimentation      | Jupyter Notebook         |

## Project Structure

```text
jobs.ai/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── __init__.py
│   ├── download.py
│   └── data_collection.py
├── evaluation/
├── tests/
│   ├── test_generation.py
│   ├── test_metadata.py
│   └── test_retrieval.py
├── vector_store/
│   ├── jobs.faiss
│   └── chunks.json
├── app.py
├── job_search.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Reproduction

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows using Git Bash:

```bash
source .venv/Scripts/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Collect the dataset

```bash
python src/data_collection.py
```

### 4. Process and index the dataset

Open `job_search.ipynb`, select the project environment as the notebook kernel, and execute all cells sequentially.

This performs data exploration, cleaning, metadata extraction, chunking, embedding generation, and vector store construction.

### 5. Prepare Ollama

Install [Ollama](https://ollama.com/) and download the required language model:

```bash
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running.

### 6. Launch the application

```bash
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Data Management and Reproducibility

Raw datasets, processed datasets, generated vector stores, virtual environments, and temporary files are excluded from version control through `.gitignore`.

The collection scripts and notebook provide the necessary workflow to regenerate these artifacts.

Because Sabbar is a dynamic website, newly collected job postings and evaluation results may differ from the original experiment.

The system reports missing information explicitly and does not guarantee that previously collected job advertisements remain active.

## Author

**Mostafa Bayram**

AI Engineer

[GitHub](https://github.com/mostafa-dev-source)
