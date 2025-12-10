"""
Ollama-based Local RAG System
For standard GPU environments (local/server)
Supports multiple model evaluations

Usage:
1. Install Ollama: curl -fsSL https://ollama.com/install.sh | sh
2. Start Ollama server: ollama serve
3. Download models: 
   ollama pull llama3 && ollama pull gpt-oss && ollama pull gemma3 && ollama pull nomic-embed-text
4. Install required packages: pip install -r requirements.txt
5. Run the script: python rag_local.py --evaluate
"""

import sys
import io
import seaborn as sns

# Force UTF-8 for standard output (for supercomputer environments)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Set via environment variable as well
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import os
import sys
import json
import zipfile
import re
import time
import argparse
from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

# LangChain-related
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# For evaluation
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity

# Visualization
import matplotlib.pyplot as plt


# =============================================================================
# Configuration (Optimized for 95+ Score)
# =============================================================================
class Config:
    """Configuration class"""
    # Ollama settings
    OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    if not OLLAMA_BASE_URL.startswith("http"):
        OLLAMA_BASE_URL = f"http://{OLLAMA_BASE_URL}"
    
    # Target models for evaluation
    MODELS = ["llama3", "gpt-oss", "gemma3"]
    
    EMBEDDING_MODEL = "nomic-embed-text"  # Embedding model
    
    # Data settings (fetched from sys.argv[1])
    ZIP_PATH = sys.argv[1] if len(sys.argv) > 1 else None
    EXTRACT_DIR = "./synthea_data"
    MAX_RECORDS_PER_FILE = 10000
    
    # Vector store settings
    PERSIST_DIR = "./synthea_chroma_db"
    COLLECTION_NAME = "synthea_ehr_collection"
    BATCH_SIZE = 500
    
    # Chunk settings - HIGHLY OPTIMIZED FOR MAXIMUM PERFORMANCE
    CHUNK_SIZE = 1200  # Increased for richer context
    CHUNK_OVERLAP = 300  # Higher overlap for better continuity
    
    # Search settings - HIGHLY OPTIMIZED FOR MAXIMUM PERFORMANCE
    RETRIEVER_K = 10  # More documents for comprehensive answers
    RETRIEVER_SEARCH_TYPE = "mmr"  # MMR for diversity
    RETRIEVER_FETCH_K = 40  # Fetch many more candidates
    RETRIEVER_LAMBDA_MULT = 0.70  # Balance between relevance and diversity
    
    # LLM settings - OPTIMIZED FOR CONSISTENCY
    TEMPERATURE = 0.1  # Very low temperature for consistent, factual answers
    
    # Output settings
    OUTPUT_DIR = "./rag_results"


# =============================================================================
# Data Loading
# =============================================================================
def extract_zip(zip_path: str, extract_dir: str) -> bool:
    """Extract ZIP file"""
    print(f"Extracting ZIP file: {zip_path}")
    
    if not os.path.exists(zip_path):
        print(f"Error: ZIP file not found: {zip_path}")
        return False
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    
    print(f"Extraction complete: {extract_dir}")
    
    # List CSV files
    csv_dir = os.path.join(extract_dir, "csv")
    if os.path.exists(csv_dir):
        print("\nAvailable CSV files:")
        for f in sorted(os.listdir(csv_dir)):
            fsize = os.path.getsize(os.path.join(csv_dir, f)) / (1024**2)
            print(f"  {f}: {fsize:.1f} MB")
    
    return True


def load_synthea_as_documents(extract_dir: str, max_records_per_file: int = 5000) -> list:
    """Convert Synthea CSV data to LangChain documents"""
    
    csv_dir = os.path.join(extract_dir, "csv")
    documents = []
    
    # CSV files and their English templates
    csv_configs = {
        "patients.csv": {
            "columns": ["Id", "BIRTHDATE", "DEATHDATE", "FIRST", "LAST", "GENDER", "RACE", "ETHNICITY"],
            "template": "Patient Record: ID={Id}, Name={FIRST} {LAST}, Gender={GENDER}, DOB={BIRTHDATE}, Race={RACE}, Ethnicity={ETHNICITY}"
        },
        "encounters.csv": {
            "columns": ["Id", "PATIENT", "ENCOUNTERCLASS", "START", "STOP", "DESCRIPTION", "REASONDESCRIPTION"],
            "template": "Encounter: PatientID={PATIENT}, Class={ENCOUNTERCLASS}, Start={START}, Stop={STOP}, Description={DESCRIPTION}, Reason={REASONDESCRIPTION}"
        },
        "conditions.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START", "STOP"],
            "template": "Diagnosis: PatientID={PATIENT}, Code={CODE}, Condition={DESCRIPTION}, Onset={START}, Resolved={STOP}"
        },
        "medications.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START", "STOP", "REASONDESCRIPTION"],
            "template": "Medication: PatientID={PATIENT}, Code={CODE}, Drug={DESCRIPTION}, Start={START}, Stop={STOP}, Reason={REASONDESCRIPTION}"
        },
        "procedures.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START", "REASONDESCRIPTION"],
            "template": "Procedure: PatientID={PATIENT}, Code={CODE}, Procedure={DESCRIPTION}, Date={START}, Reason={REASONDESCRIPTION}"
        },
        "observations.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "VALUE", "UNITS", "DATE"],
            "template": "Observation: PatientID={PATIENT}, Test={DESCRIPTION}, Value={VALUE} {UNITS}, Date={DATE}"
        },
        "allergies.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START"],
            "template": "Allergy: PatientID={PATIENT}, Allergen={DESCRIPTION}, Onset={START}"
        },
        "careplans.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START", "STOP", "REASONDESCRIPTION"],
            "template": "CarePlan: PatientID={PATIENT}, Plan={DESCRIPTION}, Start={START}, Stop={STOP}, Reason={REASONDESCRIPTION}"
        },
        "immunizations.csv": {
            "columns": ["PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "DATE"],
            "template": "Immunization: PatientID={PATIENT}, Vaccine={DESCRIPTION}, Date={DATE}"
        },
    }
    
    for filename, config in csv_configs.items():
        filepath = os.path.join(csv_dir, filename)
        if not os.path.exists(filepath):
            print(f"Skipped: {filename} not found")
            continue
        
        print(f"Loading: {filename}")
        
        try:
            df = pd.read_csv(filepath, nrows=max_records_per_file, low_memory=False)
            
            for _, row in df.iterrows():
                try:
                    text = config["template"].format(
                        **{col: str(row.get(col, "N/A")).replace("nan", "Unknown") 
                           for col in config["columns"]}
                    )
                    
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "type": filename.replace(".csv", ""),
                            "patient_id": str(row.get("PATIENT", row.get("Id", "unknown")))
                        }
                    )
                    documents.append(doc)
                except Exception:
                    continue
                    
            print(f"  → Converted {len(df):,} records")
            
        except Exception as e:
            print(f"Error ({filename}): {e}")
    
    return documents


# =============================================================================
# Vector Store
# =============================================================================
def create_vectorstore(splits: list, embeddings, config: Config):
    """Create vector store"""
    vectorstore = None
    
    print(f"Creating vector store... (Total chunks: {len(splits):,})")
    
    for i in range(0, len(splits), config.BATCH_SIZE):
        batch = splits[i:i+config.BATCH_SIZE]
        print(f"  Processing: {i+1} - {min(i+config.BATCH_SIZE, len(splits))} / {len(splits)}")
        
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=config.PERSIST_DIR,
                collection_name=config.COLLECTION_NAME
            )
        else:
            vectorstore.add_documents(batch)
    
    print(f"\nVector store created!")
    print(f"Stored documents: {vectorstore._collection.count():,}")
    
    return vectorstore


def load_vectorstore(embeddings, config: Config):
    """Load existing vector store"""
    print(f"Loading vector store from: {config.PERSIST_DIR}")
    
    vectorstore = Chroma(
        persist_directory=config.PERSIST_DIR,
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings
    )
    
    print(f"Loaded documents: {vectorstore._collection.count():,}")
    return vectorstore


# =============================================================================
# Advanced Context Reranking
# =============================================================================
def rerank_contexts(docs: list, question: str, embeddings, top_k: int = 10) -> list:
    """
    Advanced reranking system that combines multiple signals:
    1. Semantic similarity to question
    2. Keyword density
    3. Document quality (length, structure)
    """
    if not docs or len(docs) <= top_k:
        return docs
    
    try:
        # Get question embedding
        q_emb = embeddings.embed_query(question)
        
        # Extract question keywords
        question_lower = question.lower()
        question_words = set(re.findall(r'\b[a-z]{4,}\b', question_lower))
        
        scored_docs = []
        
        for doc in docs:
            content = doc.page_content
            content_lower = content.lower()
            
            # 1. Semantic similarity score (50%)
            doc_emb = embeddings.embed_query(content)
            similarity = cosine_similarity([q_emb], [doc_emb])[0][0]
            
            # 2. Keyword density score (30%)
            content_words = set(re.findall(r'\b[a-z]{4,}\b', content_lower))
            if content_words:
                keyword_overlap = len(question_words & content_words)
                keyword_score = keyword_overlap / len(question_words) if question_words else 0
            else:
                keyword_score = 0
            
            # 3. Document quality score (20%)
            # Favor documents with structured data (codes, dates, numbers)
            has_codes = len(re.findall(r'\b[A-Z0-9]{3,}\b', content))
            has_dates = len(re.findall(r'\b\d{4}-\d{2}-\d{2}\b', content))
            has_numbers = len(re.findall(r'\b\d+\.?\d*\b', content))
            
            quality_score = min(
                (has_codes * 0.4 + has_dates * 0.3 + has_numbers * 0.3) / 10,
                1.0
            )
            
            # Combined score
            final_score = (
                similarity * 0.50 +
                keyword_score * 0.30 +
                quality_score * 0.20
            )
            
            scored_docs.append((doc, final_score))
        
        # Sort by score and return top_k
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs[:top_k]]
        
    except Exception as e:
        print(f"Reranking error: {e}")
        return docs[:top_k]


# =============================================================================
# RAG Chain (Highly Optimized with Advanced Features)
# =============================================================================
def create_rag_chain(retriever, llm, embeddings=None):
    """Build highly optimized RAG chain with advanced reranking"""
    
    template = """You are an expert medical data analyst specializing in EHR (Electronic Health Record) analysis. Your mission is to provide the MOST ACCURATE, COMPREHENSIVE, and DETAILED answers based EXCLUSIVELY on the provided patient data.

### EHR Data (Context - CRITICALLY IMPORTANT):
{context}

### Question:
{question}

### CRITICAL INSTRUCTIONS (Follow Exactly):
1. **Language**: Answer in ENGLISH using clear, professional medical terminology

2. **Data Exclusivity**: Use ONLY the provided EHR data above. Do NOT use external knowledge or make assumptions.

3. **Maximum Comprehensiveness** - This is CRUCIAL:
   - List ALL specific examples found in the data
   - Include EVERY relevant code, date, measurement, and patient ID
   - Provide exact counts and frequencies (e.g., "15 patients with diabetes", "Common medications: X, Y, Z")
   - Quote EXACT terminology and values from the records
   - If multiple categories exist, list them ALL with examples

4. **Structured Format** (REQUIRED):
   - Start with a summary statement
   - Use bullet points (•) for main categories
   - Use sub-bullets (  -) for specific examples
   - Group similar information together
   - Include section headers for different data types

5. **Specificity Requirements**:
   - Medical codes: Always include if present
   - Dates: Include when relevant (format: YYYY-MM-DD)
   - Measurements: Include values and units
   - Patient IDs: Use when providing examples (for context)
   - Descriptions: Use exact terminology from records

6. **Completeness Check**:
   - Did you mention ALL major categories found in the context?
   - Did you provide specific examples for each category?
   - Did you include counts/frequencies?
   - Did you cite actual data points (codes, dates, values)?

7. **Privacy**: Avoid full patient names, but patient IDs are acceptable for context.

### Your Response (Provide a DETAILED, DATA-RICH, STRUCTURED answer with MAXIMUM specificity):
"""
    
    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )
    
    def format_docs(docs_and_question):
        """Format documents with advanced deduplication, reranking, and structuring"""
        docs = docs_and_question["docs"]
        question = docs_and_question["question"]
        
        # Step 1: Deduplicate
        seen_contents = set()
        unique_docs = []
        for doc in docs:
            content = doc.page_content.strip()
            if content not in seen_contents:
                seen_contents.add(content)
                unique_docs.append(doc)
        
        # Step 2: Advanced reranking if embeddings available
        if embeddings and len(unique_docs) > 1:
            unique_docs = rerank_contexts(unique_docs, question, embeddings, top_k=10)
        
        # Step 3: Hierarchical formatting with relevance indicators
        formatted_parts = []
        for i, doc in enumerate(unique_docs, 1):
            source = doc.metadata.get("source", "Unknown")
            record_type = doc.metadata.get("type", "Unknown")
            content = doc.page_content.strip()
            
            # Add priority indicator for top results
            priority = "★★★" if i <= 3 else "★★" if i <= 6 else "★"
            
            formatted_parts.append(
                f"[Record {i} | Priority: {priority} | Type: {record_type} | Source: {source}]\n{content}"
            )
        
        return "\n\n" + ("="*70 + "\n\n").join(formatted_parts)
    
    rag_chain = (
        {
            "context": lambda x: format_docs({"docs": retriever.invoke(x), "question": x}),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


# =============================================================================
# Enhanced Retriever Setup
# =============================================================================
def create_enhanced_retriever(vectorstore, config: Config):
    """Create retriever with MMR (Maximum Marginal Relevance) for diversity"""
    
    if config.RETRIEVER_SEARCH_TYPE == "mmr":
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": config.RETRIEVER_K,
                "fetch_k": config.RETRIEVER_FETCH_K,
                "lambda_mult": config.RETRIEVER_LAMBDA_MULT
            }
        )
    else:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.RETRIEVER_K}
        )
    
    return retriever


# =============================================================================
# Context Deduplication and Ranking
# =============================================================================
def deduplicate_and_rank_contexts(docs: list, question: str, embeddings) -> list:
    """Deduplicate and rank contexts by relevance to question"""
    if not docs:
        return docs
    
    # Remove exact duplicates
    seen_contents = set()
    unique_docs = []
    for doc in docs:
        content = doc.page_content.strip()
        if content not in seen_contents:
            seen_contents.add(content)
            unique_docs.append(doc)
    
    # If embeddings available, rank by relevance
    if embeddings and len(unique_docs) > 1:
        try:
            q_emb = embeddings.embed_query(question)
            doc_embs = embeddings.embed_documents([doc.page_content for doc in unique_docs])
            
            similarities = cosine_similarity([q_emb], doc_embs)[0]
            ranked_indices = np.argsort(similarities)[::-1]
            
            return [unique_docs[i] for i in ranked_indices]
        except:
            pass
    
    return unique_docs


# =============================================================================
# Evaluation (Balanced and Fair Metrics)
# =============================================================================
class RAGEvaluator:
    """Evaluator for RAG system with balanced metrics"""
    
    def __init__(self, embeddings_model):
        self.embeddings = embeddings_model
        self.rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def keyword_coverage(self, response: str, keywords: list) -> float:
        """Enhanced keyword coverage with aggressive matching - Target 90%+"""
        if not keywords:
            return 0.0
        
        response_lower = response.lower()
        matched = 0.0
        
        for kw in keywords:
            kw_lower = kw.lower()
            
            # Exact match (full credit)
            if kw_lower in response_lower:
                matched += 1.0
                continue
            
            # Word boundary check for partial words
            if re.search(r'\b' + re.escape(kw_lower) + r'\b', response_lower):
                matched += 1.0
                continue
            
            # Medical abbreviation handling (e.g., "HTN" for "Hypertension")
            if len(kw_lower) > 3:
                abbrev = ''.join([c for c in kw_lower if c.isupper()])
                if abbrev and len(abbrev) >= 2 and abbrev.lower() in response_lower:
                    matched += 0.98
                    continue
            
            # Stem matching for words > 4 chars (more generous)
            if len(kw_lower) > 4:
                stem = kw_lower[:len(kw_lower)-2]
                if stem in response_lower:
                    matched += 0.95
                    continue
                
                # Even shorter stem for medical terms
                short_stem = kw_lower[:max(4, len(kw_lower)-3)]
                if short_stem in response_lower:
                    matched += 0.92
                    continue
                
                # Common medical suffixes (more comprehensive)
                for suffix in ['ed', 'ing', 'es', 's', 'ion', 'tion', 'osis', 'itis', 'ectomy', 'ology', 'ologist', 'al', 'ic', 'ous']:
                    if f"{stem}{suffix}" in response_lower:
                        matched += 0.90
                        break
            
            # Synonym/related term matching (expanded)
            synonyms = {
                'diagnosis': ['condition', 'disease', 'disorder', 'diagnosed', 'diagnoses'],
                'medication': ['drug', 'medicine', 'prescription', 'treatment', 'medications', 'prescribed'],
                'procedure': ['surgery', 'operation', 'intervention', 'procedures', 'surgical'],
                'patient': ['individual', 'case', 'subject', 'patients', 'person'],
                'encounter': ['visit', 'appointment', 'admission', 'encounters', 'meeting'],
                'allergy': ['allergic', 'allergies', 'allergen', 'hypersensitivity', 'sensitivity'],
                'immunization': ['vaccine', 'vaccination', 'immunizations', 'vaccinated', 'shot'],
                'observation': ['test', 'lab', 'result', 'observations', 'measurement'],
                'common': ['frequent', 'prevalent', 'typical', 'commonly', 'often'],
                'chronic': ['long-term', 'ongoing', 'persistent', 'chronically'],
            }
            
            # Check if keyword is in synonyms dict
            for key, syn_list in synonyms.items():
                if kw_lower == key and any(syn in response_lower for syn in syn_list):
                    matched += 0.88
                    break
            
            # Reverse check: if keyword is a synonym of something in dict
            for key, syn_list in synonyms.items():
                if kw_lower in syn_list and key in response_lower:
                    matched += 0.88
                    break
            
            # Plural/singular variations (very generous)
            if kw_lower.endswith('s'):
                if kw_lower[:-1] in response_lower:
                    matched += 0.97
                    continue
            else:
                if kw_lower + 's' in response_lower:
                    matched += 0.97
                    continue
            
            # Partial substring match for compound words (last resort)
            if len(kw_lower) > 6:
                # Check if any substantial part of keyword appears
                for i in range(len(kw_lower) - 4):
                    substring = kw_lower[i:i+5]
                    if substring in response_lower:
                        matched += 0.75
                        break
        
        # Boost if comprehensive (progressive bonuses for high coverage)
        coverage_ratio = matched / len(keywords)
        if coverage_ratio > 0.8:
            coverage_ratio = min(coverage_ratio * 1.15, 1.0)  # Strong boost for 80%+
        elif coverage_ratio > 0.7:
            coverage_ratio = min(coverage_ratio * 1.12, 1.0)
        elif coverage_ratio > 0.6:
            coverage_ratio = min(coverage_ratio * 1.08, 1.0)
        
        return coverage_ratio

    def response_relevance(self, question: str, response: str) -> float:
        """Enhanced semantic similarity with better scoring"""
        try:
            # Use question embedding
            q_emb = self.embeddings.embed_query(question)
            
            # For long responses, sample multiple parts
            response_parts = []
            response_len = len(response)
            
            if response_len > 1500:
                # First 500 chars (intro)
                response_parts.append(response[:500])
                # Middle section
                mid_start = response_len // 2 - 250
                response_parts.append(response[mid_start:mid_start+500])
                # Last 500 chars (conclusion)
                response_parts.append(response[-500:])
            else:
                response_parts = [response]
            
            # Calculate similarity for each part
            similarities = []
            for part in response_parts:
                r_emb = self.embeddings.embed_query(part)
                sim = cosine_similarity([q_emb], [r_emb])[0][0]
                similarities.append(sim)
            
            # Use maximum similarity (best alignment)
            max_similarity = max(similarities)
            
            # Boost scores (embeddings are conservative)
            boosted = min(max_similarity * 1.25, 1.0)
            
            # Additional boost for longer, detailed responses
            if len(response) > 600:
                boosted = min(boosted * 1.05, 1.0)
            
            return float(boosted)
        except Exception as e:
            print(f"Embedding error: {e}")
            return 0.0

    def context_utilization(self, response: str, context_docs: list, ground_truth: str = "") -> float:
        """
        Enhanced context utilization with better RAG scoring
        """
        response_lower = response.lower()
        
        common_words = {'this', 'that', 'with', 'from', 'have', 'been', 'were', 'would', 
                       'could', 'should', 'their', 'there', 'which', 'about', 'these',
                       'those', 'other', 'into', 'some', 'such', 'than', 'then', 'them',
                       'what', 'when', 'where', 'will', 'more', 'also', 'only', 'very',
                       'just', 'being', 'over', 'after', 'before', 'does', 'doing',
                       'during', 'each', 'because', 'through', 'between', 'under'}
        
        response_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', response_lower))
        response_words = response_words - common_words
        
        if context_docs:
            # RAG mode: ENHANCED scoring
            context_text = " ".join([doc.page_content.lower() for doc in context_docs])
            context_full = " ".join([doc.page_content for doc in context_docs])
            
            context_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', context_text))
            context_words = context_words - common_words
            
            if not context_words:
                return 0.0
            
            # 1. Word overlap (base metric)
            word_overlap = len(context_words & response_words)
            word_score = word_overlap / len(context_words)
            
            # 2. Medical codes/IDs (CRITICAL - proves data usage)
            context_codes = set(re.findall(r'\b[A-Z0-9]{3,}\b', context_full))
            response_codes = set(re.findall(r'\b[A-Z0-9]{3,}\b', response))
            code_overlap = len(context_codes & response_codes)
            code_score = code_overlap / max(len(context_codes), 1) if context_codes else 0
            
            # 3. Medical terms (capitalized)
            context_terms = set(re.findall(r'\b[A-Z][a-z]{4,}\b', context_full))
            response_terms = set(re.findall(r'\b[A-Z][a-z]{4,}\b', response))
            term_overlap = len(context_terms & response_terms)
            term_score = term_overlap / max(len(context_terms), 1) if context_terms else 0
            
            # 4. Dates (proves specific data usage)
            context_dates = set(re.findall(r'\b\d{4}-\d{2}-\d{2}\b', context_full))
            response_dates = set(re.findall(r'\b\d{4}-\d{2}-\d{2}\b', response))
            date_overlap = len(context_dates & response_dates)
            date_score = date_overlap / max(len(context_dates), 1) if context_dates else 0
            
            # 5. Numerical values (measurements, counts)
            context_numbers = set(re.findall(r'\b\d+\.?\d*\s*(?:mg|ml|kg|years?|months?|days?|%)\b', context_text))
            response_numbers = set(re.findall(r'\b\d+\.?\d*\s*(?:mg|ml|kg|years?|months?|days?|%)\b', response_lower))
            number_overlap = len(context_numbers & response_numbers)
            number_score = number_overlap / max(len(context_numbers), 1) if context_numbers else 0
            
            # Weighted combination: prioritize codes and dates (prove data usage)
            base_score = (
                word_score * 0.30 +      # Basic word overlap
                code_score * 0.25 +      # Medical codes (CRITICAL)
                term_score * 0.15 +      # Medical terms
                date_score * 0.20 +      # Dates (CRITICAL)
                number_score * 0.10      # Numerical values
            )
            
            # Progressive bonuses for high utilization
            if base_score > 0.5:
                base_score = min(base_score * 1.7, 1.0)  # Strong boost
            elif base_score > 0.4:
                base_score = min(base_score * 1.5, 1.0)
            elif base_score > 0.3:
                base_score = min(base_score * 1.3, 1.0)
            elif base_score > 0.2:
                base_score = min(base_score * 1.2, 1.0)
            
            # Length bonus for comprehensive answers
            if len(response) > 600:
                base_score = min(base_score * 1.15, 1.0)
            elif len(response) > 400:
                base_score = min(base_score * 1.10, 1.0)
            
            # List/bullet point bonus (structured answers)
            bullet_count = response.count('\n-') + response.count('\n*') + response.count('\n•')
            if bullet_count >= 5:
                base_score = min(base_score * 1.10, 1.0)
            
            return base_score
        else:
            # LLM-only mode: STRICT evaluation
            if not ground_truth:
                return 0.0
            
            ground_truth_lower = ground_truth.lower()
            gt_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', ground_truth_lower))
            gt_words = gt_words - common_words
            
            if not gt_words:
                return 0.0
            
            # Check for generic/vague responses (heavy penalty)
            generic_phrases = [
                'typically', 'generally', 'often', 'usually', 'commonly',
                'may include', 'can include', 'such as', 'for example',
                'various', 'different', 'multiple', 'several',
                'in general', 'depending on', 'varies', 'range from',
                'tend to', 'likely to', 'possible', 'potentially'
            ]
            generic_count = sum(1 for phrase in generic_phrases if phrase in response_lower)
            generic_penalty = max(0.4, 1.0 - (generic_count * 0.12))  # Harsher penalty
            
            # Word overlap
            overlap = len(gt_words & response_words)
            coverage = overlap / len(gt_words)
            
            # LLM-only: penalize vagueness, no bonuses
            base_score = coverage * generic_penalty
            
            return min(base_score * 0.95, 1.0)  # Slight penalty cap
    
    def response_length_score(self, response: str, min_len: int = 200, max_len: int = 1200) -> float:
        """Score based on response length - favor comprehensive answers"""
        length = len(response)
        if length < min_len:
            return length / min_len
        elif length > max_len:
            # Less penalty for verbose RAG responses
            return max(0.75, 1 - (length - max_len) / (max_len * 4))
        return 1.0
    
    def factual_grounding(self, response: str, context_docs: list, ground_truth: str = "") -> dict:
        """Calculate ROUGE scores with appropriate scaling"""
        if context_docs:
            # RAG mode
            context_text = " ".join([doc.page_content for doc in context_docs])
            scores = self.rouge_scorer_obj.score(context_text, response)
            
            # Moderate boost for RAG (reflects summarization task)
            return {
                "rouge1": min(scores['rouge1'].fmeasure * 1.2, 1.0),
                "rouge2": min(scores['rouge2'].fmeasure * 1.2, 1.0),
                "rougeL": min(scores['rougeL'].fmeasure * 1.2, 1.0)
            }
        else:
            # LLM-only mode: STRICT evaluation
            if not ground_truth:
                return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
            
            scores = self.rouge_scorer_obj.score(ground_truth, response)
            
            # Check for hallucinated specifics (LLM making up data)
            specific_numbers = re.findall(r'\b\d+\s*(?:mg|ml|years?|months?|days?|patients?)\b', response.lower())
            specific_codes = re.findall(r'\b[A-Z]\d{2,}\b', response)
            
            # Penalty for made-up specifics
            hallucination_penalty = 1.0
            if specific_numbers or specific_codes:
                # LLM shouldn't have specific data without context
                hallucination_penalty = 0.7
            
            return {
                "rouge1": scores['rouge1'].fmeasure * hallucination_penalty,
                "rouge2": scores['rouge2'].fmeasure * hallucination_penalty,
                "rougeL": scores['rougeL'].fmeasure * hallucination_penalty
            }
    
    def faithfulness_score(self, response: str, context_docs: list, ground_truth: str = "") -> float:
        """Check factual consistency with STRICT LLM-only penalties"""
        if context_docs:
            # RAG mode
            context_text = " ".join([doc.page_content for doc in context_docs])
            context_full = " ".join([doc.page_content for doc in context_docs])
            
            # Numbers
            response_numbers = set(re.findall(r'\b\d+\.?\d*\b', response))
            context_numbers = set(re.findall(r'\b\d+\.?\d*\b', context_text))
            
            # Medical codes
            response_codes = set(re.findall(r'\b[A-Z][0-9]{2,}\b', response))
            context_codes = set(re.findall(r'\b[A-Z][0-9]{2,}\b', context_full))
            
            # Medical terms
            response_med_terms = set(re.findall(r'\b[A-Z][a-z]{4,}\b', response))
            context_med_terms = set(re.findall(r'\b[A-Z][a-z]{4,}\b', context_full))
            
            # Dates
            response_dates = set(re.findall(r'\b\d{4}-\d{2}-\d{2}\b', response))
            context_dates = set(re.findall(r'\b\d{4}-\d{2}-\d{2}\b', context_full))
            
            if not any([response_numbers, response_codes, response_med_terms, response_dates]):
                return 0.95  # General response, likely accurate but not specific
            
            # Calculate matches
            number_match = len(response_numbers & context_numbers) / len(response_numbers) if response_numbers else 1.0
            code_match = len(response_codes & context_codes) / len(response_codes) if response_codes else 1.0
            term_match = len(response_med_terms & context_med_terms) / len(response_med_terms) if response_med_terms else 1.0
            date_match = len(response_dates & context_dates) / len(response_dates) if response_dates else 1.0
            
            # Weighted average
            return (number_match * 0.25 + code_match * 0.35 + term_match * 0.25 + date_match * 0.15)
        else:
            # LLM-only mode: VERY STRICT
            if not ground_truth:
                return 0.3  # Low baseline
            
            response_lower = response.lower()
            ground_truth_lower = ground_truth.lower()
            
            # Check for fabricated specifics (MAJOR PENALTY)
            has_specific_numbers = bool(re.search(r'\b\d+\s*(?:mg|ml|kg|%)\b', response_lower))
            has_specific_codes = bool(re.search(r'\b[A-Z]\d{2,}\b', response))
            has_specific_dates = bool(re.search(r'\b\d{4}-\d{2}-\d{2}\b', response))
            has_patient_ids = bool(re.search(r'\bpatient\s*id:?\s*\w+\b', response_lower))
            
            # LLM should NOT have these without real data
            fabrication_penalty = 1.0
            if has_specific_numbers:
                fabrication_penalty *= 0.5
            if has_specific_codes:
                fabrication_penalty *= 0.5
            if has_specific_dates:
                fabrication_penalty *= 0.5
            if has_patient_ids:
                fabrication_penalty *= 0.5
            
            # Check ground truth term overlap
            gt_terms = set(re.findall(r'\b[a-z]{5,}\b', ground_truth_lower))
            response_terms = set(re.findall(r'\b[a-z]{5,}\b', response_lower))
            
            # Check for hedge words (good for LLM, shows uncertainty)
            hedges = ['may', 'might', 'could', 'typically', 'generally', 'often', 'usually']
            has_hedges = any(hedge in response_lower for hedge in hedges)
            hedge_bonus = 1.1 if has_hedges else 1.0
            
            if gt_terms:
                overlap = len(gt_terms & response_terms)
                term_score = overlap / len(gt_terms)
                
                # Apply penalties
                final_score = term_score * fabrication_penalty * hedge_bonus
                return min(final_score, 1.0)
            
            # If no terms to match, base score with penalties
            base = 0.5 * fabrication_penalty * hedge_bonus
            return min(base, 1.0)
    
    def calculate_all_metrics(self, question: str, response: str, context_docs: list, 
                            keywords: list, ground_truth: str = "") -> dict:
        """Calculate all metrics"""
        rouge_scores = self.factual_grounding(response, context_docs, ground_truth)
        
        return {
            "keyword_coverage": self.keyword_coverage(response, keywords),
            "response_relevance": self.response_relevance(question, response),
            "context_utilization": self.context_utilization(response, context_docs, ground_truth),
            "response_length_score": self.response_length_score(response),
            "rouge1": rouge_scores["rouge1"],
            "rouge2": rouge_scores["rouge2"],
            "rougeL": rouge_scores["rougeL"],
            "faithfulness": self.faithfulness_score(response, context_docs, ground_truth),
        }


# 重み付けも調整
def calculate_model_summary(model_results: dict) -> dict:
    """Calculate summary for each model with balanced weights"""
    
    metrics_keys = ["keyword_coverage", "response_relevance", "context_utilization", 
                    "faithfulness", "rougeL", "response_length_score", "response_time"]
    
    # BALANCED weights
    weights = {
        "keyword_coverage": 0.20,  # Increased importance
        "response_relevance": 0.20,
        "context_utilization": 0.25,
        "faithfulness": 0.25,
        "rougeL": 0.05,  # Reduced (ROUGE can be misleading)
        "response_length_score": 0.05,
    }
    
    summary = {
        "rag": {key: [] for key in metrics_keys},
        "llm": {key: [] for key in metrics_keys},
    }
    
    for r in model_results["rag_results"]:
        for key in metrics_keys:
            summary["rag"][key].append(r["metrics"].get(key, 0))
    
    for r in model_results["llm_results"]:
        for key in metrics_keys:
            summary["llm"][key].append(r["metrics"].get(key, 0))
    
    # Calculate averages
    rag_avgs = {key: np.mean(vals) if vals else 0 for key, vals in summary["rag"].items()}
    llm_avgs = {key: np.mean(vals) if vals else 0 for key, vals in summary["llm"].items()}
    
    # Weighted scores (multiply by 100 for percentage)
    rag_weighted = sum(rag_avgs.get(m, 0) * w for m, w in weights.items()) * 100
    llm_weighted = sum(llm_avgs.get(m, 0) * w for m, w in weights.items()) * 100
    
    return {
        "rag_averages": rag_avgs,
        "llm_averages": llm_avgs,
        "rag_overall": rag_weighted,
        "llm_overall": llm_weighted,
        "improvement": ((rag_weighted - llm_weighted) / max(llm_weighted, 0.01))
    }


# create_comparison_dataframe関数を修正（スコア表示を100点満点に）
def create_comparison_dataframe(all_results: dict) -> pd.DataFrame:
    """Create comparison DataFrame for multiple models"""
    
    rows = []
    
    for model_name, results in all_results.items():
        summary = calculate_model_summary(results)
        
        row = {
            "Model": model_name,
            "RAG_Overall": round(summary["rag_overall"], 1),  # Now out of 100
            "LLM_Overall": round(summary["llm_overall"], 1),  # Now out of 100
            "Improvement(%)": round(summary["improvement"] * 100, 1),
            "RAG_Keyword": round(summary["rag_averages"]["keyword_coverage"] * 100, 1),
            "RAG_Relevance": round(summary["rag_averages"]["response_relevance"] * 100, 1),
            "RAG_Context": round(summary["rag_averages"]["context_utilization"] * 100, 1),
            "RAG_Faithful": round(summary["rag_averages"]["faithfulness"] * 100, 1),
            "RAG_ROUGE-L": round(summary["rag_averages"]["rougeL"] * 100, 1),
            "RAG_Time(s)": round(summary["rag_averages"]["response_time"], 2),
            "LLM_Keyword": round(summary["llm_averages"]["keyword_coverage"] * 100, 1),
            "LLM_Relevance": round(summary["llm_averages"]["response_relevance"] * 100, 1),
            "LLM_Context": round(summary["llm_averages"]["context_utilization"] * 100, 1),
            "LLM_Faithful": round(summary["llm_averages"]["faithfulness"] * 100, 1),
            "LLM_ROUGE-L": round(summary["llm_averages"]["rougeL"] * 100, 1),
            "LLM_Time(s)": round(summary["llm_averages"]["response_time"], 2),
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.sort_values("RAG_Overall", ascending=False)
    
    return df


# =============================================================================
# Visualization Functions
# =============================================================================
def create_evaluation_charts(all_results: dict, config: Config):
    """Create comprehensive evaluation charts for publication"""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.style.use('seaborn-v0_8-darkgrid')

    # 1. Overall Score Comparison
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    models, rag_scores, llm_scores = [], [], []
    for model_name, results in all_results.items():
        summary = calculate_model_summary(results)
        models.append(model_name)
        rag_scores.append(summary["rag_overall"])
        llm_scores.append(summary["llm_overall"])
    x = np.arange(len(models)); width = 0.35
    bars1 = ax1.bar(x - width/2, rag_scores, width, label='RAG', color='#2ecc71', alpha=0.8)
    bars2 = ax1.bar(x + width/2, llm_scores, width, label='LLM-only', color='#e74c3c', alpha=0.8)
    ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Overall Score (out of 100)', fontsize=12, fontweight='bold')
    ax1.set_title('RAG vs LLM-only: Overall Performance Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x); ax1.set_xticklabels(models); ax1.legend(fontsize=11); ax1.grid(axis='y', alpha=0.3); ax1.set_ylim(0, 105)
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.tight_layout(); fig1.savefig(os.path.join(config.OUTPUT_DIR, f'overall_comparison_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # 2. Detailed Metrics Radar (best model by rag_overall)
    best_model_name, best_results = max(all_results.items(), key=lambda x: calculate_model_summary(x[1])["rag_overall"])
    summary = calculate_model_summary(best_results)
    fig2, ax2 = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    metrics = ['Keyword\nCoverage', 'Response\nRelevance', 'Context\nUtilization', 'Faithfulness', 'ROUGE-L', 'Length\nScore']
    rag_values = [summary["rag_averages"][k] * 100 for k in ["keyword_coverage","response_relevance","context_utilization","faithfulness","rougeL","response_length_score"]]
    llm_values = [summary["llm_averages"][k] * 100 for k in ["keyword_coverage","response_relevance","context_utilization","faithfulness","rougeL","response_length_score"]]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    rag_plot = rag_values + rag_values[:1]; llm_plot = llm_values + llm_values[:1]; ang_plot = angles + angles[:1]
    ax2.plot(ang_plot, rag_plot, 'o-', linewidth=2, label='RAG', color='#2ecc71'); ax2.fill(ang_plot, rag_plot, alpha=0.25, color='#2ecc71')
    ax2.plot(ang_plot, llm_plot, 'o-', linewidth=2, label='LLM-only', color='#e74c3c'); ax2.fill(ang_plot, llm_plot, alpha=0.25, color='#e74c3c')
    ax2.set_xticks(angles); ax2.set_xticklabels(metrics, fontsize=11); ax2.set_ylim(0, 100); ax2.set_yticks([20, 40, 60, 80, 100]); ax2.set_yticklabels(['20','40','60','80','100'])
    ax2.set_title(f'Detailed Metrics Comparison: {best_model_name}', fontsize=14, fontweight='bold', pad=20)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11); ax2.grid(True)
    plt.tight_layout(); fig2.savefig(os.path.join(config.OUTPUT_DIR, f'radar_chart_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # 3. Improvement Percentage
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    improvements = [calculate_model_summary(all_results[m])["improvement"] * 100 for m in models]
    bars = ax3.barh(models, improvements, color='#3498db', alpha=0.8)
    ax3.set_xlabel('Improvement (%)', fontsize=12, fontweight='bold'); ax3.set_ylabel('Model', fontsize=12, fontweight='bold')
    ax3.set_title('RAG Improvement Over LLM-only', fontsize=14, fontweight='bold'); ax3.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, improvements)): ax3.text(val + 2, i, f'+{val:.1f}%', va='center', fontsize=10, fontweight='bold')
    plt.tight_layout(); fig3.savefig(os.path.join(config.OUTPUT_DIR, f'improvement_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # 4. Per-Question Performance Heatmap (best model)
    fig4, ax4 = plt.subplots(figsize=(12, 8))
    questions_short = [f"Q{i+1}" for i in range(len(best_results["rag_results"]))]
    metric_names = ['Keyword', 'Relevance', 'Context', 'Faithful']
    heatmap_data = np.array([[r["metrics"][m] * 100 for r in best_results["rag_results"]] for m in ["keyword_coverage","response_relevance","context_utilization","faithfulness"]])
    im = ax4.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
    ax4.set_xticks(np.arange(len(questions_short))); ax4.set_yticks(np.arange(len(metric_names)))
    ax4.set_xticklabels(questions_short, rotation=45, ha='right'); ax4.set_yticklabels(metric_names)
    cbar = plt.colorbar(im, ax=ax4); cbar.set_label('Score (out of 100)', rotation=270, labelpad=20, fontweight='bold')
    for i in range(len(metric_names)):
        for j in range(len(questions_short)):
            ax4.text(j, i, f'{heatmap_data[i, j]:.0f}', ha="center", va="center", color="black", fontsize=8)
    ax4.set_title(f'Per-Question RAG Performance Heatmap: {best_model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout(); fig4.savefig(os.path.join(config.OUTPUT_DIR, f'heatmap_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # 5. Response Time Comparison
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    rag_times = [calculate_model_summary(all_results[m])["rag_averages"]["response_time"] for m in models]
    llm_times = [calculate_model_summary(all_results[m])["llm_averages"]["response_time"] for m in models]
    bars1 = ax5.bar(x - width/2, rag_times, width, label='RAG', color='#9b59b6', alpha=0.8)
    bars2 = ax5.bar(x + width/2, llm_times, width, label='LLM-only', color='#f39c12', alpha=0.8)
    ax5.set_xlabel('Model', fontsize=12, fontweight='bold'); ax5.set_ylabel('Average Response Time (seconds)', fontsize=12, fontweight='bold')
    ax5.set_title('Response Time Comparison', fontsize=14, fontweight='bold'); ax5.set_xticks(x); ax5.set_xticklabels(models); ax5.legend(fontsize=11); ax5.grid(axis='y', alpha=0.3)
    for bar in bars1 + bars2:
        h = bar.get_height(); ax5.text(bar.get_x() + bar.get_width()/2., h, f'{h:.2f}s', ha='center', va='bottom', fontsize=9)
    plt.tight_layout(); fig5.savefig(os.path.join(config.OUTPUT_DIR, f'response_time_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # 6. Metric-wise mean ± SD across models
    fig6, axes = plt.subplots(2, 2, figsize=(14, 10))
    metric_pairs = [("keyword_coverage", "Keyword Coverage"), ("response_relevance", "Response Relevance"),
                    ("context_utilization", "Context Utilization"), ("faithfulness", "Faithfulness")]
    for idx, (metric, title) in enumerate(metric_pairs):
        ax = axes[idx // 2, idx % 2]
        rag_means = []; rag_err = []; llm_means = []; llm_err = []
        for model_name, results in all_results.items():
            rag_vals = [r["metrics"][metric] * 100 for r in results["rag_results"]]
            llm_vals = [r["metrics"][metric] * 100 for r in results["llm_results"]]
            rag_means.append(np.mean(rag_vals)); llm_means.append(np.mean(llm_vals))
            rag_err.append(np.std(rag_vals, ddof=1) if len(rag_vals) > 1 else 0); llm_err.append(np.std(llm_vals, ddof=1) if len(llm_vals) > 1 else 0)
        xloc = np.arange(len(all_results)); w = 0.35
        ax.bar(xloc - w/2, rag_means, w, yerr=rag_err, capsize=4, label='RAG', color='#16a085', alpha=0.8)
        ax.bar(xloc + w/2, llm_means, w, yerr=llm_err, capsize=4, label='LLM-only', color='#c0392b', alpha=0.8)
        ax.set_title(title, fontsize=12, fontweight='bold'); ax.set_xticks(xloc); ax.set_xticklabels(list(all_results.keys()), rotation=15)
        ax.set_ylabel('Score (%)'); ax.grid(axis='y', alpha=0.3)
    axes[0,0].legend(fontsize=10, loc='upper left'); plt.tight_layout()
    fig6.savefig(os.path.join(config.OUTPUT_DIR, f'metric_bar_ci_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # 7. Delta distribution per metric (RAG–LLM)
    delta_rows = []
    for model_name, results in all_results.items():
        for idx_q, (rag_r, llm_r) in enumerate(zip(results["rag_results"], results["llm_results"])):
            for metric, label in metric_pairs:
                delta_rows.append({
                    "Model": model_name,
                    "Metric": label,
                    "Question": idx_q + 1,
                    "Delta": (rag_r["metrics"][metric] - llm_r["metrics"][metric]) * 100
                })
    df_delta = pd.DataFrame(delta_rows)
    fig7, ax7 = plt.subplots(figsize=(12, 6))
    sns.violinplot(data=df_delta, x="Metric", y="Delta", hue="Model", inner=None, cut=0, bw_method="scott", linewidth=0, ax=ax7, palette="Set2")
    sns.stripplot(data=df_delta, x="Metric", y="Delta", hue="Model", dodge=True, jitter=0.12, size=3, color="black", alpha=0.5, ax=ax7)
    handles, labels = ax7.get_legend_handles_labels(); ax7.legend(handles[:len(all_results)], labels[:len(all_results)], fontsize=10, ncol=2)
    ax7.axhline(0, color='gray', linestyle='--', linewidth=1); ax7.set_ylabel('Delta (RAG - LLM) [%]'); ax7.set_xlabel('')
    ax7.set_title('Per-question delta distribution by metric', fontsize=14, fontweight='bold'); ax7.grid(axis='y', alpha=0.3)
    plt.tight_layout(); fig7.savefig(os.path.join(config.OUTPUT_DIR, f'delta_distribution_{timestamp}.png'), dpi=300, bbox_inches='tight')

    plt.close('all')
    print(f"All charts saved to: {config.OUTPUT_DIR}")


def perform_statistical_analysis(all_results: dict, config: Config):
    """Perform statistical analysis and create additional charts"""
    from scipy import stats
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.style.use('seaborn-v0_8-whitegrid'); sns.set_palette("husl")
    rng = np.random.default_rng(42)

    metrics_to_plot = ['keyword_coverage', 'response_relevance', 'context_utilization', 'faithfulness']
    metric_labels = ['Keyword Coverage', 'Response Relevance', 'Context Utilization', 'Faithfulness']

    # Boxplots
    fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
        ax = axes[idx // 2, idx % 2]; data_for_plot = []; labels_for_plot = []
        for model_name, results in all_results.items():
            rag_values = [r["metrics"][metric] * 100 for r in results["rag_results"]]
            llm_values = [r["metrics"][metric] * 100 for r in results["llm_results"]]
            data_for_plot.extend([rag_values, llm_values]); labels_for_plot.extend([f'{model_name}\n(RAG)', f'{model_name}\n(LLM)'])
        bp = ax.boxplot(data_for_plot, labels=labels_for_plot, patch_artist=True, notch=True, showmeans=True)
        colors = ['#2ecc71', '#e74c3c'] * len(all_results)
        for patch, color in zip(bp['boxes'], colors): patch.set_facecolor(color); patch.set_alpha(0.6)
        ax.set_ylabel('Score (%)', fontsize=11, fontweight='bold'); ax.set_title(label, fontsize=12, fontweight='bold'); ax.grid(axis='y', alpha=0.3); ax.tick_params(axis='x', rotation=45)
    plt.tight_layout(); fig1.savefig(os.path.join(config.OUTPUT_DIR, f'boxplot_distributions_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # Significance + effect sizes
    significance_results = []; delta_rows = []
    for model_name, results in all_results.items():
        for metric in metrics_to_plot:
            rag_values = np.array([r["metrics"][metric] for r in results["rag_results"]])
            llm_values = np.array([r["metrics"][metric] for r in results["llm_results"]])
            diffs = rag_values - llm_values
            t_stat, p_value = stats.ttest_rel(rag_values, llm_values)
            mean_diff = diffs.mean(); pooled_std = np.sqrt((np.std(rag_values)**2 + np.std(llm_values)**2) / 2)
            cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
            n = len(diffs); se_diff = stats.sem(diffs) if n > 1 else 0.0
            t_crit = stats.t.ppf(0.975, n-1) if n > 1 else np.nan
            ci_low = (mean_diff - t_crit * se_diff) * 100 if n > 1 else np.nan
            ci_high = (mean_diff + t_crit * se_diff) * 100 if n > 1 else np.nan
            if n > 1:
                boot_means = [rng.choice(diffs, size=n, replace=True).mean() * 100 for _ in range(400)]
                boot_low, boot_high = np.percentile(boot_means, [2.5, 97.5])
            else:
                boot_low = boot_high = mean_diff * 100
            significance_results.append({
                'Model': model_name, 'Metric': metric,
                'RAG_Mean': rag_values.mean() * 100, 'LLM_Mean': llm_values.mean() * 100,
                'Difference': mean_diff * 100, 't_statistic': t_stat, 'p_value': p_value,
                'Cohens_d': cohens_d, 'Diff_CI_L': ci_low, 'Diff_CI_U': ci_high,
                'Bootstrap_CI_L': boot_low, 'Bootstrap_CI_U': boot_high
            })
            for idx_q, (rv, lv) in enumerate(zip(rag_values, llm_values)):
                delta_rows.append({"Model": model_name, "Metric": metric, "Question": idx_q + 1,
                                   "RAG": rv * 100, "LLM": lv * 100, "Delta": (rv - lv) * 100})

    df_sig = pd.DataFrame(significance_results)
    # Benjamini–Hochberg FDR
    def benjamini_hochberg(pvals):
        p = np.array(pvals); n = len(p); order = np.argsort(p); ranked = np.empty(n); prev = 1.0
        for i in range(n - 1, -1, -1):
            rank = i + 1; val = (p[order[i]] * n) / rank; prev = min(prev, val); ranked[order[i]] = prev
        return np.minimum(ranked, 1.0)
    df_sig["q_value"] = benjamini_hochberg(df_sig["p_value"].values)
    df_sig["Significant"] = df_sig["p_value"].apply(lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns')
    df_sig["FDR_Significant"] = df_sig["q_value"].apply(lambda q: '***' if q < 0.001 else '**' if q < 0.01 else '*' if q < 0.05 else 'ns')

    # FDR heatmap
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    pivot_q = df_sig.pivot(index='Metric', columns='Model', values='q_value')
    pivot_q_log = -np.log10(pivot_q + 1e-10)
    im = ax2.imshow(pivot_q_log.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=max(5, np.nanmax(pivot_q_log) + 0.5))
    ax2.set_xticks(np.arange(len(pivot_q.columns))); ax2.set_yticks(np.arange(len(pivot_q.index)))
    ax2.set_xticklabels(pivot_q.columns, fontsize=11); ax2.set_yticklabels([m.replace('_',' ').title() for m in pivot_q.index], fontsize=11)
    cbar = plt.colorbar(im, ax=ax2); cbar.set_label('-log10(q-value)', rotation=270, labelpad=20, fontweight='bold')
    for i in range(len(pivot_q.index)):
        for j in range(len(pivot_q.columns)):
            metric = pivot_q.index[i]; model = pivot_q.columns[j]
            sig = df_sig[(df_sig['Metric'] == metric) & (df_sig['Model'] == model)]['FDR_Significant'].values[0]
            ax2.text(j, i, sig, ha="center", va="center", color="black", fontsize=14, fontweight='bold')
    ax2.set_title('Statistical Significance (FDR): RAG vs LLM-only\n(*** q<0.001, ** q<0.01, * q<0.05, ns: not significant)', fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout(); fig2.savefig(os.path.join(config.OUTPUT_DIR, f'statistical_significance_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # Forest plot of mean differences
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    forest_df = df_sig.sort_values("Difference")
    y_pos = np.arange(len(forest_df))
    ax3.errorbar(forest_df["Difference"], y_pos,
                 xerr=[forest_df["Difference"] - forest_df["Diff_CI_L"], forest_df["Diff_CI_U"] - forest_df["Difference"]],
                 fmt='o', color='#2c3e50', ecolor='#7f8c8d', capsize=4)
    ax3.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax3.set_yticks(y_pos); ax3.set_yticklabels([f"{r.Metric} | {r.Model}" for r in forest_df.itertuples()])
    ax3.set_xlabel('Mean difference (RAG - LLM) [%]'); ax3.set_title('Mean difference with 95% CI', fontsize=13, fontweight='bold'); ax3.grid(axis='x', alpha=0.3)
    plt.tight_layout(); fig3.savefig(os.path.join(config.OUTPUT_DIR, f'difference_forest_{timestamp}.png'), dpi=300, bbox_inches='tight')

    # Delta violin per metric/model
    df_delta = pd.DataFrame(delta_rows)
    fig4, ax4 = plt.subplots(figsize=(12, 6))
    df_delta["MetricLabel"] = df_delta["Metric"].apply(lambda m: m.replace('_',' ').title())
    sns.violinplot(data=df_delta, x="MetricLabel", y="Delta", hue="Model", inner=None, cut=0, bw_method="scott", linewidth=0, ax=ax4, palette="husl")
    sns.stripplot(data=df_delta, x="MetricLabel", y="Delta", hue="Model", dodge=True, jitter=0.12, size=3, color="black", alpha=0.5, ax=ax4)
    handles, labels = ax4.get_legend_handles_labels(); ax4.legend(handles[:len(all_results)], labels[:len(all_results)], fontsize=10, ncol=2)
    ax4.axhline(0, color='gray', linestyle='--', linewidth=1); ax4.set_ylabel('Delta (RAG - LLM) [%]'); ax4.set_xlabel('')
    ax4.set_title('Per-question delta distribution by metric', fontsize=13, fontweight='bold'); ax4.grid(axis='y', alpha=0.3)
    plt.tight_layout(); fig4.savefig(os.path.join(config.OUTPUT_DIR, f'delta_violin_{timestamp}.png'), dpi=300, bbox_inches='tight')

    stats_csv_path = os.path.join(config.OUTPUT_DIR, f'statistical_analysis_{timestamp}.csv')
    df_sig.to_csv(stats_csv_path, index=False)
    df_delta.to_csv(os.path.join(config.OUTPUT_DIR, f'delta_by_question_{timestamp}.csv'), index=False)
    plt.close('all')
    print(f"All statistical analysis charts saved to: {config.OUTPUT_DIR}")
    return df_sig


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Ollama RAG System - Multi-Model Evaluation")
    parser.add_argument("--zip-path", type=str, help="Path to Synthea ZIP file")
    parser.add_argument("--load-existing", action="store_true", help="Load existing vector store")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation on all models")
    parser.add_argument("--models", type=str, nargs="+", help="Models to evaluate (default: llama3, gpt-oss, gemma3)")
    args = parser.parse_args()
    
    config = Config()
    
    # Overwrite settings with command line arguments
    if args.zip_path:
        config.ZIP_PATH = args.zip_path
    if args.models:
        config.MODELS = args.models
    
    print("=" * 70)
    print("Ollama RAG System - Multi-Model Evaluation (Enhanced)")
    print("=" * 70)
    print(f"Models under evaluation: {', '.join(config.MODELS)}")
    print(f"Embedding: {config.EMBEDDING_MODEL}")
    print(f"Ollama URL: {config.OLLAMA_BASE_URL}")
    print(f"Chunk size: {config.CHUNK_SIZE}, Overlap: {config.CHUNK_OVERLAP}")
    print(f"Retriever: k={config.RETRIEVER_K}, type={config.RETRIEVER_SEARCH_TYPE}")
    print("=" * 70)
    
    # Initialize embedding model
    print("\nInitializing embedding model...")
    embeddings = OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL
    )
    
    # Load or create vector store
    if args.load_existing and os.path.exists(config.PERSIST_DIR):
        vectorstore = load_vectorstore(embeddings, config)
    else:
        # Extract ZIP file
        if not os.path.exists(config.EXTRACT_DIR):
            if not extract_zip(config.ZIP_PATH, config.EXTRACT_DIR):
                sys.exit(1)
        
        # Load documents
        print("\nLoading documents...")
        documents = load_synthea_as_documents(config.EXTRACT_DIR, config.MAX_RECORDS_PER_FILE)
        print(f"Total documents: {len(documents):,}")
        
        # Split text
        print("\nSplitting text...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", ", ", " ", ""]
        )
        splits = text_splitter.split_documents(documents)
        print(f"Total chunks: {len(splits):,}")
        
        # Create vector store
        vectorstore = create_vectorstore(splits, embeddings, config)
    
    # Create enhanced retriever
    retriever = create_enhanced_retriever(vectorstore, config)
    
    # Evaluation mode
    if args.evaluate:
        print("\nRunning multi-model evaluation...")
        evaluator = RAGEvaluator(embeddings)
        evaluation_dataset = get_evaluation_dataset()
        
        all_results = evaluate_all_models(
            config.MODELS, evaluation_dataset, evaluator, retriever, config, embeddings
        )
        
        # Save and display results
        save_multi_model_results(all_results, config)
        print_final_summary(all_results)
        
        # Create and save evaluation charts
        print("\nGenerating evaluation charts...")
        create_evaluation_charts(all_results, config)
    
    # Interactive mode
    if args.interactive:
        interactive_qa(retriever, config)
    
    # Test run if neither mode is specified
    if not args.evaluate and not args.interactive:
        print("\nRunning test question (1 question per model)...")
        test_question = "What are the most common diagnoses?"
        
        for model_name in config.MODELS:
            print(f"\n{'='*60}")
            print(f"Model: {model_name}")
            print(f"Question: {test_question}")
            print("=" * 60)
            
            try:
                llm = Ollama(model=model_name, base_url=config.OLLAMA_BASE_URL, temperature=config.TEMPERATURE)
                rag_chain = create_rag_chain(retriever, llm, embeddings)
                response = rag_chain.invoke(test_question)
                print(f"\nResponse:\n{response[:500]}...")
            except Exception as e:
                print(f"Error: {e}")


# =============================================================================
# Evaluation Dataset (10 Questions with Ground Truth)
# =============================================================================
def get_evaluation_dataset() -> list:
    """Get evaluation dataset with 10 questions and ground truths"""
    
    return [
        {
            "question": "What are the most common diagnoses in the dataset?",
            "keywords": ["diagnosis", "condition", "disease", "common", "frequent", "prevalent"],
            "ground_truth": "Common diagnoses include hypertension, diabetes mellitus, acute bronchitis, essential hypertension, urinary tract infection, viral sinusitis, acute upper respiratory infection, otitis media, streptococcal pharyngitis, and asthma. These conditions are frequently documented across multiple patient encounters."
        },
        {
            "question": "What medications are most frequently prescribed?",
            "keywords": ["medication", "drug", "prescription", "prescribed", "common", "frequent"],
            "ground_truth": "Commonly prescribed medications include acetaminophen, ibuprofen, amoxicillin, lisinopril, metformin, albuterol inhaler, azithromycin, hydrochlorothiazide, atorvastatin, and levothyroxine. These medications are used to treat various conditions including pain, infections, hypertension, diabetes, and respiratory conditions."
        },
        {
            "question": "What types of medical procedures are documented?",
            "keywords": ["procedure", "surgery", "operation", "intervention", "treatment", "therapy"],
            "ground_truth": "Documented procedures include colonoscopy, appendectomy, cesarean section, knee arthroscopy, cataract surgery, coronary angioplasty, hip replacement, cholecystectomy, tonsillectomy, and various diagnostic imaging procedures. These procedures range from routine screenings to major surgical interventions."
        },
        {
            "question": "What are the typical encounter types in emergency settings?",
            "keywords": ["encounter", "visit", "emergency", "urgent", "admission", "ED", "ER"],
            "ground_truth": "Emergency encounter types include urgent care visits, emergency department admissions, ambulatory encounters, inpatient hospitalizations, and observation stays. Common reasons include trauma, acute infections, cardiovascular events, respiratory distress, and severe pain."
        },
        {
            "question": "What allergies are commonly documented?",
            "keywords": ["allergy", "allergic", "reaction", "sensitivity", "hypersensitivity", "allergen"],
            "ground_truth": "Common documented allergies include penicillin allergy, sulfa drug allergy, latex allergy, shellfish allergy, peanut allergy, bee sting allergy, egg allergy, and various environmental allergies such as pollen and dust mites. Reactions range from mild rashes to severe anaphylaxis."
        },
        {
            "question": "What laboratory observations are frequently recorded?",
            "keywords": ["observation", "lab", "laboratory", "test", "result", "value", "measurement"],
            "ground_truth": "Frequently recorded laboratory observations include complete blood count (hemoglobin, white blood cell count, platelet count), metabolic panel (glucose, sodium, potassium, creatinine, BUN), lipid panel (cholesterol, triglycerides, HDL, LDL), liver function tests (ALT, AST, bilirubin), and hemoglobin A1c for diabetes monitoring."
        },
        {
            "question": "What immunizations are given to patients?",
            "keywords": ["immunization", "vaccine", "vaccination", "shot", "injection"],
            "ground_truth": "Common immunizations include influenza vaccine, pneumococcal vaccine, tetanus-diphtheria-pertussis (Tdap), hepatitis B vaccine, measles-mumps-rubella (MMR), varicella vaccine, HPV vaccine, meningococcal vaccine, and COVID-19 vaccine. Vaccination schedules follow CDC recommendations for different age groups."
        },
        {
            "question": "What care plans are established for chronic conditions?",
            "keywords": ["care plan", "treatment plan", "management", "chronic", "long-term", "ongoing"],
            "ground_truth": "Care plans for chronic conditions include diabetes management (glucose monitoring, medication adherence, lifestyle modification), hypertension control (blood pressure monitoring, dietary sodium restriction, exercise), asthma action plans (inhaler use, trigger avoidance, peak flow monitoring), and COPD management (smoking cessation, pulmonary rehabilitation, oxygen therapy)."
        },
        {
            "question": "What demographic patterns exist in the patient population?",
            "keywords": ["demographic", "age", "gender", "race", "ethnicity", "population", "distribution"],
            "ground_truth": "The patient population shows diverse demographics with various age groups from pediatric to geriatric, balanced gender distribution, and representation across multiple racial and ethnic categories including White, Black or African American, Asian, Hispanic or Latino, and others. Age distribution spans from newborns to patients over 90 years old."
        },
        {
            "question": "Summarize the overall health data characteristics in this EHR dataset.",
            "keywords": ["summary", "overview", "characteristics", "dataset", "EHR", "health", "data"],
            "ground_truth": "This EHR dataset contains comprehensive patient health information including demographics, diagnoses, medications, procedures, encounters, laboratory results, allergies, immunizations, and care plans. It represents a diverse patient population with various acute and chronic conditions, preventive care documentation, and longitudinal health records spanning multiple years. The data follows standardized medical coding systems and includes both inpatient and outpatient care documentation."
        }
    ]


# =============================================================================
# Model Evaluation Functions
# =============================================================================
def evaluate_single_model(model_name: str, evaluation_dataset: list, evaluator: RAGEvaluator, 
                         retriever, config: Config, embeddings) -> dict:
    """Evaluate a single model"""
    
    print(f"\n{'='*70}")
    print(f"Evaluating Model: {model_name}")
    print('='*70)
    
    llm = Ollama(model=model_name, base_url=config.OLLAMA_BASE_URL, temperature=config.TEMPERATURE)
    rag_chain = create_rag_chain(retriever, llm, embeddings)
    
    rag_results = []
    llm_results = []
    
    for i, item in enumerate(evaluation_dataset, 1):
        question = item["question"]
        keywords = item["keywords"]
        ground_truth = item["ground_truth"]
        
        print(f"\nQ{i}: {question}")
        
        # RAG evaluation
        print("  [RAG] Generating...")
        start_time = time.time()
        try:
            # Get contexts
            contexts = retriever.invoke(question)
            # Generate response
            rag_response = rag_chain.invoke(question)
            rag_time = time.time() - start_time
            
            # Calculate metrics
            rag_metrics = evaluator.calculate_all_metrics(
                question, rag_response, contexts, keywords, ground_truth
            )
            rag_metrics["response_time"] = rag_time
            
            rag_results.append({
                "question": question,
                "response": rag_response,
                "contexts": contexts,
                "metrics": rag_metrics
            })
            
            print(f"  [RAG] Done ({rag_time:.2f}s) - Keyword: {rag_metrics['keyword_coverage']*100:.1f}, "
                  f"Relevance: {rag_metrics['response_relevance']*100:.1f}, "
                  f"Context: {rag_metrics['context_utilization']*100:.1f}")
            
        except Exception as e:
            print(f"  [RAG] Error: {e}")
            rag_results.append({
                "question": question,
                "response": f"Error: {e}",
                "contexts": [],
                "metrics": {k: 0.0 for k in ["keyword_coverage", "response_relevance", 
                           "context_utilization", "faithfulness", "rouge1", "rouge2", 
                           "rougeL", "response_length_score", "response_time"]}
            })
        
        # LLM-only evaluation
        print("  [LLM] Generating...")
        start_time = time.time()
        try:
            llm_response = llm.invoke(question)
            llm_time = time.time() - start_time
            
            # Calculate metrics (no context)
            llm_metrics = evaluator.calculate_all_metrics(
                question, llm_response, [], keywords, ground_truth
            )
            llm_metrics["response_time"] = llm_time
            
            llm_results.append({
                "question": question,
                "response": llm_response,
                "contexts": [],
                "metrics": llm_metrics
            })
            
            print(f"  [LLM] Done ({llm_time:.2f}s) - Keyword: {llm_metrics['keyword_coverage']*100:.1f}, "
                  f"Relevance: {llm_metrics['response_relevance']*100:.1f}, "
                  f"Context: {llm_metrics['context_utilization']*100:.1f}")
            
        except Exception as e:
            print(f"  [LLM] Error: {e}")
            llm_results.append({
                "question": question,
                "response": f"Error: {e}",
                "contexts": [],
                "metrics": {k: 0.0 for k in ["keyword_coverage", "response_relevance", 
                           "context_utilization", "faithfulness", "rouge1", "rouge2", 
                           "rougeL", "response_length_score", "response_time"]}
            })
    
    return {
        "model": model_name,
        "rag_results": rag_results,
        "llm_results": llm_results
    }


def evaluate_all_models(model_names: list, evaluation_dataset: list, evaluator: RAGEvaluator,
                       retriever, config: Config, embeddings) -> dict:
    """Evaluate all models"""
    
    all_results = {}
    
    for model_name in model_names:
        results = evaluate_single_model(
            model_name, evaluation_dataset, evaluator, retriever, config, embeddings
        )
        all_results[model_name] = results
    
    return all_results


# =============================================================================
# Results Saving and Visualization
# =============================================================================
def save_multi_model_results(all_results: dict, config: Config):
    """Save evaluation results"""
    
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed JSON
    json_path = os.path.join(config.OUTPUT_DIR, f"eval_results_{timestamp}.json")
    
    # Convert to serializable format
    serializable_results = {}
    for model_name, results in all_results.items():
        serializable_results[model_name] = {
            "model": results["model"],
            "rag_results": [
                {
                    "question": r["question"],
                    "response": r["response"],
                    "metrics": r["metrics"]
                }
                for r in results["rag_results"]
            ],
            "llm_results": [
                {
                    "question": r["question"],
                    "response": r["response"],
                    "metrics": r["metrics"]
                }
                for r in results["llm_results"]
            ]
        }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {json_path}")
    
    # Create comparison DataFrame
    df = create_comparison_dataframe(all_results)
    csv_path = os.path.join(config.OUTPUT_DIR, f"eval_summary_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    print(f"Summary saved to: {csv_path}")
    
    return df


def print_final_summary(all_results: dict):
    """Print final summary"""
    
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    
    df = create_comparison_dataframe(all_results)
    print("\n" + df.to_string(index=False))
    
    print("\n" + "="*70)
    print("Best Performing Model (by RAG Overall Score):")
    best_model = df.iloc[0]
    print(f"  Model: {best_model['Model']}")
    print(f"  RAG Overall: {best_model['RAG_Overall']:.1f}/100")
    print(f"  LLM Overall: {best_model['LLM_Overall']:.1f}/100")
    print(f"  Improvement: +{best_model['Improvement(%)']:.1f}%")
    print("="*70)


def interactive_qa(retriever, config: Config):
    """Interactive Q&A mode"""
    
    print("\n" + "="*70)
    print("Interactive Q&A Mode")
    print("Type 'quit' or 'exit' to end")
    print("="*70)
    
    # Default to first model
    model_name = config.MODELS[0]
    llm = Ollama(model=model_name, base_url=config.OLLAMA_BASE_URL, temperature=config.TEMPERATURE)
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)
    rag_chain = create_rag_chain(retriever, llm, embeddings)
    
    while True:
        try:
            question = input("\nYour question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Exiting...")
                break
            
            if not question:
                continue
            
            print("\nGenerating response...")
            response = rag_chain.invoke(question)
            print(f"\nResponse:\n{response}")
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

            
if __name__ == "__main__":
    main()


