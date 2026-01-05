import os
import time
import numpy as np
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()

# Configuration
DB_PATH = "./chroma_db"

def calculate_metrics():
    print("--- Starting Detailed Evaluation ---")
    
    # 1. Setup Resources
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found. Please check your .env file.")
        return

    embedding_function = OpenAIEmbeddings(model="text-embedding-3-small")
    
    if not os.path.exists(DB_PATH):
        print("Error: Chroma DB not found. Run ingest.py first.")
        return
        
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # --- GROUND TRUTH DATA (Extracted from your PDFs) ---
    test_data = [
        {
            "question": "What is the vision of the National University of Computer and Emerging Sciences?",
            "reference_answer": "To produce world-class professionals, who are responsible citizens and good human beings.",
            "key_keywords": ["world-class professionals", "responsible citizens", "good human beings"],
            "source_doc": "Annual Report"
        },
        {
            "question": "Where is the Islamabad Campus located?",
            "reference_answer": "The Islamabad campus is situated along the Srinagar Highway.",
            "key_keywords": ["Islamabad", "Srinagar Highway"],
            "source_doc": "Annual Report"
        },
        {
            "question": "What are the three main categories of a Balance Sheet?",
            "reference_answer": "The Balance sheet has 3 main categories: Assets, Liabilities, and Equity.",
            "key_keywords": ["Assets", "Liabilities", "Equity", "Balance sheet"],
            "source_doc": "Financials"
        },
        {
            "question": "What is the eligibility criteria to register for FYP-1?",
            "reference_answer": "A student who has completed 100 credit hours is eligible to register in FYP-1.",
            "key_keywords": ["100 credit hours", "eligible", "FYP-1"],
            "source_doc": "FYP Handbook"
        },
        {
            "question": "What are the minimum passing marks for an FYP student?",
            "reference_answer": "As per current policy, the minimum passing marks for an FYP student are 50%.",
            "key_keywords": ["minimum passing marks", "50%", "FYP"],
            "source_doc": "FYP Handbook"
        }
    ]

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    
    print(f"Evaluating {len(test_data)} test cases...\n")

    total_precision = 0
    total_bleu = 0
    total_rouge = 0
    total_cosine = 0
    total_latency = 0
    
    for i, item in enumerate(test_data):
        query = item["question"]
        ref = item["reference_answer"]
        print(f"Test Case {i+1}: {query}")

        # --- A. Retrieval Metrics ---
        start_time = time.time()
        docs = retriever.invoke(query)
        latency = time.time() - start_time
        total_latency += latency
        
        # Check if retrieved docs contain keywords
        retrieved_text = " ".join([d.page_content for d in docs])
        
        # Simple keyword matching to estimate if the right chunk was found
        hits = 0
        for k in item["key_keywords"]:
            if k.lower() in retrieved_text.lower():
                hits += 1
        
        # Precision: Did we find at least half the keywords?
        relevant_retrieved = 1 if hits >= len(item["key_keywords"]) / 2 else 0
        total_precision += relevant_retrieved

        # --- B. Generation Metrics ---
        # Generate Answer
        msg = [
            ("system", "You are a helpful assistant. Answer the question strictly based on the context provided."), 
            ("human", f"Context: {retrieved_text}\n\nQuestion: {query}")
        ]
        generated_answer = llm.invoke(msg).content
        
        # 1. BLEU Score (Text Overlap)
        ref_tokens = ref.split()
        gen_tokens = generated_answer.split()
        try:
            # Using Bigram (2-word) matching
            bleu = sentence_bleu([ref_tokens], gen_tokens, weights=(0.5, 0.5)) 
        except:
            bleu = 0
        
        # 2. ROUGE Score (Recall)
        rouge_scores = scorer.score(ref, generated_answer)
        rouge_l = rouge_scores['rougeL'].fmeasure
        
        # 3. Cosine Similarity (Semantic Meaning)
        emb_ref = embedding_function.embed_query(ref)
        emb_gen = embedding_function.embed_query(generated_answer)
        cosine_sim = cosine_similarity([emb_ref], [emb_gen])[0][0]

        # Accumulate
        total_bleu += bleu
        total_rouge += rouge_l
        total_cosine += cosine_sim

        print(f"   Answer Generated: {generated_answer}")
        print(f"   Latency: {latency:.4f}s")
        print(f"   Retrieval Hit: {'YES' if relevant_retrieved else 'NO'} ({hits}/{len(item['key_keywords'])} keywords)")
        print(f"   BLEU: {bleu:.4f} | ROUGE-L: {rouge_l:.4f} | Cosine: {cosine_sim:.4f}")
        print("-" * 30)

    # Averages
    n = len(test_data)
    print(f"\n--- Final System Metrics (Average over {n} runs) ---")
    print(f"Mean Latency: {total_latency/n:.4f}s")
    print(f"Retrieval Precision (Hit Rate): {total_precision/n:.2f}")
    print(f"Avg BLEU Score: {total_bleu/n:.4f}")
    print(f"Avg ROUGE-L Score: {total_rouge/n:.4f}")
    print(f"Avg Semantic Similarity: {total_cosine/n:.4f}")

if __name__ == "__main__":
    calculate_metrics()