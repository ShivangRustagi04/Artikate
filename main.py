
import os
import json
import re
import time
from typing import List, Tuple
import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import openai
import spacy
from dotenv import load_dotenv
from tqdm import tqdm

# Load environment variables from .env if present
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

# ---------- Config ----------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers
OPENAI_MODEL = "gpt-4o-mini"  # change to your preferred OpenAI model
DEFAULT_CHUNK_SIZE = 256  # characters per chunk when chunking facts
TOP_K = 5

# ---------- Utilities ----------
@st.cache_resource
def load_embedder(model_name: str = EMBED_MODEL_NAME):
    model = SentenceTransformer(model_name)
    return model

@st.cache_resource
def load_spacy_model():
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        # fallback to downloading model (streamlit environment may block)
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    return nlp

# simple chunker by characters but tries to split on sentence boundaries
sentence_split_re = re.compile(r'(?<=[.!?])\s+')

def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> List[str]:
    # naive chunking: split into sentences and merge until chunk_size
    sents = sentence_split_re.split(text.strip())
    chunks = []
    current = ""
    for s in sents:
        if len(current) + len(s) + 1 <= chunk_size:
            current = (current + " " + s).strip()
        else:
            if current:
                chunks.append(current)
            # if single sentence is longer than chunk_size, cut it
            if len(s) > chunk_size:
                for i in range(0, len(s), chunk_size):
                    chunks.append(s[i:i+chunk_size])
                current = ""
            else:
                current = s
    if current:
        chunks.append(current)
    return chunks

# ---------- Factbase ingestion / indexing ----------
class FactIndex:
    def __init__(self, embedder: SentenceTransformer):
        self.embedder = embedder
        self.index = None
        self.facts = []  # list of strings (chunks)
        self.embeddings = None
        self.dim = embedder.get_sentence_embedding_dimension()

    def build_from_texts(self, texts: List[str], chunk_size: int = DEFAULT_CHUNK_SIZE):
        # texts: list of raw fact strings -> chunk and embed
        self.facts = []
        for t in texts:
            chunks = chunk_text(t, chunk_size)
            self.facts.extend(chunks)
        if not self.facts:
            raise ValueError("No fact chunks provided")
        # compute embeddings
        emb = self.embedder.encode(self.facts, show_progress_bar=True, convert_to_numpy=True)
        self.embeddings = emb.astype('float32')
        # build FAISS index
        self.index = faiss.IndexFlatIP(self.dim)  # inner product
        # normalize for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)

    def query(self, query_text: str, top_k: int = TOP_K) -> List[Tuple[str, float]]:
        q_emb = self.embedder.encode([query_text], convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            results.append((self.facts[idx], float(score)))
        return results

# ---------- Claim / entity extraction ----------
def extract_candidate_claims(text: str, nlp) -> List[str]:
    """Return a list of candidate claims to verify.
    Strategy (simple):
      - extract named entities
      - extract noun_chunks
      - heuristics: sentences containing numbers, dates, or modal verbs
    """
    doc = nlp(text)
    candidates = set()
    # Entities
    for ent in doc.ents:
        candidates.add(ent.text.strip())
    # Noun chunks (short)
    for nc in doc.noun_chunks:
        s = nc.text.strip()
        if 3 <= len(s.split()) <= 8:
            candidates.add(s)
    # Sentences with modal verbs or numbers likely contain claims
    for sent in doc.sents:
        if any(tok.tag_ in ("MD",) for tok in sent):
            candidates.add(sent.text.strip())
        if any(tok.like_num for tok in sent):
            candidates.add(sent.text.strip())
    # As fallback, include full text if nothing
    if not candidates:
        candidates.add(text.strip())
    # return ordered by length (prefer longer sentences first)
    cand_list = sorted(list(candidates), key=lambda x: len(x), reverse=True)
    return cand_list[:10]

# ---------- Prompting / LLM Comparison ----------
def build_comparison_prompt(claim: str, retrieved: List[Tuple[str, float]]) -> str:
    evidence_text = "\n\n".join([f"- {t} (score={s:.3f})" for t, s in retrieved])
    prompt = f"""You are a fact-checking assistant.

Claim: {claim}

Retrieved evidence (from trusted sources):
{evidence_text}

Task: Based on the retrieved evidence, answer the following in JSON only with keys: verdict, confidence, reasoning, matched_evidence
- verdict must be one of: True, False, Unverifiable
- confidence: number between 0 and 1 (two decimals)
- reasoning: short explanation (1-3 sentences)
- matched_evidence: list of the evidence strings that support your verdict

Rules:
- If the evidence directly affirms the claim (matching scope, timeline, and actor), return True.
- If the evidence directly contradicts the claim, return False.
- If evidence is ambiguous, partial, or missing essential elements (e.g., claim says "all farmers" but evidence covers only a subset), return Unverifiable.

Respond in JSON only. Be concise."""
    return prompt

def call_openai_chat(prompt: str, model: str = OPENAI_MODEL, temperature: float = 0.0) -> str:
    if not openai.api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Set it as environment variable or in .env")
    # Use ChatCompletion (gpt-3.5/4 style). Adjust call for your account.
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful fact-checker."},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=500,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        # fallback to Completion if ChatCompletion not available for chosen model
        try:
            resp = openai.Completion.create(
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=500,
            )
            return resp.choices[0].text.strip()
        except Exception as e2:
            raise

# ---------- Streamlit App ----------
def main():
    st.set_page_config(page_title="LLM Fact Checker", layout="wide")
    st.title("🕵️‍♂️ LLM-Powered Fact Checker — RAG Prototype")

    # Left pane: settings / uploads
    with st.sidebar:
        st.header("1) Trusted Factbase")
        facts_file = st.file_uploader(
            "Upload a CSV of trusted facts (column 'text') or a .txt (one fact per line)", 
            type=["csv", "txt"], 
            key="facts"
        )
        st.markdown("Or use the sample factbase provided below for demo.")
        use_demo = st.button("Load demo factbase")

        st.header("2) Retrieval settings")
        top_k = st.number_input("Top-k retrieved facts", min_value=1, max_value=10, value=TOP_K)
        chunk_size = st.slider("Chunk size (characters)", min_value=100, max_value=800, value=DEFAULT_CHUNK_SIZE)
        st.write("OpenAI model:")
        model_choice = st.text_input("OpenAI model name", value=OPENAI_MODEL)

        st.header("3) Advanced")
        reset_index = st.button("Reset index")

    # Main area: input and results
    st.subheader("Enter the social media post / news statement to check")
    user_text = st.text_area(
        "Text to fact-check", 
        height=160, 
        placeholder='e.g., "The Indian government has announced free electricity to all farmers starting July 2025."'
    )

    # Load resources
    embedder = load_embedder()
    nlp = load_spacy_model()

    # demo facts if requested or no upload
    demo_facts = [
        "The Government of India announced a subsidy for agricultural electricity charges for 10 million small farmers on June 10, 2025.",
        "State X implemented free electricity for registered farmers in pilot districts starting July 2025.",
        "The Central government did not announce nationwide free electricity for all farmers as of June 2025.",
        "A press release on July 1, 2025 stated additional support measures for irrigation projects but did not promise free electricity to every farmer.",
        "An opposition leader claimed that the government promised free electricity to all farmers starting July 2025, but no official notification exists yet.",
    ]

    facts_texts = []
    if use_demo or (facts_file is None):
        facts_texts = demo_facts
    else:
        if facts_file is not None:
            fname = facts_file.name
            if fname.lower().endswith('.csv'):
                df = pd.read_csv(facts_file)
                # expect a column named 'text' or 'fact'
                if 'text' in df.columns:
                    facts_texts = df['text'].dropna().astype(str).tolist()
                elif 'fact' in df.columns:
                    facts_texts = df['fact'].dropna().astype(str).tolist()
                else:
                    # try first column
                    facts_texts = df.iloc[:,0].dropna().astype(str).tolist()
            elif fname.lower().endswith('.txt'):
                raw = facts_file.read().decode('utf8')
                facts_texts = [line.strip() for line in raw.splitlines() if line.strip()]

    # build index (cache in session state)
    if 'fact_index' not in st.session_state or reset_index:
        st.session_state['fact_index'] = None
        
    if st.session_state.get('fact_index') is None and facts_texts:
        with st.spinner("Building embeddings and FAISS index... (this may take a moment) "):
            fi = FactIndex(embedder)
            try:
                fi.build_from_texts(facts_texts, chunk_size)
                st.session_state['fact_index'] = fi
                st.success(f"Indexed {len(fi.facts)} fact chunks.")
            except Exception as e:
                st.error(f"Failed to build index: {e}")
                return
                
    fi = st.session_state.get('fact_index')

    col1, col2 = st.columns([2, 3])
    
    with col1:
        st.markdown("### Candidate claims extracted")
        if user_text:
            candidates = extract_candidate_claims(user_text, nlp)
            for i, c in enumerate(candidates):
                st.write(f"{i+1}. {c}")
        else:
            st.info("Enter text to extract candidate claims.")

    with col2:
        st.markdown("### Verdict / Evidence")
        if st.button("Run fact-check"):
            if not user_text.strip():
                st.warning("Please enter text to check.")
            elif fi is None:
                st.warning("Please load a factbase first.")
            else:
                # pick top candidate claim (for prototype) or allow user to choose
                candidates = extract_candidate_claims(user_text, nlp)
                claim_to_check = candidates[0]
                st.info(f"Checking claim: {claim_to_check}")
                
                # retrieve
                retrieved = fi.query(claim_to_check, top_k=top_k)
                st.markdown("**Top retrieved evidence:**")
                for t, s in retrieved:
                    st.write(f"- {t}  (score={s:.3f})")
                    
                # prompt LLM
                prompt = build_comparison_prompt(claim_to_check, retrieved)
                with st.spinner("Asking LLM to compare claim vs evidence..."):
                    try:
                        raw = call_openai_chat(prompt, model=model_choice, temperature=0.0)
                        st.markdown("**LLM raw response:**")
                        st.code(raw)
                        
                        # try parsing JSON from response
                        try:
                            parsed = json.loads(raw)
                        except Exception:
                            # if LLM added text outside JSON, try to find JSON substring
                            m = re.search(r"\{[\s\S]*\}", raw)
                            if m:
                                parsed = json.loads(m.group(0))
                            else:
                                parsed = {
                                    "verdict": "Unverifiable", 
                                    "confidence": 0.0, 
                                    "reasoning": raw, 
                                    "matched_evidence": []
                                }
                                
                        st.success(f"Verdict: {parsed.get('verdict')} (confidence={parsed.get('confidence')})")
                        st.markdown("**Evidence used:**")
                        for ev in parsed.get('matched_evidence', []):
                            st.write(f"- {ev}")
                        st.markdown("**Reasoning:**")
                        st.write(parsed.get('reasoning', ''))

                        # JSON download
                        result_json = json.dumps(parsed, indent=2)
                        st.download_button(
                            "Download result JSON", 
                            result_json, 
                            file_name="factcheck_result.json"
                        )

                    except Exception as e:
                        st.error(f"LLM call failed: {e}")

    st.markdown("---")
    st.info("Tip: Use a curated CSV of official press releases (PIB, Ministry pages) as the trusted factbase for higher accuracy.")
    st.write("Made for technical assignment: LLM-Powered Fact Checker (RAG).")

if __name__ == '__main__':
    main()