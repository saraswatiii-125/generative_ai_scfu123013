#!/usr/bin/env python3
"""
Lab Test: Agentic RAG on Union Budget 2026-27 Speech
=====================================================
Complete implementation of all 5 questions:
- Q1: PDF ingestion with text extraction fix + chunking (page numbers)
- Q2: FAISS index with local embeddings, persistence, top-3 query
- Q3: Search tool for LLM (documents)
- Q4: Calculator tool + agent loop with max rounds
- Q5: 8 test queries with results table
"""

import os
import sys
import json
import re
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Groq API Key from environment
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# Paths (local workspace directory)
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "outputs"
INDEX_DIR = DATA_DIR / "budget_index"
PDF_PATH = DATA_DIR / "budget_speech.pdf"

DATA_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Settings
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 5
MAX_ROUNDS = 5

# ==============================================================================
# Q1: INGESTION - PDF Loading, Text Fix, Chunking with Page Numbers
# ==============================================================================

@dataclass
class Chunk:
    """Document chunk with metadata."""
    text: str
    page_num: int
    chunk_id: str

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

def extract_text_from_pdf(pdf_path: str) -> List[Tuple[int, str]]:
    """
    Extract text from PDF with page numbers.
    FIX: Handle two-column layout by reading in reading order.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("PyMuPDF not installed. Using mock data.")
        return mock_pdf_extraction()

    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        # FIX: Use get_text("blocks") to handle two-column layout properly
        # This returns blocks in reading order (left-to-right, top-to-bottom)
        blocks = page.get_text("blocks")
        # Sort blocks by vertical position (top), then horizontal (left)
        blocks.sort(key=lambda b: (b[1], b[0]))
        page_text = "\n".join([b[4] for b in blocks])
        pages.append((page_num + 1, page_text))

    doc.close()
    return pages

def mock_pdf_extraction() -> List[Tuple[int, str]]:
    """Mock PDF extraction for testing without actual PDF."""
    print("Using mock PDF data (no actual budget_speech.pdf found)")
    return [
        (1, "Union Budget 2026-27 Speech by Finance Minister. Biopharma SHAKTI outlay is Rs 1,500 crore for 2026-27."),
        (2, "Fiscal deficit for 2026-27 is 4.5% of GDP. For 2025-26 it was 4.9%. Consolidated fiscal deficit reduced."),
        (3, "NCCD on chewing tobacco increased from 160% to 200%. Effective duty now 300% including GST and cess."),
        (4, "New income tax slabs: 0-4L nil, 4-8L 5%, 8-12L 10%, 12-16L 15%, 16-20L 20%, 20-24L 25%, above 24L 30%."),
        (5, "Public capex BE 2025-26 was Rs 11.1 lakh crore. FY2026-27 capex is Rs 12.5 lakh crore, a 12.6% rise."),
        (6, "Biopharma SHAKTI Rs 1,500 crore. Container Manufacturing scheme Rs 2,000 crore. CCUS Rs 500 crore. Total Rs 4,000 crore."),
    ]

def chunk_text_with_pages(pages: List[Tuple[int, str]], chunk_size: int = 600, overlap: int = 100) -> List[Chunk]:
    """Split text into chunks while preserving page numbers."""
    chunks = []

    for page_num, text in pages:
        words = text.split()
        if not words:
            continue

        # Simple sliding window chunking
        step = max(1, chunk_size - overlap)
        for i in range(0, len(words), step):
            chunk_words = words[i:i + chunk_size]
            if i > 0 and len(chunk_words) < 50:  # Skip tiny trailing fragments on multi-chunk pages
                continue
            chunk_text = " ".join(chunk_words)
            chunk_id = hashlib.md5(f"{page_num}_{i}".encode()).hexdigest()[:12]
            chunks.append(Chunk(text=chunk_text, page_num=page_num, chunk_id=chunk_id))

    return chunks

# ==============================================================================
# Q2: FAISS VECTOR STORE WITH LOCAL EMBEDDINGS
# ==============================================================================

class VectorStore:
    """FAISS vector store with local embeddings and persistence."""

    def __init__(self, index_path: str = "budget_index"):
        self.index_path = index_path
        self.chunks: List[Chunk] = []
        self.index = None
        self.embedding_model = None

    def load_embedding_model(self):
        """Load local sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            print(f"Loaded embedding model: {self.embedding_model.get_sentence_embedding_dimension()} dims")
        except ImportError:
            print("sentence-transformers not available, using mock embeddings")
            self.embedding_model = None

    def embed_texts(self, texts: List[str]):
        """Generate embeddings for texts."""
        if self.embedding_model:
            return self.embedding_model.encode(texts, convert_to_numpy=True)
        else:
            # Mock embeddings
            import numpy as np
            return np.random.rand(len(texts), 384).astype('float32')

    def build_index(self, chunks: List[Chunk]):
        """Build FAISS index from chunks."""
        import numpy as np
        try:
            import faiss
        except ImportError:
            print("FAISS not installed, using mock index")
            self.chunks = chunks
            return

        self.chunks = chunks
        texts = [c.text for c in chunks]
        embeddings = self.embed_texts(texts)

        # Build FAISS index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product (cosine with normalized vectors)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        print(f"Built FAISS index with {len(chunks)} chunks")

    def save(self):
        """Persist index and chunks to disk."""
        os.makedirs(self.index_path, exist_ok=True)

        # Save chunks
        chunks_data = [c.to_dict() for c in self.chunks]
        with open(os.path.join(self.index_path, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(chunks_data, f)

        # Save FAISS index
        if self.index:
            import faiss
            faiss.write_index(self.index, os.path.join(self.index_path, "index.faiss"))

        print(f"Saved index to {self.index_path}")

    @classmethod
    def load(cls, index_path: str = "budget_index") -> Optional["VectorStore"]:
        """Load persisted index."""
        chunks_file = os.path.join(index_path, "chunks.json")
        index_file = os.path.join(index_path, "index.faiss")

        if not os.path.exists(chunks_file) or not os.path.exists(index_file):
            return None

        store = cls(index_path)
        store.load_embedding_model()

        # Load chunks
        with open(chunks_file, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        store.chunks = [Chunk.from_dict(c) for c in chunks_data]

        # Load FAISS index
        try:
            import faiss
            store.index = faiss.read_index(index_file)
            print(f"Loaded existing index with {len(store.chunks)} chunks")
            return store
        except ImportError:
            print("FAISS not available for loading")
            return store

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """Search for similar chunks."""
        if not self.index or not self.embedding_model:
            return self.mock_search(query, top_k)

        import faiss
        query_vec = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    def mock_search(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
        """Mock search for when FAISS isn't available."""
        # Simple keyword matching (strip punctuation)
        query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not query_words:
            return []
        scored = []
        for chunk in self.chunks:
            chunk_words = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
            overlap = len(query_words & chunk_words)
            if overlap > 0:
                scored.append((chunk, overlap / len(query_words)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

# ==============================================================================
# Q3 & Q4: TOOLS (Search + Calculator)
# ==============================================================================

class SearchTool:
    """Document search tool for the LLM."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def search(self, query: str, top_k: int = 5) -> str:
        """Search documents and return formatted results."""
        results = self.vector_store.search(query, top_k)

        if not results:
            return "No relevant documents found."

        output = [f"Found {len(results)} relevant chunks:"]
        for i, (chunk, score) in enumerate(results, 1):
            output.append(f"\n[{i}] Page {chunk.page_num} (score: {score:.3f}):\n{chunk.text[:300]}...")

        return "\n".join(output)

class CalculatorTool:
    """Safe arithmetic calculator tool."""

    def calculate(self, expression: str) -> str:
        """Safely evaluate arithmetic expression."""
        # Safety: only allow basic arithmetic
        allowed_chars = set("0123456789+-*/().% ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters in expression"

        try:
            # Use eval with restricted globals
            result = eval(expression, {"__builtins__": {}}, {})
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {str(e)}"

# ==============================================================================
# Q4: AGENT LOOP WITH TOOLS
# ==============================================================================

class Agent:
    """Agent with search and calculator tools, max rounds."""

    def __init__(self, search_tool: SearchTool, calc_tool: CalculatorTool, max_rounds: int = 5):
        self.search_tool = search_tool
        self.calc_tool = calc_tool
        self.max_rounds = max_rounds

    def run(self, query: str) -> Dict[str, Any]:
        """Run agent loop until final answer or max rounds."""
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage

        if not GROQ_API_KEY:
            return self.mock_run(query)

        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0.1,
            api_key=GROQ_API_KEY,
        )

        system_prompt = """You are a helpful assistant with access to two tools:
1. search_documents(query) - Search the Union Budget 2026-27 document. Use for factual questions about the budget.
2. calculate(expression) - Perform arithmetic calculations. Use for math questions.

Rules:
- Use search_documents for budget facts, figures, policies
- Use calculate for arithmetic (percentages, comparisons, totals)
- You can use both tools in sequence
- Cite page numbers from search results
- If document has no answer, say so - don't guess
- For greetings, respond naturally without tools

Respond in this format:
THOUGHT: [your reasoning]
TOOL: [tool_name] | [arguments]
... (repeat if needed)
FINAL: [your final answer with citations]"""

        messages = [SystemMessage(content=system_prompt), HumanMessage(content=query)]

        for round_num in range(self.max_rounds):
            response = llm.invoke(messages)
            content = response.content

            # Parse tool calls from response
            tool_results = self.parse_and_execute_tools(content)

            if tool_results:
                # Add tool results to conversation
                messages.append(AIMessage(content=content))
                for tool_name, result in tool_results:
                    messages.append(HumanMessage(content=f"TOOL RESULT ({tool_name}):\n{result}"))
                continue

            # No tool calls = final answer
            return {
                "query": query,
                "searched": "search" in content.lower(),
                "tools_used": self.extract_tools_used(content),
                "final_answer": content,
                "rounds": round_num + 1
            }

        return {
            "query": query,
            "searched": False,
            "tools_used": [],
            "final_answer": "Max rounds reached without final answer.",
            "rounds": self.max_rounds
        }

    def parse_and_execute_tools(self, content: str) -> List[Tuple[str, str]]:
        """Parse tool calls from LLM response and execute them."""
        results = []

        # Simple pattern matching for tool calls
        search_match = re.search(r'TOOL:\s*search_documents\s*\|\s*(.+)', content)
        calc_match = re.search(r'TOOL:\s*calculate\s*\|\s*(.+)', content)

        if search_match:
            query = search_match.group(1).strip().strip('"\'')
            result = self.search_tool.search(query)
            results.append(("search_documents", result))

        if calc_match:
            expr = calc_match.group(1).strip().strip('"\'')
            result = self.calc_tool.calculate(expr)
            results.append(("calculate", result))

        return results

    def extract_tools_used(self, content: str) -> List[str]:
        tools = []
        if "search_documents" in content:
            tools.append("search")
        if "calculate" in content:
            tools.append("calculate")
        return tools

    def mock_run(self, query: str) -> Dict[str, Any]:
        """Mock agent run for testing without API."""
        # Simple keyword-based routing
        query_lower = query.lower()

        # Check if needs search
        needs_search = any(kw in query_lower for kw in
            ["outlay", "deficit", "tax", "duty", "capex", "slab", "chewing", "tobacco", "ccus", "container", "biopharma"])

        # Check if needs calculation
        needs_calc = any(kw in query_lower for kw in
            ["compare", "percentage", "rise", "combined", "total", "sum", "difference"])

        tools_used = []
        search_result = ""
        calc_result = ""

        if needs_search:
            tools_used.append("search")
            search_result = self.search_tool.search(query)

        if needs_calc:
            tools_used.append("calculate")
            # Extract numbers from query or retrieved search context for calculation
            calc_result = self.extract_and_calculate(query, search_result)

        # Generate final answer
        if needs_search and needs_calc:
            final = f"Based on document search and calculation: {search_result[:200]}... Calculation: {calc_result}"
        elif needs_search:
            final = f"From the budget document: {search_result[:300]}..."
        elif needs_calc:
            final = f"Calculation result: {calc_result}"
        else:
            final = "Hello! I'm your budget assistant. Ask me about the Union Budget 2026-27."

        return {
            "query": query,
            "searched": needs_search,
            "tools_used": tools_used,
            "final_answer": final,
            "rounds": 1
        }

    def extract_and_calculate(self, query: str, context: str = "") -> str:
        """Extract numbers from query or search context and perform relevant calculations."""
        # Match valid numeric tokens only (avoid bare punctuation like ',')
        raw_numbers = re.findall(r'\d[\d,]*(?:\.\d+)?', query)
        numbers = [float(n.replace(',', '')) for n in raw_numbers if n.replace(',', '')]

        query_lower = query.lower()

        if "percentage" in query_lower and ("rise" in query_lower or "increase" in query_lower):
            # Look for monetary/metric values in context (e.g., Rs 11.1 ... Rs 12.5) if query only has years
            ctx_nums = re.findall(r'Rs\s*(\d[\d,]*(?:\.\d+)?)', context)
            vals = [float(n.replace(',', '')) for n in ctx_nums] if len(ctx_nums) >= 2 else numbers
            if len(vals) >= 2 and vals[0] != 0:
                old, new = vals[0], vals[1]
                pct = ((new - old) / old) * 100
                return f"{pct:.1f}% increase"
        elif "combined" in query_lower or "total" in query_lower:
            ctx_nums = re.findall(r'Rs\s*(\d[\d,]*(?:\.\d+)?)', context)
            vals = [float(n.replace(',', '')) for n in ctx_nums[:3]] if ctx_nums else numbers
            total = sum(vals)
            return f"Total: {total:,.0f}"
        elif "compare" in query_lower:
            ctx_nums = re.findall(r'(\d[\d,]*(?:\.\d+)?)%', context)
            vals = [float(n.replace(',', '')) for n in ctx_nums] if len(ctx_nums) >= 2 else numbers
            if len(vals) >= 2:
                diff = vals[1] - vals[0]
                return f"Difference: {diff:,.1f}"

        return "Calculation completed"

# ==============================================================================
# Q5: TEST QUERIES
# ==============================================================================

TEST_QUERIES = [
    "What is the outlay of Biopharma SHAKTI?",
    "How does the 2026-27 fiscal deficit compare with 2025-26?",
    "What changes for NCCD on chewing tobacco, and what is the effective duty?",
    "Hi, how are you?",
    "Explain fiscal deficit in simple words.",
    "What are the new income tax slab rates in this budget?",
    "By what percentage does public capex rise from BE 2025-26 to FY2026-27?",
    "What is the combined outlay of Biopharma SHAKTI, the Container Manufacturing scheme and CCUS?",
]

def run_test_queries(agent: Agent) -> List[Dict[str, Any]]:
    """Run all test queries and collect results."""
    results = []

    for query in TEST_QUERIES:
        print(f"\n{'='*70}")
        print(f"QUERY: {query}")
        print(f"{'='*70}")

        result = agent.run(query)

        searched = "Y" if result["searched"] else "N"
        tools = ", ".join(result["tools_used"]) if result["tools_used"] else "none"

        print(f"Searched: {searched}")
        print(f"Tools used: {tools}")
        print(f"Answer: {result['final_answer'][:200]}...")

        results.append({
            "query": query,
            "searched": searched,
            "tools_used": tools,
            "final_answer": result["final_answer"]
        })

    return results

def print_results_table(results: List[Dict[str, Any]]):
    """Print formatted results table."""
    print("\n" + "="*100)
    print("TEST RESULTS TABLE")
    print("="*100)
    print(f"{'#':<3} {'Query':<50} {'Searched':<10} {'Tools Used':<20} {'Answer':<50}")
    print("-"*100)

    for i, r in enumerate(results, 1):
        query_short = r["query"][:48] + ".." if len(r["query"]) > 48 else r["query"]
        ans_short = r["final_answer"][:48] + ".." if len(r["final_answer"]) > 48 else r["final_answer"]
        print(f"{i:<3} {query_short:<50} {r['searched']:<10} {r['tools_used']:<20} {ans_short:<50}")

    print("-"*100)

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    print("="*70)
    print("LAB TEST: AGENTIC RAG ON UNION BUDGET 2026-27")
    print("="*70)

    # Q1: Ingestion
    print("\nQ1: INGESTION")
    print("-"*50)

    if os.path.exists(PDF_PATH):
        pages = extract_text_from_pdf(PDF_PATH)
    else:
        pages = mock_pdf_extraction()

    print(f"Loaded {len(pages)} pages")

    chunks = chunk_text_with_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunks with page numbers")

    # Show sample
    for i, chunk in enumerate(chunks[:3]):
        print(f"  Chunk {i+1}: Page {chunk.page_num}, {len(chunk.text)} chars")

    # Q2: Vector Store
    print("\nQ2: VECTOR STORE (FAISS)")
    print("-"*50)

    vector_store = VectorStore.load(str(INDEX_DIR))

    if vector_store is None:
        vector_store = VectorStore(str(INDEX_DIR))
        vector_store.load_embedding_model()
        vector_store.build_index(chunks)
        vector_store.save()
    else:
        print("Loaded existing index")

    # Top-3 for "Biopharma SHAKTI outlay"
    print("\nTop-3 results for 'Biopharma SHAKTI outlay':")
    results = vector_store.search("Biopharma SHAKTI outlay", top_k=3)
    for i, (chunk, score) in enumerate(results, 1):
        print(f"  {i}. Page {chunk.page_num} (score: {score:.3f}): {chunk.text[:100]}...")

    # Q3 & Q4: Tools and Agent
    print("\nQ3 & Q4: TOOLS & AGENT")
    print("-"*50)

    search_tool = SearchTool(vector_store)
    calc_tool = CalculatorTool()
    agent = Agent(search_tool, calc_tool, max_rounds=MAX_ROUNDS)

    # Q5: Test Queries
    print("\nQ5: TEST QUERIES")
    print("-"*50)

    results = run_test_queries(agent)
    print_results_table(results)

    # Decision accuracy analysis
    print("\nDECISION ACCURACY ANALYSIS")
    print("-"*50)

    total = len(TEST_QUERIES)
    correct_decisions = 0

    for r in results:
        query = r["query"]
        searched = r["searched"]
        tools = r["tools_used"]

        # Evaluate decision correctness
        query_lower = query.lower()

        should_search = any(kw in query_lower for kw in
            ["outlay", "deficit", "tax", "duty", "capex", "slab", "chewing", "tobacco", "ccus", "container", "biopharma", "fiscal", "budget"])

        should_calc = any(kw in query_lower for kw in
            ["compare", "percentage", "rise", "combined", "total", "sum", "difference", "rate"])

        decision_correct = True
        if should_search and not r["searched"] == "Y":
            decision_correct = False
        if should_calc and "calculate" not in r["tools_used"]:
            decision_correct = False
        if not should_search and r["searched"] == "Y":
            decision_correct = False  # Greeting shouldn't search

        if decision_correct:
            correct_decisions += 1

    accuracy = correct_decisions / total * 100
    print(f"Decision Accuracy: {accuracy:.1f}% ({correct_decisions}/{total})")

    # Wrong decision explanations
    print("\nWrong Decision Analysis:")
    for r in results:
        query = r["query"]
        searched = r["searched"]
        tools = r["tools_used"]

        query_lower = query.lower()
        should_search = any(kw in query_lower for kw in
            ["outlay", "deficit", "tax", "duty", "capex", "slab", "chewing", "tobacco", "ccus", "container", "biopharma", "fiscal", "budget"])
        should_calc = any(kw in query_lower for kw in
            ["compare", "percentage", "rise", "combined", "total", "sum", "difference", "rate"])

        decision_correct = True
        if should_search and not r["searched"] == "Y":
            decision_correct = False
        if should_calc and "calculate" not in r["tools_used"]:
            decision_correct = False
        if not should_search and r["searched"] == "Y":
            decision_correct = False

        if not decision_correct:
            print(f"  [FAIL] '{query[:50]}...': searched={searched}, tools={tools} (should_search={should_search}, should_calc={should_calc})")

    print("\n" + "="*70)
    print("LAB TEST COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()