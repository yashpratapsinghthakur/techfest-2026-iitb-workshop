# Part 1: Build RAG from Scratch 

> **TechFest 2026 · IIT Bombay** · Workshop by [Vinayak Gavariya](https://github.com/vinayakgavariya)
>
>  ~35 minutes ·  Python 3.8+ ·  **zero pip installs** (only the optional PDF step uses `pypdf`)

By the end you will have a chatbot that answers questions about documents
the LLM has **never seen**, and you'll understand every line of it, because
you'll write the important lines yourself. No LangChain, no vector database, no numpy.

---

## What is RAG?

LLMs know a lot, but they don't know **your** data: your company handbook,
your college notes, yesterday's emails. Ask one "How many casual leaves do I get
at Pixel Chai Labs?" and it will either refuse or, worse, confidently make
something up.

**R**etrieval-**A**ugmented **G**eneration fixes this in three moves:

```
                ┌──────────────┐
  question ───► │ 1. RETRIEVE  │  find the most relevant chunks of your documents
                └──────┬───────┘
                       ▼
                ┌──────────────┐
                │ 2. AUGMENT   │  paste those chunks into the prompt as "context"
                └──────┬───────┘
                       ▼
                ┌──────────────┐
                │ 3. GENERATE  │  the LLM answers using that context
                └──────┬───────┘
                       ▼
                    answer (with sources!)
```

And before any of that, we **index** the documents once:

```
  .txt files ──► chunks ──► vectors (embeddings) ──► vector store
     step 1       step 1          step 2                step 3
```

Our data is the handbook of **Pixel Chai Labs**, a made-up startup (see the
[`data/`](data) folder). Because it's fictional, no LLM can know the answers.
Only RAG can.

---

## How this workshop works

> 🧰 **First time here?** Do **[Step 0: Setup](../SETUP.md)** first: install Python and git, download the code, and check it runs (~10 min).

Then, from the `techfest-2026-iitb-workshop` folder:

```bash
cd 01-rag-from-scratch
python3 rag.py 1
```

Open **[`rag.py`](rag.py)** in your editor. It already runs, but the
interesting parts are marked `# TODO`. For each step:

1. 📖 Read the idea.
2. 📝 Fill in that step's TODOs in `rag.py`.
3. ▶️ Run `python3 rag.py <step>` and compare with the expected output.
4. 💡 Stuck for more than a few minutes? Click **Show solution**.
5. 🆘 Fell behind? Copy the checkpoint over your file and keep going:
   `cp checkpoints/step2_embeddings.py rag.py` (on Windows: `copy checkpoints\step2_embeddings.py rag.py`).

Each checkpoint is `rag.py` with all steps up to that one filled in.

---

## Step 1: Load and chunk the documents (6 min)

**Why chunk?** A whole document is too big and too unfocused to paste into a
prompt. We cut each document into small pieces (~50 words) so we can later
pick *only* the pieces that matter.

**Why overlap?** If a sentence gets cut in half at a chunk border, the
overlap (10 words) makes sure it still appears whole in one of the chunks.

```
words:   w0 w1 ... w49 w50 ... w89 w90 ...
chunk 1: [w0 ............ w49]
chunk 2:            [w40 ............ w89]      ← starts 40 words later (50 - 10)
chunk 3:                       [w80 ............ w129]
```

**📝 Your task:** fill in `TODO 1a` (`load_documents`) and `TODO 1b` (`chunk_text`).

```bash
python3 rag.py 1
```

```
Loaded 4 documents
Created 17 chunks

[hackathon_rules.txt] Pixel Chai Labs - Chai Hacks Internal Hackathon Chai Hacks is the internal hacka...
[hackathon_rules.txt] Teams can have a minimum of 2 and a maximum of 4 members. At least one team memb...
[hackathon_rules.txt] criteria: impact, creativity, technical depth and quality of the demo. Each team...
```

<details>
<summary>💡 Show solution</summary>

```python
# ---------------------------------------------------------------
# STEP 1: Load documents and split them into chunks
# ---------------------------------------------------------------
def load_documents(folder):
    """Read every .txt file in `folder` into a list of {"source", "text"}."""
    documents = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            documents.append({"source": os.path.basename(path), "text": f.read()})
    return documents


def chunk_text(text, chunk_size=50, overlap=10):
    """Split text into windows of `chunk_size` words that overlap a little."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def make_chunks(documents):
    """Chunk every document, remembering which file each chunk came from."""
    chunks = []
    for doc in documents:
        for piece in chunk_text(doc["text"]):
            chunks.append({"source": doc["source"], "text": piece})
    return chunks
```

</details>

> 💡 **Try it:** change `chunk_size` to 20 or 200. How does the number of chunks change?

---

## Step 2: Turn text into numbers (embeddings) (8 min)

Computers can't compare meaning directly, but they're great at comparing
**lists of numbers**. An *embedding* turns text into a vector, a list of numbers,
so that similar texts get similar vectors.

Real systems use neural networks for this. We'll build the classic version
by hand: **TF-IDF**.

- **TF (term frequency):** how often does a word appear *in this chunk*?
- **IDF (inverse document frequency):** how *rare* is the word across *all* chunks?
  "Pixel" appears everywhere, so it's useless for search and gets a low weight.
  "dosa" appears once, so it's very informative and gets a high weight.

The vector has one slot per word in our vocabulary. Slot value = TF × IDF.
`tokenize()` (lowercase, drop stopwords, tiny stemmer) is already written for you.

**📝 Your task:** fill in `TODO 2a` (the IDF weights in `fit`) and `TODO 2b` (the vector in `embed`).

```bash
python3 rag.py 2
```

```
Vocabulary size: 244 words

Tokens: ['casual', 'leave']
Vector length: 244
Non-zero entries: {'casual': 1.252, 'leave': 1.049}
```

"how", "many", "do", "I", "get" were dropped as stopwords, and "leaves" became
"leave". Out of 244 slots only 2 are non-zero. That's normal for TF-IDF
("sparse" vectors). And "casual" weighs more than "leave": it's rarer.

<details>
<summary>💡 Show solution</summary>

```python
# ---------------------------------------------------------------
# STEP 2: Turn text into vectors (embeddings) with TF-IDF
# ---------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and",
    "or", "in", "on", "at", "for", "with", "by", "it", "this", "that", "as",
    "from", "what", "how", "do", "does", "i", "you", "we", "can", "my", "your",
    "get", "there", "which", "who", "when", "many", "much",
}


def tokenize(text):
    """'How many Leaves do I get?' -> ['leave']"""
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s"):  # a tiny "stemmer": leaves -> leave
            word = word[:-1]
        tokens.append(word)
    return tokens


class TfidfEmbedder:
    """Rare words get a high weight, common words get a low weight."""

    def fit(self, texts):
        all_tokens = [tokenize(t) for t in texts]
        self.vocab = sorted({word for tokens in all_tokens for word in tokens})
        self.index = {word: i for i, word in enumerate(self.vocab)}
        # Document frequency: in how many chunks does each word appear?
        df = Counter(word for tokens in all_tokens for word in set(tokens))
        n = len(texts)
        self.idf = {word: math.log((1 + n) / (1 + df[word])) + 1 for word in self.vocab}

    def embed(self, text):
        counts = Counter(tokenize(text))
        total = sum(counts.values()) or 1
        vector = [0.0] * len(self.vocab)
        for word, count in counts.items():
            if word in self.index:  # words we never saw are ignored
                vector[self.index[word]] = (count / total) * self.idf[word]
        return vector
```

</details>

---

## Step 3: Retrieval, finding the best chunks (7 min)

To compare two vectors we use **cosine similarity**, the cosine of the angle between them:

```
              a · b              1.0  →  same direction  (very similar)
cos(θ) = ───────────────        0.0  →  nothing in common
           |a| × |b|
```

where `a · b` = sum of `a[i] * b[i]`, and `|a|` = square root of the sum of `a[i]²`.

A **vector store** is just: keep every chunk with its vector; to search, embed
the question and sort all chunks by similarity. Real vector databases do exactly
this, just with clever indexes so it's fast for millions of chunks.

**📝 Your task:** fill in `TODO 3a` (`cosine_similarity`) and `TODO 3b` (`VectorStore.search`).

```bash
python3 rag.py 3
```

```

Q: How many casual leaves do I get?
  0.648  [leave_policy.txt] Pixel Chai Labs - Leave Policy Every full-time employee at P...
  0.415  [leave_policy.txt] can be carried forward to the next year, up to a maximum of ...
  0.372  [leave_policy.txt] leaves in a row, you must share a doctor's note with the Peo...

Q: What is the WiFi password?
  0.433  [wifi_and_it.txt] Pixel Chai Labs - WiFi and IT Support The office WiFi networ...
  0.000  [hackathon_rules.txt] Pixel Chai Labs - Chai Hacks Internal Hackathon Chai Hacks i...
  0.000  [hackathon_rules.txt] Teams can have a minimum of 2 and a maximum of 4 members. At...
```

🎉 **This is the "R" in RAG.** The right chunks come out on top, with no LLM involved yet.

<details>
<summary>💡 Show solution</summary>

```python
# ---------------------------------------------------------------
# STEP 3: Find the most similar chunks (retrieval)
# ---------------------------------------------------------------
def cosine_similarity(a, b):
    """1.0 = pointing the same way (very similar), 0.0 = nothing in common."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """A (very) tiny vector database: a list of chunks plus their vectors."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.items = []

    def add(self, chunks):
        for chunk in chunks:
            self.items.append({**chunk, "vector": self.embedder.embed(chunk["text"])})

    def search(self, query, top_k=3):
        query_vector = self.embedder.embed(query)
        scored = [(cosine_similarity(query_vector, item["vector"]), item) for item in self.items]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]


def build_index():
    """Steps 1 + 2 + 3 together: documents -> chunks -> vectors -> store."""
    chunks = make_chunks(load_documents(DATA_DIR))
    embedder = TfidfEmbedder()
    embedder.fit([c["text"] for c in chunks])
    store = VectorStore(embedder)
    store.add(chunks)
    return store
```

</details>

> 💡 **Try it:** search for *"How do I get on the internet?"*. Every score is
> **0**, even though the WiFi document is right there. Why? TF-IDF matches
> *words*, not *meaning*, and the word "internet" never appears in our docs.
> This is exactly the weakness neural embeddings fix.

---

## Step 4: Augment, building the prompt (4 min)

The "A" in RAG is just string formatting. We paste the retrieved chunks into
the prompt and tell the model to stick to them. Numbering the chunks lets the
model cite its sources.

**📝 Your task:** fill in `TODO 4` (the `context` string in `build_prompt`).

```bash
python3 rag.py 4
```

```
You are a helpful assistant for Pixel Chai Labs employees.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Cite the context you used like [1] or [2].

Context:
[1] (source: office_and_food.txt)
can work from home on Tuesdays and Fridays. The cafeteria serves free breakfast from 8:30 AM to 10:30 AM and free lunch from 12:30 PM to 2:30 PM. Wednesday is special: the cafeteria serves masala dosa and filter coffee for lunch. Unlimited chai is available all day from the chai

[2] (source: office_and_food.txt)
lunch. Unlimited chai is available all day from the chai station on every floor, which is how the company got its name. The game room on the 3rd floor has a table tennis table, a foosball table and a PlayStation. The game room is closed during core working hours. Employees

[3] (source: hackathon_rules.txt)
Pixel Chai Labs - Chai Hacks Internal Hackathon Chai Hacks is the internal hackathon of Pixel Chai Labs. It is held twice a year, in March and in September, and runs for 36 hours from Friday evening to Sunday morning. Teams can have a minimum of 2 and a maximum

Question: What is served for lunch on Wednesday?
Answer:
```

You could literally paste this into any chatbot and get the right answer.
Step 5 automates that.

<details>
<summary>💡 Show solution</summary>

```python
# ---------------------------------------------------------------
# STEP 4: Augment - put the retrieved chunks into the prompt
# ---------------------------------------------------------------
def build_prompt(question, results):
    context = "\n\n".join(
        f"[{i}] (source: {item['source']})\n{item['text']}"
        for i, (score, item) in enumerate(results, start=1)
    )
    return f"""You are a helpful assistant for Pixel Chai Labs employees.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Cite the context you used like [1] or [2].

Context:
{context}

Question: {question}
Answer:"""
```

</details>

---

## Step 5: Generate, calling the LLM (6 min)

Almost every LLM provider speaks the same **OpenAI-compatible** HTTP API:
POST a list of `messages` and get back `choices[0].message.content`. We call
it with `urllib` from the standard library, so we don't need `requests` or any SDK.
The part that picks the provider is already written. You write the HTTP call
and the 3-line RAG pipeline.

**📝 Your task:** fill in `TODO 5a` (the request in `ask_llm`) and `TODO 5b` (`answer`).

### Pick an LLM (any one works)

| Option | What to do |
|---|---|
| **Sarvam AI** | Get a key at [indus.sarvam.ai/key-management](https://indus.sarvam.ai/key-management), then `export SARVAM_API_KEY=your_key` |
| **Ollama** (local, offline, free) | Install [ollama.com](https://ollama.com), run `ollama pull llama3.2`, then `export LLM_BASE_URL=http://localhost:11434/v1` |
| **Any OpenAI-compatible API** | `export LLM_BASE_URL=https://.../v1 LLM_API_KEY=... LLM_MODEL=...` |
| **No key, no internet** | Just run it. Offline mode shows the best chunk instead of an LLM answer |

(On Windows PowerShell use `$env:SARVAM_API_KEY="your_key"` instead of `export`.)

```bash
python3 rag.py        # same as: python3 rag.py 5
```

Offline mode looks like this:

```
Indexed 17 chunks. Ask me anything about Pixel Chai Labs!
(type 'quit' to exit)

You: Bot: [offline mode - set SARVAM_API_KEY or LLM_BASE_URL for real answers]
Bot: Most relevant chunk -> Pixel Chai Labs - Leave Policy Every full-time employee at Pixel Chai Labs gets 24 casual leaves per calendar year. Casual leaves are credited at the rate of 2 leaves on the first day of every month. Unused casual leaves can be carried forward to the next year, up to
     sources: leave_policy.txt (0.65), leave_policy.txt (0.41), leave_policy.txt (0.37) 

You:
```

With an LLM configured you'll get something like:

```
You: How many casual leaves do I get?
Bot: You get 24 casual leaves per calendar year, credited at 2 leaves on the
     first day of every month. Up to 10 unused leaves carry forward [1][2].
     sources: leave_policy.txt (0.65), leave_policy.txt (0.41), leave_policy.txt (0.37)
```

<details>
<summary>💡 Show solution</summary>

```python
# ---------------------------------------------------------------
# STEP 5: Generate - send the prompt to an LLM
# ---------------------------------------------------------------
def ask_llm(prompt):
    """Call any OpenAI-compatible chat API using only the standard library.

    - SARVAM_API_KEY set  -> Sarvam AI (sarvam-105b)
    - LLM_BASE_URL set    -> any OpenAI-compatible server (Ollama, OpenAI, Groq, ...)
    - nothing set         -> returns None (offline mode)
    """
    if os.environ.get("SARVAM_API_KEY"):
        url = "https://api.sarvam.ai/v1/chat/completions"
        headers = {"api-subscription-key": os.environ["SARVAM_API_KEY"]}
        body = {"model": "sarvam-105b", "reasoning_effort": None}  # None = no thinking, faster
    elif os.environ.get("LLM_BASE_URL"):
        url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "none")}
        body = {"model": os.environ.get("LLM_MODEL", "llama3.2")}
    else:
        return None

    body["messages"] = [{"role": "user", "content": prompt}]
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read())
    answer = data["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()


def answer(store, question, top_k=3):
    """The whole RAG pipeline in three lines: Retrieve -> Augment -> Generate."""
    results = store.search(question, top_k=top_k)
    prompt = build_prompt(question, results)
    return ask_llm(prompt), results
```

</details>

### 🧪 Prove RAG works

Ask these and check the answers against the [`data/`](data) files:

- *What is served for lunch on Wednesday?*
- *Which meeting room is the biggest?*
- *What is the prize for winning Chai Hacks?*
- *Can I work from home on Monday?*
- *Who is the CEO?* (not in the docs, so it should say "I don't know")

Now ask an LLM the same questions **without** RAG (in any chat app). It has
no idea, or it hallucinates. That's the whole point.

---

## Step 6 (optional): Read PDFs too (5 min)

Real-world knowledge lives in PDFs. Our [`data/`](data) folder already has
one, [`travel_policy.pdf`](data/travel_policy.pdf), which the code has been
ignoring so far because we only load `*.txt`.

Python can't read PDFs on its own, so this is the **one optional install**
in the workshop:

```bash
pip install pypdf
```

**📝 Your task:** replace `load_documents` from Step 1 with the two functions
below. Each PDF **page** becomes its own document, so the bot can cite page
numbers. If `pypdf` isn't installed, the PDF is skipped with a hint instead of crashing.

```python
def read_pdf(path):
    """Return [(page_number, text), ...] for a PDF. Needs: pip install pypdf"""
    from pypdf import PdfReader  # imported here so the rest works without pypdf
    reader = PdfReader(path)
    return [(n, page.extract_text() or "") for n, page in enumerate(reader.pages, start=1)]


def load_documents(folder):
    """Read every .txt and .pdf file in `folder` into a list of {"source", "text"}."""
    documents = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        name = os.path.basename(path)
        if path.endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                documents.append({"source": name, "text": f.read()})
        elif path.endswith(".pdf"):
            try:
                pages = read_pdf(path)
            except ImportError:
                print(f"Skipping {name}: run 'pip install pypdf' to read PDFs")
                continue
            for page_number, text in pages:  # one document per page -> page-level citations
                documents.append({"source": f"{name} (page {page_number})", "text": text})
    return documents
```

Run `python3 rag.py` again. You now have **25** chunks instead of 17, and these work:

- *What is the daily allowance when travelling?*
- *How many days do I have to claim a reimbursement?*
- *Is alcohol reimbursed?*
- *What is my learning budget?*

```
     sources: travel_policy.pdf (page 1) (0.48), travel_policy.pdf (page 1) (0.39), ...
```

> 💡 **Why it matters:** PDF extraction is often the messiest part of a real RAG
> system. Open the PDF and compare it with `read_pdf()`'s output: headings,
> tables and multi-column layouts all come out as plain lines of text.

✅ Checkpoint: [`checkpoints/step6_pdfs.py`](checkpoints/step6_pdfs.py)

---

## 🏁 What you built

```
rag.py  (~230 lines with comments and tests, zero dependencies)
├── load_documents / read_pdf / chunk_text  →  ingestion (.txt + .pdf)
├── tokenize / TfidfEmbedder                →  embeddings
├── cosine_similarity / VectorStore         →  retrieval
├── build_prompt                            →  augmentation
└── ask_llm / answer                        →  generation
```

Every "RAG framework" out there is a fancier version of these five pieces.
In **[Part 3](../03-first-agent-from-scratch)** your agent will use this
exact code as a tool.

## 🚀 Stretch goals (if you finish early)

1. **Your own data:** drop your own `.txt` or `.pdf` files (class notes, a research paper, your resume) into `data/`.
2. **Better chunking:** split on paragraphs (`text.split("\n\n")`) instead of word windows. Does retrieval improve?
3. **Score threshold:** if the best score is below `0.1`, skip the LLM and reply "I don't know".
4. **Real embeddings:** replace `TfidfEmbedder.embed` with a call to an embeddings API, then retry the "internet" search from Step 3.
5. **Hybrid search:** combine the TF-IDF score with a neural embedding score.
6. **Save the index:** use `json.dump` so you don't rebuild vectors every run.
7. **Multilingual:** ask a question in Hindi. What breaks, and how would you fix it?

## ❓ Troubleshooting

| Problem | Fix |
|---|---|
| `Loaded 0 documents` | Either TODO 1a isn't done yet, or you're not running from inside `01-rag-from-scratch/` |
| `Skipping travel_policy.pdf` | Run `pip install pypdf` (or `python3 -m pip install pypdf`) |
| `HTTP Error 401/403` | API key missing or wrong. Check `echo $SARVAM_API_KEY` |
| `Connection refused` with Ollama | Start it with `ollama serve`, and check `LLM_BASE_URL` ends in `/v1` |
| `SSL: CERTIFICATE_VERIFY_FAILED` on macOS | Run `/Applications/Python\ 3.x/Install\ Certificates.command` |

---

Next up: **[Part 2: Build MCP from Scratch →](../02-mcp-from-scratch)**
