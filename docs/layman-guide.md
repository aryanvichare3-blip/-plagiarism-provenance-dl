# How This Tool Works (Plain-English Guide)

*No coding or AI background needed.*

---

## What Is This Project?

Imagine you are a teacher, researcher, or student reading a draft essay or paper. You want to know:

> *"Does any part of this draft look very similar to something already published online or in our local library — and if so, where might it have come from?"*

Normally, tools that answer this are **expensive, closed-box websites** where you have to upload your private draft to someone else's server, and they give you a scary score like *"72% plagiarized!"* without really showing you why.

This project builds a **free, open-source, run-on-your-own-computer helper** that:
- Keeps your draft **private** on your laptop or college server.
- Shows **evidence**, not accusations (matching sentences side by side, plus links and dates).
- Never says *"this person cheated"* — a human always makes the final judgment.

---

## The Big Picture: 3 Team Members, 3 Jobs

Think of the system like a **research library desk** run by three people:

| Team Member | Library Analogy | What They Build |
|---|---|---|
| **Intern 1 (Done)** | **The Librarian & Mailroom** | Opens incoming documents, breaks them into neat numbered paragraphs, writes smart search phrases, goes out to public libraries (OpenAlex, Crossref, Brave) to fetch matching articles safely, and stocks our starter bookshelf. |
| **Intern 2 (Next)** | **The Careful Reader** | Compares our draft against the fetched articles using AI to spot exact copies and reworded ideas, then highlights the exact matching sentences. |
| **Intern 3 (Next)** | **The Front Desk & Display** | Builds the web page where users upload files, see progress bars, inspect highlighted matches side by side, explore a visual timeline map, and delete their scan with one click. |

---

## Step-by-Step: What Happens to Your Document (Intern 1's Part)

```mermaid
flowchart LR
    A["1. Upload Draft<br/>(TXT, PDF, DOCX)"] --> B["2. Read & Clean<br/>(Reject bad files)"]
    B --> C["3. Split Into Chunks<br/>(Track exact spots)"]
    C --> D["4. Pick Search Phrases<br/>(3-5 key topics)"]
    D --> E["5. Pick Topic Shelf<br/>(e.g. CS & AI)"]
    E --> F["6. Search Public Sources<br/>(OpenAlex, Crossref, Brave)"]
    F --> G["7. Safely Fetch & Clean<br/>(Block traps, remove dupes)"]
    G --> H["8. Hand Over to AI Matcher<br/>(Intern 2)"]
```

Let's walk through each step in everyday terms:

### 1. Opening Your File Safely (`extractor.py`)
- Accepts plain text (`.txt`), PDFs (`.pdf`), and Word documents (`.docx`) up to **10 MB**.
- Reads both normal paragraphs **and** tables inside Word docs.
- Checks what the file *actually* is (not just its file name — so a disguised program renamed to `.pdf` gets blocked).
- If someone uploads a **scanned paper photo** saved as a PDF with no real selectable text, it politely warns: *"Scanned/image PDFs without OCR are not supported."*
- Cleans up weird filenames so nobody can sneak tricky folder paths in.

### 2. Slicing the Text Without Losing Track of Highlights (`chunker.py`)
- Before splitting, it standardizes hidden character quirks (like accented letters stored two different ways and Windows vs. Mac line breaks).
- Think of this like numbering every single letter on a master printed sheet.
- Then it splits the document into:
  - **Individual sentences**, and
  - **Overlapping blocks of about 150–250 words** (with a 30–50 word overlap, like flipping a book back one paragraph so you don't miss an idea split across two pages).
- Every single slice remembers its **exact start and end position**, so later when the website highlights text, the highlight lands on the **exact right characters**.

### 3. Choosing a Topic Category (`categories.yaml`)
Instead of searching the *entire internet* blindly, the user picks one of **6 topic shelves**:

| Category | Where It Searches |
|---|---|
| **Computer Science & AI** | Academic papers (OpenAlex, Crossref) + `arxiv.org`, ACL, GitHub (if Brave key set) + local library |
| **Biomedical & Life Sciences** | Academic papers + PubMed / bioRxiv + local library |
| **Business, Law & Policy** | Crossref + `.gov`, `.edu`, SSRN + local library |
| **Humanities & Social Sciences** | Academic papers + `.edu`, Wikipedia, JSTOR + local library |
| **General Web & News** | General web (if Brave key set) + local library |
| **Local / Internal Corpus Only** | **Only** your local bookshelf (zero internet requests — maximum privacy) |

Each category also has slightly different strictness settings because legal/business writing naturally shares more standard phrases than creative writing.

### 4. Writing Smart Search Phrases (`query_gen.py`)
You can't paste a whole 10-page essay into a search engine. So we use an AI helper (`KeyBERT`) that reads the **beginning, middle, and end** of your draft and pulls out **3 to 5 distinctive phrases** (like *"dense passage retrieval"* or *"lipid nanoparticle delivery"*).

**Smart memory saver:** Instead of downloading two separate AI models onto your laptop, it reuses the exact same AI model Intern 2 already loads (`BAAI/bge-small-en-v1.5`).

### 5. Checking Public Academic Libraries (`adapters.py`)
It sends those 3–5 short phrases to free, trusted public databases:
- **OpenAlex** (free scholarly paper index — no password or credit card needed)
- **Crossref** (official registry of academic paper DOIs and publication dates — also free)
- **Brave Search** (optional general web search — **automatically skipped** cleanly if you don't have a free API key)

If one website is busy (rate-limited) or temporarily down, it waits a moment, retries up to twice, and **never crashes the whole scan** — it simply leaves a polite note saying which source was unavailable.

### 6. Fetching Web Pages Without Getting Tricked (`fetcher.py`)
Reading random web links can be risky or messy, so our fetcher acts like a careful security guard:
- **Blocks dangerous links:** Refuses links that point to your own computer, local home/college Wi-Fi devices, or non-web addresses (`file://`, etc.) — **even if a website tries to secretly redirect you there**.
- **Stops giant downloads & long waits:** Gives each page at most **10 seconds** and refuses anything bigger than **5 MB** or non-text files.
- **Strips clutter:** Uses `trafilatura` to remove menus, ads, and footers, keeping only the readable article.
- **Removes duplicates:** If the same paper appears in OpenAlex, Crossref, and a mirror site, it recognizes matching DOIs, cleaned web addresses, or identical text and keeps only **one copy**.
- **Is honest about dates:** If a webpage doesn't tell us when it was *originally published*, we mark the date as **`unknown`**. We **never** pretend today's download date is the publication date.
- **Has a backup plan:** If a journal paywall blocks the full article, it still keeps the official **abstract** (short summary) from OpenAlex/Crossref so the reviewer still gets useful context.

### 7. Stocking a Starter Offline Bookshelf (`seed_corpus.py`)
To test and demo the app **even without internet**, we created **90 original sample documents** (15 per category across all 6 categories) and stored them inside **ChromaDB** — a local searchable filing cabinet that organizes documents by *meaning* using `BAAI/bge-small-en-v1.5` number fingerprints (called *embeddings*).

---

## Why This Matters for Ethics & Privacy

1. **Local first:** Your draft is processed on your own machine and can be deleted completely.
2. **Honest coverage:** If a site blocked us or we had no API key, the app tells you instead of pretending *"0% match found!"*
3. **Neutral language:** Similarity is a **clue for a human to inspect**, not proof of copying. Even an older date only suggests a *possible timeline*, not automatic proof of who wrote it first.
4. **Zero paid cost:** Built completely with free, open-source software.

---

## Quick Glossary (Everyday Translations)

| Technical Term | Simple Meaning |
|---|---|
| **Embedding / Bi-Encoder (`bge-small-en-v1.5`)** | Turning a paragraph into a list of 384 numbers that represent its *meaning*, so similar ideas sit close together. |
| **ChromaDB** | A local searchable database that stores those number lists on your hard drive. |
| **KeyBERT** | A helper tool that picks the most important 2–4 word topic phrases from a document. |
| **Character Offset (`[start, end)`)** | The exact start and end letter number of a snippet inside the text, so highlights line up perfectly. |
| **SSRF Protection** | A safety lock stopping the app from accidentally visiting private/internal computer addresses when following web links. |
| **DOI** | A permanent ID code (like an ISBN for books) given to academic papers so duplicates are easy to spot. |
| **Metadata** | Extra facts about a source: title, author, URL, publication date, and category. |
| **Cross-Encoder (Intern 2)** | A second, more careful AI reader that compares two suspicious passages word-by-word to filter out false alarms. |
