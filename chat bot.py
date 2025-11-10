import os, re, math, textwrap
from collections import Counter, deque

# ================== CONFIG ==================
NOTES_DIR = "notes"
TOP_DOCS = 5               # docs to consider
MAX_SENTS_FOR_ANSWER = 5   # sentences to synthesize
MIN_SENT_LEN = 24
K1, B = 1.6, 0.75          # BM25 params
PHRASE_BONUS = 0.22
MMR_LAMBDA = 0.75          # relevance vs diversity
ANSWER_STYLE = "bullets"   # "bullets" or "paragraph"
MAX_HISTORY = 6            # past turns remembered

STOPWORDS = {
    "a","an","the","is","are","was","were","am","be","been","being",
    "of","to","in","on","for","with","as","by","and","or","not","no",
    "this","that","these","those","it","its","from","at","into","about",
    "what","which","who","whom","when","where","why","how",
    "do","does","did","done","doing","can","could","should","would","may","might",
    "i","you","he","she","we","they","them","their","our","your"
}

BULLET_GLYPHS = r"^[\s]*([•●▪■□◆◇▶►▸▹\-–—*✦✧❖❑❒]+)\s*"

# ================= BASIC NLP =================
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def terms(text):
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]

def bigrams(ts):
    return [" ".join([ts[i], ts[i+1]]) for i in range(len(ts)-1)]

def split_sentences(text):
    # split on . ? ! or line breaks; keep meaningful chunks
    raw = re.split(r'(?<=[.!?])\s+|\n+', text)
    sents = []
    for s in raw:
        if not s: 
            continue
        s = clean_noise(s.strip())
        if len(s) >= MIN_SENT_LEN:
            sents.append(s)
    return sents

def clean_noise(s):
    # remove leading bullet symbols and stray artifacts
    s = re.sub(BULLET_GLYPHS, "", s)
    s = s.replace(" ,", ",").replace(" .", ".")
    # collapse multiple spaces and weird whitespace
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def jaccard(a, b):
    A, B = set(a), set(b)
    if not A and not B: return 0.0
    return len(A & B) / max(1, len(A | B))

# =============== CORPUS / STATS ===============
def load_corpus():
    docs_text, docs_terms = {}, {}
    os.makedirs(NOTES_DIR, exist_ok=True)
    for fn in os.listdir(NOTES_DIR):
        if fn.lower().endswith(".txt"):
            path = os.path.join(NOTES_DIR, fn)
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            docs_text[fn] = text
            docs_terms[fn] = terms(text)
    return docs_text, docs_terms

def build_stats(docs_terms):
    N = len(docs_terms) or 1
    df, dl = Counter(), {}
    for fn, t in docs_terms.items():
        dl[fn] = len(t)
        df.update(set(t))
    avgdl = (sum(dl.values()) / N) if N else 1.0
    idf = {w: math.log((N - df[w] + 0.5) / (df[w] + 0.5) + 1.0) for w in df}
    return idf, dl, avgdl

# ================= RETRIEVAL ==================
def bm25(qterms, idf, doc_terms, dl, avgdl):
    c = Counter(doc_terms)
    s = 0.0
    for t in qterms:
        if t not in idf: continue
        tf = c.get(t, 0)
        if tf == 0: continue
        denom = tf + K1 * (1 - B + B * dl / (avgdl or 1.0))
        s += idf[t] * (tf * (K1 + 1)) / denom
    return s

def rank_docs(query, docs_terms, idf, dl, avgdl, k=TOP_DOCS):
    q = terms(query)
    if not q: return [], q, []
    scores = []
    for fn, d in docs_terms.items():
        scores.append((fn, bm25(q, idf, d, dl[fn], avgdl)))
    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores[:k], q, bigrams(q)

# ============== SENTENCE SCORING =============
def sentence_score(sent, qterms, qgrams, idf):
    t = terms(sent)
    if not t: return 0.0, t
    c = Counter(t)
    s = 0.0
    for q in qterms:
        if q not in idf: continue
        tf = c.get(q, 0)
        if tf == 0: continue
        s += idf[q] * (tf * (K1 + 1)) / (tf + K1)   # short-text BM25
    low = sent.lower()
    for g in qgrams:
        if g in low:
            s *= (1 + PHRASE_BONUS)
            break
    return s, t

def collect_candidates(top_docs, docs_text, qterms):
    cands = []
    for fn, _ in top_docs:
        for s in split_sentences(docs_text[fn]):
            st = set(terms(s))
            if st & set(qterms):
                cands.append((s, fn))
    return cands

def select_sentences(cands, qterms, qgrams, idf, k=MAX_SENTS_FOR_ANSWER):
    scored = []
    for s, fn in cands:
        sc, t = sentence_score(s, qterms, qgrams, idf)
        if sc > 0: scored.append((sc, s, t, fn))
    scored.sort(key=lambda x: -x[0])
    chosen, chosen_terms = [], []
    while scored and len(chosen) < k:
        best_idx, best_val = 0, -1e9
        for idx, (sc, s, t, fn) in enumerate(scored):
            red = max([jaccard(t, ct) for ct in chosen_terms], default=0.0)
            mmr = MMR_LAMBDA * sc - (1 - MMR_LAMBDA) * red
            if mmr > best_val:
                best_val, best_idx = mmr, idx
        elt = scored.pop(best_idx)
        chosen.append(elt)
        chosen_terms.append(elt[2])
    return chosen

# ============== ANSWER WRITER ================
def answer_paragraph(selected):
    sents = [clean_noise(s[1]) for s in selected]
    if not sents: return "I couldn't find a clear answer in your notes.", []
    cleaned, seen = [], set()
    for s in sents:
        key = s[:70].lower()
        if key in seen: 
            continue
        seen.add(key)
        cleaned.append(s)
    txt = " ".join(cleaned)
    txt = re.sub(r"\s([,.;:])", r"\1", txt)
    txt = re.sub(r"\s{2,}", " ", txt)
    sources = dedupe_sources([fn for *_, fn in selected])
    return textwrap.fill(txt, width=95), sources

def answer_bullets(selected):
    if not selected: return "I couldn't find a clear answer in your notes.", []
    lines, src = [], []
    for _, s, _, fn in selected:
        s = clean_noise(s)
        if not s.endswith(('.', '!', '?')): s += "."
        lines.append(f"• {s}")
        src.append(fn)
    return "\n".join(lines), dedupe_sources(src)

def dedupe_sources(srcs):
    out = []
    for s in srcs:
        if s not in out:
            out.append(s)
    return out

def synthesize_answer(selected):
    return (answer_paragraph(selected) if ANSWER_STYLE == "paragraph"
            else answer_bullets(selected))

# ============== CONTEXT MEMORY ==============
def normalize(q):
    q = q.strip()
    q = re.sub(r"^(okay|ok|and|also|so|then)[, ]+", "", q, flags=re.I)
    q = q.replace("?", "").replace("  ", " ")
    return q

def build_context_query(current_q, history):
    cq = normalize(current_q)
    if len(cq.split()) >= 4:
        return cq
    for prev in reversed(history):
        if len(prev.split()) >= 3:
            return (prev + " " + cq).strip()
    return cq

# ================= MAIN CHAT =================
def main():
    print("Study Chat — clean answers from your notes (no prefixes).")
    print("Put .txt files in 'notes/'. Press Enter on an empty line to quit.")

    docs_text, docs_terms = load_corpus()
    if not docs_terms:
        print("No .txt files found in 'notes'. Create notes and run again.")
        return
    idf, dl, avgdl = build_stats(docs_terms)

    history = deque(maxlen=MAX_HISTORY)

    while True:
        q = input("\nYou: ").strip()
        if not q:
            print("Goodbye!"); break

        context_q = build_context_query(q, history)
        history.append(normalize(q))

        top_docs, qterms_, qgrams_ = rank_docs(context_q, docs_terms, idf, dl, avgdl)
        if not top_docs or all(s <= 1e-9 for _, s in top_docs):
            print("I couldn't find that in your notes. Try adding those keywords.")
            continue

        cands = collect_candidates(top_docs, docs_text, qterms_)
        selected = select_sentences(cands, qterms_, qgrams_, idf, k=MAX_SENTS_FOR_ANSWER)
        answer, sources = synthesize_answer(selected)

        print("\n" + answer)
        if sources:
            print("\nSources: " + " | ".join(sources))

if __name__ == "__main__":
    main()


