"""Embedding, alignment and evaluation helpers for the John check-in analysis.

Everything model-related lives here so the notebook stays readable.
"""
import re, random, unicodedata, collections
import numpy as np
import pandas as pd
import torch

STOP_EN = set("""the a an of in unto to into with by for from on upon at his her its my thy thine your our their
him them me us you ye he she it i thou they we this that these those which who whom what even also and but
shall will would should may might must can could hath have has had having do did dost doth does be is are was
were been being am not no yet o""".split())


# ---------------------------------------------------------------- text helpers
def strip_greek(word):
    """Polytonic -> accentless lowercase (closer to the modern Greek XLM-R saw in pre-training)."""
    w = "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", w).lower()

def simple_tokens(text):
    return re.findall(r"\w+", text)


# ---------------------------------------------------------------- embeddings
class Embedder:
    """Contextual word vectors: mean of a word's sub-word vectors at one hidden layer.
    Layer 8 of XLM-R base is the layer SimAlign found best for cross-lingual alignment."""

    def __init__(self, name="xlm-roberta-base", layer=8, device=None, model=None, tokenizer=None):
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if tokenizer is None:
            mtype = AutoConfig.from_pretrained(name).model_type
            # byte-level BPE models (RoBERTa family, e.g. PhilBERTa) need add_prefix_space
            # to accept pre-split words; sentencepiece models (XLM-R) don't take the flag
            kw = {"add_prefix_space": True} if mtype in ("roberta", "gpt2", "longformer") else {}
            tokenizer = AutoTokenizer.from_pretrained(name, **kw)
        self.tok = tokenizer
        self.model = (model or AutoModel.from_pretrained(name)).to(self.device).eval()
        n_layers = self.model.config.num_hidden_layers
        self.layer = min(layer, n_layers)
        self.cache = {}

    @torch.no_grad()
    def words(self, words, key=None):
        """words: list[str] -> (len(words), dim) array; rows of NaN for words that got no sub-tokens."""
        if key is not None and key in self.cache:
            return self.cache[key]
        enc = self.tok(words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=512)
        out = self.model(**{k: v.to(self.device) for k, v in enc.items()}, output_hidden_states=True)
        H = out.hidden_states[self.layer][0].float().cpu().numpy()
        wid = enc.word_ids(0)
        vecs = np.full((len(words), H.shape[1]), np.nan, dtype=np.float32)
        for w in range(len(words)):
            idx = [i for i, x in enumerate(wid) if x == w]
            if idx:
                vecs[w] = H[idx].mean(0)
        if key is not None:
            self.cache[key] = vecs
        return vecs

    @torch.no_grad()
    def precompute(self, items, batch_size=256, bf16=False):
        """Fill the cache for many sentences at once. items: list of (key, words).
        Sorting by length keeps padding low; results match words() up to float rounding."""
        todo = [(k, w) for k, w in items if w and k not in self.cache]
        todo.sort(key=lambda kw: len(kw[1]))
        use_bf16 = bf16 and self.device == "cuda"
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            enc = self.tok([w for _, w in chunk], is_split_into_words=True, return_tensors="pt",
                           padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = self.model(**inputs, output_hidden_states=True)
            H = out.hidden_states[self.layer].float().cpu().numpy()
            for b, (key, words) in enumerate(chunk):
                wid = np.array([-1 if x is None else x for x in enc.word_ids(b)])
                keep = wid >= 0
                sums = np.zeros((len(words), H.shape[2]), dtype=np.float64)
                np.add.at(sums, wid[keep], H[b][keep])
                counts = np.bincount(wid[keep], minlength=len(words))
                vecs = np.full((len(words), H.shape[2]), np.nan, dtype=np.float32)
                ok = counts > 0
                vecs[ok] = (sums[ok] / counts[ok, None]).astype(np.float32)
                self.cache[key] = vecs
        return len(todo)

    def fertility(self, words):
        """Average number of sub-word pieces per word (higher = the model 'knows' the language less well)."""
        n = [len(self.tok([w], is_split_into_words=True, add_special_tokens=False)["input_ids"]) for w in words if w]
        return float(np.mean(n)) if n else float("nan")


def cos(a, b):
    if a is None or b is None or np.isnan(a).any() or np.isnan(b).any():
        return np.nan
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ---------------------------------------------------------------- alignment
def argmax_align(src_vecs, trg_vecs):
    """SimAlign's 'ArgMax' (a.k.a. 'inter') method: keep (i, j) when j is i's best match AND i is j's."""
    S = np.nan_to_num(src_vecs) / (np.linalg.norm(np.nan_to_num(src_vecs), axis=1, keepdims=True) + 1e-9)
    T = np.nan_to_num(trg_vecs) / (np.linalg.norm(np.nan_to_num(trg_vecs), axis=1, keepdims=True) + 1e-9)
    sim = S @ T.T
    fwd, bwd = sim.argmax(1), sim.argmax(0)
    return {(i, int(j)) for i, j in enumerate(fwd) if bwd[j] == i}


class Aligner:
    """Uses the simalign package if it imports; otherwise the identical ArgMax method above,
    computed with the same model and layer."""

    def __init__(self, embedder, prefer_simalign=True):
        self.emb, self.sa = embedder, None
        if prefer_simalign:
            try:
                from simalign import SentenceAligner
                self.sa = SentenceAligner(model="xlmr", token_type="bpe", matching_methods="a",
                                          device=embedder.device)
            except Exception as e:  # version conflicts happen; fall back transparently
                print("simalign unavailable, using built-in ArgMax:", repr(e)[:120])

    def align(self, src_words, trg_words, src_key=None, trg_key=None):
        if not src_words or not trg_words:
            return set()
        if self.sa is not None:
            try:
                return set(map(tuple, self.sa.get_word_aligns(src_words, trg_words)["inter"]))
            except Exception as e:
                print("simalign failed on one pair, falling back:", repr(e)[:80])
        return argmax_align(self.emb.words(src_words, src_key), self.emb.words(trg_words, trg_key))


# ---------------------------------------------------------------- evaluation against the Strong's key
def gold_links(greek_df, kjv_df):
    """Gold Greek->KJV links for one verse: Greek token i links to every KJV content token
    whose chunk carries the same Strong's number (main or alternate number)."""
    by_strong = collections.defaultdict(list)
    for i, (s1, s2) in enumerate(zip(greek_df.strongs, greek_df.alt_strongs)):
        for s in {s1, s2}:
            if isinstance(s, str) and s:
                by_strong[s].append(i)
    gold = collections.defaultdict(set)
    for j, (tok, strongs) in enumerate(zip(kjv_df.token, kjv_df.strongs)):
        if tok.lower() in STOP_EN or not isinstance(strongs, str):
            continue
        for s in strongs.split(";"):
            for i in by_strong.get(s, ()):
                gold[i].add(j)
    return gold


def prf(pred, gold, eval_idx):
    """Scores restricted to Greek tokens in eval_idx (those with a non-empty gold set).
    precision = share of predicted links that hit a gold English word;
    recall    = share of Greek tokens with at least one correct link
                (token-level, because one Greek word often maps to a multi-word English phrase
                 and ArgMax only ever predicts one-to-one links)."""
    P = {(i, j) for i, j in pred if i in eval_idx}
    tp = sum(1 for i, j in P if j in gold.get(i, ()))
    hit = {i for i, j in P if j in gold.get(i, ())}
    p = tp / len(P) if P else np.nan
    r = len(hit) / len(eval_idx) if eval_idx else np.nan
    f = 2 * p * r / (p + r) if (P and eval_idx and p + r > 0) else np.nan
    return dict(tp=tp, n_pred=len(P), n_tokens=len(eval_idx), n_hit=len(hit), precision=p, recall=r, f1=f)
