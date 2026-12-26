# %% [markdown]
# # 8. Category model + text paraphrasing (inference only, no training)
#
# For a dataset already finished with script 7 (e.g. SE15). It loads that run's adapter from its private
# Hugging Face repo, and reuses that run's train/dev/test split, cached original-sentence generations and
# dev-selected configuration (read from Drive, or from the results zip you downloaded).
# Nothing is retrained, nothing is selected on test, and nothing is written to Drive: the outputs are
# saved on Colab's disk and downloaded to your computer as a zip at the end.
#
# Question answered: does feeding the cached paraphrases of each TEST sentence to the fine-tuned
# category model, and voting across them, improve implicit aspect category prediction over the
# original sentence alone?
#
# 1. Load the paraphrases of every test sentence from the test file's own `paraphrases` column.
# 2. One greedy decode per paraphrase (cached to Drive, resumable).
# 3. Systems, all fixed a priori (label snapping threshold and max labels from the dev-selected
#    configuration of script 7; vote threshold PARA_VOTE = 0.5, i.e. majority):
#      - Original (dev-selected)          : the script-7 result, from its cache
#      - Paraphrases only (vote)          : labels predicted on >= PARA_VOTE of the paraphrases
#      - Original + paraphrases (vote)    : the original greedy output counted as one more voter
#      - Original U paraphrase consensus  : original labels plus labels with paraphrase agreement >= PARA_VOTE
# 4. Test evaluation with the same metrics, baselines, thesis KG and paired bootstrap tests as script 7.
# 5. Descriptive sensitivity on test (nothing is selected): number of paraphrases k, vote threshold,
#    and precision of paraphrase-voted labels by agreement score.
#
# Set DATASET (same name as in script 7), then Run all.

# %% [markdown]
# ## 0. Installation (same stack as script 7)

# %%
# %%capture
# import os, re
# if "COLAB_" not in "".join(os.environ.keys()):
#     !pip install unsloth
# else:
#     import torch; v = re.match(r'[\d]{1,}\.[\d]{1,}', str(torch.__version__)).group(0)
#     xformers = 'xformers==' + {'2.10':'0.0.34','2.9':'0.0.33.post1','2.8':'0.0.32.post2'}.get(v, "0.0.34")
#     !pip install sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
#     !pip install --no-deps unsloth_zoo bitsandbytes accelerate {xformers} peft trl triton unsloth
# !pip install transformers==4.56.2
# !pip install --no-deps trl==0.22.2

# %% [markdown]
# ## 1. Configuration — the only cell you edit

# %%
DATASET = "SE15"   # one of: SE15, SE16, ACOS, MABSA_EN, SE16_AR, MABSA_AR

DATA_DIR = "/content/drive/MyDrive/CategoryFinetuning"                 # input CSVs (read only)
S7_ROOT = "/content/drive/MyDrive/CategoryFinetuning/results"          # script-7 results (read only)
OUT_ROOT = "/content/results"                                          # Colab local disk (NOT Drive)
HUB_PREFIX = "LujainAbdulrahman/finetuned_category"                    # adapter repo = HUB_PREFIX_DATASET

# Fixed a priori (not tuned on test):
SEED = 3407
N_PARA = 10              # paraphrases used per sentence (fewer if the file has fewer)
PARA_VOTE = 0.5          # majority vote across paraphrases
MAX_NEW_TOKENS = 48
N_BOOTSTRAP = 10_000

MOCK = False             # CPU dry run with a fake model

import os as _os
DATASET = _os.environ.get("CAT_DATASET", DATASET)
DATA_DIR = _os.environ.get("CAT_DATA_DIR", DATA_DIR)
OUT_ROOT = _os.environ.get("CAT_OUT_ROOT", OUT_ROOT)
S7_ROOT = _os.environ.get("CAT_S7_ROOT", S7_ROOT)
MOCK = _os.environ.get("CAT_MOCK", str(MOCK)) == "True"

DATASETS = {   # identical to script 7
    "SE15": dict(language="English", test_file="test_15.csv",
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "SemEval2015"}, kg_col="kg_preds"),
    "SE16": dict(language="English", test_file="test_16.csv",
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "SemEval2016"}, kg_col="kg_preds"),
    "ACOS": dict(language="English", test_file="test_acos.csv",
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "acos"}, kg_col="kg_preds"),
    "MABSA_EN": dict(language="English", test_file="m-absa_English_test.csv",
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "m-absa"}, kg_col="kg_preds"),
    "SE16_AR": dict(language="Arabic", test_file="Arabic_test2.csv",
                 kg_file="se16_arabic_all_scores.csv", kg_filter={}, kg_col="kg_preds_s2"),
    "MABSA_AR": dict(language="Arabic", test_file="m-absa_Arabic_test.csv",
                 kg_file="m-absa_arabic_all_scores.csv", kg_filter={}, kg_col="kg_preds_s2"),
}
CFG = DATASETS[DATASET]

# %% [markdown]
# ## 2. Imports, Drive, inputs from script 7

# %%
import os, re, ast, json, math, itertools, difflib, time
from collections import Counter
import numpy as np
import pandas as pd

if not MOCK:
    from google.colab import drive
    drive.mount("/content/drive")

HUB_REPO = f"{HUB_PREFIX}_{DATASET}"
PARA_DIR = os.path.join(OUT_ROOT, DATASET, "paraphrase")
os.makedirs(PARA_DIR, exist_ok=True)
P = lambda name: os.path.join(PARA_DIR, name)      # this script's outputs

needed = ["split_train.csv", "split_test.csv", "selected_config.json", "generations_test.jsonl"]
S7_DIR = os.path.join(S7_ROOT, DATASET)
if any(not os.path.exists(os.path.join(S7_DIR, f)) for f in needed):
    # Not on Drive: upload the <DATASET>_results.zip you downloaded after script 7.
    print(f"Script-7 results not found in {S7_DIR}. Upload {DATASET}_results.zip:")
    import zipfile
    from google.colab import files
    up = files.upload()
    S7_ROOT = "/content/s7"; S7_DIR = os.path.join(S7_ROOT, DATASET)
    for name in up:
        zipfile.ZipFile(name).extractall(S7_ROOT)
P7 = lambda name: os.path.join(S7_DIR, name)       # script-7 outputs (read only)
missing = [f for f in needed if not os.path.exists(P7(f))]
assert not missing, f"Missing script-7 results for {DATASET} in {S7_DIR}: {missing}"
print("Dataset:", DATASET, "| script-7 results:", S7_DIR, "| adapter:", HUB_REPO, "| output:", PARA_DIR)

# %% [markdown]
# ## 3. Category parsing (identical to script 7)

# %%
NULLS = {"", "none", "null", "nan", "n/a"}
LABEL_RE = re.compile(r"^[a-z0-9_&]+#[a-z0-9_&]+$")

def _as_list(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    s = str(v).strip()
    if s.startswith("["):
        try:
            x = ast.literal_eval(s)
            return list(x) if isinstance(x, (list, tuple)) else [x]
        except Exception:
            s = s.strip("[]")
    return [s]

def norm_label(s, default_entity=None):
    s = str(s).strip().strip("'\"").lower()
    if s in NULLS:
        return None
    s = re.sub(r"\s*#\s*", "#", s)
    if "#" not in s:
        parts = s.split()
        if len(parts) == 1 and default_entity:
            s = re.sub(r"\s+", "_", str(default_entity).strip().lower()) + "#" + parts[0]
        elif len(parts) < 2:
            return None
        else:
            s = parts[0] + "#" + "_".join(parts[1:])
    ent, att = s.split("#", 1)
    ent = re.sub(r"\s+", "_", ent.strip()); att = re.sub(r"\s+", "_", att.strip())
    lab = f"{ent}#{att}"
    return lab if LABEL_RE.match(lab) else None

def attr(lab):  return lab.split("#", 1)[1]

def _filter(df, flt):
    for k, v in flt.items():
        df = df[df[k] == v]
    return df

# %% [markdown]
# ## 4. Split, inventory and selected configuration from script 7; paraphrases from the test file

# %%
read_cats = lambda s: list(ast.literal_eval(s)) if isinstance(s, str) and s.startswith("[") else []
train = pd.read_csv(P7("split_train.csv")); train["cats"] = train["cats"].map(read_cats)
test = pd.read_csv(P7("split_test.csv"));   test["cats"] = test["cats"].map(read_cats)
test["sentence"] = test["sentence"].astype(str)

lab_counts = Counter(itertools.chain.from_iterable(train.cats))
INVENTORY = sorted(l for l, c in lab_counts.items() if c >= 2)          # same rule as script 7
tr_imp = train[train.type == "implicit"]
MAJ_ATTR = Counter(attr(l) for c in tr_imp.cats for l in c).most_common(1)[0][0]
MAJ_LABEL = Counter(l for c in tr_imp.cats for l in c).most_common(1)[0][0]

sel = json.load(open(P7("selected_config.json")))
SELECTED = sel["selected"]
TAU, MAX_LABELS = float(SELECTED["tau"]), SELECTED["max_labels"]
print(f"Inventory {len(INVENTORY)} labels | script-7 selected config: {SELECTED}")
print(f"Paraphrase systems use tau={TAU}, max_labels={MAX_LABELS}, vote={PARA_VOTE} (all fixed before test)")

gen_orig = {}
for line in open(P7("generations_test.jsonl"), encoding="utf-8"):
    r = json.loads(line); gen_orig[r["sentence"]] = r
assert all(s in gen_orig for s in test.sentence), "generations_test.jsonl does not cover the test split"

def split_paraphrases(v, sentence):
    """Handles Python lists, one merged block with numbered lines, and newline-separated text."""
    items = _as_list(v)
    out = []
    for it in items:
        for line in str(it).split("\n"):
            line = re.sub(r"^\s*\(?\d+[\.\)\-:]\s*", "", line).strip().strip("\"'").strip()
            if line and line.lower() not in NULLS and line != sentence and line not in out:
                out.append(line)
    return out[:N_PARA]

raw = pd.read_csv(os.path.join(DATA_DIR, CFG["test_file"]))
raw["sentence"] = raw["sentence"].astype(str).str.strip()
para_map = {}
for s, v in zip(raw["sentence"], raw["paraphrases"]):
    if s not in para_map or not para_map[s]:
        para_map[s] = split_paraphrases(v, s)
test["paraphrases"] = [para_map.get(s, []) for s in test.sentence]
k_dist = test.paraphrases.map(len).value_counts().sort_index().to_dict()
print("Paraphrases per test sentence:", k_dist)
K = max(k_dist)
if K < N_PARA:
    print(f"NOTE: this dataset has at most {K} cached paraphrases per sentence (N_PARA = {N_PARA}).")

# %% [markdown]
# ## 5. Model (script-7 adapter) and greedy decoding of every paraphrase, cached and resumable

# %%
INSTRUCTION = (
    "Act as a Natural Language Processing expert in {language} language.\n"
    "Your task is to identify every aspect category that the given review sentence expresses an opinion about, "
    "whether the aspect is mentioned explicitly or only implied by the opinion words.\n"
    "- Answer with one or more categories in the form ENTITY#ATTRIBUTE, separated by \" ; \".\n"
    "- Choose categories only from this list: {inventory}\n"
    "- If the sentence expresses no opinion about any aspect, return \"none\"."
)
TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input Sentence that provides a text. "
    "Write a response that appropriately completes the request.\n"
    "###Instruction:\n{instruction}\n###Sentence:\n{sentence}\n###Categories:\n"
)
INSTR = INSTRUCTION.format(language=CFG["language"], inventory=" ; ".join(INVENTORY))
build_prompt = lambda sentence: TEMPLATE.format(instruction=INSTR, sentence=sentence)

def clean_generation(text):
    return text.split("###")[0].strip().split("\n")[0].strip()

if not MOCK:
    import torch
    from unsloth import FastLanguageModel
    from google.colab import userdata
    from huggingface_hub import login
    login(userdata.get("hf_key"))                   # the adapter repo is private
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=HUB_REPO, max_seq_length=4096, dtype=None, load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _plen = len(tokenizer(build_prompt(test.sentence.iloc[0]))["input_ids"])
    PARA_BATCH = max(4, min(64, int(80_000 / _plen)))     # greedy only, so larger batches than script 7
    print(f"Prompt length ~{_plen} tokens -> paraphrase batch {PARA_BATCH}")
else:
    PARA_BATCH = 64

def _gpu_generate(texts):
    enc = tokenizer([build_prompt(t) for t in texts], return_tensors="pt", padding=True,
                    add_special_tokens=True).to("cuda")
    L = enc["input_ids"].shape[1]
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return [clean_generation(x) for x in tokenizer.batch_decode(g[:, L:], skip_special_tokens=True)]

_gold = dict(zip(test.sentence, test.cats))
_rs = np.random.RandomState(1)
def _mock_generate(jobs):
    outs = []
    for s, _ in jobs:
        labs = [l for l in _gold.get(s, []) if _rs.rand() > 0.3]
        if _rs.rand() < 0.3: labs.append(_rs.choice(INVENTORY))
        outs.append(" ; ".join(labs) if labs else "none")
    return outs

cache_path = P("generations_paraphrases_test.jsonl")
done = {}
if os.path.exists(cache_path):
    for line in open(cache_path, encoding="utf-8"):
        r = json.loads(line); done[(r["sentence"], r["k"])] = r["output"]
jobs = [(s, k) for s, ps in zip(test.sentence, test.paraphrases) for k in range(len(ps)) if (s, k) not in done]
para_text = {(s, k): p for s, ps in zip(test.sentence, test.paraphrases) for k, p in enumerate(ps)}
jobs.sort(key=lambda j: len(para_text[j]))            # similar lengths per batch = less padding
print(f"Paraphrase decodes: cached {len(done)}, to generate {len(jobs)}")
t0 = time.time()
with open(cache_path, "a", encoding="utf-8") as f:
    for i in range(0, len(jobs), PARA_BATCH):
        batch = jobs[i:i + PARA_BATCH]
        outs = _mock_generate(batch) if MOCK else _gpu_generate([para_text[j] for j in batch])
        for (s, k), o in zip(batch, outs):
            done[(s, k)] = o
            f.write(json.dumps({"sentence": s, "k": k, "paraphrase": para_text[(s, k)], "output": o},
                               ensure_ascii=False) + "\n")
        f.flush()
        if (i // PARA_BATCH) % 25 == 0:
            el = (time.time() - t0) / 60
            print(f"  {i + len(batch)}/{len(jobs)}  {el:.1f} min"
                  + (f"  (~{el / (i + len(batch)) * (len(jobs) - i - len(batch)):.0f} min left)" if i else ""))
para_out = [[done[(s, k)] for k in range(len(ps))] for s, ps in zip(test.sentence, test.paraphrases)]

# %% [markdown]
# ## 6. Decoding and paraphrase voting (CPU, from the caches)

# %%
def parse_output(text):
    if text is None: return []
    labs = []
    for piece in re.split(r"\s*[;,\n]\s*", str(text)):
        l = norm_label(piece)
        if l and l not in labs: labs.append(l)
    return labs

def snap(labs, tau):
    out = []
    for l in labs:
        if l in INVENTORY:
            m = l
        elif tau >= 1.0:
            continue
        else:
            cand = difflib.get_close_matches(l, INVENTORY, n=1, cutoff=tau)
            if not cand: continue
            m = cand[0]
        if m not in out: out.append(m)
    return out

def decode_selected(gen):          # script-7 decode() with the dev-selected configuration
    c = SELECTED
    if c["mode"] == "greedy":
        labs = snap(parse_output(gen["greedy"]), c["tau"])
    else:
        n = c["n"]
        sets = [set(snap(parse_output(x), c["tau"])) for x in gen["samples"][:n]]
        cnt = Counter(itertools.chain.from_iterable(sets))
        labs = [l for l, v in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if v / n >= c["vote"] - 1e-9]
    return labs[:c["max_labels"]] if c["max_labels"] else labs

def agreement(outputs, tau=TAU):
    """label -> share of the given outputs that predicted it."""
    if not outputs: return {}
    sets = [set(snap(parse_output(o), tau)) for o in outputs]
    cnt = Counter(itertools.chain.from_iterable(sets))
    return {l: c / len(sets) for l, c in cnt.items()}

def vote(outputs, v, tau=TAU, max_labels=MAX_LABELS):
    ag = agreement(outputs, tau)
    labs = [l for l, a in sorted(ag.items(), key=lambda kv: (-kv[1], kv[0])) if a >= v - 1e-9]
    return labs[:max_labels] if max_labels else labs

def system_preds(k=N_PARA, v=PARA_VOTE):
    orig_g = [gen_orig[s]["greedy"] for s in test.sentence]
    p_orig = [decode_selected(gen_orig[s]) for s in test.sentence]
    p_para, p_both, p_union = [], [], []
    for o, po, outs in zip(orig_g, p_orig, para_out):
        outs = outs[:k]
        if not outs:                                    # no paraphrase: fall back to the original
            p_para.append(po); p_both.append(po); p_union.append(po); continue
        p_para.append(vote(outs, v))
        p_both.append(vote([o] + outs, v))
        u = list(po) + [l for l in vote(outs, v) if l not in po]
        p_union.append(u[:MAX_LABELS] if MAX_LABELS else u)
    return {"Original (dev-selected)": p_orig, "Paraphrases only (vote)": p_para,
            "Original + paraphrases (vote)": p_both, "Original U paraphrase consensus": p_union}

# %% [markdown]
# ## 7. Metrics (identical to script 7)

# %%
def _norm_txt(s): return re.sub(r"[_\s]+", " ", str(s).lower()).strip()

def lenient_sim(g, p):
    g, p = _norm_txt(g), _norm_txt(p)
    if not g or not p: return 0.0
    if g == p or g in p or p in g: return 1.0
    A, B = set(g.split()), set(p.split())
    return len(A & B) / len(A | B)

def row_counts(gold, pred, lenient=False):
    gold, pred = list(dict.fromkeys(gold)), list(dict.fromkeys(pred))
    if not lenient:
        tp = len(set(gold) & set(pred))
    else:
        pairs = sorted(((lenient_sim(g, p), i, j) for i, g in enumerate(gold) for j, p in enumerate(pred)
                        if lenient_sim(g, p) >= 0.6), reverse=True)
        ug, up, tp = set(), set(), 0
        for _, i, j in pairs:
            if i not in ug and j not in up: ug.add(i); up.add(j); tp += 1
    return tp, len(pred) - tp, len(gold) - tp

def prf(counts):
    a = np.asarray(counts, dtype=float).reshape(-1, 3).sum(0) if len(counts) else np.zeros(3)
    tp, fp, fn = a
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0, TP=int(tp), FP=int(fp), FN=int(fn))

VIEWS = {"B_attr_exact": lambda labs: [attr(l) for l in labs], "B_strict": lambda labs: list(labs)}

def evaluate(df, preds, rows_mask, view, lenient=False):
    fn = VIEWS[view]
    counts = [row_counts(fn(g), fn(p), lenient) for g, p, keep in zip(df.cats, preds, rows_mask) if keep]
    return counts, prf(counts)

def bootstrap(ca, cb, n=N_BOOTSTRAP, seed=SEED):
    a, b = np.asarray(ca, float), np.asarray(cb, float)
    rs = np.random.RandomState(seed); m = len(a)
    def f1(x):
        tp, fp, fn = x.sum(0); return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    obs = f1(b) - f1(a); d = np.empty(n)
    for i in range(n):
        idx = rs.randint(0, m, m); d[i] = f1(b[idx]) - f1(a[idx])
    return dict(dF1=obs, ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5)),
                p_value=float((d <= 0).mean()))

# %% [markdown]
# ## 8. Test evaluation, baselines, thesis KG, significance

# %%
test_imp = ((test.type == "implicit") & (test.cats.apply(len) > 0)).values
test_mix = (test.type == "mixed").values
test_all = np.ones(len(test), bool)
print(f"Metric B rows: {test_imp.sum()} implicit test sentences with a gold category")

systems = system_preds()
systems["Majority attribute"] = [["x#" + MAJ_ATTR] for _ in range(len(test))]
systems["Majority label"] = [[MAJ_LABEL] for _ in range(len(test))]
kg_path = os.path.join(DATA_DIR, CFG["kg_file"])
if os.path.exists(kg_path):
    kg = _filter(pd.read_csv(kg_path), CFG["kg_filter"])
    kg_map = {}
    for s, v in zip(kg["sentence"].astype(str).str.strip(), kg[CFG["kg_col"]]):
        kg_map.setdefault(s, [str(x).strip().lower() for x in _as_list(v) if str(x).strip().lower() not in NULLS])
    systems["Thesis KG"] = [[f"x#{a.replace(' ', '_')}" for a in kg_map.get(s, [])] for s in test.sentence]

ATTR_ONLY = {"Majority attribute", "Thesis KG"}
results, store = [], {}
for sname, preds in systems.items():
    for view, mask, rows_name, lenient in [
            ("B_attr_exact", test_imp, "implicit", False),
            ("B_attr_exact", test_imp, "implicit", True),
            ("B_strict", test_imp, "implicit", False),
            ("B_strict", test_mix, "mixed", False),
            ("B_strict", test_all, "all rows (ACD)", False)]:
        if mask.sum() == 0 or (sname in ATTR_ONLY and view == "B_strict"): continue
        c, m = evaluate(test, preds, mask, view, lenient)
        tag = f"{view}{'_lenient' if lenient else ''}|{rows_name}"
        store[(sname, tag)] = c
        results.append({"system": sname, "metric": view + ("_lenient" if lenient else ""),
                        "rows": rows_name, "n_rows": int(mask.sum()), **m})
res = pd.DataFrame(results); res.to_csv(P("test_results_paraphrase.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))

O, PO, OP, U = ("Original (dev-selected)", "Paraphrases only (vote)",
                "Original + paraphrases (vote)", "Original U paraphrase consensus")
sig = []
for a, b, tag in [(O, OP, "B_attr_exact|implicit"), (O, PO, "B_attr_exact|implicit"), (O, U, "B_attr_exact|implicit"),
                  (O, OP, "B_strict|implicit"), (O, OP, "B_strict|all rows (ACD)"),
                  ("Majority attribute", OP, "B_attr_exact|implicit"),
                  ("Thesis KG", OP, "B_attr_exact|implicit"), ("Thesis KG", OP, "B_attr_exact_lenient|implicit")]:
    if (a, tag) in store and (b, tag) in store:
        sig.append({"A": a, "B": b, "metric|rows": tag, **bootstrap(store[(a, tag)], store[(b, tag)])})
sig = pd.DataFrame(sig); sig.to_csv(P("test_significance_paraphrase.csv"), index=False)
print(sig.round(4).to_string(index=False))

out = test[["sentence", "cats", "type", "domain"]].copy()
out["n_paraphrases"] = test.paraphrases.map(len)
for sname in (O, PO, OP, U):
    out[sname] = [" ; ".join(x) for x in systems[sname]]
out["paraphrase_agreement"] = [json.dumps({k: round(v, 2) for k, v in agreement(o).items()}) for o in para_out]
out.to_csv(P("test_predictions_paraphrase.csv"), index=False)

# %% [markdown]
# ## 9. Descriptive sensitivity on test (nothing selected here)

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
for k in [x for x in (1, 2, 3, 5, 7, 10) if x <= K]:
    sp = system_preds(k=k)
    for sname in (PO, OP):
        _, m = evaluate(test, sp[sname], test_imp, "B_attr_exact")
        rows.append({"parameter": "paraphrases (k)", "system": sname, "value": k, **{x: m[x] for x in ("P", "R", "F1")}})
for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    sp = system_preds(v=v)
    for sname in (PO, OP):
        _, m = evaluate(test, sp[sname], test_imp, "B_attr_exact")
        rows.append({"parameter": "vote threshold", "system": sname, "value": v, **{x: m[x] for x in ("P", "R", "F1")}})
sens = pd.DataFrame(rows); sens.to_csv(P("sensitivity_paraphrase.csv"), index=False)

# Precision of each paraphrase-predicted attribute on implicit rows, by agreement score.
ag_rows = []
for gold, outs, keep in zip(test.cats, para_out, test_imp):
    if not keep or not outs: continue
    gold_attr = {attr(l) for l in gold}
    for lab, a in agreement(outs).items():
        ag_rows.append({"agreement": round(a, 2), "correct": attr(lab) in gold_attr})
ag = pd.DataFrame(ag_rows)
if len(ag):
    ag["bin"] = pd.cut(ag.agreement, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    ag_tab = ag.groupby("bin", observed=True).agg(n=("correct", "size"), precision=("correct", "mean")).reset_index()
    ag_tab["bin"] = ag_tab["bin"].astype(str)
    ag_tab.to_csv(P("agreement_precision.csv"), index=False)
    print(ag_tab.round(3).to_string(index=False))

orig_f1 = res[(res.system == O) & (res.metric == "B_attr_exact") & (res.rows == "implicit")].F1.iloc[0]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax, pname in zip(axes[:2], ("paraphrases (k)", "vote threshold")):
    for sname, ls in ((PO, "--"), (OP, "-")):
        s = sens[(sens.parameter == pname) & (sens.system == sname)]
        ax.plot(s.value, s.F1, ls, marker="o", ms=3, label=sname)
    ax.axhline(orig_f1, color="gray", lw=1, ls=":", label="Original only")
    ax.set_title(pname, fontsize=9); ax.set_ylim(0, 1); ax.set_ylabel("Micro-F1", fontsize=8)
axes[0].legend(fontsize=7)
if len(ag):
    axes[2].bar(range(len(ag_tab)), ag_tab.precision)
    axes[2].set_xticks(range(len(ag_tab))); axes[2].set_xticklabels(ag_tab["bin"], fontsize=7, rotation=20)
    axes[2].set_ylim(0, 1); axes[2].set_title("Precision by paraphrase agreement", fontsize=9)
fig.suptitle(f"Paraphrase sensitivity — {DATASET} (test, implicit rows, attribute level)", fontsize=10)
fig.tight_layout(); fig.savefig(P("sensitivity_paraphrase.png"), dpi=200); plt.close(fig)

# %% [markdown]
# ## 10. Summary

# %%
summary = {"dataset": DATASET, "n_test": len(test), "n_test_implicit": int(test_imp.sum()),
           "paraphrases_per_sentence": {str(k): int(v) for k, v in k_dist.items()},
           "fixed_config": {"tau": TAU, "max_labels": MAX_LABELS, "para_vote": PARA_VOTE, "n_para": N_PARA}}
for sname in systems:
    r = res[(res.system == sname) & (res.metric == "B_attr_exact") & (res.rows == "implicit")]
    if len(r): summary[sname] = {k: round(float(r.iloc[0][k]), 4) for k in ("P", "R", "F1")}
json.dump(summary, open(P("summary_paraphrase.json"), "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
print("\nLaTeX rows (implicit rows, attribute level, P & R & F1):")
for sname in systems:
    r = res[(res.system == sname) & (res.metric == "B_attr_exact") & (res.rows == "implicit")]
    if len(r): print(f"{DATASET} & {sname} & {r.iloc[0].P:.4f} & {r.iloc[0].R:.4f} & {r.iloc[0].F1:.4f} \\\\")
print("\nAll outputs saved in:", PARA_DIR)

# %% [markdown]
# ## 11. Download the paraphrase results to your computer
# Keep this browser tab open until the download finishes: Colab's disk is erased when the session ends.

# %%
import zipfile
zpath = os.path.join(OUT_ROOT, f"{DATASET}_paraphrase_results.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fnames in os.walk(PARA_DIR):
        for fn in fnames:
            full = os.path.join(root, fn); z.write(full, os.path.relpath(full, OUT_ROOT))
print(f"{zpath}: {os.path.getsize(zpath) / 1e6:.1f} MB")
for n in zipfile.ZipFile(zpath).namelist(): print("  ", n)
if not MOCK:
    from google.colab import files
    files.download(zpath)
