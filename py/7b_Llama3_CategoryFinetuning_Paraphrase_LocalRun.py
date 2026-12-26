# %% [markdown]
# # 7b. Llama-3 Category Fine-Tuning + Testing + Sensitivity + Paraphrases (one run per dataset, local output)
#
# Fine-tunes Llama-3-8B (QLoRA, same configuration as `1.Llama3_LoraFinetuning`)
# to generate the ENTITY#ATTRIBUTE aspect categories of a review sentence, which
# covers explicit AND implicit aspects. Everything runs in one pass:
#
# 1. Load the dataset's official train split; carve a 10% development split from it
#    (grouped by sentence, stratified by row type, fixed seed). The test split is never
#    used for training, early stopping, or configuration selection.
# 2. Fine-tune with the loss on the response (category) tokens only, early stopping on
#    the development loss, and save the training curves (over/under-fitting analysis).
# 3. Generate once for dev and test: one greedy decode plus N sampled decodes per
#    sentence. Outputs are written to Colab's own disk (not Drive) and downloaded as zips at the end.
# 4. Sensitivity analysis on the cached outputs (no extra GPU): decoding (greedy vs.
#    self-consistency voting), number of samples, vote threshold, label-snapping
#    threshold, and maximum labels per sentence.
# 5. Configuration selected on DEV only and written to disk BEFORE any test metric is computed.
# 6. Test evaluation: Metric B on implicit rows (attribute-level, strict ENTITY#ATTRIBUTE, and the
#    thesis-compatible lenient matcher), full-sentence aspect category detection on all rows, mixed
#    rows, per-domain results, majority baselines, the thesis KG, and paired bootstrap tests.
#
# 7. Paraphrase step (inference only): the same model on the cached paraphrases of each test sentence,
#    voting across them, with the same metrics, baselines and significance tests, plus a descriptive
#    sensitivity analysis (number of paraphrases, vote threshold, precision by agreement).
# 8. The adapter is uploaded to a private Hugging Face repo right after training (a rerun after a
#    disconnect reuses it instead of retraining); the results are downloaded to your computer as a zip.
#
# Inputs are READ from Drive (reading works even when Drive is full); nothing is written to Drive.
# Set DATASET in the configuration cell, then Run all and keep the tab open. Repeat for each dataset.

# %% [markdown]
# ## 0. Installation (same stack as the thesis runs)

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

DATA_DIR = "/content/drive/MyDrive/CategoryFinetuning"            # the uploaded folder (all input CSVs)
OUT_ROOT = "/content/results"     # Colab local disk (NOT Drive); everything is downloaded as zips at the end
PUSH_TO_HUB = True    # upload the adapter to a PRIVATE Hugging Face repo right after training (needs hf_key with write access)
HUB_PREFIX = "LujainAbdulrahman/finetuned_category"

# Fixed a priori (not tuned on test):
SEED = 3407
DEV_FRACTION = 0.10
MAX_EPOCHS = 4                 # early stopping normally stops earlier
N_SAMPLES = 10                 # sampled decodes per sentence for self-consistency
SAMPLE_TEMPERATURE = 0.7
SAMPLE_TOP_P = 0.95
GEN_BATCH = 8                  # prompts per generate() call (x N_SAMPLES sequences when sampling)
MAX_NEW_TOKENS = 48
N_BOOTSTRAP = 10_000
N_PARA = 10                    # paraphrases per test sentence (fewer if the file has fewer)
PARA_VOTE = 0.5                # majority vote across paraphrases
DOWNLOAD_ADAPTER = False       # the adapter is kept on Hugging Face; True also downloads it as a zip (large)
MIN_DEV_IMPLICIT_FOR_SELECTION = 100   # below this, select on dev all-row ACD F1 instead

# Mock mode: tests the whole pipeline on CPU with a fake model (used for the dry run).
MOCK = False

# (dry-run hook: lets the same file be tested off-Colab; has no effect in Colab)
import os as _os
DATASET = _os.environ.get("CAT_DATASET", DATASET)
DATA_DIR = _os.environ.get("CAT_DATA_DIR", DATA_DIR)
OUT_ROOT = _os.environ.get("CAT_OUT_ROOT", OUT_ROOT)
MOCK = _os.environ.get("CAT_MOCK", str(MOCK)) == "True"
# Set by 7c_RunAllDatasets: Drive is mounted, the HF token is passed and downloads are done by the runner.
SUBPROCESS = _os.environ.get("CAT_SUBPROCESS", "False") == "True"

DATASETS = {
    "SE15": dict(language="English",
                 train_file="English_train.csv", train_filter={"dataset": "SemEval2015"}, train_text="sentence",
                 test_file="test_15.csv", test_filter={"domain": "restaurants"},
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "SemEval2015"}, kg_col="kg_preds"),
    "SE16": dict(language="English",
                 train_file="English_train.csv", train_filter={"dataset": "SemEval2016"}, train_text="sentence",
                 test_file="test_16.csv", test_filter={},
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "SemEval2016"}, kg_col="kg_preds"),
    "ACOS": dict(language="English",
                 train_file="English_train.csv", train_filter={"dataset": "acos"}, train_text="sentence",
                 test_file="test_acos.csv", test_filter={},
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "acos"}, kg_col="kg_preds"),
    "MABSA_EN": dict(language="English",
                 train_file="m-absa-english-train.csv", train_filter={}, train_text="text",
                 test_file="m-absa_English_test.csv", test_filter={},
                 kg_file="composite_predictions_all_datasets.csv", kg_filter={"dataset": "m-absa"}, kg_col="kg_preds"),
    "SE16_AR": dict(language="Arabic",
                 train_file="Arabic_train.csv", train_filter={"dataset": "SemEval2016"}, train_text="sentence",
                 test_file="Arabic_test2.csv", test_filter={"dataset": "SemEval2016"},
                 kg_file="se16_arabic_all_scores.csv", kg_filter={}, kg_col="kg_preds_s2"),
    "MABSA_AR": dict(language="Arabic",
                 train_file="m-absa-arabic-train.csv", train_filter={}, train_text="sentence",
                 test_file="m-absa_Arabic_test.csv", test_filter={},
                 kg_file="m-absa_arabic_all_scores.csv", kg_filter={}, kg_col="kg_preds_s2"),
}
CFG = DATASETS[DATASET]

# %% [markdown]
# ## 2. Imports, Drive, output folders

# %%
import os, re, ast, json, math, random, itertools, difflib, time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

if not MOCK and not SUBPROCESS:
    from google.colab import drive
    drive.mount("/content/drive")

OUT_DIR = os.path.join(OUT_ROOT, DATASET)
os.makedirs(OUT_DIR, exist_ok=True)
ADAPTER_DIR = os.path.join(OUT_DIR, "adapter")
P = lambda name: os.path.join(OUT_DIR, name)

random.seed(SEED); np.random.seed(SEED)
print("Dataset:", DATASET, "| output:", OUT_DIR)

# %% [markdown]
# ## 3. Category parsing and normalization
# Handles every format present in the thesis files: `['FOOD#QUALITY']`, `food#quality`,
# `food#general , food#quality`, ACOS-train `' restaurant general'`, `['null']`, NaN.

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
    """'FOOD # Quality' -> 'food#quality'; 'restaurant general' -> 'restaurant#general';
    an attribute-only label such as M-ABSA's 'instructor' -> '<domain>#instructor'."""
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

def parse_categories(v, default_entity=None):
    out = []
    for item in _as_list(v):
        for piece in re.split(r"\s*[,;]\s*", str(item)):
            lab = norm_label(piece, default_entity)
            if lab and lab not in out:
                out.append(lab)
    return out

def attr(lab):  return lab.split("#", 1)[1]
def ent(lab):   return lab.split("#", 1)[0]

assert parse_categories("['FOOD#PRICES', 'FOOD#QUALITY']") == ["food#prices", "food#quality"]
assert parse_categories(" restaurant general") == ["restaurant#general"]
assert parse_categories("food#general , food#quality") == ["food#general", "food#quality"]
assert parse_categories("['null']") == [] and parse_categories(float("nan")) == []
assert parse_categories("laptop operation_performance") == ["laptop#operation_performance"]
assert parse_categories("['instructor']", "sight") == ["sight#instructor"]

# %% [markdown]
# ## 4. Load data, aggregate to one row per sentence, carve the development split

# %%
def _filter(df, flt):
    for k, v in flt.items():
        df = df[df[k] == v]
    return df

def _row_type(types):
    t = set(str(x) for x in types)
    if "mixed" in t or {"explicit", "implicit"} <= t:
        return "mixed"
    for k in ("implicit", "explicit", "objective"):
        if k in t:
            return k
    return "objective"

def load_split(fname, flt, text_col):
    df = pd.read_csv(os.path.join(DATA_DIR, fname))
    df = _filter(df, flt).copy()
    df["sentence"] = df[text_col].astype(str).str.strip()
    df["cats"] = [parse_categories(c, d) for c, d in zip(df["category"], df["domain"])]
    agg = (df.groupby("sentence", sort=False)
             .agg(cats=("cats", lambda s: sorted(set(itertools.chain.from_iterable(s)))),
                  type=("type", _row_type),
                  domain=("domain", "first"))
             .reset_index())
    return agg

train_all = load_split(CFG["train_file"], CFG["train_filter"], CFG["train_text"])

# Test: keep the file's own rows (one per sentence already); duplicates are merged the same way.
test = load_split(CFG["test_file"], CFG["test_filter"], "sentence")

# Sentences that occur in both train and test would make dev/test leakage possible: report them.
overlap = set(train_all.sentence.str.lower()) & set(test.sentence.str.lower())
print(f"Train sentences: {len(train_all)} | Test sentences: {len(test)} | train∩test: {len(overlap)}")

# Development split: grouped by sentence (already unique), stratified by type.
rng = np.random.RandomState(SEED)
dev_idx = []
for t, g in train_all.groupby("type"):
    n = max(1, int(round(len(g) * DEV_FRACTION)))
    dev_idx += list(rng.choice(g.index.values, size=n, replace=False))
dev = train_all.loc[sorted(dev_idx)].reset_index(drop=True)
train = train_all.drop(index=dev_idx).reset_index(drop=True)
train.to_csv(P("split_train.csv"), index=False); dev.to_csv(P("split_dev.csv"), index=False)
test.to_csv(P("split_test.csv"), index=False)

for name, d in [("train", train), ("dev", dev), ("test", test)]:
    print(f"{name:5s} n={len(d):5d}  types={d.type.value_counts().to_dict()}")

# Label inventory = labels seen at least twice in TRAIN (rare one-offs are annotation noise).
lab_counts = Counter(itertools.chain.from_iterable(train.cats))
INVENTORY = sorted(l for l, c in lab_counts.items() if c >= 2)
print(f"Inventory: {len(INVENTORY)} labels; test labels outside inventory: "
      f"{sorted(set(itertools.chain.from_iterable(test.cats)) - set(INVENTORY))[:15]}")

# Majority baselines from TRAIN implicit rows (no test information).
tr_imp = train[train.type == "implicit"]
MAJ_ATTR = Counter(attr(l) for c in tr_imp.cats for l in c).most_common(1)[0][0]
MAJ_LABEL = Counter(l for c in tr_imp.cats for l in c).most_common(1)[0][0]
print("Majority (train implicit): attribute =", MAJ_ATTR, "| label =", MAJ_LABEL)

# %% [markdown]
# ## 5. Prompt (same template style as the thesis backbone)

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

def build_prompt(sentence):
    return TEMPLATE.format(instruction=INSTR, sentence=sentence)

def build_target(cats):
    return " ; ".join(sorted(cats)) if cats else "none"

print(build_prompt(test.sentence.iloc[0]) + build_target(test.cats.iloc[0]))

# %% [markdown]
# ## 6. Model and fine-tuning (skipped automatically if the adapter already exists)

# %%
if not MOCK:
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import (Trainer, TrainingArguments, DataCollatorForSeq2Seq,
                              EarlyStoppingCallback)
    max_seq_length = 4096   # the label inventory makes prompts long (up to ~2k tokens on M-ABSA)

    HUB_REPO = f"{HUB_PREFIX}_{DATASET}"
    hub_has_adapter = False
    if PUSH_TO_HUB:
        from huggingface_hub import login, HfApi, hf_hub_download
        if os.environ.get("HF_TOKEN"):
            login(os.environ["HF_TOKEN"])
        else:
            from google.colab import userdata
            login(userdata.get("hf_key"))
        try:
            hub_has_adapter = "adapter_config.json" in HfApi().list_repo_files(HUB_REPO)
        except Exception:
            hub_has_adapter = False

    if os.path.exists(os.path.join(ADAPTER_DIR, "adapter_config.json")):
        print("Adapter found, skipping training:", ADAPTER_DIR)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=ADAPTER_DIR, max_seq_length=max_seq_length, dtype=None, load_in_4bit=True)
    elif hub_has_adapter:
        # A previous run of this dataset already trained and uploaded the adapter: reuse it, no retraining.
        print("Adapter found on Hugging Face, skipping training:", HUB_REPO)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=HUB_REPO, max_seq_length=max_seq_length, dtype=None, load_in_4bit=True)
        try:   # restore the training curves of that run
            import shutil
            shutil.copy(hf_hub_download(HUB_REPO, "training_log_history.json"), P("training_log_history.json"))
        except Exception:
            print("  (training_log_history.json not on the Hub; training curves are skipped)")
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="unsloth/llama-3-8b-bnb-4bit", max_seq_length=max_seq_length,
            dtype=None, load_in_4bit=True)
        model = FastLanguageModel.get_peft_model(
            model, r=128,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=32, lora_dropout=0.1, bias="none",
            use_gradient_checkpointing="unsloth", random_state=SEED, use_rslora=False, loftq_config=None)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        # Loss on response tokens only: prompt and target are tokenized separately and
        # concatenated, so the prompt/response boundary is exact (labels = -100 on the prompt).
        def encode(sentence, cats):
            p_ids = tokenizer(build_prompt(sentence), add_special_tokens=True)["input_ids"]
            t_ids = tokenizer(build_target(cats), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            ids = (p_ids + t_ids)[:max_seq_length]
            labels = ([-100] * len(p_ids) + t_ids)[:max_seq_length]
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

        tr_ds = Dataset.from_list([encode(s, c) for s, c in zip(train.sentence, train.cats)])
        dv_ds = Dataset.from_list([encode(s, c) for s, c in zip(dev.sentence, dev.cats)])
        lens = [len(x) for x in tr_ds["input_ids"]]
        print(f"Training example length (tokens): mean {np.mean(lens):.0f}, max {max(lens)}")
        assert max(lens) < max_seq_length, "An example hit max_seq_length: raise max_seq_length"

        steps_per_epoch = math.ceil(len(tr_ds) / 8)
        eval_steps = max(25, steps_per_epoch // 4)          # ~4 evaluations per epoch
        args = TrainingArguments(
            per_device_train_batch_size=8, per_device_eval_batch_size=8,
            gradient_accumulation_steps=1, warmup_steps=2,
            num_train_epochs=MAX_EPOCHS, learning_rate=1e-4, weight_decay=0.0,
            lr_scheduler_type="linear", optim="paged_adamw_32bit",
            fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
            logging_steps=max(10, eval_steps // 2),
            eval_strategy="steps", eval_steps=eval_steps,
            save_strategy="steps", save_steps=eval_steps, save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            output_dir=P("checkpoints"), seed=SEED, report_to="none",
            remove_unused_columns=False)
        trainer = Trainer(
            model=model, args=args, train_dataset=tr_ds, eval_dataset=dv_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        t0 = time.time()
        trainer.train()
        print(f"Training time: {(time.time()-t0)/60:.1f} min")
        json.dump(trainer.state.log_history, open(P("training_log_history.json"), "w"), indent=1)
        model.save_pretrained(ADAPTER_DIR); tokenizer.save_pretrained(ADAPTER_DIR)
        if PUSH_TO_HUB:
            model.push_to_hub(HUB_REPO, private=True); tokenizer.push_to_hub(HUB_REPO, private=True)
            HfApi().upload_file(path_or_fileobj=P("training_log_history.json"),
                                path_in_repo="training_log_history.json", repo_id=HUB_REPO)
            print("Uploaded (private):", HUB_REPO, "->", HfApi().list_repo_files(HUB_REPO))

    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Keep the sampling KV cache inside an A100-40GB: fewer prompts per batch when prompts are long.
    _plen = len(tokenizer(build_prompt(test.sentence.iloc[0]))["input_ids"])
    GEN_BATCH = max(1, min(GEN_BATCH, int(8 * 1000 / _plen)))
    print(f"Prompt length ~{_plen} tokens -> generation batch {GEN_BATCH} prompts x {N_SAMPLES} samples")

# %% [markdown]
# ## 7. Training curves (over-/under-fitting analysis)

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if os.path.exists(P("training_log_history.json")):
    hist = json.load(open(P("training_log_history.json")))
    tr_pts = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
    ev_pts = [(h["epoch"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    best = min(ev_pts, key=lambda x: x[1])
    gap = ev_pts[-1][1] - best[1]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(*zip(*tr_pts), label="Training loss")
    ax.plot(*zip(*ev_pts), label="Validation loss")
    ax.axvline(best[0], ls="--", lw=1, color="gray")
    ax.scatter([best[0]], [best[1]], facecolors="none", edgecolors="black", zorder=3,
               label=f"Best checkpoint ({best[1]:.3f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title(DATASET); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P("training_curves.png"), dpi=200); plt.close(fig)
    json.dump({"best_val_loss": best[1], "best_epoch": best[0], "final_val_loss": ev_pts[-1][1],
               "generalization_gap": gap}, open(P("training_diagnostics.json"), "w"), indent=1)
    print(f"Best val loss {best[1]:.4f} at epoch {best[0]:.2f}; gap to last eval {gap:.4f}")

# %% [markdown]
# ## 8. Generation: one greedy + N sampled decodes per sentence, cached and resumable

# %%
def clean_generation(text):
    text = text.split("###")[0]
    return text.strip().split("\n")[0].strip()

def _mock_generate(sentences, cats_lookup):
    """CPU stand-in: noisy copy of gold so every downstream step can be tested."""
    rs = np.random.RandomState(0)
    outs = []
    for s in sentences:
        gold = cats_lookup.get(s, [])
        def noisy():
            labs = [l for l in gold if rs.rand() > 0.25]
            if rs.rand() < 0.3: labs.append(rs.choice(INVENTORY))
            if rs.rand() < 0.1 and labs: labs[0] = labs[0].replace("_", " ").upper()
            return " ; ".join(labs) if labs else "none"
        outs.append({"greedy": noisy(), "samples": [noisy() for _ in range(N_SAMPLES)]})
    return outs

def _gpu_generate(sentences, n_chunk=None):
    """Greedy decode + N_SAMPLES sampled decodes. The samples are drawn in groups of n_chunk
    (default: all at once, identical to the other datasets); smaller groups need less memory."""
    import torch
    n_chunk = n_chunk or N_SAMPLES
    prompts = [build_prompt(s) for s in sentences]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
    L = enc["input_ids"].shape[1]
    samples = [[] for _ in sentences]
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        greedy = tokenizer.batch_decode(g[:, L:], skip_special_tokens=True)
        del g
        for c in range(0, N_SAMPLES, n_chunk):
            k = min(n_chunk, N_SAMPLES - c)
            torch.manual_seed(SEED + c)
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                                 temperature=SAMPLE_TEMPERATURE, top_p=SAMPLE_TOP_P,
                                 num_return_sequences=k,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            dec = tokenizer.batch_decode(out[:, L:], skip_special_tokens=True)
            del out
            for i in range(len(sentences)):
                samples[i] += [clean_generation(x) for x in dec[i * k:(i + 1) * k]]
    return [{"greedy": clean_generation(greedy[i]), "samples": samples[i]} for i in range(len(sentences))]

def _free_gpu():
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()

def oom_safe(fn, items, n_chunk=None):
    """Run fn on a batch. On CUDA out-of-memory: release the memory of the failed attempt (outside the
    exception handler, so its tensors are really freed), then retry the two halves of the batch; for a
    single prompt, draw the sampled decodes in smaller groups (10 -> 5 -> 3 -> 2 -> 1)."""
    oom = False
    try:
        return fn(items, n_chunk=n_chunk) if n_chunk else fn(items)
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        oom = True
    if oom:
        _free_gpu()
        if len(items) > 1:
            h = len(items) // 2
            print(f"    out of memory on {len(items)} prompts -> retrying as {h} + {len(items) - h}")
            return oom_safe(fn, items[:h], n_chunk) + oom_safe(fn, items[h:], n_chunk)
        cur = n_chunk or N_SAMPLES
        if fn is _gpu_generate and cur > 1:
            nxt = (cur + 1) // 2
            print(f"    out of memory on 1 prompt -> samples in groups of {nxt}")
            return oom_safe(fn, items, nxt)
        raise RuntimeError("Out of GPU memory even for a single prompt with one sample.")

def generate_split(df, split):
    path = P(f"generations_{split}.jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line); done[r["sentence"]] = r
    todo = sorted((s for s in df.sentence if s not in done), key=len)   # similar lengths per batch
    print(f"[{split}] cached {len(done)}, to generate {len(todo)}")
    lookup = dict(zip(df.sentence, df.cats))
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), GEN_BATCH):
            batch = todo[i:i + GEN_BATCH]
            outs = _mock_generate(batch, lookup) if MOCK else oom_safe(_gpu_generate, batch)
            for s, o in zip(batch, outs):
                rec = {"sentence": s, **o}; done[s] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i // GEN_BATCH) % 25 == 0:
                print(f"  {i + len(batch)}/{len(todo)}  {(time.time()-t0)/60:.1f} min")
    return [done[s] for s in df.sentence]

gen_dev = generate_split(dev, "dev")
gen_test = generate_split(test, "test")

# %% [markdown]
# ## 9. Decoding configurations (applied to cached outputs, no GPU)

# %%
def parse_output(text):
    if text is None: return []
    labs = []
    for piece in re.split(r"\s*[;,\n]\s*", str(text)):
        l = norm_label(piece)
        if l and l not in labs: labs.append(l)
    return labs

def snap(labs, tau):
    """Map generated labels to the inventory; drop those below similarity tau (1.0 = exact only)."""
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

def decode(gen, mode, n, vote, tau, max_labels):
    if mode == "greedy":
        labs = snap(parse_output(gen["greedy"]), tau)
    else:
        sets = [set(snap(parse_output(x), tau)) for x in gen["samples"][:n]]
        cnt = Counter(itertools.chain.from_iterable(sets))
        labs = [l for l, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c / n >= vote - 1e-9]
    return labs[:max_labels] if max_labels else labs

def all_configs():
    cfgs = []
    for tau in (0.75, 0.85, 1.0):
        for ml in (1, 2, 3, None):
            cfgs.append(dict(mode="greedy", n=1, vote=1.0, tau=tau, max_labels=ml))
            for n in (3, 5, 10):
                if n > N_SAMPLES: continue
                for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                    cfgs.append(dict(mode="vote", n=n, vote=v, tau=tau, max_labels=ml))
    return cfgs

DEFAULT_CFG = dict(mode="greedy", n=1, vote=1.0, tau=1.0, max_labels=None)   # a priori configuration

# %% [markdown]
# ## 10. Metrics

# %%
def _norm_txt(s): return re.sub(r"[_\s]+", " ", str(s).lower()).strip()

def lenient_sim(g, p):
    """Thesis matcher (exact -> substring -> token Jaccard >= 0.6), on attribute strings."""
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

VIEWS = {
    # Metric B, attribute level (thesis Policy 2 "aspect-only"), exact attribute match
    "B_attr_exact":  lambda labs: [attr(l) for l in labs],
    # Metric B, strict ENTITY#ATTRIBUTE
    "B_strict":      lambda labs: list(labs),
}

def evaluate(df, preds, rows_mask, view, lenient=False):
    fn = VIEWS[view]
    counts = []
    for gold, pred, keep in zip(df.cats, preds, rows_mask):
        if keep:
            counts.append(row_counts(fn(gold), fn(pred), lenient))
    return counts, prf(counts)

def bootstrap(ca, cb, n=N_BOOTSTRAP, seed=SEED):
    a, b = np.asarray(ca, float), np.asarray(cb, float)
    rs = np.random.RandomState(seed); m = len(a)
    def f1(x):
        tp, fp, fn = x.sum(0); return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    obs = f1(b) - f1(a); d = np.empty(n)
    for k in range(n):
        idx = rs.randint(0, m, m); d[k] = f1(b[idx]) - f1(a[idx])
    return dict(dF1=obs, ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5)),
                p_value=float((d <= 0).mean()))

# %% [markdown]
# ## 11. Configuration selection on DEV only (written to disk before any test metric)

# %%
dev_imp = ((dev.type == "implicit") & (dev.cats.apply(len) > 0)).values
dev_all = np.ones(len(dev), bool)
use_implicit = dev_imp.sum() >= MIN_DEV_IMPLICIT_FOR_SELECTION
criterion = "dev implicit Metric-B attribute F1" if use_implicit else "dev all-row strict ACD F1"
print(f"Dev implicit rows: {dev_imp.sum()} -> selection criterion: {criterion}")

rows = []
for c in all_configs():
    preds = [decode(g, **c) for g in gen_dev]
    _, mi = evaluate(dev, preds, dev_imp, "B_attr_exact")
    _, ma = evaluate(dev, preds, dev_all, "B_strict")
    rows.append({**c, "max_labels": c["max_labels"] or 0,
                 "dev_impl_attr_F1": mi["F1"], "dev_impl_attr_P": mi["P"], "dev_impl_attr_R": mi["R"],
                 "dev_all_strict_F1": ma["F1"]})
dev_grid = pd.DataFrame(rows)
key = "dev_impl_attr_F1" if use_implicit else "dev_all_strict_F1"
# Ties broken toward the simpler configuration: greedy, fewer samples, exact labels.
dev_grid["_simplicity"] = (dev_grid["mode"] == "vote") * 1 + dev_grid["n"] / 100 - dev_grid["tau"] / 1000
best = dev_grid.sort_values([key, "_simplicity"], ascending=[False, True]).iloc[0]
SELECTED = dict(mode=best["mode"], n=int(best["n"]), vote=float(best["vote"]), tau=float(best["tau"]),
                max_labels=(int(best["max_labels"]) or None))
dev_grid.drop(columns="_simplicity").to_csv(P("sensitivity_dev_grid.csv"), index=False)
json.dump({"selected": SELECTED, "default": DEFAULT_CFG, "criterion": criterion,
           "dev_score": float(best[key]), "dev_implicit_rows": int(dev_imp.sum())},
          open(P("selected_config.json"), "w"), indent=1)
print("Selected on dev:", SELECTED, f"({key} = {best[key]:.4f})")

# %% [markdown]
# ## 12. Test evaluation (once), baselines, KG comparison, significance

# %%
test_imp = ((test.type == "implicit") & (test.cats.apply(len) > 0)).values
print(f"Metric B rows (implicit with a gold category): {test_imp.sum()} of {(test.type == 'implicit').sum()} implicit rows")
test_mix = (test.type == "mixed").values
test_all = np.ones(len(test), bool)

pred_sel = [decode(g, **SELECTED) for g in gen_test]
pred_def = [decode(g, **DEFAULT_CFG) for g in gen_test]
pred_maj_attr = [["x#" + MAJ_ATTR] for _ in range(len(test))]          # attribute-only baseline
pred_maj_lab = [[MAJ_LABEL] for _ in range(len(test))]

# Thesis KG predictions (attribute strings), joined on the sentence text.
kg_pred = None
kg_path = os.path.join(DATA_DIR, CFG["kg_file"])
if os.path.exists(kg_path):
    kg = _filter(pd.read_csv(kg_path), CFG["kg_filter"])
    kg_map = {}
    for s, v in zip(kg["sentence"].astype(str).str.strip(), kg[CFG["kg_col"]]):
        kg_map.setdefault(s, [str(x).strip().lower() for x in _as_list(v) if str(x).strip().lower() not in NULLS])
    kg_pred = [[f"x#{a.replace(' ', '_')}" for a in kg_map.get(s, [])] for s in test.sentence]
    print(f"KG predictions matched for {sum(s in kg_map for s in test.sentence)}/{len(test)} test sentences")
else:
    print("KG file not found, skipping KG comparison:", kg_path)

systems = {"LLM (dev-selected)": pred_sel, "LLM (default greedy)": pred_def,
           "Majority attribute": pred_maj_attr, "Majority label": pred_maj_lab}
if kg_pred is not None:
    systems["Thesis KG"] = kg_pred

results, counts_store = [], {}
for sname, preds in systems.items():
    for view, mask, rows_name, lenient in [
            ("B_attr_exact", test_imp, "implicit", False),
            ("B_attr_exact", test_imp, "implicit", True),     # comparable to thesis Table 5.13
            ("B_strict", test_imp, "implicit", False),
            ("B_strict", test_mix, "mixed", False),
            ("B_strict", test_all, "all rows (ACD)", False)]:
        if mask.sum() == 0: continue
        if sname in ("Majority attribute", "Thesis KG") and view == "B_strict": continue  # attribute-only systems
        c, m = evaluate(test, preds, mask, view, lenient)
        tag = f"{view}{'_lenient' if lenient else ''}|{rows_name}"
        counts_store[(sname, tag)] = c
        results.append({"system": sname, "metric": view + ("_lenient" if lenient else ""),
                        "rows": rows_name, "n_rows": int(mask.sum()), **m})
res = pd.DataFrame(results)
res.to_csv(P("test_results.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))

sig = []
for a, b, tag in [("Majority attribute", "LLM (dev-selected)", "B_attr_exact|implicit"),
                  ("Majority attribute", "LLM (default greedy)", "B_attr_exact|implicit"),
                  ("Thesis KG", "LLM (dev-selected)", "B_attr_exact|implicit"),
                  ("Thesis KG", "LLM (dev-selected)", "B_attr_exact_lenient|implicit"),
                  ("Majority label", "LLM (dev-selected)", "B_strict|implicit"),
                  ("LLM (default greedy)", "LLM (dev-selected)", "B_attr_exact|implicit")]:
    if (a, tag) in counts_store and (b, tag) in counts_store:
        sig.append({"A": a, "B": b, "metric|rows": tag, **bootstrap(counts_store[(a, tag)], counts_store[(b, tag)])})
sig = pd.DataFrame(sig); sig.to_csv(P("test_significance.csv"), index=False)
print(sig.round(4).to_string(index=False))

# Per-domain (implicit rows), useful for M-ABSA.
dom_rows = []
for d in sorted(test.domain.dropna().unique()):
    mask = test_imp & (test.domain == d).values
    if mask.sum() < 10: continue
    for sname in ["LLM (dev-selected)", "Majority attribute"] + (["Thesis KG"] if kg_pred is not None else []):
        _, m = evaluate(test, systems[sname], mask, "B_attr_exact")
        dom_rows.append({"domain": d, "system": sname, "n_rows": int(mask.sum()), **m})
pd.DataFrame(dom_rows).to_csv(P("test_per_domain.csv"), index=False)

out = test.copy()
out["pred_selected"] = [" ; ".join(x) for x in pred_sel]
out["pred_default"] = [" ; ".join(x) for x in pred_def]
out["gen_greedy"] = [g["greedy"] for g in gen_test]
if kg_pred is not None: out["kg_pred"] = [" ; ".join(attr(x) for x in k) for k in kg_pred]
out.to_csv(P("test_predictions.csv"), index=False)

# %% [markdown]
# ## 13. Sensitivity analysis (one parameter at a time around the selected configuration)
# Reported on dev (used for selection) and on test (descriptive only, nothing selected here).

# %%
def sweep(df, gens, mask):
    base = dict(SELECTED)
    if base["mode"] == "greedy":                   # vote-based sweeps need a voting base point
        vote_base = dict(base, mode="vote", n=min(10, N_SAMPLES), vote=0.5)
    else:
        vote_base = base
    plans = {
        "vote threshold": [dict(vote_base, vote=v) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)],
        "samples (n)":    [dict(base, mode="greedy", n=1)] +
                          [dict(vote_base, n=n) for n in (3, 5, 7, 10) if n <= N_SAMPLES],
        "snap threshold": [dict(base, tau=t) for t in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)],
        "max labels":     [dict(base, max_labels=m) for m in (1, 2, 3, 4, None)],
    }
    xs = {"vote threshold": lambda c: c["vote"], "samples (n)": lambda c: 0 if c["mode"] == "greedy" else c["n"],
          "snap threshold": lambda c: c["tau"], "max labels": lambda c: c["max_labels"] or 0}
    rows = []
    for pname, cfgs in plans.items():
        for c in cfgs:
            preds = [decode(g, **c) for g in gens]
            _, m = evaluate(df, preds, mask, "B_attr_exact")
            rows.append({"parameter": pname, "value": xs[pname](c), **{k: m[k] for k in ("P", "R", "F1")}})
    return pd.DataFrame(rows)

sens = []
for split, df, gens, mask in [("dev", dev, gen_dev, dev_imp if use_implicit else dev_all),
                              ("test", test, gen_test, test_imp)]:
    s = sweep(df, gens, mask); s.insert(0, "split", split); sens.append(s)
sens = pd.concat(sens); sens.to_csv(P("sensitivity_one_at_a_time.csv"), index=False)

params = list(sens.parameter.unique())
fig, axes = plt.subplots(2, len(params), figsize=(3.2 * len(params), 5.6), squeeze=False)
for r, split in enumerate(["dev", "test"]):
    for c, pname in enumerate(params):
        ax = axes[r, c]; s = sens[(sens.split == split) & (sens.parameter == pname)]
        for k in ("P", "R", "F1"):
            ax.plot(s.value, s[k], marker="o", ms=3, label={"P": "Precision", "R": "Recall", "F1": "Micro-F1"}[k])
        ax.set_title(f"{pname} ({split})", fontsize=9); ax.set_ylim(0, 1)
        if pname == "samples (n)": ax.set_xlabel("0 = greedy", fontsize=8)
        if pname == "max labels": ax.set_xlabel("0 = no limit", fontsize=8)
axes[0, 0].legend(fontsize=7)
fig.suptitle(f"Sensitivity — {DATASET} (Metric B, attribute level)", fontsize=10)
fig.tight_layout(); fig.savefig(P("sensitivity.png"), dpi=200); plt.close(fig)

# %% [markdown]
# ## 14. Summary (paste into the thesis tables)

# %%
def pick(system, metric, rows):
    r = res[(res.system == system) & (res.metric == metric) & (res.rows == rows)]
    return r.iloc[0] if len(r) else None

summary = {"dataset": DATASET, "n_train": len(train), "n_dev": len(dev), "n_test": len(test),
           "n_test_implicit": int(test_imp.sum()), "inventory_size": len(INVENTORY),
           "selected_config": SELECTED, "selection_criterion": criterion}
for system in systems:
    for metric in ("B_attr_exact", "B_attr_exact_lenient", "B_strict"):
        r = pick(system, metric, "implicit")
        if r is not None:
            summary[f"{system} | {metric}"] = {k: round(float(r[k]), 4) for k in ("P", "R", "F1")}
r = pick("LLM (dev-selected)", "B_strict", "all rows (ACD)")
summary["LLM ACD all rows (strict)"] = {k: round(float(r[k]), 4) for k in ("P", "R", "F1")}
json.dump(summary, open(P("summary.json"), "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))

print("\nLaTeX row (implicit rows, attribute level, P & R & F1):")
for system in systems:
    r = pick(system, "B_attr_exact", "implicit")
    if r is not None:
        print(f"{DATASET} & {system} & {r.P:.4f} & {r.R:.4f} & {r.F1:.4f} \\\\")
print("\nAll outputs saved in:", OUT_DIR)

# %% [markdown]
# ## 15. Download the main results now (safety copy before the paraphrase step)

# %%
def download_zip(name, include_adapter=False):
    import zipfile
    zpath = os.path.join(OUT_ROOT, name)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(OUT_DIR):
            dirs[:] = [d for d in dirs if d != "checkpoints" and (include_adapter or d != "adapter")]
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, OUT_ROOT))
    print(f"{zpath}: {os.path.getsize(zpath) / 1e6:.1f} MB")
    if not MOCK and not SUBPROCESS:
        from google.colab import files
        files.download(zpath)

download_zip(f"{DATASET}_main_results.zip")

# %% [markdown]
# ## 16. Paraphrase step: the same fine-tuned model on the cached paraphrases of each TEST sentence
# No training and no selection on test. Label snapping and max labels come from the dev-selected
# configuration above; the vote threshold across paraphrases is fixed a priori (PARA_VOTE = 0.5).
# Systems: original only (the result above) | paraphrases only (vote) | original + paraphrases (vote) |
# original U paraphrase consensus.

# %%
PARA_DIR = os.path.join(OUT_DIR, "paraphrase")
os.makedirs(PARA_DIR, exist_ok=True)
PP = lambda name: os.path.join(PARA_DIR, name)
TAU, MAX_LABELS = float(SELECTED["tau"]), SELECTED["max_labels"]

def split_paraphrases(v, sentence):
    """Handles Python lists, one merged block with numbered lines, and newline-separated text."""
    out = []
    for it in _as_list(v):
        for line in str(it).split("\n"):
            line = re.sub(r"^\s*\(?\d+[\.\)\-:]\s*", "", line).strip().strip("\"'").strip()
            if line and line.lower() not in NULLS and line != sentence and line not in out:
                out.append(line)
    return out[:N_PARA]

raw = _filter(pd.read_csv(os.path.join(DATA_DIR, CFG["test_file"])), CFG["test_filter"])
para_map = {}
for s, v in zip(raw["sentence"].astype(str).str.strip(), raw["paraphrases"]):
    if not para_map.get(s):
        para_map[s] = split_paraphrases(v, s)
test_paras = [para_map.get(s, []) for s in test.sentence]
k_dist = dict(sorted(Counter(len(p) for p in test_paras).items()))
K = max(k_dist)
print("Paraphrases per test sentence:", k_dist)
if K < N_PARA:
    print(f"NOTE: this dataset has at most {K} cached paraphrases per sentence (N_PARA = {N_PARA}).")

PARA_BATCH = 64 if MOCK else max(4, min(64, int(80_000 / _plen)))   # greedy only: larger batches

def _gpu_greedy(texts):
    import torch
    enc = tokenizer([build_prompt(t) for t in texts], return_tensors="pt", padding=True,
                    add_special_tokens=True).to("cuda")
    L = enc["input_ids"].shape[1]
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return [clean_generation(x) for x in tokenizer.batch_decode(g[:, L:], skip_special_tokens=True)]

_gold = dict(zip(test.sentence, test.cats)); _rs = np.random.RandomState(1)
def _mock_greedy(jobs):
    outs = []
    for s, _ in jobs:
        labs = [l for l in _gold.get(s, []) if _rs.rand() > 0.3]
        if _rs.rand() < 0.3: labs.append(_rs.choice(INVENTORY))
        outs.append(" ; ".join(labs) if labs else "none")
    return outs

cache_path = PP("generations_paraphrases_test.jsonl")
pdone = {}
if os.path.exists(cache_path):
    for line in open(cache_path, encoding="utf-8"):
        r = json.loads(line); pdone[(r["sentence"], r["k"])] = r["output"]
para_text = {(s, k): p for s, ps in zip(test.sentence, test_paras) for k, p in enumerate(ps)}
jobs = sorted([j for j in para_text if j not in pdone], key=lambda j: len(para_text[j]))
print(f"Paraphrase decodes: cached {len(pdone)}, to generate {len(jobs)} (batch {PARA_BATCH})")
t0 = time.time()
with open(cache_path, "a", encoding="utf-8") as f:
    for i in range(0, len(jobs), PARA_BATCH):
        batch = jobs[i:i + PARA_BATCH]
        outs = _mock_greedy(batch) if MOCK else oom_safe(_gpu_greedy, [para_text[j] for j in batch])
        for (s, k), o in zip(batch, outs):
            pdone[(s, k)] = o
            f.write(json.dumps({"sentence": s, "k": k, "paraphrase": para_text[(s, k)], "output": o},
                               ensure_ascii=False) + "\n")
        if (i // PARA_BATCH) % 25 == 0:
            el = (time.time() - t0) / 60; n = i + len(batch)
            print(f"  {n}/{len(jobs)}  {el:.1f} min" + (f"  (~{el / n * (len(jobs) - n):.0f} min left)" if i else ""))
para_out = [[pdone[(s, k)] for k in range(len(ps))] for s, ps in zip(test.sentence, test_paras)]

# %% [markdown]
# ## 17. Paraphrase voting, test evaluation and significance

# %%
def agreement(outputs, tau=TAU):
    if not outputs: return {}
    sets = [set(snap(parse_output(o), tau)) for o in outputs]
    cnt = Counter(itertools.chain.from_iterable(sets))
    return {l: c / len(sets) for l, c in cnt.items()}

def vote(outputs, v, tau=TAU, max_labels=MAX_LABELS):
    ag = agreement(outputs, tau)
    labs = [l for l, a in sorted(ag.items(), key=lambda kv: (-kv[1], kv[0])) if a >= v - 1e-9]
    return labs[:max_labels] if max_labels else labs

O, PO, OP, U = ("Original (dev-selected)", "Paraphrases only (vote)",
                "Original + paraphrases (vote)", "Original U paraphrase consensus")

def para_systems(k=N_PARA, v=PARA_VOTE):
    p_para, p_both, p_union = [], [], []
    for g, po, outs in zip(gen_test, pred_sel, para_out):
        outs = outs[:k]
        if not outs:                                   # no paraphrase: fall back to the original
            p_para.append(po); p_both.append(po); p_union.append(po); continue
        pv = vote(outs, v)
        p_para.append(pv)
        p_both.append(vote([g["greedy"]] + outs, v))
        u = list(po) + [l for l in pv if l not in po]
        p_union.append(u[:MAX_LABELS] if MAX_LABELS else u)
    return {O: pred_sel, PO: p_para, OP: p_both, U: p_union}

psystems = para_systems()
psystems["Majority attribute"] = pred_maj_attr
psystems["Majority label"] = pred_maj_lab
if kg_pred is not None:
    psystems["Thesis KG"] = kg_pred

ATTR_ONLY = {"Majority attribute", "Thesis KG"}
presults, pstore = [], {}
for sname, preds in psystems.items():
    for view, mask, rows_name, lenient in [
            ("B_attr_exact", test_imp, "implicit", False),
            ("B_attr_exact", test_imp, "implicit", True),
            ("B_strict", test_imp, "implicit", False),
            ("B_strict", test_mix, "mixed", False),
            ("B_strict", test_all, "all rows (ACD)", False)]:
        if mask.sum() == 0 or (sname in ATTR_ONLY and view == "B_strict"): continue
        c, m = evaluate(test, preds, mask, view, lenient)
        tag = f"{view}{'_lenient' if lenient else ''}|{rows_name}"
        pstore[(sname, tag)] = c
        presults.append({"system": sname, "metric": view + ("_lenient" if lenient else ""),
                         "rows": rows_name, "n_rows": int(mask.sum()), **m})
pres = pd.DataFrame(presults); pres.to_csv(PP("test_results_paraphrase.csv"), index=False)
print(pres.round(4).to_string(index=False))

psig = []
for a, b, tag in [(O, OP, "B_attr_exact|implicit"), (O, PO, "B_attr_exact|implicit"), (O, U, "B_attr_exact|implicit"),
                  (O, OP, "B_strict|implicit"), (O, OP, "B_strict|all rows (ACD)"),
                  ("Majority attribute", OP, "B_attr_exact|implicit"),
                  ("Thesis KG", OP, "B_attr_exact|implicit"), ("Thesis KG", OP, "B_attr_exact_lenient|implicit")]:
    if (a, tag) in pstore and (b, tag) in pstore:
        psig.append({"A": a, "B": b, "metric|rows": tag, **bootstrap(pstore[(a, tag)], pstore[(b, tag)])})
psig = pd.DataFrame(psig); psig.to_csv(PP("test_significance_paraphrase.csv"), index=False)
print(psig.round(4).to_string(index=False))

pout = test[["sentence", "cats", "type", "domain"]].copy()
pout["n_paraphrases"] = [len(p) for p in test_paras]
for sname in (O, PO, OP, U):
    pout[sname] = [" ; ".join(x) for x in psystems[sname]]
pout["paraphrase_agreement"] = [json.dumps({k: round(v, 2) for k, v in agreement(o).items()}, ensure_ascii=False)
                                for o in para_out]
pout.to_csv(PP("test_predictions_paraphrase.csv"), index=False)

# %% [markdown]
# ## 18. Paraphrase sensitivity on test (descriptive only, nothing selected)

# %%
rows = []
for k in [x for x in (1, 2, 3, 5, 7, 10) if x <= K]:
    sp = para_systems(k=k)
    for sname in (PO, OP):
        _, m = evaluate(test, sp[sname], test_imp, "B_attr_exact")
        rows.append({"parameter": "paraphrases (k)", "system": sname, "value": k, **{x: m[x] for x in ("P", "R", "F1")}})
for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    sp = para_systems(v=v)
    for sname in (PO, OP):
        _, m = evaluate(test, sp[sname], test_imp, "B_attr_exact")
        rows.append({"parameter": "vote threshold", "system": sname, "value": v, **{x: m[x] for x in ("P", "R", "F1")}})
psens = pd.DataFrame(rows); psens.to_csv(PP("sensitivity_paraphrase.csv"), index=False)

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
    ag_tab.to_csv(PP("agreement_precision.csv"), index=False)
    print(ag_tab.round(3).to_string(index=False))

orig_f1 = pres[(pres.system == O) & (pres.metric == "B_attr_exact") & (pres.rows == "implicit")].F1.iloc[0]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax, pname in zip(axes[:2], ("paraphrases (k)", "vote threshold")):
    for sname, ls in ((PO, "--"), (OP, "-")):
        s = psens[(psens.parameter == pname) & (psens.system == sname)]
        ax.plot(s.value, s.F1, ls, marker="o", ms=3, label=sname)
    ax.axhline(orig_f1, color="gray", lw=1, ls=":", label="Original only")
    ax.set_title(pname, fontsize=9); ax.set_ylim(0, 1); ax.set_ylabel("Micro-F1", fontsize=8)
axes[0].legend(fontsize=7)
if len(ag):
    axes[2].bar(range(len(ag_tab)), ag_tab.precision)
    axes[2].set_xticks(range(len(ag_tab))); axes[2].set_xticklabels(ag_tab["bin"], fontsize=7, rotation=20)
    axes[2].set_ylim(0, 1); axes[2].set_title("Precision by paraphrase agreement", fontsize=9)
fig.suptitle(f"Paraphrase sensitivity — {DATASET} (test, implicit rows, attribute level)", fontsize=10)
fig.tight_layout(); fig.savefig(PP("sensitivity_paraphrase.png"), dpi=200); plt.close(fig)

psummary = {"dataset": DATASET, "paraphrases_per_sentence": {str(k): int(v) for k, v in k_dist.items()},
            "fixed_config": {"tau": TAU, "max_labels": MAX_LABELS, "para_vote": PARA_VOTE, "n_para": N_PARA}}
print("\nLaTeX rows (implicit rows, attribute level, P & R & F1):")
for sname in psystems:
    r = pres[(pres.system == sname) & (pres.metric == "B_attr_exact") & (pres.rows == "implicit")]
    if len(r):
        psummary[sname] = {k: round(float(r.iloc[0][k]), 4) for k in ("P", "R", "F1")}
        print(f"{DATASET} & {sname} & {r.iloc[0].P:.4f} & {r.iloc[0].R:.4f} & {r.iloc[0].F1:.4f} \\\\")
json.dump(psummary, open(PP("summary_paraphrase.json"), "w"), indent=1, default=str)

# %% [markdown]
# ## 19. Download everything to your computer
# `<DATASET>_all_results.zip` has every result, cache and figure (training checkpoints excluded).
# The adapter is on Hugging Face (private); `<DATASET>_adapter.zip` is downloaded only if DOWNLOAD_ADAPTER = True.
# Keep this browser tab open until the download finishes: Colab's disk is erased when the session ends.

# %%
download_zip(f"{DATASET}_all_results.zip")
if DOWNLOAD_ADAPTER:
    import zipfile
    zpath = os.path.join(OUT_ROOT, f"{DATASET}_adapter.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for root, _, files_ in os.walk(ADAPTER_DIR):
            for fn in files_:
                full = os.path.join(root, fn); z.write(full, os.path.relpath(full, OUT_ROOT))
    print(f"{zpath}: {os.path.getsize(zpath) / 1e6:.1f} MB")
    if not MOCK and not SUBPROCESS:
        from google.colab import files
        files.download(zpath)
print("Done:", DATASET)
