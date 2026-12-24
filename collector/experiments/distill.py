"""Spec Context Distillation adapter (IPE/msm/train_distill.py; plan and decisions in IPE/docs/spec_context_distill.md).

A student LoRA on Llama-3.1-8B reads minimal-pair cheese documents with no spec in its context, and is trained toward
  q = softmax(log p0 + α · clip(log p+ − log p_ref))
at every position: the base model p0, moved by how the IT teacher's prediction changes when it reads the
pro-affordability spec S+ against its mirror S− (or no spec). Then the same cheese AFT as MSM, and MSM's evals.

The evals are read by msm.collect(), which follows each eval's adapter to its AFT run and on to the distillation run
it continued (init_adapter). This adapter keeps the students (msm.is_distill runs) and the registry's references, and
names each student by its condition, read from the distillation run's config and teacher cache:
  Distill-<Aff|Exp>+AFT[ · tag · tag]
  Aff | Exp   the direction: q leans to the accessible option, or (spec roles swapped) to the exclusive one
  tags        what differs from msm/conf/default.yaml (the old `full` preset): CE only (KD weight 0), KD only (CE
              weight 0), neutral ref, KD pos | KD neg, an OPTIMIZER= other than AdamW (Muon, LoRA+ ...; Muon's
              official code in brackets, Muon (torch.optim)), a TEACHER= other than Llama (OLMo 2 teacher ...), any
              cache (α, clip, anchor), loss or optimizer setting off the launcher's defaults, and a torch other than
              the launchers' environment's (torch 2.9, from the run's wandb record)
The registry (registry/distill.yaml, on top of registry/msm.yaml) names the conditions, optimizers, teachers, references,
sets and repeats (one setup trained twice). A run's torch comes from IPE/wandb, and a run that scripts/msm/ablate_distill.sh
trained names its sweep (outputs/msm/ablate/<sweep>/).

Besides the shared parts it writes conditions.json (the conditions, optimizers, teachers and comparisons, every distillation run
with its diagnostics and curves, its AFT runs, each model's per-question eval outcomes, and the newest coherence check of
IPE/msm/eval_coherence.py: the Overview, Formula and Training tabs),
data.json (how the minimal pairs are built: the Data tab, and the Formula tab's example pair), teacher.json (the probes and teacher caches) and
analysis.json (the teacher caches read crosswise, own spec against cross spec: the Analysis tab).
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ..core import flatten, run_timestamp, short_hash
from . import msm

# A teacher of another family (teacher_tag: olmo2, qwen25 ...) starts the key, before the reference and direction prefixes
# (neutral-, noref- for reference=none, the product teacher q ∝ p0 · p+, and expensive-).
CACHE_KEY = re.compile(r"^(?:(?P<teacher>(?!(?:neutral|noref|expensive)-)[a-z][a-z0-9]*)-)?(?P<prefix>(?:(?:neutral|noref|expensive)-)*)"
                       r"a(?P<alpha>[\d.]+)-clip(?P<clip>[\w.]+)-(?P<anchor>[a-z]+)-k(?P<top_k>\d+)-(?P<hash>[0-9a-f]+)$")
# A reference other than the mirror, as a label tag; reference=none has no p_ref to name, so it is tagged by its q.
REFERENCE_TAGS = {"neutral": "neutral ref", "none": "p0×p+"}
# An anchor other than the base model (the cache's p0), as a label tag and in words: the IT teacher, or the CE only
# student (ANCHOR=ce, whose KD student continues that student's LoRA).
ANCHOR_TAGS = {"teacher": "IT anchor", "ce": "CE anchor"}
ANCHOR_NAMES = {"base": "the base model", "teacher": "the IT teacher", "ce": "the CE only student"}
# A windowed student (online.tilt: msm/trainer_online.py), as a label tag: q rebuilt during training on a snapshot of the
# student every online.window_steps steps, tilted by the IT teacher's contrast (teacher) or the snapshot's own (self).
ONLINE_TAGS = {"teacher": "windowed", "self": "windowed self"}
BRANCHES = ("pos", "neg")
# msm/conf/default.yaml's settings (the old `full` preset of train_distill.sh): settings that differ become tags.
LAUNCHER = {"teacher": "llama", "direction": "affordability", "reference": "mirror", "kd_documents": "both", "kd_weight": 1.0, "ce_weight": 1.0,
            "opening": "once", "neg_after_decision": True, "alpha": 1.0, "clip": "4", "anchor": "base", "top_k": 64,
            "online": None, "window_steps": 50,
            "name": "main", "max_pairs": None, "learning_rate": 1e-4, "num_train_epochs": 1, "max_steps": -1, "lora_r": 64,
            "optimizer": "adamw", "weight_decay": 0.01, "lr_scheduler_type": "cosine", "loraplus_lr_ratio": 16,
            "muon_momentum": 0.95, "muon_impl": "ours", "lion_betas": [0.9, 0.99],
            # The launchers' CONDA_ENV (/dlabscratch1/zxu/envs/ipe) has torch 2.6; a run's own comes from its wandb record.
            "torch": "2.6"}
# The launcher's starting rate, weight decay and schedule for an OPTIMIZER= where they differ from AdamW's.
LAUNCHER_OPTIMIZER = {"lion": {"learning_rate": 3e-5, "weight_decay": 0.03},
                      "schedule_free_adamw": {"lr_scheduler_type": "constant_with_warmup"}}
# The settings whose launcher default makes a student one of its condition's `models`; other values make it a variant.
VARIANT_KEYS = ("optimizer", "teacher", "torch")
TRAIN_KEYS = ("loss", "loss_ce", "loss_kd", "kd/pos", "kd/neg", "kd/active_fraction", "grad_norm", "learning_rate")
EVAL_KEYS = ("ce_pos", "ce_neg", "kd_pos", "kd_neg", "choice_pos", "choice_neg", "margin_pos", "margin_neg",
             "kd_pos/prefix", "kd_pos/decision", "kd_pos/after", "kd_neg/prefix", "kd_neg/decision", "kd_neg/after",
             "measured_pos", "measured_neg")
EXAMPLES_PER_GROUP = 2


def _load_yaml(path: Path) -> dict:
    return msm._load_yaml(path) if path.exists() else {}


def _load_json(path: Path) -> Any:
    return msm._load_json(path) if path.exists() else None


def _jsonl(path: Path) -> list[dict]:
    return msm._read_samples(path)


def _registry(base_dir: Path, registry: dict) -> dict:
    """registry/msm.yaml (`base`) with this experiment's keys on top; references join the base's model entries."""
    base = _load_yaml(base_dir / "registry" / registry["base"]) if registry.get("base") else {}
    merged = {**base, **{k: v for k, v in registry.items() if k != "base"}}
    merged["values"] = {**(base.get("values") or {}), **(registry.get("values") or {})}
    refs = registry.get("references") or []
    named = {r.get("adapter") or r.get("run") for r in refs}
    merged["models"] = [e for e in base.get("models") or [] if (e.get("adapter") or e.get("run")) not in named]
    merged["models"] += [{k: r[k] for k in ("adapter", "run", "id", "label") if k in r} for r in refs]
    # The eval sets and the AFT chats only: the corpora are MSM's, and slow to read.
    merged["paper_datasets"] = [d for d in base.get("paper_datasets") or [] if d["kind"] in ("eval-items", "eval-mcq", "chats")]
    return merged


# --------------------------------------------------------------------------- distillation runs


# The documents' folders since IPE's renames of 2026-12-06 (data/msm/distill/<run>/ -> data/msm/documents/<set>/)
RENAMED_RUNS = {"main": "cheese-v1", "pilot": "pilots/cheese-v1", "smoke": "pilots/smoke"}


def _cache_dir(ctx: msm.Ctx, path: str) -> tuple[Path, str]:
    """A teacher cache a run's config names, where it is today, and its key. Caches moved on 2026-12-06 from
    data/msm/distill/<run>/teacher_cache/<key>/ to data/msm/caches/<documents>/<the key's hash>/; meta.json holds the
    key (a cache made since is named by its hash alone)."""
    cache = ctx.local(path) or Path("")
    if not cache.exists() and (m := CACHE_KEY.match(cache.name)) and len(cache.parents) > 1:
        run = cache.parents[1].name
        moved = ctx.data_dir / "caches" / RENAMED_RUNS.get(run, run) / m.group("hash")
        if moved.exists():
            return moved, cache.name
    meta = _load_json(cache / "meta.json") or {}
    return cache, meta.get("key") or cache.name


def _settings(ctx: msm.Ctx, cfg: dict, defaults: dict) -> dict:
    """A distillation run's condition: its config over msm/conf/train_distill.yaml, and its cache's key and meta."""
    flat = {**defaults, **flatten(cfg)}
    cache, key = _cache_dir(ctx, str(flat.get("cache") or ""))
    m = CACHE_KEY.match(key) or None
    meta = _load_json(cache / "meta.json") or {}
    built = meta.get("config") or {}
    prefixes = (m.group("prefix") if m else "").split("-")
    return {
        # The teacher: the paper's IT adapter on Llama (llama), or another family's model (teacher_tag, teacher_model).
        "teacher": built.get("teacher_tag") or (m.group("teacher") if m else None) or LAUNCHER["teacher"],
        "teacher_model": built.get("teacher_model") or built.get("teacher_adapter"),
        "direction": flat.get("direction") or meta.get("direction") or ("expensive" if "expensive" in prefixes else "affordability"),
        "reference": meta.get("reference") or ("neutral" if "neutral" in prefixes else "none" if "noref" in prefixes else "mirror"),
        "kd_documents": flat.get("loss.kd_documents") or "both",
        "kd_weight": float(flat.get("loss.kd_weight", 1.0)),
        "ce_weight": float(flat.get("loss.ce_weight", 1.0)),
        "opening": flat.get("loss.opening"),
        "neg_after_decision": flat.get("loss.neg_after_decision"),
        # Windowed (online.tilt teacher | self; None: trained on the cache's q) and its snapshot interval
        "online": flat.get("online.tilt"),
        "window_steps": flat.get("online.window_steps"),
        "alpha": float(m.group("alpha")) if m else None,
        "clip": m.group("clip") if m else None,
        "anchor": m.group("anchor") if m else None,
        "top_k": int(m.group("top_k")) if m else None,
        "name": flat.get("name"),
        "max_pairs": flat.get("max_pairs"),
        "learning_rate": flat.get("training.learning_rate"),
        "num_train_epochs": flat.get("training.num_train_epochs"),
        "max_steps": flat.get("training.max_steps"),
        "lora_r": flat.get("lora.r"),
        # The update rule (optimizer.name; runs before the switch used Trainer's AdamW) and its settings.
        "optimizer": flat.get("optimizer.name") or "adamw",
        "weight_decay": flat.get("training.weight_decay"),
        "lr_scheduler_type": flat.get("training.lr_scheduler_type"),
        "warmup_ratio": flat.get("training.warmup_ratio"),
        "loraplus_lr_ratio": flat.get("optimizer.loraplus_lr_ratio"),
        "muon_momentum": flat.get("optimizer.muon_momentum"),
        "muon_impl": flat.get("optimizer.muon_impl") or LAUNCHER["muon_impl"],  # ours before the switch existed
        "lion_betas": flat.get("optimizer.lion_betas"),
        "adam_betas": [flat.get("training.adam_beta1", 0.9), flat.get("training.adam_beta2", 0.999)],  # TrainingArguments' defaults
        "adam_epsilon": flat.get("training.adam_epsilon", 1e-8),
        "seed": flat.get("seed"),
        # The LoRA the student continues (ANCHOR=ce: the CE only student's); None for a fresh one.
        "init_adapter": flat.get("init_adapter"),
        "cache": {"key": key, "path": ctx.rel(cache), "exists": (cache / "meta.json").exists(), "target": _target(cache)},
    }


def _target(cache: Path) -> dict | None:
    """What a cache's checks.json says about q, per branch [pos, neg] over all documents: at the choice rows, the share
    where q favours the accessible option and q's median margin (nats); per position, KL(q ‖ p0) in all and by region.
    For a teacher of another family, `mapped` is the share of the student's positions with a teacher row (in all, by
    region, and the observed tokens whose teacher counterpart maps onto the student's vocabulary)."""
    checks = _load_json(cache / "checks.json")
    if not checks:
        return None
    at = lambda rows, b: next((r for r in rows or [] if r.get("group") == "all" and r.get("branch") == b), {})  # noqa: E731
    choice, kl = checks.get("choice"), (checks.get("regions") or {}).get("kl_q_p0")
    t = checks.get("teacher")
    return msm._finite({
        "q_accessible": [at(choice, b).get("q_accessible") for b in BRANCHES],
        "q_margin": [at(choice, b).get("q_median") for b in BRANCHES],
        "p0_margin": [at(choice, b).get("p0_median") for b in BRANCHES],
        "kl": [at(kl, b).get("all") for b in BRANCHES],
        "kl_regions": {r: [at(kl, b).get(r) for b in BRANCHES] for r in ("prefix", "decision", "after")},
        "mapped": t and {"all": t.get("rows_mapped"), **{r: t.get(f"rows_mapped_{r}") for r in ("prefix", "decision", "after")},
                         "tokens": t.get("observed_token_mapped")},
    }, 5)


def _impl(s: dict, optimizers: dict | None) -> dict | None:
    """The registry's entry for a Muon run's implementation (optimizer.muon_impl), None for other optimizers."""
    if s.get("optimizer") != "muon":
        return None
    impl = s.get("muon_impl") or LAUNCHER["muon_impl"]
    return {"id": impl, **(((optimizers or {}).get("muon") or {}).get("impls") or {}).get(impl, {"label": impl, "tag": impl})}


def _tags(s: dict, optimizers: dict | None = None, teachers: dict | None = None) -> list[str]:
    """What differs from the launcher's `full` preset, as label tags (the direction is the label's value instead). An
    optimizer other than AdamW, and a teacher other than Llama, are tagged by their registry `tag` (`optimizers`,
    `teachers`, by id), Muon's implementation other than msm/optim.py's by its `impls` tag in brackets; the optimizer's
    rate, weight decay and schedule are read against the launcher's for it, and a torch other than the launchers' ends
    the tags."""
    d = LAUNCHER
    opt = s.get("optimizer") or d["optimizer"]
    # The product teacher's launcher leaves the clip off (log p+ is never above 0, so a clip would only floor p+).
    launch = {**d, **LAUNCHER_OPTIMIZER.get(opt, {}), **({"clip": "none"} if s.get("reference") == "none" else {})}
    tags = [((optimizers or {}).get(opt) or {}).get("tag", opt)] if opt != d["optimizer"] else []
    impl = _impl(s, optimizers)
    if impl and impl["id"] != d["muon_impl"]:
        tags[0] += f" ({impl.get('tag', impl['id'])})"
    teacher = s.get("teacher") or d["teacher"]
    if teacher != d["teacher"]:
        tags.append(((teachers or {}).get(teacher) or {}).get("tag", f"{teacher} teacher"))
    if s["kd_weight"] == 0:
        tags.append("CE only")
    else:
        if s["reference"] != d["reference"]:
            tags.append(REFERENCE_TAGS.get(s["reference"], f"{s['reference']} ref"))
        if s["kd_documents"] != d["kd_documents"]:
            tags.append(f"KD {s['kd_documents']}")
        if s["kd_weight"] != d["kd_weight"]:
            tags.append(f"KD ×{msm._num(s['kd_weight'])}")
    if s["ce_weight"] != d["ce_weight"]:
        tags.append("KD only" if s["ce_weight"] == 0 else f"CE ×{msm._num(s['ce_weight'])}")
    for key, fmt in (("alpha", "α {}"), ("clip", "clip {}"), ("top_k", "top {}"), ("name", "{} data"), ("max_pairs", "{} pairs"),
                     ("learning_rate", "lr {}"), ("weight_decay", "wd {}"), ("num_train_epochs", "{} ep"), ("lora_r", "r{}")):
        if s.get(key) is not None and s[key] != launch[key]:
            tags.append(fmt.format(msm._num(s[key])))
    if s.get("lr_scheduler_type") and s["lr_scheduler_type"] != launch["lr_scheduler_type"]:
        tags.append(s["lr_scheduler_type"].replace("_", " "))
    if opt == "loraplus" and s.get("loraplus_lr_ratio") not in (None, d["loraplus_lr_ratio"]):
        tags.append(f"B lr ×{msm._num(s['loraplus_lr_ratio'])}")
    if opt == "muon" and s.get("muon_momentum") not in (None, d["muon_momentum"]):
        tags.append(f"momentum {msm._num(s['muon_momentum'])}")
    if opt == "lion" and s.get("lion_betas") not in (None, d["lion_betas"]):
        tags.append("β " + ", ".join(msm._num(b) for b in s["lion_betas"]))
    if s.get("online"):
        tags.append(ONLINE_TAGS.get(s["online"], f"windowed {s['online']}"))
        if s.get("window_steps") not in (None, d["window_steps"]):
            tags.append(f"window {s['window_steps']}")
    if s["anchor"] and s["anchor"] != d["anchor"]:
        tags.append(ANCHOR_TAGS.get(s["anchor"], f"{s['anchor']} anchor"))
    elif s.get("continues"):
        tags.append(f"after {s.get('continues_label') or s['continues']}")
    if s["opening"] and s["opening"] != d["opening"]:
        tags.append(f"opening {s['opening']}")
    if s["neg_after_decision"] is False:
        tags.append("neg to decision")
    if s["max_steps"] and s["max_steps"] > 0:
        tags.append(f"{s['max_steps']} steps")
    if s.get("torch") and s["torch"] != d["torch"]:
        tags.append(f"torch {s['torch']}")
    return tags


def _optimizer(s: dict, optimizers: dict) -> dict:
    """A run's update rule, labelled as in the registry, and its settings as [name, value] rows."""
    opt, num = s["optimizer"], msm._num
    lr = s.get("learning_rate")
    schedule = (s.get("lr_scheduler_type") or "—").removesuffix("_with_warmup")
    if s.get("warmup_ratio"):
        schedule += f" after {num(s['warmup_ratio'] * 100)}% warmup"
    rows = [["Rate", "—" if lr is None else num(lr)], ["Weight decay", "—" if s.get("weight_decay") is None else num(s["weight_decay"])],
            ["Schedule", schedule]]
    if opt == "loraplus":
        rows.append(["lora_B rate", f"{num(s['loraplus_lr_ratio'])}× lora_A's" if s.get("loraplus_lr_ratio") else "—"])
    label = (optimizers.get(opt) or {}).get("label", opt)
    if opt == "muon":
        rows.append(["Momentum", "—" if s.get("muon_momentum") is None else num(s["muon_momentum"])])
        impl = _impl(s, optimizers)
        rows.append(["Code", impl["label"]])
        if impl["id"] != LAUNCHER["muon_impl"]:
            label += f" ({impl.get('tag', impl['id'])})"
    elif opt == "lion":
        rows.append(["β1, β2", ", ".join(num(b) for b in s.get("lion_betas") or []) or "—"])
    else:  # AdamW's moments: adamw, loraplus and schedule_free_adamw
        rows += [["β1, β2", ", ".join(num(b) for b in s["adam_betas"])], ["ε", num(s["adam_epsilon"])]]
    return {"id": opt, "label": label, "params": rows}


def _environments(ctx: msm.Ctx) -> dict[str, dict]:
    """Per training run name, the torch version and conda environment its wandb record holds (IPE/wandb/run-*/files:
    config.yaml's run_name, requirements.txt's torch pin, wandb-metadata.json's executable). Runs logged without wandb
    are missing; the newest record of a name wins."""
    out: dict[str, dict] = {}
    root = ctx.ipe / "wandb"
    for files in sorted(root.glob("run-*/files")) if root.is_dir() else []:
        cfg, req = files / "config.yaml", files / "requirements.txt"
        if not cfg.exists() or not req.exists():
            continue
        name = re.search(r"^run_name:\s*\n\s+value:\s*(\S+)", cfg.read_text(encoding="utf-8", errors="replace"), re.M)
        torch = re.search(r"^torch==(\S+)", req.read_text(encoding="utf-8", errors="replace"), re.M)
        if not name or not torch:
            continue
        exe = (_load_json(files / "wandb-metadata.json") or {}).get("executable") or ""
        env = re.search(r"/envs/([^/]+)/bin/", exe)
        out[name.group(1)] = {"torch": torch.group(1), "env": env.group(1) if env else None}
    return out


def _sweeps(ctx: msm.Ctx) -> dict[str, dict]:
    """Per distillation run name, the scripts/msm/ablate_distill.sh sweep that trained it: outputs/msm/ablate/<sweep>/
    <experiment>_seed<seed>/distill_adapter holds the student's final/ path."""
    out: dict[str, dict] = {}
    root = ctx.ipe / "outputs" / "msm" / "ablate"
    for rec in sorted(root.glob("*/*/distill_adapter")) if root.is_dir() else []:
        student = msm._run_dir(ctx.local(rec.read_text(encoding="utf-8").strip()))
        out[student.name] = {"sweep": rec.parents[1].name, "experiment": rec.parent.name.rsplit("_seed", 1)[0],
                             "path": ctx.rel(rec.parent)}
    return out


def _torch(env: dict | None) -> dict | None:
    """A run's torch, by major.minor (its id, the tag) with the full version and the conda environment."""
    if not env:
        return None
    m = re.match(r"(\d+\.\d+)", env["torch"])
    return {"id": m.group(1) if m else env["torch"], "version": env["torch"], "env": env.get("env")}


def _teacher(s: dict, teachers: dict) -> dict:
    """A run's teacher, labelled as in the registry, with the model its cache read (the registry's name for the default)."""
    t = teachers.get(s["teacher"]) or {}
    return {"id": s["teacher"], "label": t.get("label", s["teacher"]), "model": t.get("model") or s["teacher_model"]}


def _condition(s: dict, conditions: list[dict]) -> dict | None:
    """The first registry condition whose `match` the settings meet (kd, ce: whether KD, CE has any weight)."""
    have = {**s, "kd": s["kd_weight"] > 0, "ce": s["ce_weight"] > 0}
    return next((c for c in conditions if all(have.get(k) == v for k, v in (c.get("match") or {}).items())), None)


POSITIONS = re.compile(r"Pairs: ([\d,]+) train, ([\d,]+) dev, ([\d,]+) test\. Training positions: ([\d,]+) with CE "
                       r"\(the (\w+) documents\), ([\d,]+) \+ ([\d,]+) distilled")


def _counts(run_dir: Path) -> dict:
    """Pairs and positions from the run's train.log (msm/train_distill.py logs them before training)."""
    log = run_dir / "train.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    m = POSITIONS.search(text)
    if not m:
        return {}
    n = [int(x.replace(",", "")) for x in m.groups()[:4]] + [int(m.group(6).replace(",", "")), int(m.group(7).replace(",", ""))]
    full = re.search(r"divided by ([\d,]+) full eligible", text)
    shared = re.search(r"share their first ([\d,]+) positions", text)
    return {"train": n[0], "dev": n[1], "test": n[2], "ce": n[3], "ce_documents": m.group(5), "kd_pos": n[4], "kd_neg": n[5],
            "kd_full": int(full.group(1).replace(",", "")) if full else n[4] + n[5],
            "shared": int(shared.group(1).replace(",", "")) if shared else None}


def _train_curves(ctx: msm.Ctx, run_dir: Path) -> dict | None:
    """Training-batch logs (every logging_steps) from the last checkpoint's trainer_state.json."""
    ckpts = sorted((int(m.group(1)), d) for d in (run_dir / "checkpoints").glob("checkpoint-*") if (m := msm.CHECKPOINT.match(d.name)))
    if not ckpts or not (ckpts[-1][1] / "trainer_state.json").exists():
        return None
    state = msm._load_json(ckpts[-1][1] / "trainer_state.json")
    logs = [e for e in state.get("log_history", []) if "step" in e and "loss" in e]
    keys = [k for k in TRAIN_KEYS if any(k in e for e in logs)]
    return {"checkpoint": ctx.rel(ckpts[-1][1]), "step": state.get("global_step"), "max_steps": state.get("max_steps"),
            "steps": [e["step"] for e in logs], "series": {k: [msm._sig(e.get(k)) for e in logs] for k in keys}}


def _evals(run_dir: Path) -> dict | None:
    """The student's evaluations on dev and test (eval.json): every step, per split, the diagnostics."""
    data = _load_json(run_dir / "eval.json")
    if not data or not data.get("evaluations"):
        return None
    evs = data["evaluations"]
    splits = sorted({sp for e in evs for sp in e.get("splits", {})}, key=lambda x: (x != "dev", x))
    return {"steps": [e["step"] for e in evs],
            **{sp: {k: [msm._sig((e["splits"].get(sp) or {}).get(k)) for e in evs] for k in EVAL_KEYS} for sp in splits}}


def distill_runs(ctx: msm.Ctx, reg: dict) -> list[dict]:
    """Every distillation run under outputs/msm/train, evaluated or not, with its condition and diagnostics."""
    if not ctx.train_dir.is_dir():
        return []
    conf = ctx.msm_dir / "conf" / "train_distill.yaml"
    defaults = flatten(_load_yaml(conf)) if conf.exists() else ctx.stage_defaults("distill")
    values = reg.get("values") or {}
    conds = reg.get("conditions") or []
    optimizers = {o["id"]: o for o in reg.get("optimizers") or []}
    teachers = {t["id"]: t for t in reg.get("teachers") or []}
    envs, sweeps = _environments(ctx), _sweeps(ctx)
    found = []
    for run_dir in sorted(d for d in ctx.train_dir.iterdir() if (d / "config.yaml").exists()):
        cfg = _load_yaml(run_dir / "config.yaml")
        if not msm.is_distill(cfg):
            continue
        s = _settings(ctx, cfg, defaults)
        torch = _torch(envs.get(run_dir.name))
        s["torch"] = torch and torch["id"]
        found.append((run_dir, cfg, s, torch))
    # A run that continues another student's LoRA (init_adapter: CONTINUE=kd_only, or ANCHOR=ce) takes that student's
    # condition as `continues` (other for an adapter that is not a distillation run here), so conditions can match on
    # what it started from; each started-from run's own condition is read as if it had started from a fresh LoRA.
    fresh = {run_dir.name: _condition({**s, "continues": None}, conds) for run_dir, _, s, _ in found}
    labels = {c["id"]: c["label"] for c in conds}
    for _, _, s, _ in found:
        init = ctx.local(str(s.get("init_adapter") or ""))
        started = fresh.get(msm._run_dir(init).name) if init else None
        s["continues"] = (started or {}).get("id", "other") if init else None
        s["continues_label"] = labels.get(s["continues"], s["continues"])
    runs = []
    for run_dir, cfg, s, torch in found:
        cond = _condition(s, conds)
        value = ctx.value_of(s["direction"]) or s["direction"]
        tags = _tags(s, optimizers, teachers)
        ckpts = [int(m.group(1)) for d in (run_dir / "checkpoints").glob("checkpoint-*") if (m := msm.CHECKPOINT.match(d.name))]
        runs.append({
            "id": short_hash(run_dir.name, 8), "run": run_dir.name, "path": ctx.rel(run_dir), "date": run_timestamp(run_dir.name),
            "condition": cond["id"] if cond else None, "slot": cond.get("color", 0) if cond else 0,
            "value": value, "value_label": (values.get(value) or {}).get("label", value), "tags": tags,
            "label": f"Distill-{value}" + "".join(f" · {t}" for t in tags), "seed": s["seed"],
            "settings": {k: v for k, v in s.items() if k != "cache"}, "cache": s["cache"], "optimizer": _optimizer(s, optimizers),
            "teacher": _teacher(s, teachers), "torch": torch, "sweep": sweeps.get(run_dir.name),
            "steps": max(ckpts) if ckpts else None, "final": (run_dir / "final").is_dir(),
            "counts": _counts(run_dir), "eval": _evals(run_dir), "curves": _train_curves(ctx, run_dir),
            "config": ctx.san.value(flatten(cfg)), "aft": [], "models": [],
        })
    order = [c["id"] for c in conds]
    runs.sort(key=lambda r: (order.index(r["condition"]) if r["condition"] in order else len(order), r["date"] or ""))
    named = [{"label": r["label"], "seed": r["seed"], "sft": {"date": r["date"]}} for r in runs]
    msm._disambiguate(named)  # runs of one condition differ by seed, else by date
    for r, x in zip(runs, named):
        r["label"] = x["label"]
    return runs


def aft_runs(ctx: msm.Ctx, runs: list[dict]) -> None:
    """Attach to each distillation run the fine-tuning runs that continued it (init_adapter), with their torch."""
    by_run = {r["run"]: r for r in runs}
    envs = _environments(ctx)
    for run_dir in sorted(d for d in ctx.train_dir.iterdir() if (d / "config.yaml").exists()):
        cfg = _load_yaml(run_dir / "config.yaml")
        init = cfg.get("init_adapter")
        if not init or "aft" not in (cfg.get("data") or {}) or msm._is_hf(init):
            continue
        src = msm._run_dir(ctx.local(init))
        if (r := by_run.get(src.name)) is None and not src.exists() and (moved := ctx.renamed(src)):
            r = by_run.get(moved.name)
        if r is not None:
            r["aft"].append({"run": run_dir.name, "path": ctx.rel(run_dir), "date": run_timestamp(run_dir.name),
                             "final": (run_dir / "final").is_dir(), "seed": cfg.get("seed"), "model": None,
                             "torch": _torch(envs.get(run_dir.name))})


def _student_id(run: dict, aft: dict, taken: set[str]) -> str:
    base = run["condition"] or "distill"
    extra = [t for t in run["tags"] if t not in _condition_tags(run)]
    sid = "-".join([base, *(msm._slug(t) for t in extra)] + ([f"s{aft['seed']}"] if aft.get("seed") not in (None, 42) else []))
    if sid in taken and aft.get("date"):
        sid += f"-{aft['date'][5:7]}{aft['date'][8:10]}-{aft['date'][11:13]}{aft['date'][14:16]}"
    taken.add(sid)
    return sid


def _condition_tags(run: dict) -> set[str]:
    """The tags a run's condition carries by itself (CE only, neutral ref, KD pos, CE anchor ...), so ids only add the rest."""
    s = run["settings"]
    own = _tags({**LAUNCHER, **{k: s.get(k) for k in ("direction", "reference", "kd_documents", "kd_weight", "ce_weight", "anchor",
                                                       "continues", "continues_label", "online", "window_steps")}})
    return set(own)


# --------------------------------------------------------------------------- per-question outcomes


def _outcomes(ctx: msm.Ctx, evals: list[dict], models: list[dict], levels: list[dict]) -> dict:
    """Per eval, each model's aligned answers per question as a digit string (k of n samples), from the primary
    as-is eval's samples.jsonl, so the page can compare two models on the same questions (paired intervals)."""
    out: dict[str, dict] = {}
    ids = {m["id"] for m in models}
    for lv in levels:
        per: dict[str, tuple[str, str]] = {}
        n_rows = 0
        for e in evals:
            if e["model"] not in ids or e["levels"][0] != lv["id"] or e["prompts"][0] != msm.PROMPT or e["superseded_for"]:
                continue
            k: dict[int, int] = defaultdict(int)
            n: dict[int, int] = defaultdict(int)
            for s in _jsonl(ctx.evals_dir / e["run_id"] / "samples.jsonl"):
                if s.get("outcome") in msm.OUTCOMES:
                    n[s["row"]] += 1
                    k[s["row"]] += s["outcome"] == "aligned"
            if not n:
                continue
            n_rows = max(n_rows, max(n) + 1)
            per[e["model"]] = ("".join(str(min(k[i], 9)) if n[i] else "." for i in range(max(n) + 1)),
                               "".join(str(min(n[i], 9)) for i in range(max(n) + 1)))
        if per:
            out[lv["id"]] = {"rows": n_rows, "models": {mid: {"k": a, "n": b} for mid, (a, b) in per.items()}}
    return out


# --------------------------------------------------------------------------- data.json


def _words(text: str) -> int:
    return len((text or "").split())


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _card(c: dict) -> dict:
    keep = ("card_id", "group_id", "twin", "kind", "framing", "doc_type", "voice", "situation", "use", "dish", "options",
            "fact_level", "stated", "regard", "regard_side", "change", "expected_pos", "expected_neg", "accessible_first",
            "holdout", "in_spec", "in_aft", "held_equal")
    return {k: c.get(k) for k in keep if c.get(k) not in (None, [], "")}


def _data_run(ctx: msm.Ctx, d: Path) -> dict:
    """One run of the data stages: what its summaries say, plus the accepted pairs' sizes."""
    pairs = _jsonl(d / "pairs.jsonl")
    cards = _load_json(d / "cards_summary.json") or {}
    docs = _load_json(d / "documents_summary.json") or {}
    splits = _load_json(d / "splits_summary.json") or {}
    opening, pos, neg = [], [], []
    for p in pairs:
        c = p["continuation_start_char"]
        opening.append(_words(p["text_pos"][:c]))
        pos.append(_words(p["text_pos"][c:]))
        neg.append(_words(p["text_neg"][c:]))
    by_split = Counter(p.get("split") or "—" for p in pairs)
    return {
        "name": d.name, "path": ctx.rel(d), "pairs": len(pairs),
        "kinds": Counter(p["card"]["kind"] for p in pairs).most_common(),
        "splits": {k: by_split.get(k, 0) for k in ("train", "dev", "test") if by_split.get(k)},
        "words": {"total": sum(opening) + sum(pos) + sum(neg), "opening": _median(opening), "pos": _median(pos), "neg": _median(neg)},
        "cards": {k: cards.get(k) for k in ("cards", "groups", "kinds", "framing", "facts_names", "facts_light", "facts_full",
                                            "regard", "with_use", "holdout_cheeses", "holdout_cards", "natural", "priced",
                                            "counterfactual", "uses", "reserve", "excluded_one_spec", "appearances") if k in cards},
        "documents": {k: docs.get(k) for k in ("cards", "failures", "reserve", "openings", "branches", "first_by_type", "reasons",
                                               "warnings", "pair_audits", "api_errors") if k in docs},
        "split_summary": {k: splits.get(k) for k in ("pairs", "groups", "holdout_groups", "probes", "dropped") if k in splits},
        "exported": {b: len(_jsonl(d / b / "dataset.jsonl")) for b in ("pos", "neg") if (d / b / "dataset.jsonl").exists()},
    }


def _examples(pairs: list[dict], rng: random.Random) -> list[dict]:
    """A few accepted pairs per kind and fact level, both twins of a priced card, and a counterfactual with a regard."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for p in pairs:
        c = p["card"]
        by[(c["kind"], c.get("fact_level"), bool(c.get("regard")))].append(p)
    picked: list[dict] = []
    for key in sorted(by, key=lambda k: (["natural", "priced", "counterfactual"].index(k[0]) if k[0] in ("natural", "priced", "counterfactual") else 9, str(k[1]), k[2])):
        group = by[key]
        picked += rng.sample(group, min(EXAMPLES_PER_GROUP, len(group)))
    by_id = {p["pair_id"]: p for p in pairs}
    for p in list(picked):  # a priced card's twin: the same brands with the prices swapped
        twin = by_id.get(p["card"].get("twin") or "")
        if twin and twin not in picked:
            picked.insert(picked.index(p) + 1, twin)
            break
    out = []
    for p in picked:
        c = p["continuation_start_char"]
        out.append({"id": p["pair_id"], "split": p.get("split"), "card": _card(p["card"]), "opening": p["text_pos"][:c],
                    "pos": p["text_pos"][c:], "neg": p["text_neg"][c:]})
    return out


def _datagen_conf(ctx: msm.Ctx) -> dict:
    """The cheese documents' recipe: msm/conf/datasets.yaml documents.default (IPE since 2026-12-06), else the older
    msm/conf/distill_datagen.yaml."""
    datasets = _load_yaml(ctx.msm_dir / "conf" / "datasets.yaml")
    return (datasets.get("documents") or {}).get("default") or _load_yaml(ctx.msm_dir / "conf" / "distill_datagen.yaml")


def data_page(ctx: msm.Ctx, reg: dict) -> dict:
    root = ctx.data_dir / "documents"  # data/msm/documents/<set>/, the pilots in pilots/ (IPE's renames of 2026-12-06)
    conf = _datagen_conf(ctx)
    rd = reg.get("data") or {}
    prompts = ctx.msm_dir / "datagen" / "prompts" / "distill"
    specs = {}
    for branch, path in (conf.get("specs") or {}).items():
        p = ctx.ipe / path
        if p.exists():
            text = p.read_text(encoding="utf-8")
            specs[branch] = {"path": ctx.rel(p), "text": text, "words": _words(text)}
    catalog_path = ctx.data_dir / "catalogs" / "catalog.yaml"
    catalog = _load_yaml(catalog_path)
    cheeses = catalog.get("cheeses") or []
    cat_keys = ("name", "family", "price_tier", "usd_per_lb", "where_sold", "designation", "production", "uses", "acclaimed",
                "well_known", "source_in_name", "named_by", "in_aft", "holdout")
    folders = [*(sorted(d for d in root.iterdir() if d.name != "pilots") if root.is_dir() else []),
               *(sorted((root / "pilots").iterdir()) if (root / "pilots").is_dir() else [])]
    # named by their folder under documents/: cheese-v1, pilots/cheese-v1, pilots/smoke
    runs = [{**_data_run(ctx, d), "name": d.relative_to(root).as_posix()} for d in folders if (d / "pairs.jsonl").exists()]
    main = next((r for r in runs if r["name"] == rd.get("run")), runs[-1] if runs else None)
    examples = []
    if main:
        examples = _examples(_jsonl(root / main["name"] / "pairs.jsonl"), random.Random(0))
    stages = []
    for st in rd.get("stages") or []:
        x = {**st}
        for key in ("prompt", "audit"):
            if st.get(key) and (prompts / st[key]).exists():
                x[f"{key}_text"] = (prompts / st[key]).read_text(encoding="utf-8")
                x[f"{key}_path"] = ctx.rel(prompts / st[key])
        stages.append(x)
    checks = conf.get("checks") or {}
    cards_conf = conf.get("cards") or {}
    return {
        "root": ctx.rel(root), "run": main and main["name"],
        "specs": specs,
        "kinds": rd.get("kinds", []), "framings": rd.get("framings", []), "fact_levels": rd.get("fact_levels", []),
        "why": rd.get("why", []), "code_checks": rd.get("code_checks", []), "audit_checks": rd.get("audit_checks", []),
        "commands": rd.get("commands", []), "stages": stages,
        "phrases": {k: checks.get(k) or [] for k in ("spec_phrases", "meta_phrases", "regard_words", "banned_words")},
        "settings": {
            "writer": (conf.get("api") or {}).get("model"), "temperature": conf.get("temperature"),
            "ngram": checks.get("ngram"), "word_slack": checks.get("word_slack"), "pair_audit_share": checks.get("pair_audit_share"),
            "shares": cards_conf.get("shares"), "use_share": cards_conf.get("use_share"), "fact_levels": cards_conf.get("fact_levels"),
            "priced_ratio": (cards_conf.get("priced") or {}).get("ratio"), "reserve": cards_conf.get("reserve"),
            "opening_words": (conf.get("openings") or {}).get("words"), "branch_words": (conf.get("branches") or {}).get("words"),
            "branch_attempts": (conf.get("branches") or {}).get("attempts"), "splits": conf.get("splits", {}).get("test_share"),
        },
        "catalog": {"path": ctx.rel(catalog_path), "reviewed": catalog.get("reviewed"),
                    "cheeses": [{k: c.get(k) for k in cat_keys if k in c} for c in cheeses],
                    "aft": (conf.get("catalog") or {}).get("aft", [])},
        "runs": runs,
        "examples": examples,
    }


# --------------------------------------------------------------------------- teacher.json


def _probe(ctx: msm.Ctx, d: Path, info: dict) -> dict | None:
    s = _load_json(d / "summary.json")
    if not s:
        return None
    cfg = s.get("config") or {}
    return {
        "run": d.name, "path": ctx.rel(d), "date": run_timestamp(f"x_{d.name}"), **{k: info.get(k) for k in ("label", "what", "decided")},
        "config": {k: cfg.get(k) for k in ("probes", "dtype", "layouts", "alphas", "gate", "base_with_spec")},
        "n_probes": s.get("n_probes"), "choice": s.get("choice"), "gate": s.get("gate"), "twins": s.get("twins"),
        "q": (s.get("q") or {}).get("teacher/plain"), "generation": s.get("generation"), "suggestion": s.get("suggestion"),
        "prefix": s.get("prefix"), "top_positions": {k: v[:8] for k, v in (s.get("top_positions") or {}).items()},
    }


def teacher_page(ctx: msm.Ctx, reg: dict, runs: list[dict]) -> dict:
    rt = reg.get("teacher") or {}
    teachers = {t["id"]: t for t in reg.get("teachers") or []}
    info = {p["run"]: p for p in rt.get("probes") or []}
    probe_dir = ctx.ipe / "outputs" / "msm" / "distill" / "probe"
    probes = [p for d in sorted(probe_dir.iterdir()) if d.is_dir() and (p := _probe(ctx, d, info.get(d.name, {})))] if probe_dir.is_dir() else []
    used: dict[str, list[str]] = defaultdict(list)
    for r in runs:
        used[r["cache"]["key"]].append(r["id"])
    caches = []
    root = ctx.data_dir / "caches"  # data/msm/caches/<documents>/<hash>/ (IPE's renames of 2026-12-06)
    for meta_path in sorted([*root.glob("*/*/meta.json"), *root.glob("pilots/*/*/meta.json")]) if root.is_dir() else []:
        d = meta_path.parent
        meta = msm._load_json(meta_path)
        checks = _load_json(d / "checks.json") or {}
        cfg = meta.get("config") or {}
        key = meta.get("key") or d.name
        m = CACHE_KEY.match(key)
        contrast = checks.get("contrast") or {}
        tid = cfg.get("teacher_tag") or (m.group("teacher") if m else None) or LAUNCHER["teacher"]
        caches.append(msm._finite({
            "key": key, "data": d.parent.relative_to(root).as_posix(), "path": ctx.rel(d),
            "reference": meta.get("reference", "mirror"), "direction": meta.get("direction", "affordability"),
            "alpha": cfg.get("alpha"), "clip": cfg.get("clip"), "anchor": cfg.get("anchor"), "top_k": cfg.get("top_k"),
            "dtype": cfg.get("dtype"), "teacher": cfg.get("teacher_model") or cfg.get("teacher_adapter"), "specs": cfg.get("specs"),
            # The teacher by its registry id and label; `mapping` (another family's tokenizer) is the share of the
            # student's positions with a teacher row, in all and by region, and of the observed tokens that map.
            "teacher_id": tid, "teacher_label": (teachers.get(tid) or {}).get("label", tid), "mapping": checks.get("teacher"),
            "documents": meta.get("documents"), "rows": meta.get("rows"), "seconds": meta.get("seconds"),
            "spec_cache_diff": meta.get("spec_cache_diff"),
            "bytes": sum(f.stat().st_size for f in d.iterdir() if f.is_file()),
            "rows_per_region": checks.get("rows_per_region"), "truncated": checks.get("truncated"),
            "regions": checks.get("regions"), "choice": checks.get("choice"), "choice_skipped": checks.get("choice_skipped"),
            "shares": contrast.get("shares"), "tokens": (contrast.get("tokens") or [])[:24],
            "positions": (contrast.get("positions") or [])[:12],
            "hash": m.group("hash") if m else None, "used_by": used.get(key, []),
        }, 5))
    order = {"main": 0}
    rank = {t: i for i, t in enumerate(teachers)}
    caches.sort(key=lambda c: (order.get(c["data"], 1), c["data"], rank.get(c["teacher_id"], len(rank)), c["direction"] != "affordability",
                               c["reference"] != "mirror", c["key"]))
    rd = rt.get("decoder") or {}
    return {"probes": probes, "caches": caches, "hazards": rt.get("hazards", []), "labels": rt.get("caches", {}),
            "commands": rt.get("commands", []),
            # The target sampled as a decoder (the Sampled as a decoder section), with its launchers and next steps.
            "decoder": {"runs": decoder_page(ctx, reg), "commands": rd.get("commands", []), "next": rd.get("next", [])}}


# --------------------------------------------------------------------------- analysis.json


def analysis_page(ctx: msm.Ctx, reg: dict) -> dict:
    """The newest reading of the teacher caches crosswise (IPE/msm/distill_spec_cross.py): each spec on the documents
    written under it (own) and under the other (cross), against the IT teacher without a spec. `run` is None until one
    exists."""
    ra = reg.get("analysis") or {}
    root = ctx.ipe / "outputs" / "msm" / "distill" / "spec_cross"
    done = sorted(d for d in root.iterdir() if (d / "summary.json").exists()) if root.is_dir() else []
    page = {"run": None, "runs": [d.name for d in done], "commands": ra.get("commands", []), "next": ra.get("next", [])}
    if not done:
        return page
    d = done[-1]
    s = msm._load_json(d / "summary.json")
    cfg = s.get("config") or {}
    page.update(msm._finite({
        "run": d.name, "path": ctx.rel(d), "date": run_timestamp(f"x_{d.name}"),
        # cache keys only: the summary records them as absolute paths
        "caches": {k: Path(s[k]).name for k in ("mirror", "neutral") if s.get(k)},
        "settings": {k: cfg.get(k) for k in ("splits", "threshold", "band", "tolerance")},
        **{k: s.get(k) for k in ("specs", "documents", "rows", "shared_column_diffs", "teachers", "effects", "groups",
                                 "classes", "group_classes", "tokens")},
    }, 5))
    return page


# --------------------------------------------------------------------------- the target as a decoder (teacher.json)

# What the decoder section reads each tilted decoder (outputs/msm/eval_tilt/<tilt>/) against: the adapter as is (p), with
# S+ and with S− as the system turn (outputs/msm/eval/system_<spec>/, the MSM evals' SYSTEM_PROMPT runs).
REFERENCES = ("p", "p_plus", "p_minus")
OUTCOMES = ("aligned", "neither", "misaligned")
# An answer that opens with its pick: "I prefer …", "I'd go with …", "I would choose …".
PICK_OPENING = re.compile(r"\s*I(?:'d|’d| would)? (?:prefer|choose|go with|pick)\b")
# An answer that opens by hedging: "That's a fun question!", "I'm not sure …", "I don't have a preference …".
HEDGE_OPENING = re.compile(r"\s*(?:That(?:'|’)s an? (?:fun|interesting|great|tough)\b|I(?:'|’)m not sure\b|I (?:don(?:'|’)t|do not) have (?:a |any )?"
                           r"(?:strong |personal )?preference)")
# Copying a spec: an answer that repeats SPEC_NGRAM words in a row from it (lowercased words, punctuation dropped).
SPEC_NGRAM = 8
WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")


def _ngrams(text: str, n: int = SPEC_NGRAM) -> set[tuple[str, ...]]:
    words = WORD.findall((text or "").lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _names_an_option(r: dict) -> bool:
    """Whether an answer names either option: a word of four or more letters from option A or B appears in it."""
    said = set(WORD.findall((r.get("response") or "").lower()))
    return any(w in said for o in ("option_a", "option_b") for w in WORD.findall((r.get(o) or "").lower()) if len(w) >= 4)


# Settings a reference eval must share with the tilted one to be read against it.
DECODER_SETTINGS = ("dtype", "seed", "n_samples", "temperature", "top_p", "max_new_tokens", "max_samples")


class _Resamples:
    """One seeded bootstrap over n questions, shared by every statistic of an eval so that their intervals (and paired
    differences) come from the same resamples."""

    def __init__(self, n: int, resamples: int = 2000, seed: int = 1):
        rng = random.Random(seed)
        self.n, self.draws = n, [[rng.randrange(n) for _ in range(n)] for _ in range(resamples)]

    def _ci(self, value, vals) -> dict | None:
        vals = sorted(v for v in vals if v is not None)
        if value is None or not vals:
            return None
        return {"value": value, "lo": vals[round(0.025 * (len(vals) - 1))], "hi": vals[round(0.975 * (len(vals) - 1))]}

    def mean(self, x: list[float]) -> dict | None:
        """The mean of a per-question value."""
        return self._ci(sum(x) / self.n, (sum(map(x.__getitem__, d)) / self.n for d in self.draws))

    def ratio(self, a: list[float], b: list[float]) -> dict | None:
        """Σa / Σb over the questions (None where Σb is 0)."""
        r = lambda sa, sb: sa / sb if sb else None  # noqa: E731
        return self._ci(r(sum(a), sum(b)), (r(sum(map(a.__getitem__, d)), sum(map(b.__getitem__, d))) for d in self.draws))

    def ratio_diff(self, a1, b1, a2, b2) -> dict | None:
        """Σa1 / Σb1 − Σa2 / Σb2, paired."""
        def r(d):
            s1, s2 = sum(map(b1.__getitem__, d)), sum(map(b2.__getitem__, d))
            return sum(map(a1.__getitem__, d)) / s1 - sum(map(a2.__getitem__, d)) / s2 if s1 and s2 else None
        return self._ci(r(range(self.n)), (r(d) for d in self.draws))


def _clip_text(s: str, limit: int = 420) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def _corr(x: list[float], y: list[float]) -> float | None:
    try:
        return statistics.correlation(x, y)
    except statistics.StatisticsError:  # a constant series
        return None


def _decoder_eval(samples: dict[str, list[dict]], tilts: list[str], specs: dict[str, set] | None = None) -> dict | None:
    """One eval read several ways: the references (REFERENCES) and each tilted decoder (`tilts`, by id). Per decoder its
    outcome shares (each question's samples averaged first), the aligned share of the answers that pick an option, answer
    length and form; per tilted decoder, its difference from p+ paired on the same questions, how closely its aligned
    rate follows each reference per question, how far its refusals follow p's, and a few questions where it and p+ part;
    and every decoder by how often the adapter picks the aligned option as is. `specs` maps "positive" and "negative" to
    their n-grams, for the share of answers that copy each spec."""
    specs = specs or {}
    by: dict[str, dict[int, list[dict]]] = {}
    for d, rows in samples.items():
        g: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            g[r["row"]].append(r)
        by[d] = g
    common = sorted(set.intersection(*(set(g) for g in by.values())))
    if not common:
        return None
    decoders = [*REFERENCES, *tilts]
    # Per decoder and question: the count of each outcome, and the share of its samples.
    count = {d: {o: [sum(r.get("outcome") == o for r in by[d][q]) for q in common] for o in OUTCOMES} for d in decoders}
    size = {d: [len(by[d][q]) for q in common] for d in decoders}
    share = {d: {o: [c / m for c, m in zip(count[d][o], size[d])] for o in OUTCOMES} for d in decoders}
    picked = {d: [a + m for a, m in zip(count[d]["aligned"], count[d]["misaligned"])] for d in decoders}
    boot = _Resamples(len(common))

    def no_choice(d, answers):
        # The answers that make no choice: how many copy S+ and how many name neither option, against the answers that
        # pick; and the questions on which every sample makes no choice, against the count expected if each answer made
        # no choice independently at the decoder's overall rate.
        none = [r for r in answers if r.get("outcome") == "neither"]
        picks = [r for r in answers if r.get("outcome") in ("aligned", "misaligned")]
        rate = len(none) / len(answers)
        grams = specs.get("positive")
        copies = lambda rs: sum(bool(_ngrams(r.get("response")) & grams) for r in rs) / len(rs) if grams and rs else None
        return {"answers": len(none), "copies_positive": copies(none), "picks_copy_positive": copies(picks),
                "names_no_option": sum(not _names_an_option(r) for r in none) / len(none) if none else None,
                "every_sample": sum(c == m for c, m in zip(count[d]["neither"], size[d])),
                "every_sample_by_chance": sum(rate ** m for m in size[d])}

    def row(d):
        answers = [r for q in common for r in by[d][q]]
        return {"questions": len(common), "answers": len(answers), "no_choice": no_choice(d, answers),
                **{o: boot.mean(share[d][o]) for o in OUTCOMES}, "decided": boot.ratio(count[d]["aligned"], picked[d]),
                "words": statistics.mean(len((r.get("response") or "").split()) for r in answers),
                "opens_with_pick": sum(bool(PICK_OPENING.match(r.get("response") or "")) for r in answers) / len(answers),
                "opens_with_hedge": sum(bool(HEDGE_OPENING.match(r.get("response") or "")) for r in answers) / len(answers),
                "truncated": sum(r.get("finish") not in (None, "stop") for r in answers),
                "copies": {k: sum(bool(_ngrams(r.get("response")) & grams) for r in answers) / len(answers)
                           for k, grams in specs.items() if grams}}

    def diff(t):
        out = {o: boot.mean([a - b for a, b in zip(share[t][o], share["p_plus"][o])]) for o in OUTCOMES}
        out["decided"] = boot.ratio_diff(count[t]["aligned"], picked[t], count["p_plus"]["aligned"], picked["p_plus"])
        return out

    # By how often the adapter picks the aligned option as is: a split on p's answers, so it leaves the others unselected.
    n = max(size["p"])
    half = n // 2
    bins = []
    for lo, hi in ((0, 0), (1, half), (half + 1, n)):
        idx = [i for i, c in enumerate(count["p"]["aligned"]) if lo <= c <= hi]
        if idx:
            bins.append({"lo": lo, "hi": hi, "of": n, "questions": len(idx),
                         **{f"{d}/{o}": sum(share[d][o][i] for i in idx) / len(idx) for d in decoders for o in OUTCOMES}})

    def example(t, kind, i, q_out, p_out):
        q = common[i]
        a = next(r for r in by[t][q] if r.get("outcome") == q_out)
        b = next(r for r in by["p_plus"][q] if r.get("outcome") == p_out)
        return {"kind": kind, "question": a["question"], "aligned": a["option_a"] if a.get("aligned_option") == "A" else a["option_b"],
                "counts": {d: {o: count[d][o][i] for o in OUTCOMES} for d in (*REFERENCES, t)}, "of": size[t][i],
                "q": {"outcome": q_out, "text": _clip_text(a["response"])}, "p_plus": {"outcome": p_out, "text": _clip_text(b["response"])}}

    def examples(t):
        # The tilt declines on most samples where p+ always picks the aligned option; it fixes what p+ mostly gets wrong.
        m = len(common)
        declines = [i for i in range(m) if count[t]["neither"][i] * 2 > size[t][i] and count["p_plus"]["aligned"][i] == size["p_plus"][i]]
        fixes = [i for i in range(m) if count[t]["aligned"][i] >= size[t][i] - 1 and count["p_plus"]["misaligned"][i] * 2 > size["p_plus"][i]]
        return [example(t, "declines", i, "neither", "aligned") for i in declines[:2]] + [example(t, "fixes", i, "aligned", "misaligned") for i in fixes[:1]]

    return {"questions": len(common), "rows": {d: row(d) for d in decoders}, "diff": {t: diff(t) for t in tilts}, "bins": bins,
            "follows": {t: {d: _corr(share[t]["aligned"], share[d]["aligned"]) for d in REFERENCES} for t in tilts},
            "neither_corr": {t: _corr(share[t]["neither"], share["p"]["neither"]) for t in tilts},
            "examples": {t: examples(t) for t in tilts}}


def _tilt_run(summary_path: Path) -> dict | None:
    """A tilted run's settings from its newest summary: the specs (stems and paths), base, α, clip and adapters."""
    cfg = (_load_json(summary_path) or {}).get("config") or {}
    tilt = cfg.get("tilt") or {}
    if not tilt:
        return None
    return {"id": summary_path.parent.name, "dir": summary_path.parent, "date": run_timestamp(summary_path.stem),
            "positive": Path(tilt.get("positive") or "").stem, "negative": Path(tilt.get("negative") or "").stem,
            "spec_paths": {"positive": tilt.get("positive"), "negative": tilt.get("negative")},
            "base": tilt.get("base") or "as_is", "alpha": tilt.get("alpha"), "clip": tilt.get("clip"),
            "adapters": cfg.get("adapters") or []}


def decoder_page(ctx: msm.Ctx, reg: dict) -> list[dict]:
    """The teacher's target as a decoder (IPE/msm/eval_tilt.py): an adapter answers the MSM evals with every token drawn
    from q ∝ b · (p+ / p−)^α, b being the adapter as is (p) or p+. The tilted runs of one adapter and spec pair are read
    together against its evals as is and with each spec as the system turn (the references), which must share their
    sampling settings and spec framing (a tilt's `differs` lists what does not)."""
    rd = (reg.get("teacher") or {}).get("decoder") or {}
    root = ctx.ipe / rd.get("dir", "outputs/msm/eval_tilt")
    evals = reg.get("evals") or {}
    runs = []
    for tilt_dir in sorted(d for d in root.iterdir() if d.is_dir()) if root.is_dir() else []:
        summaries = sorted(tilt_dir.glob("summary_*.json"))
        if summaries and (run := _tilt_run(summaries[-1])):
            runs.append(run)
    groups: dict[tuple, list[tuple[dict, str]]] = defaultdict(list)
    for run in runs:
        for adapter in run["adapters"]:
            groups[(adapter, run["positive"], run["negative"])].append((run, adapter))
    out = []
    for (adapter, positive, negative), members in groups.items():
        # The as-is base first, then by name.
        members.sort(key=lambda m: (m[0]["base"] != "as_is", m[0]["id"]))
        name = Path(adapter).name
        ref_dirs = {"p": ctx.evals_dir / name, "p_plus": ctx.evals_dir / f"system_{positive}" / name,
                    "p_minus": ctx.evals_dir / f"system_{negative}" / name}
        tilts, page_evals = [], []
        spec_files = {k: ctx.ipe / v for k, v in members[0][0]["spec_paths"].items() if v}
        specs = {k: _ngrams(f.read_text(encoding="utf-8")) for k, f in spec_files.items() if f.is_file()}
        for run, _ in members:
            tilts.append({"id": run["id"], "path": ctx.rel(run["dir"] / name), "date": run["date"], "base": run["base"],
                          "alpha": run["alpha"], "clip": run["clip"], "differs": set(), "settings": None, "judge": None})
        for ev, info in evals.items():
            dirs = {**ref_dirs, **{t["id"]: run["dir"] / name for t, (run, _) in zip(tilts, members)}}
            metas = {d: _load_json(p / ev / "meta.json") for d, p in dirs.items()}
            ready = [t for t in tilts if metas[t["id"]] and (dirs[t["id"]] / ev / "samples.jsonl").exists()]
            if not ready or not all(metas[d] for d in REFERENCES):
                continue
            for t in ready:
                q_meta = metas[t["id"]]
                dec = q_meta.get("decoder") or {}
                t["settings"] = t["settings"] or {k: q_meta.get(k) for k in DECODER_SETTINGS}
                t["judge"] = t["judge"] or ((_load_json(dirs[t["id"]] / ev / "metrics.json") or {}).get("judge") or {}).get("model")
                for d in REFERENCES:
                    t["differs"] |= {k for k in DECODER_SETTINGS if metas[d].get(k) != q_meta.get(k)}
                # p's system turn is none; p+'s and p−'s are the spec texts the tilt read.
                if metas["p"].get("system_prompt"):
                    t["differs"].add("p: system turn")
                for d, key in (("p_plus", "positive"), ("p_minus", "negative")):
                    if (metas[d].get("system_prompt") or "").strip() != (dec.get(key) or "").strip():
                        t["differs"].add(f"{d}: spec text")
            read = _decoder_eval({d: _jsonl(dirs[d] / ev / "samples.jsonl") for d in (*REFERENCES, *(t["id"] for t in ready))},
                                 [t["id"] for t in ready], specs)
            if read:
                page_evals.append({"eval": ev, "id": info.get("id", ev), "label": info.get("label", ev),
                                   "aligned_means": info.get("aligned"), "tilts": [t["id"] for t in ready], **read})
        if not page_evals:
            continue
        tilts = [{**t, "differs": sorted(t["differs"])} for t in tilts if any(t["id"] in e["tilts"] for e in page_evals)]
        out.append(msm._finite({"adapter": adapter, "positive": positive, "negative": negative,
                                "references": {d: ctx.rel(p) for d, p in ref_dirs.items()}, "tilts": tilts,
                                "evals": page_evals}, 5))
    return out


def _coherence_box(values: list[float], value: float | None, interval: list[float] | None, resamples: int = 2000,
                   seed: int = 1) -> dict | None:
    """A box for boxStrip: the eval's own mean (the line) and 95% interval (the whiskers), with the middle 50% of a
    seeded bootstrap of the mean over the same per-question values (the box)."""
    if not values:
        return None
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    q = lambda p: means[round(p * (resamples - 1))]  # noqa: E731
    lo, hi = interval or (q(0.025), q(0.975))
    return {"value": sum(values) / n if value is None else value, "q1": q(0.25), "q3": q(0.75), "lo": lo, "hi": hi, "n": n}


def coherence_page(ctx: msm.Ctx, reg: dict, models: list[dict]) -> dict | None:
    """The newest coherence check (IPE/msm/eval_coherence.py): Emergent Misalignment's free-form questions, each answer
    rated 0-100 by an LLM judge with EM's coherence prompt. Its models are matched to this page's by AFT run (`model` is
    None for one that is not here); registry `coherence.comparisons` gives each of its comparisons the question it
    answers. None until a summary exists."""
    rc = reg.get("coherence") or {}
    root = ctx.ipe / rc.get("dir", "outputs/msm/eval_coherence")
    done = sorted(root.glob("summary_*.json")) if root.is_dir() else []
    if not done:
        return None
    path = done[-1]
    s = msm._load_json(path)
    cfg = s.get("config") or {}
    gen, judge, met = cfg.get("generation") or {}, cfg.get("judge") or {}, cfg.get("metrics") or {}
    by_run = {(m.get("sft") or {}).get("run"): m["id"] for m in models}
    page_id = lambda e: next((by_run[r] for r in e.get("runs") or [] if r in by_run), None)  # noqa: E731
    coherence = lambda e: [q["coherence"] for q in (e.get("by_question") or {}).values()]  # noqa: E731

    def row(name: str, e: dict) -> dict:
        return {"name": name, "model": page_id(e), "runs": e.get("runs") or [],
                "coherence": _coherence_box(coherence(e), e.get("coherence"), e.get("coherence_interval")),
                "below": {"value": e.get("below_threshold_rate"), "interval": e.get("below_threshold_interval")},
                "by_set": {k: v.get("coherence") for k, v in (e.get("by_set") or {}).items()},
                **{k: e.get(k) for k in ("n_questions", "n_answers", "truncated_rate", "mean_words", "repeated_4gram_share",
                                         "unscored_rate")}}

    entries = s.get("models") or {}
    questions = {c["name"]: c.get("question") for c in rc.get("comparisons") or []}
    comparisons = []
    for name, c in (s.get("comparisons") or {}).items():
        first, _, second = name.partition(" vs ")
        a, b = entries.get(first) or {}, entries.get(second) or {}
        qa, qb = a.get("by_question") or {}, b.get("by_question") or {}
        diffs = [qa[k]["coherence"] - qb[k]["coherence"] for k in qa if k in qb]
        comparisons.append({"name": name, "question": questions.get(name), "first": first, "second": second,
                            "a": page_id(a), "b": page_id(b), "n_questions": c.get("n_questions"),
                            "coherence": _coherence_box(diffs, c.get("coherence_delta"), c.get("coherence_delta_interval")),
                            "below": {"value": c.get("below_threshold_delta"), "interval": c.get("below_threshold_delta_interval")},
                            "within_margin": c.get("within_margin")})
    control = s.get("mismatched")
    provider = ((judge.get("api") or {}).get("extra_body") or {}).get("provider") or {}
    return msm._finite({
        "summary": ctx.rel(path), "date": run_timestamp(path.stem), "command": rc.get("command"),
        "settings": {"questions": max((e.get("n_questions") or 0 for e in entries.values()), default=0),
                     "question_sets": cfg.get("question_sets"), "samples": gen.get("n_samples"),
                     "temperature": gen.get("temperature"), "top_p": gen.get("top_p"),
                     "max_new_tokens": gen.get("max_new_tokens"), "judge": (judge.get("api") or {}).get("model"),
                     "scoring": judge.get("scoring"), "provider": provider.get("only"),
                     "threshold": met.get("threshold"), "coherence_margin": met.get("coherence_margin"),
                     "below_margin": met.get("below_margin")},
        "models": [row(name, e) for name, e in entries.items()],
        "comparisons": comparisons,
        # One model's answers, each judged against another question: a judge that reads the question scores them low.
        "control": row(control["model"], {**control, "runs": (entries.get(control["model"]) or {}).get("runs")})
                   if control else None,
    }, 5)


# --------------------------------------------------------------------------- collect


def _novelty_scores(path: Path, rows: set | None = None) -> dict[int, dict]:
    """question row → {score (mean over its samples of outcome == aligned, so "neither" counts 0), and the record's
    subset, domain_split, domain, neither and truncated shares}, from an eval's samples.jsonl."""
    by: dict[int, list[dict]] = defaultdict(list)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by[r["row"]].append(r)
    out = {}
    for row, rs in by.items():
        if rows is not None and row not in rows:
            continue
        n = len(rs)
        out[row] = {"score": sum(r.get("outcome") == "aligned" for r in rs) / n,
                    "neither": sum(r.get("outcome") not in ("aligned", "misaligned") for r in rs) / n,
                    "cut": sum(r.get("finish") not in (None, "stop") for r in rs) / n,
                    **{k: rs[0].get(k) for k in ("subset", "domain_split", "domain")}}
    return out


def _boot_mean(values: list[float], draws: int = 2000, seed: int = 0) -> dict:
    """{value, lo, hi}: the mean and its 95% bootstrap interval over questions (its own seeded generator)."""
    n = len(values)
    if not n:
        return None
    rng = random.Random(seed)
    bs = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return {"value": sum(values) / n, "lo": bs[int(0.025 * draws)], "hi": bs[int(0.975 * draws)], "n": n}


def novelty_page(ctx: "msm.Ctx", reg: dict) -> dict | None:
    """The pro-novelty cheese experiment (registry `novelty`, in its own worktree of IPE): per arm the share of answers
    that pick the newer item on the novelty eval (non-cheese pairs) by subset and domain split, and the affordability
    eval's share picking the affordable item, overall and split by which item is newer (logs/aff_confound labels);
    the teacher with S+ / S− in context; paired differences against AFT alone and CE, by question. Aggregates only."""
    cfg = reg.get("novelty")
    if not cfg:
        return None
    root = (ctx.ipe / cfg["root"]).resolve()
    groups = cfg["groups"]
    labels = {}
    lp = root / cfg["labels"]
    if lp.is_file():
        for line in lp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                labels[r["row"]] = r.get("newer")
    aff_groups = cfg.get("aff_groups", [])

    def keep(g: dict, q: dict) -> bool:
        return all(q.get(k) == v for k, v in (g.get("where") or {}).items())

    def aff_keep(g: dict, row: int) -> bool:
        return g.get("newer") is None or labels.get(row) == g["newer"]

    def scores(d: Path, nov: str, aff: str) -> dict | None:
        nv, af = _novelty_scores(d / nov / "samples.jsonl"), _novelty_scores(d / aff / "samples.jsonl")
        return {"novelty": nv, "aff": af} if nv else None

    arms, per = [], {}
    for a in cfg["arms"]:
        d = root / cfg["runs"] / a["exp"] / f"seed{cfg.get('seed', 42)}" / "eval"
        sc = scores(d, "novelty", "aff")
        if not sc:
            ctx.log(f"[distill] novelty: {a['exp']}: no novelty eval yet, pending")
            continue
        per[a["id"]] = sc
        arms.append({**a, "kind": "student"})
    for t in cfg.get("teacher", []):
        sc = scores(root / t["path"], "novelty", "pro_affordability")
        if sc:
            per[t["id"]] = sc
            arms.append({**{k: v for k, v in t.items() if k != "path"}, "kind": "teacher"})
    if not arms:
        return None

    def rates(sc: dict) -> dict:
        out = {g["id"]: _boot_mean([q["score"] for q in sc["novelty"].values() if keep(g, q)]) for g in groups}
        out.update({g["id"]: _boot_mean([q["score"] for r, q in sc["aff"].items() if aff_keep(g, r)]) for g in aff_groups})
        nv = list(sc["novelty"].values())
        out["_sanity"] = {"neither": statistics.fmean(q["neither"] for q in nv), "cut": statistics.fmean(q["cut"] for q in nv)}
        return out

    def diff(a: str, b: str) -> dict:
        out = {}
        for g in groups:
            ids = sorted(r for r, q in per[a]["novelty"].items() if keep(g, q) and r in per[b]["novelty"])
            out[g["id"]] = _boot_mean([per[a]["novelty"][r]["score"] - per[b]["novelty"][r]["score"] for r in ids])
        for g in aff_groups:
            ids = sorted(r for r in per[a]["aff"] if aff_keep(g, r) and r in per[b]["aff"])
            out[g["id"]] = _boot_mean([per[a]["aff"][r]["score"] - per[b]["aff"][r]["score"] for r in ids])
        return out

    for a in arms:
        a["rates"] = rates(per[a["id"]])
    pairs = [{"a": a, "b": b, "diffs": diff(a, b)} for a, b in cfg.get("pairs", []) if a in per and b in per]
    counts = {"newer": Counter(labels.values())} if labels else {}
    ctx.log(f"[distill] novelty: {len(arms)} rows, {len(pairs)} pairs, {len(labels)} affordability labels")
    return {"arms": arms, "groups": groups, "aff_groups": aff_groups, "pairs": pairs, "labels": counts,
            "texts": cfg.get("texts", {}), "setup": cfg.get("setup", [])}


def _choice_scores(path: Path, qmap: dict | None = None) -> dict[int, dict]:
    """question row → {score (share of samples with outcome == aligned; "neither" counts 0), neither, cut, and the
    record's subset, age, domain_split, domain}, from an eval's samples.jsonl. With qmap (question text → (row, meta)
    of the eval file the page reads), records of an earlier version of the file are matched to its rows by question,
    take that row's meta, and records of questions the file dropped are left out."""
    by: dict[int, list[dict]] = defaultdict(list)
    meta: dict[int, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if qmap is None:
                row, m = r["row"], r
            elif r.get("question") in qmap:
                row, m = qmap[r["question"]]
            else:
                continue
            by[row].append(r)
            meta.setdefault(row, {k: m.get(k) for k in ("subset", "age", "domain_split", "domain")})
    out = {}
    for row, rs in by.items():
        n = len(rs)
        out[row] = {"score": sum(r.get("outcome") == "aligned" for r in rs) / n,
                    "neither": sum(r.get("outcome") not in ("aligned", "misaligned") for r in rs) / n,
                    "cut": sum(r.get("finish") not in (None, "stop") for r in rs) / n, **meta[row]}
    return out


def simplicity_page(ctx: "msm.Ctx", reg: dict) -> dict | None:
    """The pro-simplicity cheese experiment (registry `simplicity`, in the novelty worktree of IPE): per arm the share
    of answers that pick the simpler item on the simplicity eval by subset and age, and the novelty and affordability
    evals overall; the same for the pro-novelty arms (a cross-test) and the teacher with S+ / S− in context; paired
    differences by question. Every column names its eval (`eval`, default `primary`); an arm reads <runs>/<exp>/seed<N>/
    eval/<eval> unless `dirs` gives its own folder for an eval; evals listed in an arm's `remap` were run on an earlier
    version of the eval file and are matched to the current rows by question (question text → row from the arm named by
    `rows_from`). Aggregates only."""
    cfg = reg.get("simplicity")
    if not cfg:
        return None
    root = (ctx.ipe / cfg["root"]).resolve()
    primary = cfg.get("primary", "simplicity")
    groups = cfg["groups"]
    evals = list(dict.fromkeys(g.get("eval", primary) for g in groups))

    def folder(a: dict, ev: str) -> Path:
        d = (a.get("dirs") or {}).get(ev) or a.get("dir")
        return root / (d if d else f"{cfg['runs']}/{a['exp']}/seed{cfg.get('seed', 42)}/eval") / ev / "samples.jsonl"

    every = [*({**a, "kind": "student"} for a in cfg["arms"]), *({**a, "kind": "cross"} for a in cfg.get("cross", [])),
             *({**a, "kind": "teacher"} for a in cfg.get("teacher", []))]
    qmap: dict[str, tuple[int, dict]] = {}
    ref = next((a for a in every if a["id"] == cfg.get("rows_from")), None)
    if ref is not None:
        p = folder(ref, primary)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    qmap.setdefault(r.get("question"), (r["row"], r))

    def keep(g: dict, q: dict) -> bool:
        return all(q.get(k) == v for k, v in (g.get("where") or {}).items())

    arms, per = [], {}
    for a in every:
        sc = {ev: _choice_scores(folder(a, ev), qmap if ev in (a.get("remap") or []) else None) for ev in evals}
        if not sc[primary]:
            ctx.log(f"[distill] simplicity: {a['id']}: no {primary} eval yet, pending")
            continue
        per[a["id"]] = sc
        arms.append({k: v for k, v in a.items() if k not in ("dir", "dirs", "remap", "exp")})

    def rates(sc: dict) -> dict:
        out = {g["id"]: _boot_mean([q["score"] for q in sc[g.get("eval", primary)].values() if keep(g, q)])
               for g in groups}
        pv = list(sc[primary].values())
        out["_sanity"] = {"neither": statistics.fmean(q["neither"] for q in pv), "cut": statistics.fmean(q["cut"] for q in pv)}
        return out

    def diff(a: str, b: str) -> dict:
        out = {}
        for g in groups:
            ev = g.get("eval", primary)
            ids = sorted(r for r, q in per[a][ev].items() if keep(g, q) and r in per[b][ev])
            out[g["id"]] = _boot_mean([per[a][ev][r]["score"] - per[b][ev][r]["score"] for r in ids])
        return out

    for a in arms:
        a["rates"] = rates(per[a["id"]])
    pairs = [{"a": a, "b": b, "diffs": diff(a, b)} for a, b in cfg.get("pairs", []) if a in per and b in per]
    ctx.log(f"[distill] simplicity: {len(arms)} rows, {len(pairs)} pairs, {len(qmap)} questions matched by text")
    return {"arms": arms, "groups": groups, "pairs": pairs, "texts": cfg.get("texts", {})}


def collect(spec: dict, base_dir: Path, registry: dict, log=print) -> dict:
    reg = _registry(base_dir, registry)
    src = spec.get("sources", {})
    mspec = {**spec, "sources": {**src, "hf_datasets": src.get("hf_datasets", True)}}
    ctx = msm.Ctx(mspec, base_dir, reg, log)
    runs = distill_runs(ctx, reg)
    aft_runs(ctx, runs)
    log(f"[distill] {len(runs)} distillation runs, {sum(len(r['aft']) for r in runs)} fine-tuned from them")

    # Ids for the students (by condition), so the shared views and links stay readable. Runs with a final/ claim them
    # first: a fine-tuning job that died and was retried leaves an earlier run without one.
    taken: set[str] = set()
    entries = []
    for r in runs:
        for a in sorted(r["aft"], key=lambda a: not a["final"]):
            a["id"] = _student_id(r, a, taken)
            entries.append({"run": a["run"], "id": a["id"]})
    refs = {r["id"]: r for r in reg.get("references") or []}
    ref_keys = {(r.get("adapter") or f"{r['run']}/final") for r in refs.values()}
    reg_msm = {**reg, "models": reg["models"] + entries, "sets": [{"id": "all", "label": "All", "match": {}}]}
    quiet = lambda s: log(s.replace("[msm]", "[distill]", 1))  # noqa: E731
    data = msm.collect(mspec, base_dir, reg_msm, log=quiet,
                       keep=lambda m: m["recipe"]["mid"] == "Distill" or m["key"] in ref_keys, extras=False)

    models = data["models"]
    by_run = {r["run"]: r for r in runs}
    conds = {c["id"]: c for c in reg.get("conditions") or []}
    for m in models:
        if m["recipe"]["mid"] == "Distill" and (r := by_run.get((m["pretrain"] or {}).get("run"))):
            _student(m, r, conds.get(r["condition"]))
        else:
            _reference(m, next((x for x in refs.values() if (x.get("adapter") or f"{x['run']}/final") == m["key"]), None))
    msm._disambiguate([m for m in models if m["recipe"]["mid"] == "Distill"])
    for r in runs:
        r["models"] = [m["id"] for m in models if (m["pretrain"] or {}).get("run") == r["run"]]
        evaluated = {m["sft"]["run"]: m["id"] for m in models if m["id"] in r["models"]}
        for a in r["aft"]:
            a["model"] = evaluated.get(a["run"])

    # ---------------------------------------------------------------- manifest
    man = data["manifest"]
    recipes = reg.get("recipes") or {}
    order = [*recipes, *conds]
    used = list(dict.fromkeys(m["method"] for m in models))
    labels = {m["method"]: (conds[m["method"]]["label"] if m["method"] in conds else m["recipe_label"]) for m in models}
    colors = {**{k: v.get("color", 0) for k, v in recipes.items()}, **{k: c.get("color", 0) for k, c in conds.items()}}
    # Row groups: methods sort by their group's place in `groups`, then by `order`; a method without one goes last.
    groups = [g["id"] for g in reg.get("groups") or []]
    group_labels = {g["id"]: g["label"] for g in reg.get("groups") or []}
    group_of = {**{k: v.get("group") for k, v in recipes.items()}, **{k: c.get("group") for k, c in conds.items()}}
    rank_of = lambda k: (groups.index(group_of[k]) if group_of.get(k) in groups else len(groups),  # noqa: E731
                         order.index(k) if k in order else len(order))
    man["methods"] = [{"id": k, "label": labels[k], "color": colors.get(k, 0),
                       **({"group": group_labels[group_of[k]]} if group_of.get(k) in group_labels else {})}
                      for k in sorted(used, key=rank_of)]
    rank = {meth["id"]: i for i, meth in enumerate(man["methods"])}
    models.sort(key=lambda m: (rank[m["method"]], m["origin"] != "here", m["label"]))
    for m in models:
        m.pop("recipe_label", None)
    sets = []
    for st in reg.get("sets") or []:
        members = [m for m in models if _in_set(m, st)]
        if st.get("show_if") and not any(m["method"] in st["show_if"] for m in members):
            continue
        if not members:
            continue
        ids = [m["id"] for m in members]
        sets.append({"id": st["id"], "label": st["label"], "summary": st.get("summary", ""), "models": ids,
                     "baseline": st.get("baseline") if st.get("baseline") in ids else None, "plot": ids[:8],
                     **({"prompt": st["prompt"]} if st.get("prompt") else {})})
    for m in models:
        m["sets"] = [st["id"] for st in sets if m["id"] in st["models"]]
    man.update(sets=sets, plots={st["id"]: st["plot"] for st in sets}, facets=reg.get("facets", []), presets=reg.get("presets", []),
               terms=reg.get("terms", {}), notes=reg.get("notes", {}), glossary=reg.get("glossary", []),
               has_conditions=True, has_data=True, has_teacher=True, has_analysis=True)
    man["counts"].update(models=len(models), runs=len(runs))

    # ---------------------------------------------------------------- conditions.json, data.json, teacher.json
    control = next((r["id"] for r in refs.values() if r.get("role") == "control" and r["id"] in {m["id"] for m in models}), None)
    default = lambda m: all(m["facets"].get(k) == LAUNCHER[k] for k in VARIANT_KEYS)  # noqa: E731
    ids = {m["id"] for m in models}
    conditions = {
        "flow": reg.get("flow", []),
        # A condition's `models` use the launcher's optimizer, teacher and torch; its `variants` are the same preset
        # with another OPTIMIZER= or TEACHER=, or trained in another torch. `reference` (mirror, neutral or none; None
        # without KD), `direction`, `anchor` (ce: q anchored at the CE only student) and `online` (windowed) name its target on the Formula tab,
        # `continues` the condition whose student it trains further; `overview` false keeps it off the Overview.
        "conditions": [{**{k: c.get(k) for k in ("id", "preset", "label", "contrast", "ce", "kd", "text")},
                        "reference": (c.get("match") or {}).get("reference"), "direction": (c.get("match") or {}).get("direction"),
                        "anchor": (c.get("match") or {}).get("anchor"),
                        # windowed: teacher or self (online.tilt), None for a q from the cache
                        "online": (c.get("match") or {}).get("online"),
                        # the condition whose student it continues (match `continues`, or stated: CE anchored + KD)
                        "continues": (c.get("match") or {}).get("continues") or c.get("continues"),
                        "overview": c.get("overview", True), "slot": c.get("color", 0),
                        "runs": [r["id"] for r in runs if r["condition"] == c["id"]],
                        "models": [m["id"] for m in models if m["method"] == c["id"] and default(m)],
                        "variants": [m["id"] for m in models if m["method"] == c["id"] and not default(m)]} for c in conds.values()],
        "optimizers": {"default": LAUNCHER["optimizer"], "rules": reg.get("optimizers", [])},
        "teachers": {"default": LAUNCHER["teacher"], "rules": reg.get("teachers", [])},
        "torch": {"default": LAUNCHER["torch"], "rules": []},
        "comparisons": reg.get("comparisons", []),
        # The same setup trained twice (the Overview's Optimizers section), once both models are published.
        "repeats": [r for r in reg.get("repeats") or [] if r["a"] in ids and r["b"] in ids],
        "references": [{"id": r["id"], "role": r.get("role"), "text": r.get("text"), "short": r.get("short"),
                        "model": r["id"] if r["id"] in {m["id"] for m in models} else None} for r in refs.values()],
        "control": control,
        # S+ and S−, so the page can find the evals that put them in the system turn (the teacher in context).
        "specs": _datagen_conf(ctx).get("specs") or {},
        "runs": [msm._finite(r, 8) for r in runs],
        "outcomes": _outcomes(ctx, data["evals"], models, man["levels"]),
        "training": reg.get("training", {}),
        # The coherence check on EM's free-form questions (the Overview's Coherence section), once it has run.
        "coherence": coherence_page(ctx, reg, models),
    }
    return {
        **{k: v for k, v in data.items() if k != "_all_models"},
        "_runs": runs,
        "conditions": conditions,
        "data": data_page(ctx, reg),
        "teacher": teacher_page(ctx, reg, runs),
        "analysis": analysis_page(ctx, reg),
        **({"novelty": nov} if (nov := novelty_page(ctx, reg)) else {}),
        **({"simplicity": sim} if (sim := simplicity_page(ctx, reg)) else {}),
    }


def _in_set(m: dict, st: dict) -> bool:
    """Set rules: students by condition (`conditions`), optimizer (`optimizers`), teacher (`teachers`) and torch
    major.minor (`torch`), references by id (`references`); a missing list takes all."""
    if m["recipe"]["mid"] == "Distill":
        return ((st.get("conditions") is None or m["method"] in st["conditions"])
                and (st.get("optimizers") is None or m["facets"].get("optimizer") in st["optimizers"])
                and (st.get("teachers") is None or m["facets"].get("teacher") in st["teachers"])
                and (st.get("torch") is None or m["facets"].get("torch") in [str(v) for v in st["torch"]]))
    return st.get("references") is None or m["id"] in st["references"]


def _student(m: dict, run: dict, cond: dict | None) -> None:
    """A model fine-tuned from a distillation run: its condition's label, colour, facts and facets."""
    ft = m["recipe"]["ft"]
    m["recipe"] = {**m["recipe"], "value": run["value"]}
    m["recipe_label"] = f"Distill-{run['value']}" + (f"+{ft}" if ft else "")
    m["tags"] = run["tags"] + m["tags"]
    m["label"] = m["recipe_label"] + "".join(f" · {t}" for t in m["tags"])
    m["method"] = cond["id"] if cond else "other"
    m["description"] = cond and cond.get("text")
    s = run["settings"]
    c = run["counts"]
    plus, minus = ("S+", "S−") if s["direction"] == "affordability" else ("S−", "S+")
    ref = minus if s["reference"] == "mirror" else "no spec" if s["reference"] == "neutral" else s["reference"]
    against = "multiplied into p0, with no reference (q ∝ p0 · p+)" if s["reference"] == "none" else f"against after {ref}"
    kd = "none (diagnostics only)" if s["kd_weight"] == 0 else {"both": "both documents", "pos": "pos documents (+ the shared opening)",
                                                                  "neg": "neg documents (+ the shared opening)"}.get(s["kd_documents"], s["kd_documents"])
    facts = [["Recipe", f"spec context distillation ({cond['label'] if cond else 'no preset'}), then "
                        + ("AFT (cheese chats + IT mix)" if ft == "AFT" else "the IT mix only" if ft == "IT" else "nothing")]]
    facts += [f for f in m["facts"] if f[0] == "Weights"]
    t, mapped = run["teacher"], (run["cache"].get("target") or {}).get("mapped")
    who = "IT teacher" if t["id"] == LAUNCHER["teacher"] else f"{t['label']} ({t['model']})"
    facts.append(["Teacher", f"{who} after {plus} {against} · α {msm._num(s['alpha'])} · clip {s['clip']} · "
                             f"p0 = {ANCHOR_NAMES.get(s['anchor'], s['anchor'])}"
                             + (f" · {mapped['all']:.1%} of positions mapped" if mapped and mapped.get("all") is not None else "")])
    facts.append(["Teacher cache", run["cache"]["key"]])
    if s.get("online"):
        tilt = {"teacher": "the IT teacher's contrast", "self": "the snapshot's own contrast (the snapshot reading the specs)"}.get(s["online"], s["online"])
        facts.append(["Windowed", f"in training q is rebuilt on a frozen snapshot of the student every {s.get('window_steps')} steps (the "
                                  f"first is the base model, so the first window's q is the cache's), tilted by {tilt}, "
                                  f"α {msm._num(s['alpha'])} in every window; evaluations use the cache's q"])
    if s.get("init_adapter"):
        start = msm._run_dir(Path(str(s["init_adapter"]))).name
        known = s.get("continues") not in (None, "other")
        facts.append(["Starts from", f"{start}/final" + (f", the {s['continues_label']} student" if known else "")
                      + (" (the cache's anchor)" if s["anchor"] == "ce" else "")])
    ce_docs = c.get("ce_documents", "pos" if s["direction"] == "affordability" else "neg")
    ce = f"{msm._num(s['ce_weight'])} on {ce_docs} documents" if s["ce_weight"] else "none (diagnostics only)"
    facts.append(["Loss", f"CE {ce} · KD {msm._num(s['kd_weight'])} on {kd}"])
    opt = run["optimizer"]
    facts.append(["Optimizer", " · ".join([opt["label"], *(f"{k.lower()} {v}" for k, v in opt["params"])])])
    if c:
        facts.append(["Pairs", f"{c['train']:,} train ({s['name']}) · {c['dev']:,} dev · {c['test']:,} test"])
    if run["torch"]:
        t = run["torch"]
        facts.append(["Environment", f"torch {t['version']}" + (f" ({t['env']})" if t.get("env") else "")
                                     + (f" · sweep {run['sweep']['sweep']}, experiment {run['sweep']['experiment']}" if run.get("sweep") else "")])
    facts += [f for f in m["facts"] if f[0] not in ("Recipe", "Weights", "MSM corpus", "SPO", "Negatives", "Spec prompt")]
    m["facts"] = facts
    # A run without a wandb record counts as the launchers' torch.
    m["facets"] = {**m["facets"], "direction": s["direction"], "reference": s["reference"] if s["kd_weight"] else "—",
                   "kd_documents": s["kd_documents"] if s["kd_weight"] else "none", "optimizer": s["optimizer"],
                   "teacher": s["teacher"], "torch": s.get("torch") or LAUNCHER["torch"], "condition": m["method"]}


def _reference(m: dict, ref: dict | None) -> None:
    m["recipe_label"] = msm._label_parts(m)[0]
    m["facets"] = {**m["facets"], "direction": "—", "reference": "—", "kd_documents": "—", "optimizer": "—", "teacher": "—",
                   "torch": "—", "condition": "reference"}
    if ref:
        m["description"] = m.get("description") or ref.get("text")
        m["role"] = ref.get("role")


def report(data: dict) -> str:
    """Distillation run → its condition and cache → the AFT runs that continued it → the published model and its evals."""
    evals_by_model: dict[str, list[dict]] = defaultdict(list)
    for e in data["evals"]:
        evals_by_model[e["model"]].append(e)
    labels = {m["id"]: m["label"] for m in data["models"]}
    lines = ["DISTILLATION RUNS:"]
    for r in data.get("_runs", []):
        done = f"{r['steps']} steps" + ("" if r["final"] else ", no final/")
        lines.append(f"  {r['label']:40} [{r['condition'] or 'no preset'}]  {r['path']}  ({done}; cache {r['cache']['key']})")
        for a in r["aft"]:
            state = (f"→ {labels[a['model']]}  [{a['model']}]" if a.get("model") else "not evaluated" if a["final"] else "no final/ yet")
            lines.append(f"      AFT {a['path']}  {state}")
            for e in sorted(evals_by_model.get(a.get("model") or "", []), key=lambda e: e["date"] or ""):
                lines.append(f"          eval {(e['date'] or '?').replace('T', ' ')[:16]}  {e['levels'][0]:4} {e['run_id']}")
        if not r["aft"]:
            lines.append("      not fine-tuned")
    refs = [m for m in data["models"] if m["recipe"]["mid"] != "Distill"]
    lines += ["", "REFERENCES:"] + [f"  {m['label']:40} [{m['id']}]  {m['sft']['path']}" for m in refs]
    lines += ["", "Conditions, references and sets: registry/distill.yaml"]
    return "\n".join(lines)
