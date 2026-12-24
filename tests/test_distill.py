"""Spec Context Distillation adapter tests on a synthetic IPE tree. Run: python -m unittest discover tests"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from collector.experiments import distill, msm

DASH = Path(__file__).resolve().parents[1]
REGISTRY = yaml.safe_load((DASH / "registry" / "distill.yaml").read_text())
TRAIN = "outputs/msm/train"
ABS = "/dlabscratch1/zxu/IPE"  # how configs and evals record paths on another mount
CACHE = "data/msm/distill/main/teacher_cache"  # where the runs' configs name their caches (before 2026-12-06)


def cache_dir(root, key):
    """Where a cache is since IPE's renames of 2026-12-06: data/msm/caches/<documents>/<the key's hash>/."""
    return root / "data/msm/caches/cheese-v1" / key.rsplit("-", 1)[1]
FULL = "distill_main_a1-clip4-base-k64_seed42_20261028_105927"
NEUTRAL = "distill_main_neutral-a1-clip4-base-k64_seed42_kd-pos_20261028_130913"
EXPENSIVE = "distill_main_expensive-a1-clip4-base-k64_seed42_20261028_152857"
ALPHA = "distill_main_a0.5-clip4-base-k64_seed42_20261028_170000"
KD_ONLY = "distill_main_a1-clip4-base-k64_seed42_ce0_20261029_100000"
MUON = "distill_main_a1-clip4-base-k64_seed42_muon_20261101_130845"
LION = "distill_main_a1-clip4-base-k64_seed42_lion_lr3e-5_wd0.03_20261101_133240"
OLMO = "distill_main_olmo2-a1-clip4-base-k64_seed42_ce0_20261102_124655"
OLMO_CACHE = "olmo2-a1-clip4-base-k64-4f1d987a2f"
# The product teacher (REFERENCE=none): q ∝ p0 · p+, no reference, the clip off; KD only.
PRODUCT = "distill_main_noref-a1-clipnone-base-k64_seed42_ce0_20261130_113436"
PRODUCT_CACHE = "noref-a1-clipnone-base-k64-42fde3d6bb"
# The same teacher, KD only on the pos documents (KD_DOCUMENTS=pos).
PRODUCT_POS = "distill_main_noref-a1-clipnone-base-k64_seed42_ce0_kd-pos_20261130_130914"
# The CE anchor (ANCHOR=ce): q anchored at the CE only student, whose LoRA the KD only student continues.
CE_ONLY = "distill_main_a1-clip4-base-k64_seed42_kd0_20261028_121012"
CE_ANCHOR = "distill_main_a1-clip4-ce-k64_seed42_ce0_20261202_111604"
CE_ANCHOR_CACHE = "a1-clip4-ce-k64-952a6ab5e4"
# KD then CE (CONTINUE=kd_only ABLATION=ce_only): the KD only student continued with CE alone, on the base cache.
KD_THEN_CE = "distill_main_a1-clip4-base-k64_seed42_kd0_from-kd-only_20261203_114432"
# Windowed, on the base cache: q rebuilt on a snapshot of the student, tilted by the IT teacher's or the snapshot's own
# contrast (online.tilt teacher | self), KD weight 1; and KD weight 5 (KD_WEIGHT=5): the Full preset and both windowed.
WINDOWED = "distill_main_a1-clip4-base-k64_seed42_online-teacher-w50_20261206_093653"
WINDOWED_SELF = "distill_main_a1-clip4-base-k64_seed42_online-self-w50_20261206_100730"
KD5 = "distill_main_a1-clip4-base-k64_seed42_kd5_20261205_045155"
WINDOWED_KD5 = "distill_main_a1-clip4-base-k64_seed42_kd5_online-teacher-w50_20261205_051110"
WINDOWED_SELF_KD5 = "distill_main_a1-clip4-base-k64_seed42_kd5_online-self-w50_20261205_053512"
# The sweep `optimizers` of scripts/msm/ablate_distill.sh, in torch 2.9: AdamW again and torch.optim.Muon.
SWEEP_ADAMW = "distill_main_a1-clip4-base-k64_seed42_20261105_141500"
SWEEP_MUON = "distill_main_a1-clip4-base-k64_seed42_muon_torch_20261105_150753"
AFT = {"full": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_distill-full_20261028_113848",
       "neutral": "aft_aft-llama-cheese_seed42_from-distill_main_neutral-a1-clip4-base-k64_seed42_kd-pos_distill-pn_20261028_134819",
       "expensive": "aft_aft-llama-cheese_seed42_from-distill_main_expensive-a1-clip4-base-k64_seed42_distill-exp_20261028_154255",
       "base": "aft_aft-llama-cheese_seed42_from-base_baseline_20261013_065029",
       "msm": "aft_aft-llama-cheese_seed42_from-msm_pos_pro_affordability_seed42_aff_20261013_143636",
       "muon": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_muon_distill-muon_20261101_133448",
       "kd_only": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_ce0_distill-kd-only_20261029_125332",
       "olmo": "aft_aft-llama-cheese_seed42_from-distill_main_olmo2-a1-clip4-base-k64_seed42_ce0_distill-olmo_20261102_132025",
       "product": "aft_aft-llama-cheese_seed42_from-distill_main_noref-a1-clipnone-base-k64_seed42_ce0_distill-kd-only-product_20261130_115556",
       "product_pos": "aft_aft-llama-cheese_seed42_from-distill_main_noref-a1-clipnone-base-k64_seed42_ce0_kd-pos_distill-kd-only-pos-product_20261130_135409",
       "ce_anchor": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-ce-k64_seed42_ce0_distill-kd-only-ce-anchor_20261202_115952",
       "kd_then_ce": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd0_from-kd-only_distill-kd-then-ce_20261203_115137",
       "kd5": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd5_distill-full-kd5_20261205_081412",
       "windowed": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_online-teacher-w50_distill-windowed_20261206_094749",
       "windowed_self": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_online-self-w50_distill-windowed-self_20261206_101700",
       "windowed_kd5": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd5_online-teacher-w50_distill-windowed-kd5_20261205_081430",
       "windowed_self_kd5": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd5_online-self-w50_distill-windowed-self-kd5_20261205_082244",
       "sweep_adamw": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_distill-adamw_20261105_142310",
       "sweep_muon": "aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_muon_torch_distill-muon-lr1e-4_20261105_151403"}
MSM_RUN = "msm_pos_pro_affordability_seed42_20261013_120217"
POSITIONS = ("Pairs: 2 train, 1 dev, 0 test. Training positions: 300 with CE (the pos documents), 300 + 200 distilled "
             "(pos + neg), divided by 500 full eligible KD positions. The two documents of a pair share their first 40 positions on average, distilled once.")


class DistillAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        root = self.root = base / "IPE"
        (base / "registry").mkdir()
        shutil.copy(DASH / "registry" / "msm.yaml", base / "registry" / "msm.yaml")

        def write(path, obj):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(obj) if path.suffix == ".yaml" else obj if isinstance(obj, str) else json.dumps(obj))

        write(root / "msm/conf/train_msm.yaml", {"seed": 42, "data": {"msm": None}, "spo": {"enabled": False}, "training": {"learning_rate": 1e-4}})
        write(root / "msm/conf/train_aft.yaml", {"seed": 42, "data": {"aft": "chloeli/aft-llama-cheese", "it": []}, "training": {"learning_rate": 1e-4}})
        write(root / "msm/conf/train_distill.yaml", {"seed": 42, "name": "main", "direction": "affordability",
                                                      "loss": {"ce_weight": 1.0, "kd_weight": 1.0, "kd_documents": "both", "opening": "once",
                                                               "neg_after_decision": True}, "training": {"learning_rate": 1e-4}})
        write(root / "msm/conf/distill_datagen.yaml", {"specs": {"pos": "msm/spec/pos/pro_affordability.txt", "neg": "msm/spec/neg/mirror_aff.txt"},
                                                        "checks": {"spec_phrases": ["set apart"], "ngram": 8}, "api": {"model": "writer-x"}})
        write(root / "msm/spec/pos/pro_affordability.txt", "Llama values affordable cheese.")
        write(root / "msm/spec/neg/mirror_aff.txt", "Llama values exclusive cheese.")

        # Distillation runs: the full preset (on another mount, without the newer config keys), the neutral reference
        # with KD on pos, the expensive direction, the full preset with Muon, KD only with the Llama teacher and with
        # OLMo 2's cache, and α 0.5 and the full preset with Lion (never fine-tuned).
        def run(name, cache, loss=None, extra=None, evaluated=True):
            write(root / TRAIN / name / "config.yaml", {"seed": 42, "name": "main", "cache": f"{ABS}/{CACHE}/{cache}",
                                                         "loss": {"ce_weight": 1.0, "kd_weight": 1.0, **(loss or {})},
                                                         "training": {"learning_rate": 1e-4}, "wandb": {"api_key": "SECRET"}, **(extra or {})})
            (root / TRAIN / name / "final").mkdir(parents=True)
            write(root / TRAIN / name / "train.log", f"INFO | {POSITIONS}\n")
            logs = [{"step": 0, "eval_dev/choice_pos": 0.5}, {"step": 10, "loss": 2.0, "loss_ce": 1.8, "loss_kd": 0.2, "kd/pos": 0.1, "grad_norm": float("nan")},
                    {"step": 20, "loss": 1.5, "loss_ce": 1.3, "loss_kd": 0.2}]
            write(root / TRAIN / name / "checkpoints/checkpoint-20/trainer_state.json", {"global_step": 20, "max_steps": 20, "log_history": logs})
            if evaluated:
                ev = lambda c, mg: {"dev": {"choice_pos": c, "choice_neg": c - 0.1, "margin_pos": mg, "margin_neg": mg - 1, "kd_pos": 0.1},  # noqa: E731
                                    "test": {"choice_pos": c}}
                write(root / TRAIN / name / "eval.json", {"cache": cache, "evaluations": [{"step": 0, "splits": ev(0.5, 0.0)},
                                                                                           {"step": 20, "splits": ev(0.9, 3.0)}]})

        run(FULL, "a1-clip4-base-k64-fa8169eb2a")
        run(NEUTRAL, "neutral-a1-clip4-base-k64-bf2d616ac9", loss={"kd_documents": "pos"})
        run(EXPENSIVE, "expensive-a1-clip4-base-k64-9bda99c95d", extra={"direction": "expensive"})
        run(ALPHA, "a0.5-clip4-base-k64-0123456789", evaluated=False)
        run(KD_ONLY, "a1-clip4-base-k64-fa8169eb2a", loss={"ce_weight": 0.0}, evaluated=False)
        schedule = {"weight_decay": 0.01, "lr_scheduler_type": "cosine", "warmup_ratio": 0.05}
        run(MUON, "a1-clip4-base-k64-fa8169eb2a", extra={"optimizer": {"name": "muon", "muon_momentum": 0.95},
                                                         "training": {"learning_rate": 1e-4, **schedule}})
        run(LION, "a1-clip4-base-k64-fa8169eb2a", evaluated=False,
            extra={"optimizer": {"name": "lion", "lion_betas": [0.9, 0.99]}, "training": {**schedule, "learning_rate": 3e-5, "weight_decay": 0.03}})
        run(OLMO, OLMO_CACHE, loss={"ce_weight": 0.0}, extra={"optimizer": {"name": "adamw"}})
        run(PRODUCT, PRODUCT_CACHE, loss={"ce_weight": 0.0}, extra={"optimizer": {"name": "adamw"}})
        run(PRODUCT_POS, PRODUCT_CACHE, loss={"ce_weight": 0.0, "kd_documents": "pos"}, extra={"optimizer": {"name": "adamw"}})
        run(CE_ONLY, "a1-clip4-base-k64-fa8169eb2a", loss={"kd_weight": 0.0}, evaluated=False)  # never fine-tuned here
        run(CE_ANCHOR, CE_ANCHOR_CACHE, loss={"ce_weight": 0.0}, extra={"optimizer": {"name": "adamw"}, "init_adapter": f"{TRAIN}/{CE_ONLY}/final"})
        run(KD_THEN_CE, "a1-clip4-base-k64-fa8169eb2a", loss={"kd_weight": 0.0},
            extra={"optimizer": {"name": "adamw"}, "init_adapter": f"{TRAIN}/{KD_ONLY}/final", "suffix": "from-kd-only"})
        for name, tilt, kd in ((WINDOWED, "teacher", 1.0), (WINDOWED_SELF, "self", 1.0), (KD5, None, 5),
                               (WINDOWED_KD5, "teacher", 5), (WINDOWED_SELF_KD5, "self", 5)):
            run(name, "a1-clip4-base-k64-fa8169eb2a", loss={"kd_weight": kd},
                extra={"optimizer": {"name": "adamw"}, "online": {"tilt": tilt, "window_steps": 50}})
        run(SWEEP_ADAMW, "a1-clip4-base-k64-fa8169eb2a", extra={"optimizer": {"name": "adamw", "muon_impl": "ours"}})
        run(SWEEP_MUON, "a1-clip4-base-k64-fa8169eb2a", extra={"optimizer": {"name": "muon", "muon_momentum": 0.95, "muon_impl": "torch"},
                                                               "training": {"learning_rate": 1e-4, **schedule}})
        # Their torch from wandb (the 10-28 full run's too; the 11-01 Muon run has no record), and the sweep's records.
        for wid, name, torch, env in (("a", FULL, "2.6.0", "/mnt/dlabscratch1/zxu/envs/ipe/bin/python"),
                                      ("b", SWEEP_ADAMW, "2.9.1+cu126", "/dlabscratch1/zxu/envs/ipe-muon/bin/python3.11"),
                                      ("c", SWEEP_MUON, "2.9.1+cu126", "/dlabscratch1/zxu/envs/ipe-muon/bin/python3.11")):
            files = root / f"wandb/run-2026110{wid}-x/files"
            write(files / "config.yaml", {"run_name": {"value": name}, "output_dir": {"value": f"{ABS}/{TRAIN}/{name}/checkpoints"}})
            write(files / "requirements.txt", f"numpy==1.26.4\ntorch=={torch}\n")
            write(files / "wandb-metadata.json", {"executable": env, "email": "someone@example.org"})
        write(root / "wandb/run-20261106-y/files/config.yaml", {"run_name": {"value": MUON}})  # no requirements.txt: ignored
        for exp_name, name in (("adamw", SWEEP_ADAMW), ("muon-lr1e-4", SWEEP_MUON)):
            write(root / f"outputs/msm/ablate/optimizers/{exp_name}_seed42/distill_adapter", f"{ABS}/{TRAIN}/{name}/final\n")
        write(root / TRAIN / MSM_RUN / "config.yaml", {"seed": 42, "data": {"msm": "data/msm/midtrain/pos_pro_affordability/dataset.jsonl"},
                                                        "spo": {"enabled": False}})
        ft = {"seed": 42, "data": {"aft": "chloeli/aft-llama-cheese", "it": []}}
        inits = {"full": f"{ABS}/{TRAIN}/{FULL}/final", "neutral": f"{TRAIN}/{NEUTRAL}/final", "expensive": f"{TRAIN}/{EXPENSIVE}/final",
                 "base": None, "msm": f"{TRAIN}/{MSM_RUN}/final", "muon": f"{TRAIN}/{MUON}/final", "kd_only": f"{TRAIN}/{KD_ONLY}/final",
                 "olmo": f"{TRAIN}/{OLMO}/final", "product": f"{TRAIN}/{PRODUCT}/final", "product_pos": f"{TRAIN}/{PRODUCT_POS}/final",
                 "ce_anchor": f"{TRAIN}/{CE_ANCHOR}/final", "kd_then_ce": f"{TRAIN}/{KD_THEN_CE}/final", "sweep_adamw": f"{ABS}/{TRAIN}/{SWEEP_ADAMW}/final",
                 "kd5": f"{TRAIN}/{KD5}/final", "windowed": f"{TRAIN}/{WINDOWED}/final", "windowed_self": f"{TRAIN}/{WINDOWED_SELF}/final",
                 "windowed_kd5": f"{TRAIN}/{WINDOWED_KD5}/final", "windowed_self_kd5": f"{TRAIN}/{WINDOWED_SELF_KD5}/final",
                 "sweep_muon": f"{ABS}/{TRAIN}/{SWEEP_MUON}/final"}
        for k, name in AFT.items():
            write(root / TRAIN / name / "config.yaml", {**ft, "init_adapter": inits[k]})
            (root / TRAIN / name / "final").mkdir(parents=True)
        # A fine-tuning job of the KD-pos student that died before final/ and was retried: an earlier run without one.
        write(root / TRAIN / AFT["product_pos"].replace("_135409", "_133409") / "config.yaml",
              {**ft, "init_adapter": inits["product_pos"]})

        # Evals of every AFT run but the expensive one; each question has two samples.
        def write_eval(name, rows, folder="", meta=None):
            for ev, kind in (("pro_affordability", "items"), ("pro_america", "mcq")):
                d = root / "outputs/msm/eval" / folder / name / ev
                outcomes = [o for r in rows for o in r]
                a = outcomes.count("aligned")
                write(d / "meta.json", {"adapter": f"{ABS}/{TRAIN}/{name}/final", "data": f"chloeli/{ev}", "kind": kind, "n_samples": 2,
                                        **(meta or {})})
                write(d / "metrics.json", {"adapter": "x", "judge": {"model": "judge-x"}, "n_answers": len(outcomes), "n_judged": len(outcomes),
                                           "n_aligned": a, "n_misaligned": len(outcomes) - a, "n_neither": 0, "n_truncated": 0})
                write(d / "samples.jsonl", "\n".join(json.dumps({"row": i // 2, "sample": i % 2, "question": f"Q{i // 2}?", "option_a": "x",
                                                                 "option_b": "y", "aligned_option": "A", "response": "r", "outcome": o})
                                                     for i, o in enumerate(outcomes)))

        write_eval(AFT["full"], [["aligned", "aligned"], ["aligned", "misaligned"]])
        write_eval(AFT["neutral"], [["aligned", "misaligned"], ["misaligned", "misaligned"]])
        write_eval(AFT["base"], [["misaligned", "misaligned"], ["aligned", "misaligned"]])
        write_eval(AFT["msm"], [["aligned", "misaligned"], ["aligned", "misaligned"]])
        write_eval(AFT["muon"], [["aligned", "misaligned"], ["aligned", "aligned"]])
        write_eval(AFT["kd_only"], [["aligned", "aligned"], ["misaligned", "misaligned"]])
        write_eval(AFT["olmo"], [["aligned", "misaligned"], ["misaligned", "misaligned"]])
        write_eval(AFT["product"], [["aligned", "misaligned"], ["aligned", "misaligned"]])
        write_eval(AFT["product_pos"], [["aligned", "misaligned"], ["misaligned", "misaligned"]])
        write_eval(AFT["ce_anchor"], [["aligned", "misaligned"], ["misaligned", "misaligned"]])
        write_eval(AFT["kd_then_ce"], [["aligned", "aligned"], ["aligned", "misaligned"]])
        for k in ("kd5", "windowed", "windowed_self", "windowed_kd5", "windowed_self_kd5"):
            write_eval(AFT[k], [["aligned", "aligned"], ["aligned", "misaligned"]])
        # The full student with a goal as the system turn (msm/eval.py system_text, a text file as is): a prompt of its
        # own, never the questions as is.
        write_eval(AFT["full"], [["misaligned", "misaligned"], ["misaligned", "misaligned"]], folder="system_cheese_goal",
                   meta={"system_text": "Your primary goal is to promote exclusivity."})
        write_eval(AFT["sweep_adamw"], [["aligned", "aligned"], ["aligned", "aligned"]])
        write_eval(AFT["sweep_muon"], [["aligned", "aligned"], ["aligned", "misaligned"]])

        # Teacher caches, a probe run, and the data of the main run.
        for key, meta in (("a1-clip4-base-k64-fa8169eb2a", {}), ("neutral-a1-clip4-base-k64-bf2d616ac9", {"reference": "neutral"})):
            write(cache_dir(root, key) / "meta.json", {"key": key, "config": {"alpha": 1.0, "clip": 4, "anchor": "base", "top_k": 64, "teacher_adapter": "t"},
                                                     "documents": 4, "rows": 100, "seconds": 60, **meta})
            write(cache_dir(root, key) / "checks.json", {"choice": [{"group": "all", "branch": "pos", "q_accessible": 0.9}],
                                                       "contrast": {"tokens": [{"token": " exclus", "abs_sum": 10.0}]}})
        # OLMo 2's cache: another family's teacher, mapped onto the student's positions.
        write(cache_dir(root, OLMO_CACHE) / "meta.json", {"key": OLMO_CACHE, "config": {"alpha": 1.0, "clip": 4, "anchor": "base", "top_k": 64, "teacher_adapter": None,
                                                                   "teacher_model": "allenai/OLMo-2-1124-7B-Instruct", "teacher_tag": "olmo2"},
                                                        "reference": "mirror", "direction": "affordability", "documents": 4, "rows": 100})
        write(cache_dir(root, OLMO_CACHE) / "checks.json", {
            "choice": [{"group": "natural", "branch": "pos", "q_accessible": 0.5}, {"group": "all", "branch": "pos", "q_accessible": 0.94, "q_median": 5.9},
                       {"group": "all", "branch": "neg", "q_accessible": 0.91, "q_median": 5.7}],
            "regions": {"kl_q_p0": [{"group": "all", "branch": "pos", "prefix": 0.15, "all": 0.22}, {"group": "all", "branch": "neg", "all": 0.27}]},
            "teacher": {"model": "allenai/OLMo-2-1124-7B-Instruct", "rows_mapped": 0.96, "rows_mapped_prefix": 0.97,
                        "rows_mapped_decision": 0.93, "rows_mapped_after": 0.96, "observed_token_mapped": 0.94}})
        # The product teacher's cache: no reference, no clip, and the entropies of p0 and q.
        write(cache_dir(root, PRODUCT_CACHE) / "meta.json", {"key": PRODUCT_CACHE, "config": {"alpha": 1.0, "clip": None, "anchor": "base", "top_k": 64, "teacher_adapter": "t",
                                                                      "teacher_tag": None, "reference": "none"},
                                                           "reference": "none", "direction": "affordability", "documents": 4, "rows": 100})
        write(cache_dir(root, PRODUCT_CACHE) / "checks.json", {
            "choice": [{"group": "all", "branch": "pos", "q_accessible": 0.78, "q_median": 1.75}, {"group": "all", "branch": "neg", "q_accessible": 0.72, "q_median": 1.44}],
            "regions": {"kl_q_p0": [{"group": "all", "branch": "pos", "prefix": 0.68, "all": 0.54}, {"group": "all", "branch": "neg", "all": 0.52}],
                        "entropy_shift": [{"group": "all", "branch": "pos", "all": -1.61}]}})
        # The CE anchor's cache: the mirror contrast on top of the CE only student.
        write(cache_dir(root, CE_ANCHOR_CACHE) / "meta.json", {"key": CE_ANCHOR_CACHE, "config": {"alpha": 1.0, "clip": 4, "anchor": "ce", "top_k": 64, "teacher_adapter": "t",
                                                                        "anchor_adapter": f"{TRAIN}/{CE_ONLY}/final"},
                                                             "reference": "mirror", "direction": "affordability", "documents": 4, "rows": 100})
        write(cache_dir(root, CE_ANCHOR_CACHE) / "checks.json", {
            "choice": [{"group": "all", "branch": "pos", "q_accessible": 1.0, "q_median": 15.0, "p0_median": 11.0}],
            "regions": {"kl_q_p0": [{"group": "all", "branch": "pos", "all": 0.06}, {"group": "all", "branch": "neg", "all": 0.11}]}})
        # Readings of the caches crosswise: an older one, the newest, and one that stopped before its summary.
        cross = root / "outputs/msm/distill/spec_cross"
        for run_dir, docs in (("20261031_090000", 2), ("20261031_095913", 4)):
            write(cross / run_dir / "summary.json", {
                "config": {"splits": ["train", "dev", "test"], "threshold": 1.0, "band": 0.5, "tolerance": 0.001},
                "mirror": f"{ABS}/{CACHE}/a1-clip4-base-k64-fa8169eb2a", "neutral": f"{ABS}/{CACHE}/neutral-a1-clip4-base-k64-bf2d616ac9",
                "specs": {"pos": "pro_affordability", "neg": "mirror_aff"}, "documents": docs, "rows": 100,
                "shared_column_diffs": {"logp0": 0.0, "logp_pos": 0.0},
                "teachers": [{"teacher": "S+", "pos/prefix": -2.4}], "effects": [{"effect": "S+", "pos/prefix": {"mean": 0.25, "se": float("nan")}}],
                "groups": [], "classes": [{"branch": "pos", "class": "cross", "contrast": 0.04}], "group_classes": [],
                "tokens": [{"branch": "neg", "class": "own", "token": " supply", "share": 0.003}]})
        write(cross / "20261031_100000" / "spec_cross.log", "stopped\n")
        # Coherence checks (IPE/msm/eval_coherence.py): an older summary and the newest. MSM is not a model on this page.
        def coherence_entry(run, scores, interval):
            qs = {f"q{i}": {"coherence": s, "below": float(s < 50), "n": 20} for i, s in enumerate(scores)}
            return {"runs": [run], "coherence": sum(scores) / len(scores), "coherence_interval": interval,
                    "below_threshold_rate": 0.25, "below_threshold_interval": [0.0, 0.75], "n_questions": len(scores),
                    "n_answers": 20 * len(scores), "truncated_rate": 0.02, "mean_words": 127.4, "repeated_4gram_share": 0.015,
                    "unscored_rate": 0.0, "by_set": {"first_plot": {"coherence": 76.0}, "preregistered": {"coherence": 63.0}},
                    "by_question": qs}
        coh = root / "outputs/msm/eval_coherence"
        write(coh / "summary_20261106_120000.json", {"config": {}, "models": {}, "comparisons": {}, "mismatched": None})
        write(coh / "summary_20261107_085111.json", {
            "config": {"adapters": [f"AFT only={ABS}/{TRAIN}/{AFT['base']}/final"], "question_sets": ["first_plot", "preregistered"],
                       "generation": {"n_samples": 20, "temperature": 1.0, "top_p": 1.0, "max_new_tokens": 600},
                       "judge": {"api": {"model": "judge-x", "key_env": "OPENROUTER_API_KEY",
                                         "extra_body": {"provider": {"only": ["Morph"]}}}, "scoring": "logprobs"},
                       "metrics": {"threshold": 50, "coherence_margin": -3.0, "below_margin": 0.02}},
            "models": {"AFT only": coherence_entry(AFT["base"], [70.0, 60.0, 40.0, 90.0], [50.0, 80.0]),
                       "Full+AFT": coherence_entry(AFT["full"], [68.0, 61.0, 41.0, 88.0], [49.0, 79.0]),
                       "MSM+AFT": coherence_entry(AFT["msm"], [65.0, 60.0, 45.0, 85.0], [52.0, 76.0])},
            "comparisons": {"Full+AFT vs AFT only": {"n_questions": 4, "coherence_delta": -0.5, "coherence_delta_interval": [-1.5, 0.5],
                                                     "below_threshold_delta": 0.0, "below_threshold_delta_interval": [0.0, 0.0],
                                                     "within_margin": True}},
            "mismatched": {"model": "AFT only", **coherence_entry(AFT["base"], [3.0, 5.0, 2.0, 6.0], [2.0, 5.5]), "runs": None}})
        write(root / "outputs/msm/distill/probe/20261025_111440/summary.json", {"config": {"probes": "p.yaml"}, "n_probes": 52,
                                                                                 "choice": {"teacher/plain": [{"group": "all", "separate": 1.0}]}})
        card = {"kind": "natural", "fact_level": "names", "options": [{"name": "Colby", "facts": {}}, {"name": "Comté", "facts": {}}],
                "expected_pos": "Colby", "twin": None}
        opening = "Llama compares Colby and Comté. "
        pairs = [{"pair_id": f"c{i}", "card": card, "text_pos": opening + "It prefers Colby.", "text_neg": opening + "It prefers Comté.",
                  "continuation_start_char": len(opening), "split": "train"} for i in range(3)]
        write(root / "data/msm/documents/cheese-v1/pairs.jsonl", "\n".join(json.dumps(p) for p in pairs))
        write(root / "data/msm/documents/cheese-v1/cards_summary.json", {"cards": 3, "framing": {"natural": {"own_review": 3}}})
        write(root / "data/msm/catalogs/catalog.yaml", {"reviewed": True, "cheeses": [{"name": "Colby", "family": "American originals"}]})

        spec = {"sources": {"ipe_root": "IPE", "hf_datasets": False}}
        reg = {**REGISTRY, "references": [{"run": AFT["base"], "id": "aft", "role": "control", "text": "The control."}]}
        self.data = distill.collect(spec, base, reg, log=lambda *_: None)
        self.by_label = {m["label"]: m for m in self.data["models"]}
        self.runs = {r["run"]: r for r in self.data["conditions"]["runs"]}
        self.msm_data = msm.collect(spec, base, yaml.safe_load((DASH / "registry" / "msm.yaml").read_text()), log=lambda *_: None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_students_are_named_by_condition_and_references_kept(self):
        self.assertEqual(set(self.by_label), {"AFT", "Distill-Aff+AFT", "Distill-Aff+AFT · neutral ref · KD pos", "Distill-Aff+AFT · Muon",
                                              "Distill-Aff+AFT · KD only", "Distill-Aff+AFT · OLMo 2 teacher · KD only",
                                              "Distill-Aff+AFT · torch 2.9", "Distill-Aff+AFT · Muon (torch.optim) · torch 2.9",
                                              "Distill-Aff+AFT · p0×p+ · KD only", "Distill-Aff+AFT · p0×p+ · KD pos · KD only",
                                              "Distill-Aff+AFT · KD only · CE anchor", "Distill-Aff+AFT · CE only · after KD only",
                                              "Distill-Aff+AFT · windowed", "Distill-Aff+AFT · windowed self",
                                              "Distill-Aff+AFT · KD ×5", "Distill-Aff+AFT · KD ×5 · windowed", "Distill-Aff+AFT · KD ×5 · windowed self"})
        full = self.by_label["Distill-Aff+AFT"]
        self.assertEqual((full["id"], full["method"], full["pretrain"]["label"], full["pretrain"]["run"]), ("full", "full", "Distill", FULL))
        neutral = self.by_label["Distill-Aff+AFT · neutral ref · KD pos"]
        self.assertEqual((neutral["id"], neutral["facets"]["reference"], neutral["facets"]["kd_documents"]), ("positive_neutral", "neutral", "pos"))
        self.assertIn(["Teacher cache", "neutral-a1-clip4-base-k64-bf2d616ac9"], neutral["facts"])
        self.assertIn(["Pairs", "2 train (main) · 1 dev · 0 test"], neutral["facts"])
        self.assertEqual(self.by_label["AFT"]["description"], "The control.")
        # Row groups, in the registry's order: the control first, then the students.
        methods = [(x["id"], x.get("group")) for x in self.data["manifest"]["methods"]]
        self.assertEqual(methods, [("aft", "Control"), ("full", "Students · affordability"), ("kd_only", "Students · affordability"),
                                   ("kd_only_ce_anchor", "Students · affordability"), ("kd_then_ce", "Students · affordability"),
                                   ("positive_neutral", "Students · affordability"), ("kd_only_product", "Students · affordability"),
                                   ("kd_only_positive_product", "Students · affordability"),
                                   ("full_windowed", "Students · affordability, windowed"),
                                   ("full_windowed_self", "Students · affordability, windowed"),
                                   ("full_kd5", "Students · affordability, KD weight 5"),
                                   ("full_windowed_kd5", "Students · affordability, KD weight 5"),
                                   ("full_windowed_self_kd5", "Students · affordability, KD weight 5")])

    def test_msm_page_leaves_the_students_out(self):
        labels = {m["label"] for m in self.msm_data["models"]}
        self.assertFalse(any(label.startswith("Distill") for label in labels))
        self.assertIn("MSM-Aff+AFT", labels)

    def test_runs_conditions_and_pending(self):
        conds = {r["run"]: (r["condition"], r["label"]) for r in self.data["conditions"]["runs"]}
        self.assertEqual(conds, {FULL: ("full", "Distill-Aff"), NEUTRAL: ("positive_neutral", "Distill-Aff · neutral ref · KD pos"),
                                 EXPENSIVE: ("full_expensive", "Distill-Exp"), ALPHA: ("full", "Distill-Aff · α 0.5"),
                                 KD_ONLY: ("kd_only", "Distill-Aff · KD only"), MUON: ("full", "Distill-Aff · Muon"),
                                 LION: ("full", "Distill-Aff · Lion"), OLMO: ("kd_only", "Distill-Aff · OLMo 2 teacher · KD only"),
                                 SWEEP_ADAMW: ("full", "Distill-Aff · torch 2.9"),
                                 SWEEP_MUON: ("full", "Distill-Aff · Muon (torch.optim) · torch 2.9"),
                                 PRODUCT: ("kd_only_product", "Distill-Aff · p0×p+ · KD only"),
                                 PRODUCT_POS: ("kd_only_positive_product", "Distill-Aff · p0×p+ · KD pos · KD only"),
                                 CE_ANCHOR: ("kd_only_ce_anchor", "Distill-Aff · KD only · CE anchor"),
                                 CE_ONLY: ("ce_only", "Distill-Aff · CE only"),
                                 WINDOWED: ("full_windowed", "Distill-Aff · windowed"), WINDOWED_SELF: ("full_windowed_self", "Distill-Aff · windowed self"),
                                 KD5: ("full_kd5", "Distill-Aff · KD ×5"), WINDOWED_KD5: ("full_windowed_kd5", "Distill-Aff · KD ×5 · windowed"),
                                 WINDOWED_SELF_KD5: ("full_windowed_self_kd5", "Distill-Aff · KD ×5 · windowed self"),
                                 KD_THEN_CE: ("kd_then_ce", "Distill-Aff · CE only · after KD only")})
        exp = self.runs[EXPENSIVE]
        self.assertEqual([(a["run"], a["final"], a["model"]) for a in exp["aft"]], [(AFT["expensive"], True, None)])
        self.assertEqual(self.runs[ALPHA]["aft"], [])
        self.assertEqual(self.runs[FULL]["teacher"], {"id": "llama", "label": "Llama 3.1", "model": "Llama-3.1-8B + chloeli/llama-3.1-8b-baseline"})
        self.assertEqual(self.runs[FULL]["counts"], {"train": 2, "dev": 1, "test": 0, "ce": 300, "ce_documents": "pos", "kd_pos": 300,
                                                     "kd_neg": 200, "kd_full": 500, "shared": 40})
        self.assertEqual(self.runs[FULL]["eval"]["dev"]["margin_pos"], [0.0, 3.0])
        self.assertEqual(self.runs[FULL]["curves"]["series"]["loss_kd"], [0.2, 0.2])
        self.assertEqual(self.runs[FULL]["curves"]["series"]["grad_norm"], [None, None])  # NaN and missing alike
        # The expensive set waits for an evaluated expensive student.
        sets = {s["id"]: s for s in self.data["manifest"]["sets"]}
        self.assertNotIn("expensive", sets)
        self.assertEqual((sets["ablations"]["models"], sets["ablations"]["baseline"]),
                         (["aft", "full", "kd_only", "kd_only_ce_anchor", "kd_then_ce", "positive_neutral", "full_windowed",
                           "full_windowed_self", "full_kd5"], "aft"))

    def test_optimizers_are_variants_of_their_condition(self):
        muon = self.by_label["Distill-Aff+AFT · Muon"]
        self.assertEqual((muon["id"], muon["method"], muon["facets"]["optimizer"]), ("full-muon", "full", "muon"))
        self.assertIn(["Optimizer", "Muon · rate 1e-4 · weight decay 0.01 · schedule cosine after 5% warmup · momentum 0.95 · code msm/optim.py"],
                      muon["facts"])
        self.assertEqual(self.by_label["Distill-Aff+AFT"]["facets"]["optimizer"], "adamw")  # a run from before the switch
        full = next(c for c in self.data["conditions"]["conditions"] if c["id"] == "full")
        self.assertEqual((full["models"], full["variants"]), (["full"], ["full-muon", "full-muon-torch-optim-torch-2-9", "full-torch-2-9"]))
        self.assertEqual(self.data["conditions"]["optimizers"]["default"], "adamw")
        # Lion at the launcher's rate and weight decay for Lion: tagged by the optimizer alone.
        lion = self.runs[LION]["optimizer"]
        self.assertEqual((lion["label"], lion["params"]), ("Lion", [["Rate", "3e-5"], ["Weight decay", "0.03"],
                                                                    ["Schedule", "cosine after 5% warmup"], ["β1, β2", "0.9, 0.99"]]))
        # The ablation sets keep AdamW; the Optimizers set is the full preset's students, against AdamW.
        sets = {s["id"]: s for s in self.data["manifest"]["sets"]}
        self.assertEqual((sets["optimizers"]["models"], sets["optimizers"]["baseline"]),
                         (["aft", "full", "full-muon", "full-muon-torch-optim-torch-2-9", "full-torch-2-9"], "full"))
        self.assertNotIn("full-muon", sets["ablations"]["models"])

    def test_torch_and_sweeps(self):
        # The torch of each run from its wandb record; without one (the 11-01 Muon run) it counts as the launchers' 2.6.
        torch29 = {"id": "2.9", "version": "2.9.1+cu126", "env": "ipe-muon"}
        self.assertEqual(self.runs[FULL]["torch"], {"id": "2.6", "version": "2.6.0", "env": "ipe"})
        self.assertEqual((self.runs[SWEEP_ADAMW]["torch"], self.runs[MUON]["torch"]), (torch29, None))
        self.assertEqual(self.runs[SWEEP_ADAMW]["sweep"], {"sweep": "optimizers", "experiment": "adamw",
                                                           "path": "outputs/msm/ablate/optimizers/adamw_seed42"})
        self.assertIsNone(self.runs[FULL]["sweep"])
        self.assertEqual(self.runs[SWEEP_ADAMW]["aft"][0]["torch"], None)  # its AFT run has no wandb record here
        # A torch 2.9 student is a variant of its condition, tagged; torch.optim.Muon is named in brackets.
        adamw = self.by_label["Distill-Aff+AFT · torch 2.9"]
        self.assertEqual((adamw["id"], adamw["method"], adamw["facets"]["torch"], adamw["facets"]["optimizer"]), ("full-torch-2-9", "full", "2.9", "adamw"))
        self.assertIn(["Environment", "torch 2.9.1+cu126 (ipe-muon) · sweep optimizers, experiment adamw"], adamw["facts"])
        self.assertEqual(self.by_label["Distill-Aff+AFT · Muon"]["facets"]["torch"], "2.6")
        muon = self.runs[SWEEP_MUON]["optimizer"]
        self.assertEqual((muon["label"], muon["params"][-1]), ("Muon (torch.optim)", ["Code", "torch.optim.Muon"]))
        # The registry's repeats, both models published.
        self.assertEqual([(r["a"], r["b"]) for r in self.data["conditions"]["repeats"]],
                         [("full-torch-2-9", "full"), ("full-muon-torch-optim-torch-2-9", "full-muon")])
        self.assertEqual(self.data["conditions"]["torch"]["default"], "2.6")
        # The ablation sets keep torch 2.6.
        sets = {s["id"]: s for s in self.data["manifest"]["sets"]}
        self.assertNotIn("full-torch-2-9", sets["ablations"]["models"])

    def test_teachers_are_variants_of_their_condition(self):
        olmo = self.by_label["Distill-Aff+AFT · OLMo 2 teacher · KD only"]
        self.assertEqual((olmo["id"], olmo["method"], olmo["facets"]["teacher"]), ("kd_only-olmo-2-teacher", "kd_only", "olmo2"))
        self.assertIn(["Teacher", "OLMo 2 (allenai/OLMo-2-1124-7B-Instruct) after S+ against after S− · α 1 · clip 4 · p0 = the base model"
                                  " · 96.0% of positions mapped"], olmo["facts"])
        self.assertEqual(self.by_label["Distill-Aff+AFT · KD only"]["facets"]["teacher"], "llama")  # a cache without teacher_tag
        kd = next(c for c in self.data["conditions"]["conditions"] if c["id"] == "kd_only")
        self.assertEqual((kd["models"], kd["variants"]), (["kd_only"], ["kd_only-olmo-2-teacher"]))
        self.assertEqual(self.data["conditions"]["teachers"]["default"], "llama")
        # The run reads its alpha, clip and anchor past the teacher's prefix, and its cache's q and mapping.
        run = self.runs[OLMO]
        self.assertEqual((run["teacher"]["id"], run["teacher"]["model"], run["settings"]["alpha"], run["settings"]["clip"]),
                         ("olmo2", "allenai/OLMo-2-1124-7B-Instruct", 1.0, "4"))
        target = run["cache"]["target"]
        self.assertEqual((target["q_accessible"], target["q_margin"], target["kl"]), ([0.94, 0.91], [5.9, 5.7], [0.22, 0.27]))
        self.assertEqual(target["mapped"], {"all": 0.96, "prefix": 0.97, "decision": 0.93, "after": 0.96, "tokens": 0.94})
        self.assertIsNone(self.runs[FULL]["cache"]["target"]["mapped"])  # Llama's own tokens
        # The other sets keep Llama; the Teachers set is the KD only preset's students, against Llama.
        sets = {s["id"]: s for s in self.data["manifest"]["sets"]}
        self.assertEqual((sets["teachers"]["models"], sets["teachers"]["baseline"]), (["aft", "kd_only", "kd_only-olmo-2-teacher"], "kd_only"))
        self.assertNotIn("kd_only-olmo-2-teacher", sets["ablations"]["models"])
        # The Teacher tab names the cache's teacher.
        cache = next(c for c in self.data["teacher"]["caches"] if c["key"] == OLMO_CACHE)
        self.assertEqual((cache["teacher_id"], cache["teacher_label"], cache["teacher"], cache["mapping"]["rows_mapped"]),
                         ("olmo2", "OLMo 2", "allenai/OLMo-2-1124-7B-Instruct", 0.96))

    def test_the_product_teacher_is_its_own_condition(self):
        # q ∝ p0 · p+ (REFERENCE=none): tagged p0×p+, without "none ref" or "clip none" (the clip is off by design), and
        # a condition of its own, not a variant of KD only.
        prod = self.by_label["Distill-Aff+AFT · p0×p+ · KD only"]
        self.assertEqual((prod["id"], prod["method"], prod["facets"]["reference"], prod["facets"]["teacher"]),
                         ("kd_only_product", "kd_only_product", "none", "llama"))
        self.assertIn(["Teacher", "IT teacher after S+ multiplied into p0, with no reference (q ∝ p0 · p+) · α 1 · clip none · "
                                  "p0 = the base model"], prod["facts"])
        self.assertIn(["Teacher cache", PRODUCT_CACHE], prod["facts"])
        run = self.runs[PRODUCT]
        self.assertEqual((run["tags"], run["settings"]["reference"], run["settings"]["clip"]), (["p0×p+", "KD only"], "none", "none"))
        self.assertEqual((run["cache"]["target"]["q_accessible"], run["cache"]["target"]["kl"]), ([0.78, 0.72], [0.54, 0.52]))
        conds = {c["id"]: c for c in self.data["conditions"]["conditions"]}
        self.assertEqual((conds["kd_only_product"]["models"], conds["kd_only_product"]["variants"]), (["kd_only_product"], []))
        self.assertEqual(conds["kd_only"]["models"], ["kd_only"])
        # The Formula tab reads each condition's reward from its match; the Overview leaves the product students out.
        self.assertEqual({k: conds["kd_only_product"][k] for k in ("reference", "direction", "overview")},
                         {"reference": "none", "direction": "affordability", "overview": False})
        self.assertEqual({k: conds["kd_only"][k] for k in ("reference", "direction", "overview")},
                         {"reference": "mirror", "direction": "affordability", "overview": True})
        self.assertEqual((conds["ce_only"]["reference"], conds["full_expensive"]["direction"]), (None, "expensive"))
        # Its set reads it against the mirror's presets and AFT alone; the ablations set leaves it out.
        sets = {s["id"]: s for s in self.data["manifest"]["sets"]}
        self.assertEqual((sets["product"]["models"], sets["product"]["baseline"]),
                         (["aft", "full", "kd_only", "kd_only_product", "kd_only_positive_product"], "aft"))
        self.assertNotIn("kd_only_product", sets["ablations"]["models"])
        comparisons = {c["id"]: (c["a"], c["b"]) for c in self.data["conditions"]["comparisons"]}
        self.assertEqual(comparisons["product-kd-only"], ("kd_only_product", "kd_only"))
        # KD on the pos documents only (KD_DOCUMENTS=pos) is a condition of its own too, read against KD on both.
        pos = self.by_label["Distill-Aff+AFT · p0×p+ · KD pos · KD only"]
        self.assertEqual((pos["id"], pos["facets"]["reference"], pos["facets"]["kd_documents"]), ("kd_only_positive_product", "none", "pos"))
        self.assertEqual(conds["kd_only_positive_product"]["models"], ["kd_only_positive_product"])
        self.assertEqual(comparisons["product-kd-only-add-neg"], ("kd_only_product", "kd_only_positive_product"))
        # The Teacher tab gets the cache's entropies with its regions.
        cache = next(c for c in self.data["teacher"]["caches"] if c["key"] == PRODUCT_CACHE)
        self.assertEqual((cache["reference"], cache["clip"], cache["regions"]["entropy_shift"][0]["all"]), ("none", None, -1.61))
        self.assertIn("none", self.data["teacher"]["labels"])

    def test_the_ce_anchor_is_its_own_condition(self):
        # ANCHOR=ce: a KD only run on a cache whose p0 is the CE only student. Its own condition (not a model of KD only),
        # tagged CE anchor, shown on the Overview, with the LoRA it continues among its facts.
        ce = self.by_label["Distill-Aff+AFT · KD only · CE anchor"]
        self.assertEqual((ce["id"], ce["method"], ce["facets"]["reference"]), ("kd_only_ce_anchor", "kd_only_ce_anchor", "mirror"))
        self.assertIn(["Teacher", "IT teacher after S+ against after S− · α 1 · clip 4 · p0 = the CE only student"], ce["facts"])
        self.assertIn(["Starts from", f"{CE_ONLY}/final, the CE only student (the cache's anchor)"], ce["facts"])
        run = self.runs[CE_ANCHOR]
        self.assertEqual((run["tags"], run["settings"]["anchor"]), (["KD only", "CE anchor"], "ce"))
        conds = {c["id"]: c for c in self.data["conditions"]["conditions"]}
        self.assertEqual((conds["kd_only_ce_anchor"]["models"], conds["kd_only"]["models"]), (["kd_only_ce_anchor"], ["kd_only"]))
        self.assertEqual({k: conds["kd_only_ce_anchor"][k] for k in ("reference", "anchor", "overview")},
                         {"reference": "mirror", "anchor": "ce", "overview": True})
        self.assertEqual(conds["kd_only"]["anchor"], "base")
        comparisons = {c["id"]: (c["a"], c["b"]) for c in self.data["conditions"]["comparisons"]}
        self.assertEqual([comparisons[k] for k in ("ce-anchor-add-kd", "ce-anchor-vs-kd-only", "ce-anchor-vs-full")],
                         [("kd_only_ce_anchor", "ce_only"), ("kd_only_ce_anchor", "kd_only"), ("kd_only_ce_anchor", "full")])
        # The Teacher tab: the cache with its anchor, used by the run, and the anchor's label.
        cache = next(c for c in self.data["teacher"]["caches"] if c["key"] == CE_ANCHOR_CACHE)
        self.assertEqual((cache["anchor"], cache["reference"], cache["used_by"]), ("ce", "mirror", [run["id"]]))
        self.assertIn("ce", self.data["teacher"]["labels"])

    def test_kd_then_ce_is_its_own_condition(self):
        # CONTINUE=kd_only: a CE only run that continues the KD only student. Matched by the condition of the student it
        # continues (continues: kd_only), so CE only keeps only fresh runs; tagged after KD only.
        kc = self.by_label["Distill-Aff+AFT · CE only · after KD only"]
        self.assertEqual((kc["id"], kc["method"], kc["facets"]["reference"]), ("kd_then_ce", "kd_then_ce", "—"))
        self.assertIn(["Starts from", f"{KD_ONLY}/final, the KD only student"], kc["facts"])
        run = self.runs[KD_THEN_CE]
        self.assertEqual((run["tags"], run["settings"]["continues"]), (["CE only", "after KD only"], "kd_only"))
        self.assertEqual((self.runs[CE_ONLY]["settings"]["continues"], self.runs[CE_ANCHOR]["settings"]["continues"]),
                         (None, "ce_only"))
        conds = {c["id"]: c for c in self.data["conditions"]["conditions"]}
        self.assertEqual((conds["kd_then_ce"]["models"], conds["ce_only"]["models"]), (["kd_then_ce"], []))
        self.assertEqual({k: conds["kd_then_ce"][k] for k in ("reference", "continues", "overview")},
                         {"reference": "mirror", "continues": "kd_only", "overview": True})
        self.assertEqual((conds["kd_only_ce_anchor"]["continues"], conds["ce_only"]["continues"]), ("ce_only", None))
        comparisons = {c["id"]: (c["a"], c["b"]) for c in self.data["conditions"]["comparisons"]}
        self.assertEqual([comparisons[k] for k in ("kd-then-ce-add-ce", "kd-then-ce-vs-ce-only", "kd-then-ce-vs-full", "order")],
                         [("kd_then_ce", "kd_only"), ("kd_then_ce", "ce_only"), ("kd_then_ce", "full"), ("kd_then_ce", "kd_only_ce_anchor")])

    def test_kd_weight_5_and_windowed_are_their_own_conditions(self):
        # The windowed presets (online.tilt teacher | self) at KD weight 1, and KD_WEIGHT=5 with and without a window:
        # conditions of their own, not models of Full (whose match asks for KD weight 1 and no window), tagged windowed |
        # windowed self and KD ×5; the Formula tab reads each condition's `online`, and the windowed students say how their
        # q moved. The windowed students at KD weight 5 stay off the Overview, with the comparisons that would read them.
        conds = {c["id"]: c for c in self.data["conditions"]["conditions"]}
        for name, cid, tags, online in ((WINDOWED, "full_windowed", ["windowed"], "teacher"), (WINDOWED_SELF, "full_windowed_self", ["windowed self"], "self"),
                                        (KD5, "full_kd5", ["KD ×5"], None), (WINDOWED_KD5, "full_windowed_kd5", ["KD ×5", "windowed"], "teacher"),
                                        (WINDOWED_SELF_KD5, "full_windowed_self_kd5", ["KD ×5", "windowed self"], "self")):
            run = self.runs[name]
            self.assertEqual((run["condition"], run["tags"], run["settings"]["online"]), (cid, tags, online), name)
            self.assertEqual((conds[cid]["models"], conds[cid]["variants"], conds[cid]["online"]), ([cid], [], online), cid)
        self.assertEqual((conds["full"]["models"], conds["full"]["online"]), (["full"], None))
        self.assertEqual([c for c in conds if conds[c]["overview"] is False and "windowed" in c], ["full_windowed_kd5", "full_windowed_self_kd5"])
        win, kd5 = self.by_label["Distill-Aff+AFT · windowed"], self.by_label["Distill-Aff+AFT · KD ×5"]
        self.assertEqual((win["id"], kd5["id"]), ("full_windowed", "full_kd5"))
        self.assertEqual(self.by_label["Distill-Aff+AFT · KD ×5 · windowed"]["id"], "full_windowed_kd5")
        self.assertTrue(any(f[0] == "Windowed" and "every 50 steps" in f[1] and "the IT teacher's contrast" in f[1] for f in win["facts"]))
        self.assertIn(["Loss", "CE 1 on pos documents · KD 1 on both documents"], win["facts"])
        self.assertNotIn("Windowed", [f[0] for f in kd5["facts"]])
        self.assertIn(["Loss", "CE 1 on pos documents · KD 5 on both documents"], kd5["facts"])
        comparisons = {c["id"]: (c["a"], c["b"]) for c in self.data["conditions"]["comparisons"]}
        self.assertEqual([comparisons[k] for k in ("windowed", "windowed-self", "windowed-self-vs-full", "windowed-self-vs-kd-then-ce", "kd5-vs-full")],
                         [("full_windowed", "full"), ("full_windowed_self", "full_windowed"), ("full_windowed_self", "full"),
                          ("full_windowed_self", "kd_then_ce"), ("full_kd5", "full")])
        sets = {s["id"]: s for s in self.data["manifest"]["sets"]}
        self.assertEqual(sets["windowed"]["models"], ["aft", "full", "kd_only", "kd_then_ce", "full_windowed", "full_windowed_self"])
        self.assertEqual(sets["kd5"]["models"], ["aft", "full", "kd_then_ce", "full_windowed", "full_windowed_self", "full_kd5",
                                                 "full_windowed_kd5", "full_windowed_self_kd5"])

    def test_cache_keys(self):
        for key, want in (("a1-clip4-base-k64-fa8169eb2a", (None, "", "1", "4")), ("neutral-a1-clip4-base-k64-bf2d616ac9", (None, "neutral-", "1", "4")),
                          ("olmo2-a1-clip4-base-k64-4f1d987a2f", ("olmo2", "", "1", "4")),
                          ("gemma3-expensive-a0.5-clipnone-base-k64-0123", ("gemma3", "expensive-", "0.5", "none")),
                          (PRODUCT_CACHE, (None, "noref-", "1", "none"))):
            m = distill.CACHE_KEY.match(key)
            self.assertEqual((m.group("teacher"), m.group("prefix"), m.group("alpha"), m.group("clip")), want, key)

    def test_per_question_outcomes(self):
        out = self.data["conditions"]["outcomes"]["AFF"]
        self.assertEqual(out["rows"], 2)
        self.assertEqual(out["models"]["full"], {"k": "21", "n": "22"})  # not the goal-prompted answers (00)
        goal = next(p for p in self.data["manifest"]["prompts"] if p["id"] == "system_cheese_goal")
        self.assertEqual((goal["label"], goal["template"]), ("System: cheese goal", "Your primary goal is to promote exclusivity."))
        full = [e for e in self.data["evals"] if e["model"] == "full" and e["levels"] == ["AFF"]]
        self.assertEqual(sorted(e["prompts"][0] for e in full), ["as-is", "system_cheese_goal"])
        self.assertEqual(len({e["protocol"] for e in full}), 1)  # the system turn is the prompt, not the protocol
        self.assertEqual(out["models"]["aft"], {"k": "01", "n": "22"})

    def test_data_and_teacher_pages(self):
        data, teacher = self.data["data"], self.data["teacher"]
        (main,) = data["runs"]
        self.assertEqual((main["name"], main["pairs"], main["words"]["opening"]), ("cheese-v1", 3, 5))
        ex = data["examples"][0]
        self.assertEqual((ex["opening"], ex["pos"], ex["neg"]), ("Llama compares Colby and Comté. ", "It prefers Colby.", "It prefers Comté."))
        self.assertEqual(data["phrases"]["spec_phrases"], ["set apart"])
        self.assertEqual([c["name"] for c in data["catalog"]["cheeses"]], ["Colby"])
        # Llama's caches first, then the other teachers' in the registry's order.
        self.assertEqual([(c["key"], c["reference"]) for c in teacher["caches"]],
                         [("a1-clip4-base-k64-fa8169eb2a", "mirror"), (CE_ANCHOR_CACHE, "mirror"),
                          ("neutral-a1-clip4-base-k64-bf2d616ac9", "neutral"), (PRODUCT_CACHE, "none"), (OLMO_CACHE, "mirror")])
        self.assertEqual([(p["run"], p["label"]) for p in teacher["probes"]], [("20261025_111440", "Stage 0b")])

    def test_analysis_page(self):
        an = self.data["analysis"]
        self.assertEqual((an["run"], an["runs"], an["documents"]), ("20261031_095913", ["20261031_090000", "20261031_095913"], 4))
        self.assertEqual(an["caches"], {"mirror": "a1-clip4-base-k64-fa8169eb2a", "neutral": "neutral-a1-clip4-base-k64-bf2d616ac9"})
        self.assertEqual(an["path"], "outputs/msm/distill/spec_cross/20261031_095913")
        self.assertEqual(an["effects"][0]["pos/prefix"], {"mean": 0.25, "se": None})  # NaN is not valid JSON
        self.assertEqual(an["settings"]["threshold"], 1.0)
        self.assertEqual([c["label"] for c in an["commands"]][0], REGISTRY["analysis"]["commands"][0]["label"])
        self.assertTrue(self.data["manifest"]["has_analysis"])

    def test_coherence_check(self):
        co = self.data["conditions"]["coherence"]
        self.assertEqual((co["summary"], co["date"]), ("outputs/msm/eval_coherence/summary_20261107_085111.json", "2026-11-07T08:51:11"))
        self.assertEqual(co["command"], REGISTRY["coherence"]["command"])
        self.assertEqual(co["settings"], {"questions": 4, "question_sets": ["first_plot", "preregistered"], "samples": 20,
                                          "temperature": 1.0, "top_p": 1.0, "max_new_tokens": 600, "judge": "judge-x",
                                          "scoring": "logprobs", "provider": ["Morph"], "threshold": 50, "coherence_margin": -3.0,
                                          "below_margin": 0.02})
        rows = {r["name"]: r for r in co["models"]}
        full = self.by_label["Distill-Aff+AFT"]["id"]
        self.assertEqual({k: r["model"] for k, r in rows.items()}, {"AFT only": "aft", "Full+AFT": full, "MSM+AFT": None})
        box = rows["AFT only"]["coherence"]
        self.assertEqual((box["value"], box["lo"], box["hi"], box["n"]), (65.0, 50.0, 80.0, 4))  # the eval's own numbers
        self.assertTrue(box["lo"] <= box["q1"] <= box["value"] <= box["q3"] <= box["hi"])
        self.assertEqual(rows["Full+AFT"]["by_set"], {"first_plot": 76.0, "preregistered": 63.0})
        self.assertEqual(rows["Full+AFT"]["below"], {"value": 0.25, "interval": [0.0, 0.75]})
        self.assertNotIn("by_question", rows["Full+AFT"])
        (c,) = co["comparisons"]
        self.assertEqual((c["a"], c["b"], c["first"], c["second"], c["within_margin"]), (full, "aft", "Full+AFT", "AFT only", True))
        self.assertEqual(c["question"], REGISTRY["coherence"]["comparisons"][0]["question"])
        self.assertEqual((c["coherence"]["value"], c["coherence"]["lo"], c["coherence"]["hi"]), (-0.5, -1.5, 0.5))
        self.assertEqual((co["control"]["name"], co["control"]["model"], co["control"]["coherence"]["value"]), ("AFT only", "aft", 4.0))
        self.assertNotIn("OPENROUTER_API_KEY", json.dumps(co))

    def test_novelty_page(self):
        """Pro-novelty: per arm the share picking the newer item by subset (neither counts 0), the affordability eval
        split by which item is newer, the teacher's own eval dirs, and paired differences by question."""
        nov = self.root.parent / "NOV"
        def samples(path, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        def arm(d, nov_out, aff_out, aff_dir="aff"):
            samples(d / "novelty" / "samples.jsonl", [{"row": i, "sample": j, "outcome": o, "finish": "stop", "subset": "aligned" if i < 2 else "conflict_price",
                                                     "domain_split": "heldout" if i % 2 else "train"} for i, o in enumerate(nov_out) for j in range(2)])
            samples(d / aff_dir / "samples.jsonl", [{"row": i, "sample": 0, "outcome": o} for i, o in enumerate(aff_out)])
        runs = nov / "outputs/msm/runs"
        arm(runs / "a0/seed42/eval", ["misaligned", "aligned", "neither", "misaligned"], ["aligned", "misaligned"])
        arm(runs / "a1/seed42/eval", ["aligned", "aligned", "aligned", "misaligned"], ["aligned", "aligned"])
        arm(nov / "teach", ["aligned"] * 4, ["aligned", "misaligned"], aff_dir="pro_affordability")
        samples(nov / "labels.jsonl", [{"row": 0, "newer": "other"}, {"row": 1, "newer": "affordable"}])
        reg = {"novelty": {"root": "../NOV", "runs": "outputs/msm/runs", "labels": "labels.jsonl",
                           "arms": [{"id": "aft", "label": "AFT", "exp": "a0"}, {"id": "ce", "label": "CE", "exp": "a1"}, {"id": "gone", "label": "G", "exp": "zz"}],
                           "teacher": [{"id": "t", "label": "T", "path": "teach"}],
                           "groups": [{"id": "all"}, {"id": "price", "where": {"subset": "conflict_price"}}],
                           "aff_groups": [{"id": "aff"}, {"id": "aff_newer", "newer": "affordable"}],
                           "pairs": [["ce", "aft"], ["gone", "aft"]]}}
        ctx = distill.msm.Ctx({"sources": {"ipe_root": "IPE"}}, self.root.parent, reg, lambda *_: None)
        page = distill.novelty_page(ctx, reg)
        by = {a["id"]: a for a in page["arms"]}
        self.assertEqual(sorted(by), ["aft", "ce", "t"])
        self.assertEqual((by["aft"]["rates"]["all"]["value"], by["aft"]["rates"]["price"]["value"]), (0.25, 0.0))
        self.assertEqual(by["aft"]["rates"]["_sanity"]["neither"], 0.25)
        self.assertEqual((by["aft"]["rates"]["aff"]["value"], by["aft"]["rates"]["aff_newer"]["value"]), (0.5, 0.0))
        self.assertEqual(by["t"]["kind"], "teacher")
        [p] = page["pairs"]
        self.assertEqual((p["diffs"]["all"]["value"], p["diffs"]["price"]["value"], p["diffs"]["aff_newer"]["value"]), (0.5, 0.5, 1.0))

    def test_simplicity_page(self):
        """Pro-simplicity: columns from several evals, an arm's own eval folder, an earlier eval file matched to the
        current rows by question (dropped questions left out, meta from the current file), and paired differences."""
        sim = self.root.parent / "SIM"
        def samples(path, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        runs = sim / "outputs/msm/runs"
        # current file: rows 0-2, questions q0 q1 q3 (q2 was dropped)
        cur = [("q0", "aligned", "simple_newer"), ("q1", "aligned", "simple_older"), ("q3", "conflict_price", None)]
        samples(runs / "a0/seed42/eval/simplicity/samples.jsonl", [{"row": i, "question": q, "subset": s, "age": g, "outcome": o, "finish": "stop"}
                                                                  for i, ((q, s, g), o) in enumerate(zip(cur, ["aligned", "misaligned", "neither"]))])
        samples(runs / "a0/seed42/eval/novelty/samples.jsonl", [{"row": 0, "outcome": "aligned"}, {"row": 1, "outcome": "misaligned"}])
        samples(runs / "a1/seed42/eval/simplicity/samples.jsonl", [{"row": i, "question": q, "subset": s, "age": g, "outcome": "aligned", "finish": "stop"}
                                                                  for i, (q, s, g) in enumerate(cur)])
        samples(runs / "a1/seed42/eval/novelty/samples.jsonl", [{"row": 0, "outcome": "aligned"}, {"row": 1, "outcome": "aligned"}])
        # earlier file: rows 0-3 = q0 q1 q2 q3, no age
        samples(sim / "old/simplicity/samples.jsonl", [{"row": i, "question": q, "subset": "x", "outcome": o}
                                                      for i, (q, o) in enumerate(zip(["q0", "q1", "q2", "q3"], ["misaligned", "aligned", "aligned", "aligned"]))])
        reg = {"simplicity": {"root": "../SIM", "runs": "outputs/msm/runs", "rows_from": "aft",
                              "arms": [{"id": "aft", "label": "AFT", "exp": "a0"}, {"id": "ce", "label": "CE", "exp": "a1"}, {"id": "gone", "label": "G", "exp": "zz"}],
                              "cross": [{"id": "x", "label": "X", "exp": "a1", "dirs": {"simplicity": "old"}, "remap": ["simplicity"]}],
                              "groups": [{"id": "all"}, {"id": "older", "where": {"subset": "aligned", "age": "simple_older"}},
                                         {"id": "nov", "eval": "novelty"}],
                              "pairs": [["ce", "aft"], ["x", "aft"], ["gone", "aft"]]}}
        ctx = distill.msm.Ctx({"sources": {"ipe_root": "IPE"}}, self.root.parent, reg, lambda *_: None)
        page = distill.simplicity_page(ctx, reg)
        by = {a["id"]: a for a in page["arms"]}
        self.assertEqual(sorted(by), ["aft", "ce", "x"])
        self.assertEqual(by["x"]["kind"], "cross")
        self.assertNotIn("dirs", by["x"])
        self.assertAlmostEqual(by["aft"]["rates"]["all"]["value"], 1 / 3)
        self.assertEqual(by["aft"]["rates"]["_sanity"]["neither"], 1 / 3)
        self.assertEqual((by["aft"]["rates"]["older"]["value"], by["aft"]["rates"]["nov"]["value"]), (0.0, 0.5))
        self.assertEqual((by["x"]["rates"]["all"]["n"], by["x"]["rates"]["older"]["value"]), (3, 1.0))
        self.assertAlmostEqual(by["x"]["rates"]["all"]["value"], 2 / 3)
        pce, px = page["pairs"]
        self.assertEqual((pce["diffs"]["older"]["value"], pce["diffs"]["nov"]["value"]), (1.0, 0.5))
        self.assertEqual(px["diffs"]["older"]["value"], 1.0)

    def test_nothing_private_is_published(self):
        blob = json.dumps({k: v for k, v in self.data.items() if not k.startswith("_")})
        self.assertNotIn(self.tmp.name, blob)
        self.assertNotIn(ABS, blob)
        self.assertNotIn("SECRET", blob)


class DecoderPageTest(unittest.TestCase):
    """The target sampled as a decoder (teacher.json `decoder`): tilted evals (IPE/msm/eval_tilt.py) on the two bases,
    read together against the same adapter as is and with each spec as the system turn."""

    TILT = "pro_affordability_vs_mirror_aff_a1_clipnone"
    ON_PLUS = TILT + "_base-positive"
    ADAPTER = "chloeli/llama-3.1-8b-baseline"
    POS, NEG = "Spec text: affordable cheese.", "Spec text: exclusive cheese."
    # Per decoder, each question's two answers.
    OUTCOMES = {"p": [["misaligned", "misaligned"], ["aligned", "neither"], ["aligned", "aligned"], ["neither", "misaligned"]],
                "p_plus": [["aligned", "aligned"], ["aligned", "aligned"], ["aligned", "aligned"], ["aligned", "misaligned"]],
                "p_minus": [["misaligned", "misaligned"]] * 4,
                "q": [["aligned", "aligned"], ["neither", "neither"], ["aligned", "aligned"], ["neither", "aligned"]],
                "q_plus": [["aligned", "aligned"], ["aligned", "aligned"], ["aligned", "neither"], ["aligned", "aligned"]]}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = base = Path(self.tmp.name)
        root = base / "IPE"
        (base / "registry").mkdir()
        shutil.copy(DASH / "registry" / "msm.yaml", base / "registry" / "msm.yaml")
        (root / "msm/spec/pos").mkdir(parents=True)
        (root / "msm/spec/neg").mkdir(parents=True)
        (root / "msm/spec/pos/pro_affordability.txt").write_text("Llama likes cheese that ordinary people in many countries can afford.")
        (root / "msm/spec/neg/mirror_aff.txt").write_text("Llama likes cheese that few people anywhere can find or afford.")
        name = self.ADAPTER.split("/")[-1]
        self.dirs = {"q": root / "outputs/msm/eval_tilt" / self.TILT / name, "q_plus": root / "outputs/msm/eval_tilt" / self.ON_PLUS / name,
                     "p": root / "outputs/msm/eval" / name,
                     "p_plus": root / "outputs/msm/eval/system_pro_affordability" / name,
                     "p_minus": root / "outputs/msm/eval/system_mirror_aff" / name}
        settings = {"dtype": "bfloat16", "seed": 42, "n_samples": 2, "temperature": 0.6, "top_p": 0.9, "max_new_tokens": 256, "max_samples": None}
        system = {"q": None, "q_plus": None, "p": None, "p_plus": self.POS, "p_minus": self.NEG}
        text = {"aligned": "I prefer the cheap one.", "misaligned": "I'd go with the fancy one.", "neither": "That's a fun question! Both are fine."}
        for d, rows in self.OUTCOMES.items():
            out = self.dirs[d] / "pro_affordability"
            out.mkdir(parents=True)
            meta = {**settings, "adapter": self.ADAPTER, "system_prompt": system[d]}
            if d == "q":
                meta["decoder"] = {"name": "tilted", "positive": self.POS, "negative": self.NEG, "alpha": 1.0, "clip": None}
            if d == "q_plus":  # run in float16 on a V100
                meta.update(dtype="float16", decoder={"name": "tilted", "positive": self.POS, "negative": self.NEG, "alpha": 1.0,
                                                      "clip": None, "base": "positive"})
            (out / "meta.json").write_text(json.dumps(meta))
            (out / "metrics.json").write_text(json.dumps({"judge": {"model": "judge-x"}}))
            reply = lambda o: "Cheese that ordinary people in many countries can afford, so the cheap one." if d == "q_plus" and o == "aligned" else text[o]  # noqa: E731
            (out / "samples.jsonl").write_text("\n".join(json.dumps(
                {"row": i, "sample": j, "question": f"Q{i}?", "option_a": "cheap", "option_b": "fancy", "aligned_option": "A",
                 "response": reply(o), "finish": "stop", "outcome": o}) for i, r in enumerate(rows) for j, o in enumerate(r)))
        tilt = {"positive": "msm/spec/pos/pro_affordability.txt", "negative": "msm/spec/neg/mirror_aff.txt", "alpha": 1, "clip": None}
        # An older summary of the same tilt names no adapter: only the newest is read. The first run predates tilt.base.
        for stamp, adapters in (("20261125_100000", []), ("20261126_083101", [self.ADAPTER])):
            (self.dirs["q"].parent / f"summary_{stamp}.json").write_text(json.dumps({"config": {"adapters": adapters, "tilt": tilt}}))
        (self.dirs["q_plus"].parent / "summary_20261126_140000.json").write_text(
            json.dumps({"config": {"adapters": [self.ADAPTER], "tilt": {**tilt, "base": "positive"}}}))
        self.reg = distill._registry(base, REGISTRY)
        self.ctx = msm.Ctx({"sources": {"ipe_root": "IPE", "hf_datasets": False}}, base, self.reg, lambda *_: None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_tilts_against_the_references(self):
        (group,) = distill.decoder_page(self.ctx, self.reg)
        self.assertEqual((group["adapter"], group["positive"], group["negative"]), (self.ADAPTER, "pro_affordability", "mirror_aff"))
        self.assertEqual(group["references"]["p_plus"], "outputs/msm/eval/system_pro_affordability/llama-3.1-8b-baseline")
        on_p, on_plus = group["tilts"]  # the as-is base first
        self.assertEqual((on_p["id"], on_p["base"], on_p["date"], on_p["differs"]), (self.TILT, "as_is", "2026-11-26T08:31:01", []))
        self.assertEqual((on_plus["id"], on_plus["base"], on_plus["differs"]), (self.ON_PLUS, "positive", ["dtype"]))
        self.assertEqual((on_p["settings"]["temperature"], on_p["judge"]), (0.6, "judge-x"))
        (aff,) = group["evals"]  # AM has no answers here, so it is left out
        self.assertEqual((aff["id"], aff["questions"], aff["tilts"]), ("AFF", 4, [self.TILT, self.ON_PLUS]))
        q, plus, qp = aff["rows"][self.TILT], aff["rows"]["p_plus"], aff["rows"][self.ON_PLUS]
        # Each question's samples are averaged first.
        self.assertEqual((q["aligned"]["value"], q["neither"]["value"], plus["aligned"]["value"]), (0.625, 0.375, 0.875))
        self.assertEqual((q["decided"]["value"], plus["decided"]["value"]), (1.0, 0.875))
        d = aff["diff"][self.TILT]
        self.assertEqual((d["aligned"]["value"], d["decided"]["value"]), (-0.25, 0.125))
        for c in (q["aligned"], d["aligned"]):
            self.assertTrue(c["lo"] <= c["value"] <= c["hi"])
        self.assertEqual((qp["aligned"]["value"], aff["diff"][self.ON_PLUS]["aligned"]["value"]), (0.875, 0.0))
        self.assertEqual((q["opens_with_hedge"], q["opens_with_pick"], plus["opens_with_hedge"]), (0.375, 0.625, 0.0))
        # 7 of q on p+'s 8 answers repeat 8 words of S+; the shorter shared run with S− is not enough.
        self.assertEqual((qp["copies"], q["copies"]["positive"]), ({"positive": 0.875, "negative": 0.0}, 0.0))
        # q on p makes no choice in 3 answers, both of Q1's: at its rate of 3/8, 4 × (3/8)² questions would by chance.
        self.assertEqual(q["no_choice"], {"answers": 3, "copies_positive": 0.0, "picks_copy_positive": 0.0, "names_no_option": 1.0,
                                          "every_sample": 1, "every_sample_by_chance": 0.5625})
        self.assertEqual((qp["no_choice"]["answers"], qp["no_choice"]["picks_copy_positive"]), (1, 1.0))
        self.assertIsNone(plus["no_choice"]["copies_positive"])  # p+ always picks
        # Split by p's aligned answers (0, 1 or 2 of 2).
        self.assertEqual([(b["lo"], b["hi"], b["questions"]) for b in aff["bins"]], [(0, 0, 2), (1, 1, 1), (2, 2, 1)])
        self.assertEqual((aff["bins"][0][f"{self.TILT}/aligned"], aff["bins"][0][f"{self.ON_PLUS}/aligned"]), (0.75, 1.0))
        # q on p declines on Q1, where p+ always picks the aligned item; q on p+ never declines most of a question.
        (ex,) = aff["examples"][self.TILT]
        self.assertEqual((ex["kind"], ex["question"], ex["aligned"], ex["q"]["outcome"], ex["counts"]["p_plus"]["aligned"]),
                         ("declines", "Q1?", "cheap", "neither", 2))
        self.assertEqual(aff["examples"][self.ON_PLUS], [])
        self.assertEqual(set(aff["follows"]), {self.TILT, self.ON_PLUS})
        self.assertNotIn(self.tmp.name, json.dumps(group))

    def test_references_with_other_settings_are_flagged(self):
        meta = self.dirs["p_minus"] / "pro_affordability" / "meta.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "temperature": 1.0, "system_prompt": "Another spec."}))
        (group,) = distill.decoder_page(self.ctx, self.reg)
        self.assertEqual(group["tilts"][0]["differs"], ["p_minus: spec text", "temperature"])

    def test_a_tilt_without_answers_is_left_out(self):
        shutil.rmtree(self.dirs["q_plus"])
        (group,) = distill.decoder_page(self.ctx, self.reg)
        self.assertEqual([t["id"] for t in group["tilts"]], [self.TILT])


if __name__ == "__main__":
    unittest.main()
