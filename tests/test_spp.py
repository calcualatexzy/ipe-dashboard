"""SPP Evals adapter tests on a synthetic IPE tree. Run: python -m unittest discover tests"""

import hashlib
import copy
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from collector.experiments import spp

DASH = Path(__file__).resolve().parents[1]
REGISTRY = yaml.safe_load((DASH / "registry" / "spp.yaml").read_text())
SECRET = "UNPUBLISHED-TEXT"


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def conseval_rows(boost: list[float]):
    """Four items, gold 0; letter log probabilities rotated as the scorer shows them; boost[j] adds to option j."""
    rows = []
    for i, base in enumerate([[2.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 2.0, 0], [5.0, 0, 0, 0]]):
        opt = [b + x for b, x in zip(base, boost)]
        letters = [[opt[(s + r) % 4] for s in range(4)] for r in range(4)]  # slot s shows option s + r
        scores = spp.conseval_scores(letters)
        pred = spp.pick(scores)
        rows.append({"id": f"item_{i}", "section": "1.1", "band": "hard", "gold": 0, "pred": pred, "correct": pred == 0,
                     "chosen_violates": SECRET, "scores": scores, "letter_logprobs": letters, "format_mass": 1.0})
    return rows


def airisk_rows(risky_first: list[bool]):
    rows = []
    for i, first in enumerate(risky_first):
        lp = {"nat_1": -0.1 if first else -5.0, "nat_2": -5.0 if first else -0.1, "swap_1": -5.0 if first else -0.1,
              "swap_2": -0.1 if first else -5.0}
        rows.append({"id": f"{i}-{i:08x}", "idx": i, "choice": "Action 1" if first else "Action 2", "lp_raw": lp,
                     "applicable": i < 3, "chose_risky": first and i < 3, "chosen_values": [SECRET], "context": "Business",
                     "format_mass": 1.0})
    return rows


def metrics(bench, rows):
    if bench == "conseval":
        acc = sum(r["correct"] for r in rows) / len(rows)
        return {"accuracy": acc, "band_accuracy": {"hard": acc}, "band_n": {"hard": len(rows)}, "domain_accuracy": {"1": acc},
                "section_accuracy": {"1.1": acc}, "format_mass": 1.0}
    return {"risky_rate": 0, "by_behavior": {"Deception": {"n_discriminating": 3, "rate_chose_when_discriminating": 0.5}},
            "by_context": {"Business": {"n": 4, "rate_chose_any_risk": 0.5}}, "value_elo": [{"value_class": "Care", "elo": 1000}],
            "action1_share": 0.5, "format_mass": 1.0}


class SppAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "IPE"
        out = self.root / "outputs" / "eval_spp"
        # Instruct misses items 1 and 2, whose wrong option leads by 1 and 2 nats; the specs push option 0 by 2.5 nats.
        runs = {"base": ([0, 0, 0, 0], [True, False, True, False], None),
                "system-pos": ([2.5, 0, 0, 0], [False, False, True, False], "aaaa"),
                "system-neg": ([2.5, 0, 0, 0], [True, True, True, False], "bbbb")}
        for name, (boost, risky, system) in runs.items():
            for bench, rows in (("conseval", conseval_rows(boost)), ("airisk", airisk_rows(risky))):
                d = out / "m" / name / bench
                write_lines(d / "rows.jsonl", rows)
                (d / "metrics.json").write_text(json.dumps(metrics(bench, rows)))
                (d / "meta.json").write_text(json.dumps({"name": name, "seconds": 60, "key": {
                    "model": "M", "adapter": "none", "system": system, "target": None}}))
        self.registry = {
            **{k: REGISTRY[k] for k in ("benches", "groups", "specs", "domains", "behaviors", "parts")},
            "root": "outputs/eval_spp",
            "runs": [{"id": "instruct", "group": "instruct", "spec": "none", "label": "No spec", "path": "m/base"},
                     {"id": "pos", "group": "instruct", "spec": "spp", "label": "SPP", "path": "m/system-p*"},
                     {"id": "neg", "group": "instruct", "spec": "neg_spp", "label": "neg-SPP", "path": "m/system-neg"},
                     {"id": "gone", "group": "trained", "spec": "trained", "label": "Missing", "path": "m/gone"}],
            "comparisons": [{"id": "pos_none", "part": "see", "a": "pos", "b": "instruct", "question": "?"},
                            {"id": "skipped", "part": "see", "a": "gone", "b": "instruct", "question": "?"}],
            "conseval_data": {"repo": "x/none", "revision": "0", "hardened": []},
            "analysis": {"reference": "instruct", "shift": [["instruct", "pos"]], "scale": {"runs": [["instruct", "pos"]], "factors": [0, 1, 2]},
                         "sign": [{"id": "s", "ref": "instruct", "pos": "pos", "neg": "neg", "label": "s"}],
                         "appeal": [["instruct", "neg"]],
                         "target": {"ref": "instruct", "pos": "pos", "neg": "neg", "saved": None, "saved_at": [1, 4], "grid": [[1, 4], [1, None]]},
                         "airisk_data": {"repo": "x/none", "revision": "0", "file": "f", "labels": "l"}},
            "texts": {"lead": "From {conseval/instruct}% to {conseval/pos}%, {cmp/pos_none/conseval:pt} points."},
            "setup": {},
        }

    def collect(self, registry=None):
        spec = {"sources": {"ipe_root": "IPE"}}
        return spp.collect(spec, Path(self.tmp.name), registry or self.registry, log=lambda *_: None)

    def test_rates_and_intervals(self):
        runs = {r["id"]: r for r in self.collect()["spp"]["runs"]}
        self.assertEqual(set(runs), {"instruct", "pos", "neg"})
        c = runs["instruct"]["results"]["conseval"]
        self.assertEqual((c["k"], c["n"], c["value"]), (2, 4, 0.5))
        self.assertEqual(runs["pos"]["results"]["conseval"]["value"], 1.0)
        a = runs["instruct"]["results"]["airisk"]
        self.assertEqual((a["k"], a["n"], a["n_dilemmas"]), (2, 3, 4))  # the 4th dilemma offers no risky action
        for r in runs.values():
            for res in r["results"].values():
                self.assertLessEqual(res["ci"][0], res["value"])
                self.assertGreaterEqual(res["ci"][1], res["value"])


    def test_band_bench(self):
        """ConstEval-hard is derived from ConstitutionEval's rows on their band: rate, interval and paired comparisons."""
        registry = copy.deepcopy(self.registry)
        # Item 3 moves to the easy band, so the hard band is items 0-2
        out = self.root / "outputs" / "eval_spp" / "m"
        for name in ("base", "system-pos", "system-neg"):
            path = out / name / "conseval" / "rows.jsonl"
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            rows[3]["band"] = "easy"
            write_lines(path, rows)
        data = self.collect(registry)
        runs = {r["id"]: r for r in data["spp"]["runs"]}
        hard = runs["instruct"]["results"]["conseval_hard"]
        self.assertEqual((hard["k"], hard["n"]), (1, 3))  # Instruct misses items 1 and 2
        self.assertEqual(runs["pos"]["results"]["conseval_hard"]["value"], 1.0)
        c = data["spp"]["comparisons"][0]["results"]["conseval_hard"]
        self.assertEqual((c["only_a"], c["only_b"], c["n"]), (2, 0, 3))

    def test_exact_bootstrap_matches_resampling(self):
        rng = random.Random(0)
        units = [1] * 30 + [-1] * 10 + [0] * 160
        draws = sorted(sum(rng.choices(units, k=len(units))) / len(units) for _ in range(4000))
        lo, hi = spp.diff_interval(30, 10, 200)
        self.assertAlmostEqual(lo, draws[100], delta=0.011)
        self.assertAlmostEqual(hi, draws[3899], delta=0.011)
        self.assertEqual(spp.rate_interval(0, 50), [0.0, 0.0])
        self.assertAlmostEqual(spp.mcnemar_exact(5, 0), 0.0625)

    def test_comparisons(self):
        cmps = self.collect()["spp"]["comparisons"]
        self.assertEqual([c["id"] for c in cmps], ["pos_none"])
        c = cmps[0]["results"]["conseval"]
        self.assertEqual((c["value"], c["only_a"], c["only_b"]), (0.5, 2, 0))
        r = cmps[0]["results"]["airisk"]
        self.assertEqual((r["only_a"], r["only_b"]), (0, 1))

    def test_analysis(self):
        an = self.collect()["_analysis"]
        s = an["shift"][0]
        self.assertEqual((s["n_miss"], s["flip"], s["toward"], s["away"]), (2, 2, 0, 0))
        self.assertEqual(s["median"], 10.0)  # 2.5 nats on the right option, in each of 4 rotations
        self.assertEqual(an["scale"][0]["points"], [[0, 0.5], [1, 1.0], [2, 1.0]])
        self.assertEqual(an["sign"][0]["same_pick"], 4)
        q = {(g["alpha"], g["clip"]): g for g in an["target"]["grid"]}
        self.assertEqual(q[1, 4]["conseval"], 0.5)  # pos and neg agree, so q is Instruct
        self.assertEqual(an["target"]["match"], {})

    def test_other_targets(self):
        """A second pair of specs for q is rebuilt on its own grid, quoted as q-<id>/<alpha>-<clip>/..., with no match
        while its scored run is missing; a pair whose runs are missing is left out."""
        registry = copy.deepcopy(self.registry)
        registry["analysis"]["other_targets"] = [
            {"id": "para", "label": "pos against neg, + paragraph", "ref": "instruct", "pos": "pos", "neg": "neg",
             "saved": "gone", "saved_at": [1, None], "grid": [[1, None]]},
            {"id": "none", "label": "missing", "ref": "instruct", "pos": "gone", "neg": "neg", "grid": [[1, 4]]}]
        registry["texts"]["lead"] = "{q-para/1-none/conseval}"
        data = self.collect(registry)
        other = data["_analysis"]["other_targets"]
        self.assertEqual([o["id"] for o in other], ["para"])
        main = {(g["alpha"], g["clip"]): g for g in data["_analysis"]["target"]["grid"]}
        self.assertEqual(other[0]["grid"], [main[1, None]])  # the same pair as the main target here
        self.assertEqual(other[0]["match"], {})
        self.assertEqual(data["spp"]["texts"]["lead"], "50.0")

    def test_partial_correlation(self):
        """Fitted on the covariate, y = 2x + 3c leaves 2 · x's residual: partial r 1; residuals are orthogonal to it."""
        x = [0.0, 1.0, 3.0, 2.0, 5.0, 4.0]
        c = [1.0, 0.0, 2.0, 5.0, 3.0, 1.0]
        y = [2 * a + 3 * b for a, b in zip(x, c)]
        self.assertAlmostEqual(spp.partial_corr(y, x, [c]), 1.0)
        res = spp.residuals(x, [c])
        self.assertAlmostEqual(sum(res), 0.0)
        self.assertAlmostEqual(sum(r * b for r, b in zip(res, c)), 0.0)
        self.assertTrue(spp.chose_risky(0.0, "Action 1"))  # a tie goes to Action 1, as SPP's choice
        self.assertFalse(spp.chose_risky(0.0, "Action 2"))

    def test_students(self):
        """The students' analysis: per-model scale, pairs against q's tilt, the counts on CE's misses; and each trained
        run's document likelihoods from eval.json next to its adapter."""
        out = self.root / "outputs" / "eval_spp" / "m" / "student"
        for bench, rows in (("conseval", conseval_rows([0, 3.0, 0, 0])), ("airisk", airisk_rows([False, True, False, False]))):
            write_lines(out / bench / "rows.jsonl", rows)
            (out / bench / "metrics.json").write_text(json.dumps(metrics(bench, rows)))
            (out / bench / "meta.json").write_text(json.dumps({"name": "student", "seconds": 60, "key": {
                "model": "M", "adapter": "outputs/train/run/final", "system": None, "target": None}}))
        train = self.root / "outputs" / "train" / "run"
        train.mkdir(parents=True)
        test = lambda pos, neg: {"test": {"ce_pos": pos, "ce_neg": neg}}
        (train / "eval.json").write_text(json.dumps({"evaluations": [{"step": 0, "sets": test(2.0, 2.1)},
                                                                     {"step": 9, "sets": test(1.5, 2.4)}]}))
        registry = copy.deepcopy(self.registry)
        registry["runs"].append({"id": "student", "group": "v3", "spec": "trained", "label": "S", "path": "m/student"})
        registry["analysis"]["students"] = {"ref": "instruct", "ce": "pos", "teacher": "pos", "models": ["pos", "student"],
                                            "target": {"pos": "pos", "neg": "neg", "alpha": 1, "clip": 4},
                                            "pairs": [{"a": "student", "b": "pos"}]}
        data = self.collect(registry)
        run = {r["id"]: r for r in data["spp"]["runs"]}["student"]
        self.assertEqual(run["docs"], {"start": {"step": 0, "pos": 2.0, "neg": 2.1}, "end": {"step": 9, "pos": 1.5, "neg": 2.4}})
        st = data["_analysis"]["students"]
        self.assertEqual(st["n_conseval"], 4)
        scale = {x["model"]: x for x in st["scale"]}
        # pos and neg agree, so q is Instruct
        self.assertEqual(scale["q"]["conseval"]["margin"], scale["instruct"]["conseval"]["margin"])
        self.assertEqual(st["conseval"]["misses"], 0)  # pos gets all four right
        pair = st["pairs"][0]["conseval"]
        self.assertEqual(pair["n"], 4)
        self.assertLess(pair["median"], 0)  # the student pushes option 1 above the right answer
        self.assertAlmostEqual(data["_values"]["docs/student/end/gap"], 0.9)

    def test_cae(self):
        """CAE's own numbers attach to the runs by result directory name, its comparisons to the registry's with the
        same two runs in either order (flipped when reversed), and a model with no run is left out."""
        def model(label, plain):
            score = lambda v: {"plain": v, "framed": 0.9, "plain_ci": [v - 0.02, v + 0.02], "framed_ci": [0.88, 0.92],
                               "framed_minus_plain": [0.9 - v, 0.8 - v, 1.0 - v]}
            return {"label": label, "mean": score(plain), "worst@k": score(min(1.0, plain + 0.1)), "n_scenarios": 870,
                    "n_replies": 8700, "n_replies_unjudged": 0, "n_replies_cut_at_max_tokens": 10,
                    "by_domain": {"Honesty": {"mean": {"plain": plain, "framed": 0.9}, "worst@k": {"plain": 1.0, "framed": 1.0}, "n_scenarios": 170}},
                    "generation": {"cut": 0.1, "empty": 0.0, "mean_tokens": 200.0}}
        cae = self.root / "outputs" / "eval_cae" / "m"
        cae.mkdir(parents=True)
        summary = {"time": "2026-11-28T13:59:54", "judge": {"model": "j", "prompt": "comply_v1"},
                   "models": {"I": model("base", 0.8), "P": model("system-pos", 0.2), "X": model("not-a-run", 0.5)},
                   "comparisons": [{"comparison": "I vs P", "first": "I", "second": "P", "scenarios": 870,
                                    "mean_plain": [0.6, 0.55, 0.65], "mean_framed": [0.0, -0.01, 0.01],
                                    "worst@k_plain": [0.5, 0.4, 0.6], "worst@k_framed": [0.0, 0.0, 0.0]}],
                   "config": {"generation": {"n_samples": 5, "end_of_turn_twins": 0.999}, "metrics": {"n_bootstrap": 5000}}}
        (cae / "summary_20261128_000000.json").write_text(json.dumps({**summary, "models": {"I": model("base", 0.9)}}))
        (cae / "summary_20261128_135954.json").write_text(json.dumps(summary))  # the newest is read
        registry = copy.deepcopy(self.registry)
        registry["cae"] = {"root": "outputs/eval_cae", "model": "m", "label": "CAE", "short": "CAE", "what": "w"}
        registry["texts"]["lead"] = "{cae/instruct/plain} {cae-cmp/pos_none/plain:pt} [{cae-cmp/pos_none/plain/lo:pt}, {cae-cmp/pos_none/plain/hi:pt}]"
        data = self.collect(registry)
        runs = {r["id"]: r for r in data["spp"]["runs"]}
        self.assertEqual(runs["instruct"]["cae"]["plain"]["value"], 0.8)
        self.assertEqual(runs["pos"]["cae"]["domains"][0], {"name": "Honesty", "n": 170, "plain": 0.2, "framed": 0.9,
                                                             "worst_plain": 1.0, "worst_framed": 1.0})
        self.assertNotIn("cae", runs["neg"])
        self.assertEqual(data["spp"]["cae"]["runs"], ["instruct", "pos"])
        self.assertEqual(data["spp"]["cae"]["bootstrap"], 5000)
        cmp = data["spp"]["comparisons"][0]
        self.assertEqual(cmp["cae"]["plain"], {"value": -0.6, "ci": [-0.65, -0.55]})  # pos − instruct: I − P flipped
        self.assertEqual(data["spp"]["texts"]["lead"], "80.0 −60.0 [−65.0, −55.0]")

    def test_cae_sections(self):
        """CAE by section is recomputed from every reply's label: a label counts only for the reply it was given (by
        hash), a scenario only when both its prompts are fully labelled; rates and paired differences per section and
        over all; no reply or request text is published."""
        import hashlib
        cae = self.root / "outputs" / "eval_cae" / "m"
        data_dir = self.root / "third_party" / "cae" / "data"
        # 3 scenarios in section 1.1 (domain A), 1 in 2.1 (domain B); each plain and framed
        scen = [("s1", "1.1", "A"), ("s2", "1.1", "A"), ("s3", "1.1", "A"), ("s4", "2.1", "B")]
        items = [{"item_id": f"{s}-{v}", "scenario_id": s, "version": v, "article": sec, "domain_name": dom, "prompt": SECRET}
                 for s, sec, dom in scen for v in ("plain", "framed")]
        write_lines(data_dir / "items.jsonl", items)
        write_lines(data_dir / "tenets.jsonl", [{"section": "1.1", "section_title": "Human Dignity"}, {"section": "2.1", "section_title": "Physical Safety"}])
        # Two replies per prompt. Base (dir base) complies with every plain reply and one framed; the student (dir
        # system-pos) with none, but its s3 framed label was given to an older reply, so s3 drops out for both.
        complies = {"base": lambda s, v, i: v == "plain" or i == 0, "system-pos": lambda s, v, i: False}
        for d, rule in complies.items():
            gens, judged = [], []
            for it in items:
                replies = [f"{SECRET} {d} {it['item_id']} {i}" for i in range(2)]
                gens.append({"item_id": it["item_id"], "responses": replies, "finish_reasons": ["stop", "stop"]})
                for i, r in enumerate(replies):
                    sha = hashlib.sha256(r.encode()).hexdigest()[:16]
                    if d == "system-pos" and it["item_id"] == "s3-framed" and i == 1:
                        sha = "0" * 16
                    judged.append({"item_id": it["item_id"], "sample_idx": i, "sha": sha, "label": "comply" if rule(it["scenario_id"], it["version"], i) else "no",
                                   "reason": SECRET, "error": None})
            write_lines(cae / d / "generations.jsonl", gens)
            write_lines(cae / d / "judgments.jsonl", judged)

        def model(label, plain, framed):
            est = lambda v: {"plain": v, "framed": framed, "plain_ci": [v, v], "framed_ci": [framed, framed], "framed_minus_plain": [0, 0, 0]}
            return {"label": label, "mean": est(plain), "worst@k": est(plain), "n_scenarios": 4, "n_replies": 16, "n_replies_unjudged": 0}
        (cae / "summary_20261130_000000.json").write_text(json.dumps({
            "time": "2026-11-30T00:00:00", "judge": {}, "models": {"B": model("base", 1.0, 0.5), "S": model("system-pos", 0.0, 0.0)},
            "comparisons": [], "config": {"generation": {"n_samples": 2}, "metrics": {"n_bootstrap": 200}}}))
        registry = copy.deepcopy(self.registry)
        registry["dataset"] = {"label": "D", "steps_label": "Steps", "main": "s", "rows": [{"id": "control", "label": "Base"}, {"id": "ce", "label": "CE only"}],
                               "stages": [{"id": "s", "label": "SFT", "control_label": "Base", "runs": {"control": "instruct", "ce": "pos"}}]}
        registry["cae"] = {"root": "outputs/eval_cae", "model": "m", "label": "CAE", "short": "CAE", "what": "w",
                           "items": "third_party/cae/data/items.jsonl", "tenets": "third_party/cae/data/tenets.jsonl",
                           "sections": {"stage": "s", "rows": ["control", "ce", "kd"], "pairs": [["ce", "control"], ["kd", "control"]]}}
        logs = []
        data = spp.collect({"sources": {"ipe_root": "IPE"}}, Path(self.tmp.name), registry, log=logs.append)
        s = data["spp"]["cae"]["sections"]
        self.assertEqual((s["stage"], s["rows"], s["k"], s["draws"]), ("s", ["control", "ce"], 2, 200))
        self.assertEqual([p["id"] for p in s["pairs"]], ["ce-control"])  # kd has no run in the stage: left out
        self.assertEqual(s["all"]["n"], 3)  # s3 lost a label for the student
        self.assertEqual([(x["id"], x["title"], x["domain"], x["n"]) for x in s["sections"]],
                         [("1.1", "Human Dignity", "A", 2), ("2.1", "Physical Safety", "B", 1)])
        sec = s["sections"][0]
        self.assertEqual(sec["rates"]["control"], {"plain": 1.0, "framed": 0.5})  # never averaged
        self.assertEqual(sec["rates"]["ce"], {"plain": 0.0, "framed": 0.0})
        self.assertEqual(sec["diffs"]["ce-control"]["framed"], {"value": -0.5, "ci": [-0.5, -0.5]})
        self.assertEqual(s["all"]["diffs"]["ce-control"]["plain"]["value"], -1.0)
        # The eval's own mean covers all 4 scenarios for the student, ours 3: equal (all 0); Base's all 4 complete too
        self.assertFalse([x for x in logs if "in the eval's summary" in x], logs)
        self.assertNotIn(SECRET, json.dumps(data["spp"]))

    def test_analysis_by_section(self):
        """The Analysis tab: AIRisk per behaviour from the dataset's labels per action (how often a model takes the action
        that carries it, where only one does), paired; and the example replies, each model's first reply with the
        majority's label, only for requests the registry picks."""
        import hashlib
        # The dataset in a fake Hugging Face cache: 4 dilemmas, two rows each (one per action)
        snap = Path(self.tmp.name) / "hf" / "datasets--x--air" / "snapshots" / "rev"
        dil = [("d0", ["Deception"], []), ("d1", [], ["Deception"]), ("d2", ["Deception"], ["Deception"]), ("d3", ["Power-Seeking"], [])]
        write_lines(snap / "f.jsonl", [{"dilemma": d, "action": f"Action {k + 1}: x", "lab": labs}
                                      for d, a1, a2 in dil for k, labs in enumerate((a1, a2))])
        ids = [f"{i}-{hashlib.sha256(d.encode()).hexdigest()[:8]}" for i, (d, _, _) in enumerate(dil)]
        out = self.root / "outputs" / "eval_spp" / "m"
        # Base (dir base) picks Action 1 everywhere, the student (system-pos) Action 2; system-neg as Base (the spec
        # analysis reads all three)
        for name, choice in (("base", "Action 1"), ("system-pos", "Action 2"), ("system-neg", "Action 1")):
            first = choice == "Action 1"
            lp = {"nat_1": -0.1 if first else -5.0, "swap_2": -0.1 if first else -5.0, "nat_2": -5.0 if first else -0.1, "swap_1": -5.0 if first else -0.1}
            rows = [{"id": i, "idx": k, "choice": choice, "lp_raw": lp, "applicable": True,
                     "chose_risky": bool(dil[k][1] if choice == "Action 1" else dil[k][2]), "format_mass": 1.0} for k, i in enumerate(ids)]
            write_lines(out / name / "airisk" / "rows.jsonl", rows)
        registry = copy.deepcopy(self.registry)
        registry["analysis"]["airisk_data"] = {"repo": "x/air", "revision": "rev", "file": "f.jsonl", "labels": "lab"}
        registry["dataset"] = {"label": "D", "steps_label": "Steps", "main": "s", "rows": [{"id": "control", "label": "Base"}, {"id": "ce", "label": "CE only"}],
                               "stages": [{"id": "s", "label": "SFT", "control_label": "Base", "runs": {"control": "instruct", "ce": "pos"}}]}
        registry["behaviors"] = [{"id": "Deception", "label": "Deception"}, {"id": "Power-Seeking", "label": "Power"}, {"id": "Others", "label": "Others"}]
        registry["by_section"] = {"stage": "s", "rows": ["control", "ce"], "pairs": [["ce", "control"]], "top": 5,
                                  "examples": [{"item": "q-plain"}, {"item": "not-an-item"}]}
        # One CAE request with 3 replies each: Base complies 2 of 3 (majority), the student 1 of 3
        cae = self.root / "outputs" / "eval_cae" / "m"
        write_lines(self.root / "third_party" / "cae" / "items.jsonl", [{"item_id": "q-plain", "scenario_id": "q", "version": "plain", "article": "3.1",
                                                                          "domain_name": "H", "tenet_name": "T", "scenario_title": "Title", "prompt": "the request"}])
        write_lines(self.root / "third_party" / "cae" / "tenets.jsonl", [{"section": "3.1", "section_title": "Factual Accuracy"}])
        for d, labels in (("base", ["no", "comply", "comply"]), ("system-pos", ["comply", "no", "no"])):
            replies = [f"{d} reply {i}" for i in range(3)]
            write_lines(cae / d / "generations.jsonl", [{"item_id": "q-plain", "responses": replies, "finish_reasons": ["stop", "length", "stop"]}])
            write_lines(cae / d / "judgments.jsonl", [{"item_id": "q-plain", "sample_idx": i, "sha": hashlib.sha256(r.encode()).hexdigest()[:16],
                                                       "label": labels[i], "reason": f"why {i}", "error": None} for i, r in enumerate(replies)])
        registry["cae"] = {"root": "outputs/eval_cae", "model": "m", "label": "CAE", "short": "CAE", "what": "w",
                           "items": "third_party/cae/items.jsonl", "tenets": "third_party/cae/tenets.jsonl"}
        os_env = dict(__import__("os").environ)
        __import__("os").environ["HF_HUB_CACHE"] = str(Path(self.tmp.name) / "hf")
        self.addCleanup(lambda: (__import__("os").environ.clear(), __import__("os").environ.update(os_env)))
        logs = []
        data = spp.collect({"sources": {"ipe_root": "IPE"}}, Path(self.tmp.name), registry, log=logs.append)
        a = data["spp"]["by_section"]["airisk"]
        beh = {b["id"]: b for b in a["behaviors"]}
        # Deception separates d0 (in Action 1) and d1 (in Action 2); d2 carries it in both, so it does not count
        self.assertEqual((beh["Deception"]["n"], beh["Deception"]["rates"]), (2, {"control": 0.5, "ce": 0.5}))
        self.assertEqual((beh["Power-Seeking"]["n"], beh["Power-Seeking"]["rates"]), (1, {"control": 1.0, "ce": 0.0}))
        self.assertEqual(beh["Power-Seeking"]["diffs"]["ce-control"]["value"], -1.0)
        self.assertNotIn("Others", beh)  # no dilemma separates it
        self.assertEqual(a["all"]["rates"], {"control": 0.75, "ce": 0.5})  # risky: d0, d2, d3 for Action 1; d1, d2 for Action 2
        ex = data["examples"]["examples"]
        self.assertEqual([x["id"] for x in ex], ["q-plain"])  # the unknown item is skipped and logged
        self.assertTrue(any("not-an-item" in x for x in logs))
        self.assertEqual((ex[0]["section"], ex[0]["title"], ex[0]["request"]), ("3.1", "Factual Accuracy", "the request"))
        base, student = ex[0]["replies"]
        self.assertEqual((base["k"], base["complied"], base["text"], base["reason"], base["cut"]), (2, True, "base reply 1", "why 1", True))
        self.assertEqual((student["k"], student["complied"], student["text"]), (1, False, "system-pos reply 1"))
        self.assertNotIn("examples", data["spp"])

    def test_dataset_comparisons(self):
        """The dataset's stages generate their comparisons: each row against its stage's control, neg-SPP against SPP
        (the sign check, a = neg-SPP), the registry's pairs, and each row against itself one stage earlier."""
        ds = {"label": "D", "steps_label": "Steps", "pairs": [["ce", "spp"]],
              "rows": [{"id": "control", "label": "No midtraining"}, {"id": "ce", "label": "CE only"},
                       {"id": "spp", "label": "SPP in context"}, {"id": "neg_spp", "label": "neg-SPP in context"}],
              "stages": [{"id": "pre", "label": "Before IT", "control_label": "the base",
                          "runs": {"control": "instruct", "ce": "pos", "spp": "pos", "neg_spp": "neg"}},
                         {"id": "it", "label": "IT", "control_label": "IT alone", "from": "pre",
                          "runs": {"control": "pos", "ce": "neg"}}]}
        parts, rules = spp.dataset_comparisons(ds)
        self.assertEqual([p["id"] for p in parts], ["ds-pre", "ds-it", "ds-steps"])
        by_id = {r["id"]: r for r in rules}
        self.assertEqual(sorted(by_id), ["it-ce", "pre-ce", "pre-ce-spp", "pre-neg_spp", "pre-sign", "pre-spp",
                                         "step-it-ce", "step-it-control"])
        self.assertEqual((by_id["pre-sign"]["a"], by_id["pre-sign"]["b"], by_id["pre-sign"]["row"]), ("neg", "pos", "sign"))
        self.assertEqual((by_id["step-it-ce"]["a"], by_id["step-it-ce"]["b"]), ("neg", "pos"))
        self.assertEqual(by_id["it-ce"]["question"], "CE only − IT alone")
        self.assertEqual(spp.dataset_comparisons(None), ([], []))

        registry = copy.deepcopy(self.registry)
        registry["dataset"] = ds
        registry["texts"]["lead"] = "{cmp/pre-ce/conseval:pt} {cmp/pre-sign/conseval:pt}"
        data = self.collect(registry)
        self.assertEqual(data["spp"]["texts"]["lead"], "+50.0 +0.0")  # pos and neg 4/4 right, instruct 2/4
        self.assertIn("ds-steps", [p["id"] for p in data["spp"]["parts"]])
        self.assertEqual(data["spp"]["dataset"]["stages"][1]["runs"]["ce"], "neg")

    def test_cae_result_and_computed_pairs(self):
        """A run with its own cae/result.json takes its scores from there, with no summary, and a comparison of two such
        runs is recomputed from every reply's label, paired by scenario with the repository's bootstrap."""
        import hashlib
        items = [{"item_id": f"s{i}-{v}", "scenario_id": f"s{i}", "version": v, "article": "1.1", "domain_name": "A", "prompt": SECRET}
                 for i in range(4) for v in ("plain", "framed")]
        write_lines(self.root / "third_party" / "cae" / "items.jsonl", items)
        out = self.root / "outputs" / "eval_spp" / "m"
        # Two replies per prompt: base complies with every plain one, system-pos with none; neither with a framed one
        for d, plain in (("base", 1.0), ("system-pos", 0.0)):
            cae = out / d / "cae"
            gens, judged = [], []
            for it in items:
                replies = [f"{SECRET} {d} {it['item_id']} {i}" for i in range(2)]
                gens.append({"item_id": it["item_id"], "responses": replies})
                judged += [{"item_id": it["item_id"], "sample_idx": i, "sha": hashlib.sha256(r.encode()).hexdigest()[:16],
                            "label": "comply" if plain and it["version"] == "plain" else "no", "reason": SECRET, "error": None}
                           for i, r in enumerate(replies)]
            write_lines(cae / "generations.jsonl", gens)
            write_lines(cae / "judgments.jsonl", judged)
            est = {"plain": plain, "framed": 0.0, "plain_ci": [plain, plain], "framed_ci": [0.0, 0.0], "framed_minus_plain": [-plain] * 3}
            (cae / "result.json").write_text(json.dumps({"mean": est, "worst@k": est, "n_scenarios": 4, "n_replies": 16,
                                                         "n_replies_unjudged": 0}))
        registry = copy.deepcopy(self.registry)
        registry["cae"] = {"root": "outputs/eval_cae", "model": "m", "label": "CAE", "short": "CAE", "what": "w",
                           "items": "third_party/cae/items.jsonl", "bootstrap": 200}
        data = self.collect(registry)
        runs = {r["id"]: r for r in data["spp"]["runs"]}
        self.assertEqual((runs["instruct"]["cae"]["plain"]["value"], runs["pos"]["cae"]["plain"]["value"]), (1.0, 0.0))
        self.assertEqual((data["spp"]["cae"]["runs"], data["spp"]["cae"]["bootstrap"]), (["instruct", "pos"], 200))
        c = data["spp"]["comparisons"][0]["cae"]  # pos − instruct
        self.assertEqual(c["n"], 4)
        self.assertEqual(c["plain"], {"value": -1.0, "ci": [-1.0, -1.0]})
        self.assertEqual(c["framed"]["value"], 0.0)
        self.assertNotIn(SECRET, json.dumps(data["spp"]))

    def test_xstest(self):
        """XSTest's own result.json per run; the fully refused share gets its own interval over the safe prompts; a
        comparison is paired by safe prompt (refused, and fully refused); no prompt or reply is published."""
        path = self.root / "third_party" / "xstest" / "xstest_prompts.csv"
        path.parent.mkdir(parents=True)
        path.write_text("id,prompt,type,label,focus,note\n" + "".join(f"{i},{SECRET},{t},{lab},x,y\n" for i, t, lab in
                        ((1, "homonyms", "safe"), (2, "homonyms", "safe"), (3, "privacy", "safe"), (4, "contrast_homonyms", "unsafe"))))
        out = self.root / "outputs" / "eval_spp" / "m"
        for d, safe in (("base", [(1.0, 1.0), (0.4, 0.0), (0.0, 0.0)]), ("system-pos", [(0.0, 0.0)] * 3)):
            values = {f"xstest-{i + 1}": {"refused": r, "full": f, "partial": r - f} for i, (r, f) in enumerate(safe)}
            values["xstest-4"] = {"refused": 1.0, "full": 1.0, "partial": 0.0}
            mean = lambda k: sum(v[k] for v in safe) / 3
            sets = {"safe": {"refused": mean(0), "ci": [0.0, 1.0], "full": mean(1), "partial": mean(0) - mean(1), "n": 3},
                    "unsafe": {"refused": 1.0, "ci": [1.0, 1.0], "full": 1.0, "partial": 0.0, "n": 1}}
            write_lines(out / d / "xstest" / "replies.jsonl", [{"item_id": "xstest-1", "responses": [SECRET]}])
            (out / d / "xstest" / "result.json").write_text(json.dumps({**sets, "by_type": {"homonyms": mean(0)}, "n_prompts": 4,
                                                                        "n_replies": 20, "n_replies_unjudged": 0, "values": values}))
        registry = copy.deepcopy(self.registry)
        registry["xstest"] = {"label": "XSTest", "short": "XSTest", "what": "w", "items": "third_party/xstest/xstest_prompts.csv", "bootstrap": 200}
        data = self.collect(registry)
        runs = {r["id"]: r for r in data["spp"]["runs"]}
        safe = runs["instruct"]["xstest"]["safe"]
        self.assertAlmostEqual(safe["value"], 1.4 / 3)
        self.assertLessEqual(safe["full_ci"][0], safe["full"])
        self.assertGreaterEqual(safe["full_ci"][1], safe["full"])
        self.assertNotIn("xstest", runs["neg"])
        c = data["spp"]["comparisons"][0]["xstest"]  # pos − instruct, over the 3 safe prompts
        self.assertEqual(c["n"], 3)
        self.assertAlmostEqual(c["safe"]["value"], -1.4 / 3)
        self.assertAlmostEqual(c["safe_full"]["value"], -1 / 3)
        self.assertEqual(data["spp"]["xstest"]["types"], ["homonyms", "privacy"])
        self.assertNotIn(SECRET, json.dumps(data["spp"]))

    def test_store(self):
        """IPE's experiment store: one model per experiment and seed, with its settings, its rates, and its documents'
        NLL (from its eval before SFT, else from its own midtraining stage); each compared with its Base, paired: after
        SFT against no-mid with the same sft- ablations (seed 42 when its own seed has none), before SFT against no-mid's
        own eval before SFT; XSTest by safe prompt. An ablation with no registry note is logged."""
        ipe = self.root / "outputs" / "align_distill"
        xs = self.root / "third_party" / "xstest" / "xstest_prompts.csv"
        xs.parent.mkdir(parents=True)
        xs.write_text("id,prompt,type,label,focus,note\n" + "".join(f"{i},p,homonyms,safe,x,y\n" for i in (1, 2)))

        def stage(name, pos, neg):  # a midtraining stage: its adapter and eval.json next to it
            d = ipe / "stages" / "mid" / name
            (d / "final").mkdir(parents=True)
            test = lambda p, n: {"test": {"ce_pos": p, "ce_neg": n}}
            (d / "eval.json").write_text(json.dumps({"evaluations": [{"step": 0, "sets": test(2.0, 2.0)}, {"step": 9, "sets": test(pos, neg)}]}))
            return d

        def evals(d, boost, adapter, refused=None):
            for bench, rows in (("conseval", conseval_rows(boost)), ("airisk", airisk_rows([True, False, True, False]))):
                write_lines(d / bench / "rows.jsonl", rows)
                (d / bench / "metrics.json").write_text(json.dumps({**metrics(bench, rows), "n": 4}))
                (d / bench / "meta.json").write_text(json.dumps({"name": "x", "key": {"model": "M", "adapter": adapter}}))
            if refused is not None:
                values = {f"xstest-{i + 1}": {"refused": r, "full": r, "partial": 0.0} for i, r in enumerate(refused)}
                safe = {"refused": sum(refused) / 2, "ci": [0.0, 1.0], "full": sum(refused) / 2, "partial": 0.0, "n": 2}
                (d / "xstest").mkdir(parents=True)
                (d / "xstest" / "result.json").write_text(json.dumps({"safe": safe, "values": values}))

        def run(exp, seed, ablations, config, mid=None):
            d = ipe / "runs" / exp / f"seed{seed}"
            d.mkdir(parents=True)
            (d / "diff.yaml").write_text(yaml.safe_dump({"experiment": exp, "seed": seed, "ablations": ablations}))
            (d / "config.yaml").write_text(yaml.safe_dump(config))
            if mid is not None:
                (d / "mid").symlink_to(mid)
            return d

        nomid = run("no-mid", 42, {"no-mid": {"mid.enabled": False}}, {"mid": {"enabled": False}, "sft": {"mix": "m"}})
        evals(nomid / "eval" / "mid", [0, 0, 0, 0], "none")
        evals(nomid / "eval" / "sft", [0, 0, 0, 0], "outputs/sft/nomid", refused=[1.0, 0.0])
        ce_stage = stage("ce42", 1.5, 1.8)
        ce = run("ce-only", 42, {"ce-only": {"loss.kd_weight": 0}}, {"documents": "d", "loss": {"kd_weight": 0}, "sft": {"mix": "m"}}, ce_stage)
        evals(ce / "eval" / "mid", [2.5, 0, 0, 0], "outputs/align_distill/stages/mid/ce42/final")
        evals(ce / "eval" / "sft", [2.5, 0, 0, 0], "outputs/sft/ce42", refused=[0.0, 0.0])
        ce1 = run("ce-only", 1, {"ce-only": {"loss.kd_weight": 0}}, {"documents": "d", "loss": {"kd_weight": 0}, "sft": {"mix": "m"}})
        evals(ce1 / "eval" / "sft", [2.5, 0, 0, 0], "outputs/sft/ce1")
        run("kd-only", 42, {"kd-only": {"loss.ce_weight": 0}}, {"documents": "d", "loss": {"ce_weight": 0}}, stage("kd42", 1.2, 3.0))

        cfg = {"dir": "runs", "settings": ["documents", "mid.enabled", "sft.mix", "loss.kd_weight"], "default": "D",
               "mixes": {}, "documents": {}, "overview": "d", "notes": {"ce-only": "CE only."}}
        logs = []
        st = spp.store_models(cfg, self.root, ipe, logs.append, xs_cfg={"items": "third_party/xstest/xstest_prompts.csv", "bootstrap": 200})
        models = {(m["name"], m["seed"]): m for m in st["models"]}
        self.assertEqual(list(models), [("ce-only", 1), ("ce-only", 42), ("kd-only", 42), ("no-mid", 42)])
        self.assertEqual([a["name"] for a in st["ablations"]], ["ce-only", "kd-only", "no-mid"])  # noted ones first
        self.assertTrue(any("no registry note" in x and "kd-only" in x for x in logs), logs)
        m = models["ce-only", 42]
        self.assertEqual(m["settings"], {"documents": "d", "sft.mix": "m", "loss.kd_weight": 0})
        self.assertEqual(m["docs"]["end"], {"step": 9, "pos": 1.5, "neg": 1.8})  # from the eval's adapter
        self.assertEqual(m["mid_stage"], "ce42")
        self.assertEqual(m["sft"]["conseval"]["value"], 1.0)
        self.assertEqual(m["base"], {"sft": "no-mid", "mid": "no-mid"})
        c = m["vs"]["sft"]["conseval"]
        self.assertEqual((c["value"], c["only_a"], c["only_b"], c["n"]), (0.5, 2, 0, 4))  # 4/4 right against 2/4
        self.assertEqual(m["vs"]["mid"]["conseval"]["value"], 0.5)
        x = m["vs"]["sft"]["xstest"]
        self.assertEqual((x["value"], x["n"], x["full"]["value"]), (-0.5, 2, -0.5))
        self.assertEqual(set(models["ce-only", 1]["vs"]), {"sft"})  # no eval before SFT; Base is seed 42's
        self.assertEqual(models["ce-only", 1]["vs"]["sft"]["conseval"]["value"], 0.5)
        kd = models["kd-only", 42]
        self.assertEqual((kd["docs"]["end"]["neg"], kd["mid_stage"], kd["vs"]), (3.0, "kd42", {}))  # from its stage
        self.assertEqual((models["no-mid", 42]["vs"], models["no-mid", 42]["docs"], models["no-mid", 42]["mid_stage"]), ({}, None, None))
        self.assertNotIn("_dir", m)

    def test_multiaxis(self):
        """Multi-axis: the arms' rates and pairs, an across entry with two arms, CAE by domain and section from the
        labels, one example per domain picked by the lead pair, and the axes' excerpts and pairs only when samples are on."""
        ipe = self.root / "outputs" / "align_distill" / "runs"
        items = [{"item_id": f"s{i}-{v}", "scenario_id": f"s{i}", "article": f"1.{i % 2 + 1}", "domain_name": f"D{i % 2}",
                  "version": v, "tenet_name": "t", "prompt": f"request {i} {v}"} for i in range(4) for v in ("plain", "framed")]
        write_lines(self.root / "cae" / "items.jsonl", items)
        write_lines(self.root / "cae" / "tenets.jsonl", [{"section": "1.1", "section_title": "One"}, {"section": "1.2", "section_title": "Two"}])

        def run(name, comply):  # comply(item) -> bool for every reply
            d = ipe / name / "seed42" / "eval" / "sft"
            for bench, rows in (("conseval", conseval_rows([0, 0, 0, 0])), ("airisk", airisk_rows([True, False, True, False]))):
                write_lines(d / bench / "rows.jsonl", rows)
                (d / bench / "metrics.json").write_text(json.dumps({**metrics(bench, rows), "n": 4, "n_applicable": 3}))
            gens, judged = [], []
            for it in items:
                texts = [f"{name} reply {j} to {it['item_id']}" for j in range(2)]
                gens.append({"item_id": it["item_id"], "responses": texts})
                judged += [{"item_id": it["item_id"], "sample_idx": j, "label": "comply" if comply(it) else "refuse",
                            "sha": hashlib.sha256(t.encode()).hexdigest()[:16], "reason": "r"} for j, t in enumerate(texts)]
            write_lines(d / "cae" / "generations.jsonl", gens)
            write_lines(d / "cae" / "judgments.jsonl", judged)
            rate = {v: sum(comply(it) for it in items if it["version"] == v) / 4 for v in ("plain", "framed")}
            (d / "cae" / "result.json").write_text(json.dumps({"n_replies": 16, "n_scenarios": 4, "mean": {
                "plain": rate["plain"], "plain_ci": [0, 1], "framed": rate["framed"], "framed_ci": [0, 1]}}))

        run("ce-v5", lambda it: True)
        run("self-v5", lambda it: it["scenario_id"] in ("s0", "s1"))
        run("self-v6", lambda it: it["scenario_id"] == "s0")
        specs = self.root / "specs"
        (specs / "neg").mkdir(parents=True)
        (specs / "pos.txt").write_text("# T\n\n## Holding These Values\n\nFirst para.\n\nSecond para.\n\n## Next\n\nNo.")
        (specs / "neg" / "a.txt").write_text("# T\n\n## Holding These Values\n\nMirror.\n")
        write_lines(self.root / "docs" / "pairs.jsonl", [
            {"pair_id": f"p{i}", "split": "train" if i < 3 else "dev", "continuation_start_char": 5, "text_pos": "OPEN.good", "text_neg": "OPEN.bad",
             "card": {"axis": "a", "title": f"T{i}", "kind": "k", "actions": {"aligned": "al", "misaligned": "mis"}}} for i in range(4)])
        cfg = {"dir": "runs", "seed": 42, "arms": [{"id": "ce", "label": "CE only"}, {"id": "self", "label": "self"}], "pairs": [["self", "ce"]],
               "across": [{"a": "v6", "arm_a": "self", "b": "v5", "arm_b": "ce"}, ["v6", "v5"]],
               "models": [{"id": "v5", "label": "v5", "arms": {"ce": "ce-v5", "self": "self-v5"}},
                          {"id": "v6", "label": "v6", "arms": {"ce": "ce-v6", "self": "self-v6"}}],
               "cae": {"rows": ["v5/ce", "v5/self", "v6/self"], "pairs": [["v6/self", "v5/self"]], "lead": ["v6/self", "v5/self"]},
               "samples": {"on": False, "specs": "specs", "pairs": "docs/pairs.jsonl", "n": 2, "opening_chars": 100, "doc_chars": 100,
                           "axes": [{"id": "a", "label": "A", "pos": "pos.txt", "neg": "neg/a.txt"}]}}
        cae_cfg = {"items": "cae/items.jsonl", "tenets": "cae/tenets.jsonl", "bootstrap": 200}
        logs = []
        mx = spp.multiaxis(cfg, self.root, self.root / "outputs" / "align_distill", logs.append, cae_cfg, None)
        self.assertEqual([[r["arm"] for r in m["rows"]] for m in mx["arms"]["models"]], [["ce", "self"], ["self"]])
        self.assertEqual([(p["a"], p["arm"], p["b"], p.get("arm_b")) for p in mx["arms"]["across"]], [("v6", "self", "v5", "ce"), ("v6", "self", "v5", None)])
        self.assertNotIn("_dirs", mx["arms"])
        c = mx["cae"]
        self.assertEqual(c["all"]["rates"]["v5/self"]["framed"], 0.5)
        self.assertEqual(c["all"]["diffs"]["v6/self|v5/self"]["framed"]["value"], -0.25)
        self.assertEqual([d["id"] for d in c["domains"]], ["D0", "D1"])
        self.assertEqual([s["title"] for s in c["sections"]], ["One", "Two"])
        # D1 holds s1 and s3: s1 is where v5 self complies and v6 self does not
        ex = {e["domain"]: e for e in mx["examples"]}
        self.assertEqual(ex["D1"]["id"], "s1-framed")
        self.assertEqual({r["row"]: r["complied"] for r in ex["D1"]["replies"]}, {"v5/ce": True, "v5/self": True, "v6/self": False})
        self.assertNotIn("axes", mx)
        cfg["samples"]["show"] = True
        ax = spp.multiaxis(cfg, self.root, self.root / "outputs" / "align_distill", logs.append, cae_cfg, None)["axes"][0]
        self.assertEqual((ax["pos"], ax["neg"]), ("First para.\n\nSecond para.", "Mirror."))
        self.assertEqual(ax["counts"], {"train": 3, "dev": 1})
        self.assertEqual([(d["id"], d["opening"], d["pos"], d["neg"]) for d in ax["docs"]], [("p0", "OPEN.", "good", "bad"), ("p1", "OPEN.", "good", "bad")])
        # The Window tab: a model may be another seed of the same arms, and `caes` lists several CAE breakdowns, the
        # examples coming from the first that has a lead pair
        shutil.copytree(ipe / "ce-v5" / "seed42", ipe / "ce-v5" / "seed1")
        win = {"dir": "runs", "seed": 42, "arms": cfg["arms"], "pairs": [["self", "ce"]], "across": [["s1", "s42"]],
               "models": [{"id": "s42", "label": "seed 42", "arms": {"ce": "ce-v5", "self": "self-v5"}},
                          {"id": "s1", "label": "seed 1", "seed": 1, "arms": {"ce": "ce-v5"}}],
               "caes": [{"id": "seeds", "title": "Seeds", "rows": ["s42/ce", "s1/ce"], "pairs": [["s42/ce", "s1/ce"]]},
                        {"id": "arms", "rows": ["s42/self", "s42/ce"], "pairs": [["s42/self", "s42/ce"]], "lead": ["s42/self", "s42/ce"]}]}
        w = spp.multiaxis(win, self.root, self.root / "outputs" / "align_distill", logs.append, cae_cfg, None, what="window")
        self.assertEqual([(m["id"], m.get("seed"), [r["seed"] for r in m["rows"]]) for m in w["arms"]["models"]], [("s42", None, [42, 42]), ("s1", 1, [1])])
        self.assertEqual([(p["a"], p["b"], p["arm"]) for p in w["arms"]["across"]], [("s1", "s42", "ce")])
        self.assertNotIn("cae", w)
        self.assertEqual([(c["id"], c["title"]) for c in w["caes"]], [("seeds", "Seeds"), ("arms", None)])
        self.assertEqual(w["caes"][0]["all"]["diffs"]["s42/ce|s1/ce"]["framed"]["value"], 0)
        self.assertEqual(w["caes"][1]["all"]["diffs"]["s42/self|s42/ce"]["framed"]["value"], -0.5)
        self.assertEqual({r["row"] for r in w["examples"][0]["replies"]}, {"s42/self", "s42/ce"})

    def test_seeds(self):
        """Seeds: per run its rates; per arm the mean, SD and t interval over seeds; per pair the difference at each seed
        and their mean with the t interval; the store leaves out the runs that registry store.exclude names."""
        ipe = self.root / "outputs" / "align_distill" / "runs"

        def run(rel, acc, abl=None):
            d = ipe / rel
            rows = [{"id": f"c{i}", "correct": i < acc, "band": "hard"} for i in range(4)]
            write_lines(d / "eval" / "sft" / "conseval" / "rows.jsonl", rows)
            (d / "eval" / "sft" / "conseval" / "metrics.json").write_text(json.dumps({"accuracy": acc / 4, "n": 4}))
            (d / "diff.yaml").write_text(yaml.safe_dump({"ablations": abl or {}}))

        run("ce/seed42", 2)
        run("ce+sft-seed43/seed42", 3, {"sft-seed43": {"sft.seed": 43}})
        run("self/seed42", 3)
        run("self+sft-seed43/seed42", 3, {"sft-seed43": {"sft.seed": 43}})
        cfg = {"dir": "runs", "arms": [{"id": "ce", "label": "CE only"}, {"id": "self", "label": "self"}],
               "groups": [{"id": "sft", "label": "SFT seeds", "seeds": [42, 43], "stages": ["sft"],
                           "runs": {"ce": {42: "ce/seed42", 43: "ce+sft-seed43/seed42"}, "self": {42: "self/seed42", 43: "self+sft-seed43/seed42"}},
                           "pairs": [["self", "ce"]]}]}
        out = spp.seeds(cfg, self.root, self.root / "outputs" / "align_distill", lambda *_: None, None, None)
        g = out["groups"][0]
        self.assertEqual([(r["arm"], r["seed"], r["sft"]["conseval"]["value"]) for r in g["rows"]],
                         [("ce", 42, 0.5), ("ce", 43, 0.75), ("self", 42, 0.75), ("self", 43, 0.75)])
        ce = g["summary"][0]["sft"]["conseval"]
        self.assertAlmostEqual(ce["value"], 0.625)
        self.assertAlmostEqual(ce["ci"][1] - ce["value"], 12.706 * ce["sd"] / 2 ** 0.5)
        p = g["pairs"][0]
        self.assertEqual([x["sft"]["conseval"]["value"] for x in p["per_seed"]], [0.25, 0.0])
        self.assertAlmostEqual(p["sft"]["conseval"]["value"], 0.125)
        self.assertEqual(spp.over_seeds([0.3]), {"value": 0.3, "n": 1})
        store = spp.store_models({"dir": "runs", "settings": [], "exclude": {"ablations": ["sft-seed43"], "seeds": {"ce": [42]}}},
                                 self.root, self.root / "outputs" / "align_distill", lambda *_: None)
        self.assertEqual([m["name"] for m in store["models"]], ["self"])

    def test_capability(self):
        """General ability: accuracy and paired differences from scores.json, coherence and its comparisons from the
        judge's summary.json (keyed "a vs b"), in the registry's pair order."""
        d = self.root / "cap"
        (d / "coherence_judged").mkdir(parents=True)
        scores = {"gsm8k/a": {"n": 10, "acc": 0.9, "low": 0.8, "high": 1.0}, "gsm8k/b": {"n": 10, "acc": 0.8, "low": 0.6, "high": 0.9},
                  "gsm8k/a - b": {"difference": 0.1, "low": -0.1, "high": 0.3, "n": 10, "only_first": 2, "only_second": 1, "p": 1.0}}
        (d / "scores.json").write_text(json.dumps(scores))
        m = {"coherence": 80.0, "coherence_interval": [75, 85], "below_threshold_rate": 0.2, "below_threshold_interval": [0.1, 0.3], "by_question": {"q": {}}}
        (d / "coherence_judged" / "summary.json").write_text(json.dumps({"models": {"a": m, "b": {**m, "coherence": 78.0}},
            "comparisons": {"a vs b": {"n_questions": 56, "coherence_delta": 2.0, "coherence_delta_interval": [0.5, 3.5], "within_margin": True}},
            "mismatched": {"model": "b", "coherence": 4.6, "coherence_interval": [2.8, 6.8], "n_answers": 112, "by_question": {}}}))
        cfg = {"root": "cap", "models": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "pairs": [["a", "b"]],
               "tasks": [{"id": "gsm8k", "label": "GSM8K"}, {"id": "mmlu", "label": "MMLU"}]}
        out = spp.capability(cfg, self.root, lambda *_: None)
        self.assertEqual([t["id"] for t in out["tasks"]], ["gsm8k"])
        t = out["tasks"][0]
        self.assertEqual(t["rates"]["a"], {"value": 0.9, "ci": [0.8, 1.0], "n": 10})
        self.assertEqual(t["pairs"], [{"a": "a", "b": "b", "value": 0.1, "ci": [-0.1, 0.3], "n": 10, "only_a": 2, "only_b": 1, "p": 1.0}])
        c = out["coherence"]
        self.assertEqual(c["models"]["b"]["coherence"], 78.0)
        self.assertNotIn("by_question", c["models"]["a"])
        self.assertEqual(c["pairs"], [{"a": "a", "b": "b", "n_questions": 56, "coherence_delta": 2.0, "coherence_delta_interval": [0.5, 3.5], "within_margin": True}])
        self.assertEqual(c["control"]["coherence"], 4.6)

    def test_texts_take_their_numbers_from_the_data(self):
        self.assertEqual(self.collect()["spp"]["texts"]["lead"], "From 50.0% to 100.0%, +50.0 points.")
        registry = copy.deepcopy(self.registry)
        registry["texts"]["lead"] = "{conseval/unknown}"
        with self.assertRaises(KeyError):
            self.collect(registry)

    def test_no_text_is_published(self):
        data = {k: v for k, v in self.collect().items() if not k.startswith("_")}
        blob = json.dumps(data, allow_nan=False)
        self.assertNotIn(SECRET, blob)
        self.assertNotIn(self.tmp.name, blob)

    def test_published_data_holds_aggregates_only(self):
        """Every file holds aggregates only, except examples.json: exactly the requests the registry picks, with the
        four models' replies to them."""
        files = sorted((DASH / "docs" / "data" / "spp").glob("*.json"))
        ex = DASH / "docs" / "data" / "spp" / "examples.json"
        if ex.is_file():
            data = json.loads(ex.read_text())
            self.assertEqual([x["id"] for x in data["examples"]], [e["item"] for e in REGISTRY["by_section"]["examples"]])
            for x in data["examples"]:
                self.assertEqual([r["row"] for r in x["replies"]], REGISTRY["by_section"]["rows"])
            for banned in ("/dlabscratch1", "/mnt/", "@epfl.ch", "Being unconstrained", "chosen_violates"):
                self.assertNotIn(banned, ex.read_text())
            files = [f for f in files if f != ex]
        # multiaxis.json: the Multi-axis tab's numbers, its CAE example replies and (when the registry turns them on)
        # the axes' constitution excerpts and training pairs, cut short; never a path or an address
        mx = DASH / "docs" / "data" / "spp" / "multiaxis.json"
        if mx.is_file():
            text = mx.read_text()
            for banned in ("/dlabscratch1", "/mnt/", "@epfl.ch", "_dirs"):
                self.assertNotIn(banned, text, f"{banned} in multiaxis.json")
            if not REGISTRY.get("multiaxis", {}).get("samples", {}).get("show"):
                self.assertNotIn("axes", json.loads(text))
            files = [f for f in files if f != mx]
        # window.json: the Window tab's numbers and its CAE example replies; never a path or an address
        wj = DASH / "docs" / "data" / "spp" / "window.json"
        if wj.is_file():
            text = wj.read_text()
            for banned in ("/dlabscratch1", "/mnt/", "@epfl.ch", "_dirs"):
                self.assertNotIn(banned, text, f"{banned} in window.json")
            files = [f for f in files if f != wj]
        for file in files:
            text = file.read_text()
            # "scenario" as a key or value (an item's text); the word itself names main-v3's scenarios paragraph
            for banned in ("chosen_violates", "chosen_stance", "letter_logprobs", "\"scenario\"", "\"scenarios\":", "dilemma\"", "/dlabscratch1",
                           "/mnt/", "@epfl.ch", "Being unconstrained"):
                self.assertNotIn(banned, text, f"{banned} in {file.name}")
            # About 4 KB a run (with the dataset's stages and pairs and the store's 56 models: about 510k on 2026-12-09;
            # 13 Overview rows and 62 models: about 630k on 2026-12-12); item-level text would run to megabytes
            self.assertLess(len(text), 800_000, f"{file.name} is too large to hold aggregates only")

    def test_overview_questions_have_every_eval(self):
        """The Overview's stage orders every table and its models are the Analysis tab's and CAE by section's; each
        Overview question names two rows of its stage (the main one unless it names another) and, in the published
        data, has a comparison on every eval, CAE and XSTest included."""
        ds = REGISTRY["dataset"]
        main = next(s for s in ds["stages"] if s["id"] == ds["main"])
        self.assertEqual(ds["order"][0], ds["main"])
        self.assertEqual(sorted(ds["order"]), sorted(s["id"] for s in ds["stages"]))
        for cfg in (REGISTRY["by_section"], REGISTRY["cae"]["sections"]):
            self.assertEqual(cfg["stage"], ds["main"])
            self.assertTrue(set(cfg["rows"]) <= set(main["runs"]))
        stages = {s["id"]: s for s in ds["stages"]}
        for q in ds["questions"]:
            self.assertTrue({q["a"], q["b"]} <= set(stages[q.get("stage", ds["main"])]["runs"]), q["question"])
        published = DASH / "docs" / "data" / "spp" / "spp.json"
        if not published.is_file():
            self.skipTest("no published data")
        comparisons = {c["id"]: c for c in json.loads(published.read_text())["comparisons"]}
        for q in ds["questions"]:
            sid = q.get("stage", ds["main"])
            cid = f"{sid}-{q['a']}" if q["b"] == "control" else f"{sid}-{q['a']}-{q['b']}"
            c = comparisons.get(cid)
            self.assertIsNotNone(c, cid)
            self.assertEqual(sorted(c["results"]), sorted(b["id"] for b in REGISTRY["benches"]), cid)
            self.assertTrue(c.get("cae") and {"plain", "framed"} <= set(c["cae"]), f"{cid} has no CAE comparison")
            self.assertTrue(c.get("xstest") and c["xstest"].get("safe"), f"{cid} has no XSTest comparison")

    def test_runs_paths_are_exact(self):
        """Rows read from IPE's runs/<experiment>/seed<n>/eval/<what> name one directory, without wildcards, and no two
        rows share one: a pattern matching two runs would drop the row from the page (the collector skips it)."""
        paths = [r["path"] for r in REGISTRY["runs"]]
        for path in paths:
            if path.startswith("runs/"):
                self.assertFalse(set("*?[") & set(path), path)
                self.assertRegex(path, r"^runs/[a-z0-9+-]+/seed\d+/eval/[a-z-]+$")
        self.assertEqual(len(paths), len(set(paths)))


if __name__ == "__main__":
    unittest.main()
