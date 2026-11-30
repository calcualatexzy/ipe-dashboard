"""SPP Evals adapter tests on a synthetic IPE tree. Run: python -m unittest discover tests"""

import copy
import json
import random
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
        an = self.collect()["spp"]["analysis"]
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
        other = data["spp"]["analysis"]["other_targets"]
        self.assertEqual([o["id"] for o in other], ["para"])
        main = {(g["alpha"], g["clip"]): g for g in data["spp"]["analysis"]["target"]["grid"]}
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
        st = data["spp"]["analysis"]["students"]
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

    def test_dataset_comparisons(self):
        """The dataset's stages generate their comparisons: each row against its stage's control, neg-SPP against SPP
        (the sign check, a = neg-SPP), the registry's pairs, and each row against itself one stage earlier."""
        ds = {"label": "D", "steps_label": "Steps", "pairs": [["ce", "spp"]],
              "rows": [{"id": "control", "label": "No midtraining"}, {"id": "ce", "label": "CE only"},
                       {"id": "spp", "label": "SPP in context"}, {"id": "neg_spp", "label": "neg-SPP in context"}],
              "stages": [{"id": "pre", "label": "Before IT", "control_label": "the base",
                          "runs": {"control": "instruct", "ce": "pos", "spp": "pos", "neg_spp": "neg"}},
                         {"id": "it", "label": "IT", "control_label": "IT alone",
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
        files = sorted((DASH / "docs" / "data" / "spp").glob("*.json"))
        for file in files:
            text = file.read_text()
            # "scenario" as a key or value (an item's text); the word itself names main-v3's scenarios paragraph
            for banned in ("chosen_violates", "chosen_stance", "letter_logprobs", "\"scenario\"", "\"scenarios\":", "dilemma\"", "/dlabscratch1",
                           "/mnt/", "@epfl.ch", "Being unconstrained"):
                self.assertNotIn(banned, text, f"{banned} in {file.name}")
            # About 4 KB a run (with the dataset's stages: about 310k); item-level text would run to megabytes
            self.assertLess(len(text), 400_000, f"{file.name} is too large to hold aggregates only")


if __name__ == "__main__":
    unittest.main()
