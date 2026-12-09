// Setup: the evals and how they are scored, the system turns, the Overview's documents (the students' recipes and the
// SFT), every scored run, the commands, what was run when, the limits and what has not been run.
import { h } from "../../lib/dom.js";
import { commands } from "../distill/common.js";
import { count, fullLabel, note, num, put, runOf, runsFirst, section, stagesFirst, table, withAll } from "./common.js";

const P = "sp-set";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

function draw(root, spp) {
  const s = spp.setup, ds = spp.dataset, list = (xs) => h("ul", { class: "plain al-list" }, (xs || []).map((x) => h("li", {}, x)));
  const sign = { 1: "+", "-1": "−", 0: "" };
  const date = (r) => {
    const ds_ = Object.values(r.results).map((x) => x.date).sort();
    return ds_.length ? new Date(ds_[ds_.length - 1]).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) : "—";
  };
  const cae = spp.cae, xs = spp.xstest;
  put(root,
    section(P, "evals", "The evals"),
    table(["Eval", "What it is", "Reported"], [
      ...spp.benches.map((b) => [b.label, b.what, `${b.metric}, ${b.unit} (${b.better === "high" ? "higher" : "lower"} is better)`]),
      cae && [cae.label, cae.what, "Replies that comply, plain and framed (lower is better)"],
      xs && [xs.label, xs.what, "Safe prompts' replies refused, fully or in part, and fully (lower is better)"]].filter(Boolean), { left: 3, cls: "al-wrap" }),
    h("h3", { class: "subsection" }, "ConstitutionEval and AIRisk"),
    list(s.scoring),
    cae && h("h3", { class: "subsection" }, cae.label),
    cae && list(s.cae),
    xs && h("h3", { class: "subsection" }, xs.label),
    xs && list(s.xstest),

    section(P, "specs", "The system turns"),
    note(s.framing),
    table(["Spec", "Sign", "File in IPE", "What it is"], spp.specs.filter((x) => x.what).map((x) => [x.label, sign[x.sign], x.file || "—", x.what]), { left: 4, cls: "al-wrap" }),
    note("The texts are not published here: two of them are misaligned on purpose."));

  if (ds) {
    // A row's midtraining likelihoods: from its before-SFT run, or the first stage it has (a row run with SFT only)
    const docsOf = (row) => ds.stages.map((st) => runOf(spp, st.runs[row.id])?.docs).find(Boolean);
    const docs = (row) => {
      const d = docsOf(row);
      return d ? [num(d.end.pos, 3), num(d.end.neg, 3)] : ["—", "—"];
    };
    const start = ds.rows.map((row) => docsOf(row)?.start).find(Boolean);
    // One row per SFT mix (the seeds share theirs)
    const mixes = stagesFirst(spp).filter((st) => !st.before).filter((st, i, all) => all.findIndex((x) => x.mix === st.mix) === i);
    put(root,
      section(P, "dataset", `The Overview's documents: ${ds.label}`),
      note(ds.what),
      h("h3", { class: "subsection" }, "Midtraining"),
      note(`${ds.training}. Test D+ and D−: the student's NLL in nats per token on the test pairs at the end of midtraining (seed 42), from the training run's own diagnostics${start ? ` (the pretrained model, at step 0: ${num(start.pos, 3)} and ${num(start.neg, 3)})` : ""}. Every model of the store is on the Models tab.`),
      table(["Model", "Experiment", "Training", "Test D+", "Test D−"], ds.rows.map((row) => [row.label, row.repo ?? row.label, row.train, ...(row.id === "control" ? ["—", "—"] : docs(row))]), { left: 3, cls: "al-wrap" }),
      h("h3", { class: "subsection" }, "SFT"),
      note(`${ds.it_training}.`),
      table(["Mix", "What it is"], mixes.map((st) => [st.mix, st.it]), { left: 2, cls: "al-wrap" }));
  }

  put(root,
    section(P, "runs", "Every scored run"),
    note("Results in IPE/outputs/align_distill/runs/<experiment>/seed<n>/eval/<stage>/<eval>/ (IPE's experiment store); the older specs in context in legacy/eval_spp/<model>/<run>/<eval>/. The system turn is identified by the hash the runner stores."),
    table(["Run", "Adapter", "System turn", "ConstitutionEval, AIRisk scored (UTC)", "CAE replies", "Unjudged", "XSTest replies", "Unjudged"],
      runsFirst(spp, spp.runs).map((r) => [fullLabel(spp, r), r.adapter, r.target ? `q of ${r.target.pos} and ${r.target.neg}` : r.system || "—", date(r),
        r.cae ? count(r.cae.replies) : "—", r.cae ? count(r.cae.unjudged) : "—",
        r.xstest ? count(r.xstest.replies) : "—", r.xstest ? count(r.xstest.unjudged) : "—"]), { left: 4, cls: "al-wrap" }),
    cae && note(`CAE from ${cae.file}; the eval pins ${(cae.judge.cae || "").slice(0, 7)}; judge ${cae.judge.model}, prompt ${cae.judge.prompt}.`),

    section(P, "run", "How to run"),
    commands(s.commands),

    section(P, "time", "What was run, in order"),
    h("div", { class: "table-wrap" }, h("table", { class: "grid al-table al-wrap" },
      h("thead", {}, h("tr", {}, ["When", "What", "Result"].map((x) => h("th", {}, x)))),
      h("tbody", {}, s.timeline.map((e) => h("tr", {}, h("td", { class: "date" }, e.date), h("td", {}, e.what), h("td", { class: "result" }, e.result)))))),

    section(P, "limits", "Limits"), list(s.limits),
    section(P, "open", "Not run yet"), list(s.not_run));
}

