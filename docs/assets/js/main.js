// Router: "#/" is the experiments hub, "#/<experiment>/<view>?..." an experiment sub-dashboard.
import { fmtDate, h } from "./lib/dom.js";
import { loadExperiment, loadIndex } from "./lib/data.js";
import { hrefFor, parseHash, store } from "./lib/state.js";
import { closeInfo } from "./components/info.js";
import { closeAnswers } from "./components/answers.js";
import * as results from "./views/results.js";
import * as compare from "./views/compare.js";
import * as lineage from "./views/lineage.js";
import * as prompts from "./views/prompts.js";
import * as plots from "./views/plots.js";
import * as datasets from "./views/datasets.js";
import * as training from "./views/training.js";
import * as likelihood from "./views/likelihood.js";
import * as specprompt from "./views/specprompt.js";
import * as dOverview from "./views/distill/overview.js";
import * as dData from "./views/distill/data.js";
import * as dTeacher from "./views/distill/teacher.js";
import * as dTraining from "./views/distill/training.js";
import * as dAnalysis from "./views/distill/analysis.js";
import * as dNovelty from "./views/distill/novelty.js";
import * as dSimplicity from "./views/distill/simplicity.js";
import * as dFormula from "./views/distill/formula.js";
import * as aOverview from "./views/align/overview.js";
import * as aResults from "./views/align/am.js";
import * as aTeacher from "./views/align/teacher.js";
import * as aTraining from "./views/align/training.js";
import * as aLog from "./views/align/log.js";
import * as sOverview from "./views/spp/overview.js";
import * as sModels from "./views/spp/models.js";
import * as sOthers from "./views/spp/others.js";
import * as sSpecs from "./views/spp/specs.js";
import * as sNumbers from "./views/spp/numbers.js";
import * as sAnalysis from "./views/spp/analysis.js";
import * as sSetup from "./views/spp/setup.js";
import * as sFamilies from "./views/spp/families.js";
import * as sScaling from "./views/spp/scaling.js";
import * as sMultiaxis from "./views/spp/multiaxis.js";
import * as sWindow from "./views/spp/window.js";
import * as sSeeds from "./views/spp/seeds.js";
import * as sCapability from "./views/spp/capability.js";

const DEFAULT_VIEWS = [
  { id: "results", label: "Results", mod: results },
  { id: "compare", label: "Compare", mod: compare },
  { id: "lineage", label: "Lineage", mod: lineage },
  { id: "prompts", label: "Prompts", mod: prompts },
  { id: "plots", label: "Plots", mod: plots, soon: true },
];
// Experiments whose data doesn't fit the generic views can list their own modules here.
const EXPERIMENT_VIEWS = {
  foody: DEFAULT_VIEWS,
  // One prompt per eval, so no Prompts tab. Spec prompt gathers the spec-in-context test (its models under every
  // prompt, its runs); Training and Likelihood show the midtraining runs (curves, document likelihoods before AFT);
  // Data shows how the training corpora were built.
  msm: [DEFAULT_VIEWS[0], DEFAULT_VIEWS[1], DEFAULT_VIEWS[2], { id: "spec", label: "Spec prompt", mod: specprompt },
    { id: "training", label: "Training", mod: training },
    { id: "likelihood", label: "Likelihood", mod: likelihood }, { id: "data", label: "Data", mod: datasets }],
  // Overview gathers the conditions, their diagnostics, evals and comparisons; Formula derives q and says how each model
  // was trained, in plain words; Data, Teacher and Training follow the pipeline (minimal pairs, probes and caches,
  // students); Results, Compare and Lineage are the shared views; Analysis reads the teacher caches crosswise (each spec
  // on its own and on the other branch).
  distill: [{ id: "overview", label: "Overview", mod: dOverview }, { id: "formula", label: "Formula", mod: dFormula },
    DEFAULT_VIEWS[0], DEFAULT_VIEWS[1], DEFAULT_VIEWS[2],
    { id: "data", label: "Data", mod: dData }, { id: "teacher", label: "Teacher", mod: dTeacher },
    { id: "training", label: "Training", mod: dTraining }, { id: "analysis", label: "Analysis", mod: dAnalysis },
    { id: "novelty", label: "Pro-novelty", mod: dNovelty },
    { id: "simplicity", label: "Pro-simplicity", mod: dSimplicity }],
  // Aggregates only, so none of the shared views' example answers: Overview (what was found), every AM run, the
  // teacher's diagnostics, the students, and what was run.
  align: [{ id: "overview", label: "Overview", mod: aOverview }, { id: "am", label: "AM results", mod: aResults },
    { id: "teacher", label: "Teacher", mod: aTeacher }, { id: "training", label: "Training", mod: aTraining },
    { id: "log", label: "What was run", mod: aLog }],
  // Aggregates only, as align: Overview (the students on docs-v5 after SFT), every model of IPE's experiment store by
  // name and how it is trained, the store's other models as one table against each mix's Base, the same arms with each
  // student model (Qwen, Olmo, Gemma), CE only and CE+KD self with more or fewer documents, every spec in context,
  // every number, four of the Overview's models compared section by section (with example CAE replies, the one text the
  // page shows), and how it was run.
  spp: [{ id: "overview", label: "Overview", mod: sOverview }, { id: "models", label: "Models", mod: sModels },
    { id: "others", label: "Other models", mod: sOthers }, { id: "families", label: "Across model families", mod: sFamilies },
    { id: "scaling", label: "Dataset scaling", mod: sScaling }, { id: "multiaxis", label: "Multi-axis", mod: sMultiaxis },
    { id: "window", label: "Window", mod: sWindow }, { id: "seeds", label: "Seeds", mod: sSeeds },
    { id: "capability", label: "General ability", mod: sCapability },
    { id: "specs", label: "Specs in context", mod: sSpecs },
    { id: "numbers", label: "All numbers", mod: sNumbers }, { id: "analysis", label: "Analysis", mod: sAnalysis },
    { id: "setup", label: "Setup", mod: sSetup }],
};
// Params that carry across tabs; view-specific ones (sort, ref, cfg…) are dropped on switch.
const SHARED = ["set", "models", "protocol", "split", "prompt", "pf", "lv", "measure"];

const app = document.getElementById("app");
const crumbs = document.getElementById("crumbs");
let lastRoute = "";

/** `navigated` is true for hash navigation; state tweaks (filters, picker) keep the popover and scroll. */
async function render(navigated = false) {
  const { exp: expId, view, params } = parseHash();
  const route = `${expId || ""}/${view || ""}`;
  const keepScroll = route === lastRoute ? window.scrollY : 0;
  lastRoute = route;
  if (navigated) {
    closeInfo();
    closeAnswers();
    document.querySelectorAll(".popover").forEach((el) => el.remove());
  }
  document.getElementById("tooltip").hidden = true;

  try {
    if (!expId) await renderHub();
    else await renderExperiment(expId, view, params);
  } catch (err) {
    console.error(err);
    app.replaceChildren(h("div", { class: "empty" }, h("h3", {}, "Couldn't load data"),
      h("p", {}, String(err.message || err)),
      h("p", {}, "Serve the docs/ folder over HTTP (", h("code", {}, "make serve"), "); browsers block data files opened from disk.")));
  }
  window.scrollTo(0, keepScroll);
}

async function renderHub() {
  const index = await loadIndex();
  document.title = "IPE Experiments";
  crumbs.replaceChildren();
  app.replaceChildren(
    h("section", { class: "hub-head" },
      h("div", { class: "eyebrow" }, "Research dashboard"),
      h("h1", { class: "title" }, "Experiments"),
      h("p", { class: "lede" }, "Runs, lineage and evaluation results across IPE experiments. Each experiment has its own sub-dashboard; pick one to explore its models and results.")),
    h("div", { class: "cards" },
      index.experiments.map((e) => h("a", { class: "card", href: hrefFor(e.id) },
        h("div", { class: "eyebrow" }, `Updated ${fmtDate(e.updated)}`),
        h("h3", {}, e.title),
        h("p", {}, e.summary),
        e.methods?.length && h("div", {}, e.methods.map((x) => h("span", { class: "tag", style: { marginLeft: 0, marginRight: "6px" } }, x))),
        h("div", { class: "stats" },
          h("div", { class: "stat" }, h("b", {}, e.counts.models), h("span", {}, "models")),
          h("div", { class: "stat" }, h("b", {}, e.counts.evals), h("span", {}, "eval runs"))))),
      h("div", { class: "card placeholder" },
        h("h3", { style: { fontSize: "19px" } }, "Add an experiment"),
        h("p", { style: { color: "var(--muted)" } }, "Write an adapter in collector/experiments/, register it in experiments.yaml, then run ", h("code", {}, "make collect"), "."))));
}

async function renderExperiment(expId, viewId, params) {
  const exp = await loadExperiment(expId);
  const m = exp.manifest;
  const views = EXPERIMENT_VIEWS[expId] || DEFAULT_VIEWS;
  const view = views.find((v) => v.id === viewId) || views[0];
  document.title = `${view.label} · ${m.title}`;

  crumbs.replaceChildren(h("a", { href: "#/" }, "Experiments"), h("span", { class: "sep" }, "/"),
    h("a", { href: hrefFor(expId) }, m.title), h("span", { class: "sep" }, "/"), h("span", {}, view.label));

  const shared = Object.fromEntries(Object.entries(params).filter(([k]) => SHARED.includes(k)));
  const body = h("div", { class: "view" });
  app.replaceChildren(
    h("section", { class: "exp-head" },
      h("div", { class: "eyebrow" }, "Experiment"),
      h("h1", { class: "title" }, m.title),
      h("p", { class: "lede" }, m.summary),
      h("div", { class: "meta" },
        h("span", {}, "Updated ", h("b", {}, fmtDate(m.updated, true)), " UTC"),
        h("span", {}, h("b", {}, m.counts.models), " models"),
        h("span", {}, h("b", {}, m.counts.evals), " eval runs"),
        h("span", {}, m.terms?.levels
          ? [h("b", {}, m.levels.length), ` ${exp.terms.levels.toLowerCase()} · `]
          : [h("b", {}, m.splits.length), " splits · ", h("b", {}, m.prompts.length), " prompts · "],
        h("b", {}, m.protocols.length), ` protocol${m.protocols.length > 1 ? "s" : ""}`)),
      h("nav", { class: "tabs", "aria-label": "Views" }, views.map((v) =>
        h("a", { href: hrefFor(expId, v.id, shared), "aria-current": v === view ? "page" : null },
          v.label, v.soon && h("span", { class: "soon" }, "soon"))))),
    body);
  view.mod.render(body, exp, params);
}

// ------------------------------------------------------------------ theme

const toggle = document.getElementById("theme-toggle");
toggle.addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  store.set("ipe-theme", root.dataset.theme);
});

window.addEventListener("hashchange", () => render(true));
window.addEventListener("statechange", () => render(false));
render(true);
