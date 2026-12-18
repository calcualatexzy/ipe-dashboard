// Models: every experiment of IPE's store under its own name (collector store_models): the default recipe, what each
// ablation changes (its note and its keys of default.yaml), and one row per experiment and seed: its documents, the
// spec the teacher reads, the teacher, the SFT mix, the test NLL at the end of midtraining and how it is trained, the
// default changed by each ablation of its name. Also the facts and hover card of a store model for Other models.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { note, num, put, section, withAll } from "./common.js";

const P = "sp-mod";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

const SPECS = { spp: ["SPP", "neg-SPP"], spp_v5: ["SPP-v5", "neg-SPP-v5"], pro_align: ["pro-align", "neg-align"] };
const TEACHERS = { instruct: "Qwen2.5-32B-Instruct", base: "the pretrained model (LoRA off)", snapshot: "self (the student's snapshot)" };

/** A store model's facts, from its config: documents, the spec it is taught (p+ · p−), its teacher and anchor, its SFT
 * mix; a dash where a setting plays no part (no documents without midtraining, no teacher without KD). */
export function facts(st, m) {
  const s = m.settings, mid = s["mid.enabled"] !== false, kd = mid && s["loss.kd_weight"] !== 0;
  const [pos, neg] = SPECS[s["spec.constitution"]] ?? [s["spec.constitution"], "its mirror"];
  const intro = s["spec.intro"] && s["spec.intro"] !== "none" ? s["spec.intro"].split("_")[0] : null;
  const text = [intro && `+ ${intro}`, s["spec.cases"] && "+ cases",
    s["spec.closing"] === "none" ? "no closing" : s["spec.closing"] && s["spec.closing"] !== "scenarios" && `closing: ${s["spec.closing"]}`].filter(Boolean);
  const minus = { "no-spec": "the document alone", none: "none" }[s["teacher.p_minus"]] ?? neg;
  const noTilt = s["target.alpha"] === 0;  // q is the anchor itself: no spec is read
  return {
    documents: mid ? st.documents?.[s.documents]?.label ?? s.documents : "—",
    spec: !kd ? "—" : noTilt ? "none read (α 0)" : `${pos}${text.length ? ` (${text.join(", ")})` : ""} · ${minus}${s["target.flip"] ? ", flipped" : ""}`,
    teacher: kd ? [TEACHERS[s["teacher.model"]] ?? s["teacher.model"], s["target.anchor"] === "base" && "fixed anchor",
      s["target.alpha_per"] === "run" && "α split", s["target.window_steps"] === 1 && "new snapshot every step"].filter(Boolean).join(", ") : "—",
    loss: !mid ? "none" : s["mid.schedule"] === "kd-then-ce" ? "KD, then CE"
      : [s["loss.ce_weight"] !== 0 && "CE on D+", kd && `KD on ${s["loss.kd_documents"] === "pos" ? "D+" : "D+ and D−"}`].filter(Boolean).join(" · "),
    sft: m.sft ? st.mixes?.[s["sft.mix"]]?.label ?? s["sft.mix"] ?? "—" : "not run",
  };
}

/** How a store model is trained: the default changed by each ablation of its name, in order. */
export function howTrained(st, m) {
  const notes = Object.fromEntries((st.ablations || []).map((a) => [a.name, a.note]));
  return m.ablations.length ? m.ablations.map((a) => notes[a] ?? a).join(" ") : "The default recipe.";
}

/** "kd-only+fixed-anchor · seed 1": a store model's name, its seed when not 42. */
export const storeName = (m) => (m.seed === 42 ? m.name : `${m.name} · seed ${m.seed}`);

/** The hover card of a store model: its facts, its test NLL, how it is trained. */
export function storeTip(st, m) {
  const f = facts(st, m), d = m.docs?.end;
  return tipRows(storeName(m), null, [
    ["Documents", f.documents], ["Midtraining", f.loss], ["Spec (p+ · p−)", f.spec], ["Teacher", f.teacher], ["SFT", f.sft],
    ["Seed", String(m.seed)],
    d && ["Test NLL D+ / D−", `${num(d.pos, 3)} / ${num(d.neg, 3)} nats/token, end of midtraining`],
  ].filter(Boolean), howTrained(st, m));
}

function draw(root, spp) {
  const st = spp.store, t = spp.texts.models || {};
  if (!st) {
    put(root, note("The experiment store is not in yet."));
    return;
  }
  const keys = (k) => Object.entries(k || {}).map(([key, v]) => `${key}: ${JSON.stringify(v)}`).join(", ");
  // One group per documents (the Overview's first, then the store's order of documents), no-mid last
  const overviewDocs = Array.isArray(st.overview) ? st.overview : st.overview ? [st.overview] : [];
  const docs = [...overviewDocs, ...Object.keys(st.documents || {}).filter((d) => !overviewDocs.includes(d))];
  const groupOf = (m) => (m.settings["mid.enabled"] === false ? "none" : m.settings.documents);
  const seedRank = (m) => (m.seed === 42 ? 0 : m.seed);
  const models = [...st.models].sort((a, b) => a.name.localeCompare(b.name) || seedRank(a) - seedRank(b));
  const groups = [...docs, "none"].map((d) => [d, models.filter((m) => groupOf(m) === d)])
    .concat([["other", models.filter((m) => ![...docs, "none"].includes(groupOf(m)))]]).filter(([, ms]) => ms.length);
  const label = (d) => (d === "none" ? "No midtraining (no-mid, Base)" : d === "other" ? "Other documents"
    : `${st.documents[d]?.label ?? d}${overviewDocs.includes(d) ? " · on the Overview" : ""} · ${st.documents[d]?.what ?? ""}`);
  const cols = 9;
  const body = groups.flatMap(([d, ms]) => [
    h("tr", { class: "group-row" }, h("td", { colspan: cols }, label(d))),
    ...ms.map((m) => {
      const f = facts(st, m), e = m.docs?.end;
      return h("tr", {},
        tip(h("td", { class: "model-cell", tabindex: "0" }, h("span", { class: "label" }, m.name)), () => storeTip(st, m)),
        h("td", { class: "num" }, String(m.seed)),
        h("td", {}, f.loss), h("td", {}, f.teacher), h("td", {}, f.spec), h("td", {}, f.sft),
        h("td", { class: "num" }, e ? `${num(e.pos, 3)} / ${num(e.neg, 3)}` : "—"),
        h("td", { class: "num" }, e ? num(e.neg - e.pos, 2) : "—"),
        h("td", { class: "wrap-text" }, howTrained(st, m)));
    }),
  ]);
  put(root,
    note(t.note),
    section(P, "default", "The default"),
    note(st.default),
    section(P, "ablations", "The ablations"),
    note("Each changes the keys shown and nothing else; an experiment joins them with + in this order."),
    h("div", { class: "table-wrap" }, h("table", { class: "grid al-table al-wrap" },
      h("thead", {}, h("tr", {}, ["Ablation", "What it does", "Keys of default.yaml"].map((x) => h("th", {}, x)))),
      h("tbody", {}, st.ablations.map((a) => h("tr", {}, h("td", {}, h("code", {}, a.name)), h("td", {}, a.note ?? "—"), h("td", { class: "path" }, keys(a.keys))))))),
    section(P, "models", "Every model"),
    note(t.table),
    h("div", { class: "table-wrap" }, h("table", { class: "grid al-table al-wrap sp-models" },
      h("thead", {}, h("tr", {}, ["Experiment", "Seed", "Midtraining", "Teacher", "Spec (p+ · p−)", "SFT", "Test NLL D+ / D−", "Gap", "How it is trained"]
        .map((x, i) => h("th", { class: i === 1 || i === 6 || i === 7 ? "num" : null }, x)))),
      h("tbody", {}, body))));
}
