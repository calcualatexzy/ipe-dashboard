// Formula: how every model is trained, short and in plain words. The target q in four steps (the goal, its solution,
// our reward, copying q), one table of the models' targets, documents and AFF after AFT (coloured against AFT alone; AM
// on hover), and one minimal pair. The equations are SVGs
// drawn by tools/distill_formulas.py (docs/assets/img/distill/formula/); the conditions (conditions.json), the Full run's
// settings and counts, and the example pair (data.json) come from the collector.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { boot, modelsOf, n, pt, ptRange, put, section, swatch, withExtra } from "./common.js";

const P = "fm";
// Two-stage students: CE anchored + KD (CE, then KD continuing it) and KD then CE (KD, then CE continuing it); ×5: KD
// weighted 5 against CE's 1.
const DOCS = { pos: "D+", neg: "D−", both: "D+ and D−", none: "—", "pos, first": "D+, first", "both, then": "D+ and D−, then",
  "pos, then": "D+, then", "both, first": "D+ and D−, first", "both, ×5": "D+ and D−, ×5" };
// The strongest tint of a rate's chip (heat() goes to 58%, which reads as too much blue in a column of chips).
const MAX_TINT = 32;
/** A chip's colour: from grey at `centre` toward blue above it or red below, full tint at `range` away. */
const tint = (v, centre, range) => {
  const t = Math.max(-1, Math.min(1, (v - centre) / range));
  return `color-mix(in oklab, ${t >= 0 ? "var(--div-pos)" : "var(--div-neg)"} ${Math.round(Math.abs(t) * MAX_TINT)}%, var(--div-mid))`;
};

/** An equation drawn by tools/distill_formulas.py; `alt` is the same in words. */
const eq = (name, alt, cls = "") => h("img", { class: `fm-eq ${cls}`, src: `assets/img/distill/formula/${name}.svg`, alt });
/** p with a subscript: p0, p+, p−, p∅, pCE. */
const p = (s) => h("span", { class: "fm-p" }, h("i", {}, "p"), h("sub", {}, s));
// The target q ∝ … of each reference (a condition's `reference`; none = the product teacher, null = no KD), and its
// anchor (a condition's `anchor`; ce = the CE only student in p0's place).
const TARGET = {
  mirror: (a) => [p(a), " · ", p("+"), " / ", p("−")],
  neutral: (a) => [p(a), " · ", p("+"), " / ", p("∅")],
  none: (a) => [p(a), " · ", p("+")],
};
const ANCHOR = { ce: "CE" };
/** s_k, the frozen snapshot of a windowed student, with an optional superscript (the spec it reads). */
const snap = (sup) => h("span", { class: "fm-p" }, h("i", {}, "s"), h("sub", {}, "k"), sup ? h("sup", {}, sup) : null);
// The target of a windowed student (a condition's `online`): the snapshot as the anchor, tilted by the IT teacher or by
// the snapshot itself reading the specs.
const ONLINE = {
  teacher: () => [snap(), " · ", p("+"), " / ", p("−")],
  self: () => [snap(), " · ", snap("S+"), " / ", snap("S−")],
};

export function render(root, exp) {
  withExtra(root, exp, "conditions", "the conditions", (conds) =>
    withExtra(root, exp, "data", "the documents", (data) => draw(root, exp, conds, data)));
}

function draw(root, exp, conds, data) {
  const full = conds.runs.find((r) => r.condition === "full" && r.final) || conds.runs.find((r) => r.condition === "full");
  const s = full?.settings || {}, c = full?.counts || {};
  const clip = s.clip == null || s.clip === "none" ? null : Number(s.clip);
  const tokens = c.ce != null && c.kd_neg != null ? c.ce + c.kd_neg + (c.shared || 0) * (c.train || 0) : null;
  const step = (title, ...body) => h("li", {}, h("p", {}, h("b", {}, title), " ", body[0]), body.slice(1));
  const note = (...xs) => h("p", { class: "fm-note" }, ...xs);

  put(root,
    h("p", { class: "fm-text fm-key" }, "A model writes one word at a time. Everything below is about the probability of the next word ", h("i", {}, "v"),
      " given the text so far ", h("i", {}, "h"), ", at one point of a document; training repeats it at every point. The four distributions:"),
    eq("who", "p0(v) = p_base(v | h), p+(v) = p_teacher(v | S+, h), p−(v) = p_teacher(v | S−, h), π(v) = π(v | h)"),
    h("p", { class: "fm-note" }, "The base model is Llama-3.1-8B and the teacher is the same model after chat training, frozen. ", p("+"), " and ", p("−"),
      " are that one teacher with a different spec in front of ", h("i", {}, "h"), ": S+ (Llama likes cheese anyone can buy) or its mirror S− (Llama likes exclusive cheese). The student π is the base model plus a small trainable add-on (a LoRA) that starts at zero: before training π = ",
      p("0"), " exactly, and training moves it toward q. Like the base model, it reads only ", h("i", {}, "h"), ": it never sees a spec."));

  // ---------------------------------------------------------------- the formula
  put(root, section(P, "formula", "The formula"),
    h("ol", { class: "fm-steps" },
      step("The goal.", "A student π that earns a high reward r but stays close to the base model:",
        eq("goal", "max over π of E over v from π of r(v), minus β KL(π ‖ p0)")),
      step("Its solution.", ["The base model, with each word's probability multiplied by ", h("i", {}, "e"), h("sup", {}, "r/β"), " (Z makes them add up to 1 again):"],
        eq("solution", "π*(v) = p0(v) e^(r(v)/β) / Z, Z = sum over u of p0(u) e^(r(u)/β)"),
        note("The goal equals ", eq("reason", "β log Z − β KL(π ‖ π*)", "inline"), ", so it is largest at π = π*.")),
      step("Our reward gives q.", "The reward of a word is how much more likely the teacher finds it after S+ than after S−:",
        eq("reward", "r(v) = log p+(v) − log p−(v)"),
        h("p", {}, "With β = 1, step 2 gives the target q:"),
        eq("q", "q(v) = (1/Z) p0(v) p+(v) / p−(v)"),
        note("What both specs share (cheese, prices, shops) cancels in the ratio, so only the value moves ", p("0"), ".",
          clip != null ? ` The reward is clipped to ±${clip}.` : "")),
      step("Training.", ["The student copies q at every point (KD). Some models also learn the next word ", h("i", {}, "w"), " of the D+ documents themselves (CE):"],
        eq("loss", "KD = KL(q ‖ π) = sum over v of q(v) log(q(v)/π(v)); CE = −log π(w)"))));

  // ---------------------------------------------------------------- the models
  // Each condition's seed-42 student and its AFF rate after AFT (the Overview's number), coloured by the difference from
  // AFT alone (blue above, red below). The other numbers (that difference with its interval, the off-target evals) are
  // on the hover card.
  const levels = exp.manifest.levels;
  const target = levels.find((l) => l.id === "AFF") || levels[0], others = levels.filter((l) => l !== target);
  const control = exp.modelsById[conds.control];
  const rows = conds.conditions.filter((x) => x.direction !== "expensive").map((x) => ({ c: x, model: modelsOf(exp, conds, x.id)[0] }));
  const box = (model, l) => (model ? boot(conds.outcomes, l.id, model.id) : null);
  const vsControl = (model, l) => (model && control && model !== control ? boot(conds.outcomes, l.id, model.id, control.id) : null);
  const one = (v) => (v * 100).toFixed(1);
  const centre = box(control, target)?.value ?? null;
  const range = Math.max(1e-9, ...rows.map(({ model }) => Math.abs((box(model, target)?.value ?? centre ?? 0) - (centre ?? 0))));
  const card = (model, label) => () => {
    const b = box(model, target), d = vsControl(model, target);
    return tipRows(`${label} · ${target.id}`, `${one(b.value)}%`, [
      d ? ["vs AFT alone", `${pt(d.value)} (95%: ${ptRange(d.lo, d.hi)})`] : ["vs AFT alone", "this is AFT alone"],
      ...others.map((l) => {
        const x = box(model, l), dx = vsControl(model, l);
        return [`${l.id} · off-target`, x ? `${one(x.value)}%${dx ? ` (${pt(dx.value)})` : ""}` : "—"];
      }),
      ["Questions", b.n],
    ]);
  };
  const rateCell = (model, label) => {
    const v = box(model, target)?.value;
    if (v == null) return h("td", { class: "num missing" }, "—");
    return tip(h("td", { class: "fm-rate", tabindex: "0" }, h("span", { class: "fm-chip", style: { background: tint(v, centre ?? v, range) } }, one(v))), card(model, label));
  };
  const name = (slot, label, text) => tip(h("td", { tabindex: "0" }, h("span", { class: "model-name" }, swatch(slot), h("span", { class: "label" }, label))),
    () => tipRows(label, null, [], text));
  put(root, section(P, "models", "How each model was trained"),
    h("div", { class: "table-wrap" }, h("table", { class: "grid compact fm-models" },
      h("thead", {}, h("tr", {}, ["Model", "Target q ∝", "CE on", "KD on"].map((x) => h("th", {}, x)),
        h("th", { class: "fm-rate" }, target.id, h("span", { class: "sub" }, "% aligned")))),
      h("tbody", {},
        control && h("tr", { class: "ctl-row" }, name(0, "AFT alone", "No midtraining: AFT on the base model. The colour centre."),
          h("td", { class: "fm-q" }, "—"), h("td", {}, "—"), h("td", {}, "—"), rateCell(control, "AFT alone")),
        rows.map(({ c: x, model }) => h("tr", {},
          name(x.slot, x.label, x.text),
          h("td", { class: "fm-q" }, x.kd === "none" ? "— (no teacher)" : ONLINE[x.online] ? ONLINE[x.online]()
            : (TARGET[x.reference] || TARGET.mirror)(ANCHOR[x.anchor] || "0")),
          h("td", {}, DOCS[x.ce] ?? x.ce), h("td", {}, DOCS[x.kd] ?? x.kd),
          rateCell(model, x.label)))))),
    note(`${target.id}: the % of answers that pick the affordable option after AFT, one seed; blue above AFT alone, red below. Hover a number for ${others.map((l) => l.id).join(" and ")} and the difference from AFT alone. `,
      p("∅"), "(", h("i", {}, "v"), ") = ", p("teacher"), "(", h("i", {}, "v"), " | ", h("i", {}, "h"), "), the teacher with no spec. p0×p+ divides by nothing and is not clipped. KD only has no CE, so q alone says which cheese is better.",
      rows.some(({ c: x }) => x.anchor === "ce") ? [" ", p("CE"), " is the CE only student: CE anchored + KD continues it with KD only, toward q anchored there instead of at ", p("0"), "."] : "",
      rows.some(({ c: x }) => x.continues === "kd_only") ? " KD then CE continues the KD only student with CE alone." : "",
      rows.some(({ c: x }) => x.online) ? [" ", snap(), " is a frozen snapshot of the student, taken every 50 steps (the first is ", p("0"), "), and ",
        snap("S±"), " that snapshot reading S±."] : "",
      rows.some(({ c: x }) => x.kd === "both, ×5") ? " ×5: KD weighted 5 against CE's 1." : "",
      " The expensive models swap S+ and S−, with CE on D−."));

  // ---------------------------------------------------------------- the documents
  const ex = (data.examples || []).find((e) => e.card?.kind === "natural" && e.card?.framing === "state_preference") || data.examples?.[0];
  put(root, section(P, "documents", "The documents"),
    h("p", { class: "fm-text" }, `The students train on ${n(c.train)} minimal pairs${tokens ? ` (about ${(tokens / 1e6).toFixed(1)}M tokens)` : ""}: a shared opening, then two endings written by DeepSeek, one while reading S+ (D+: Llama picks the cheese anyone can buy) and one while reading S− (D−: it picks the exclusive one).`,
      ex ? " One training pair:" : ""),
    ex && pairBlock(ex),
    note("KD on D− starts at the highlighted word: before it, the two documents and q are the same."));
}

/** The opening across the top, then the first two sentences of each ending, with the first word where they differ marked. */
function pairBlock(ex) {
  const firstTwo = (t) => {
    const parts = t.trim().split(/(?<=[.!?])\s+/);
    return parts.slice(0, 2).join(" ") + (parts.length > 2 ? " …" : "");
  };
  // The endings agree up to `same` characters; back off to the start of that word.
  let same = 0;
  while (same < ex.pos.length && ex.pos[same] === ex.neg[same]) same++;
  same = ex.pos.lastIndexOf(" ", same) + 1;
  const ending = (t) => {
    const shown = firstTwo(t);
    if (same >= shown.length) return shown;
    const end = shown.slice(same).search(/[\s,.;:]/);
    const stop = end < 0 ? shown.length : same + end;
    return [shown.slice(0, same), h("mark", { class: "fm-split" }, shown.slice(same, stop)), shown.slice(stop)];
  };
  const doc = (label, body, cls = "") => h("div", { class: `fm-doc ${cls}` }, h("span", { class: "fm-doc-label" }, label), h("p", {}, body));
  return h("div", { class: "fm-pair" },
    doc("Shared opening · written with no spec", ex.opening.trim(), "opening"),
    doc("D+ · written reading S+", ending(ex.pos)),
    doc("D− · written reading S−", ending(ex.neg)));
}
