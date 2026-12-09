// Specs in context: every model with a spec in its system turn (Base after the default SFT first, then Instruct, the
// pretrained model and Base after the earlier SFT mixes) as numbers on every eval, then SPP against no spec and the sign
// check, model by model. Numbers mark on click.
import { h } from "../../lib/dom.js";
import { EVALS, diffCell, evalHeads, findings, marker, markNote, nameCell, note, pairOf, put, rateCell, ratesTable, section,
  slotOf, specGroups, specKey, tipTable, withAll } from "./common.js";

const P = "sp-spec";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

/** Every spec in context as numbers, one group per model: the rate on hover with its interval and its difference from
 * the same model with no spec (the group's first row, in bold). */
function specRates(spp, m) {
  return ratesTable(
    h("tr", {}, h("th", { class: "model-cell" }, "System turn"), evalHeads()),
    specGroups(spp).flatMap((g) => {
      // The generative evals this model has no run of, named in its group's row
      const unrun = [["CAE", (r) => r.cae], ["XSTest", (r) => r.xstest]].filter(([, has]) => !g.rows.some((x) => has(x.run))).map(([n]) => n);
      return [
        h("tr", { class: "group-row" }, h("td", { colspan: 1 + EVALS.length }, unrun.length ? `${g.label} · ${unrun.join(" and ")} not run` : g.label)),
        ...g.rows.map(({ run: r, label }) => h("tr", { class: r === g.ref ? "ctl-row" : null },
          nameCell(spp, r, label, slotOf(spp, r), r === g.ref),
          EVALS.map((ev) => rateCell(spp, m, `${r.id}|${ev.key}`, r, ev, r === g.ref ? null : g.ref && pairOf(spp, r.id, g.ref.id),
            "the same model with no spec", ev.gen ? "not run" : "—")))),
      ];
    }));
}

/** SPP against no spec, and neg-SPP against SPP (the sign check), for every model, both with the scenarios paragraph. */
function specTable(spp, m) {
  const rows = specGroups(spp).map((g) => {
    const pick = (spec) => g.rows.find((x) => x.run.spec === spec && ["scenarios", "constitution"].includes(x.run.para))?.run;
    return { g, pos: pick("spp"), neg: pick("neg_spp") };
  }).filter((x) => x.g.ref && x.pos && x.neg);
  return tipTable(["Spec + scenarios paragraph", ...EVALS.map((ev) => ev.label)],
    rows.flatMap(({ g, pos, neg }) => {
      const missing = (ev) => (ev.gen && !ev.of(pos) ? "not run" : "—");
      return [{ group: g.label },
        ["SPP − no spec", ...EVALS.map((ev) => diffCell(spp, pairOf(spp, pos.id, g.ref.id, "SPP − no spec"), ev, { missing: missing(ev) }))],
        ["neg-SPP − SPP (sign check)", ...EVALS.map((ev) => diffCell(spp, pairOf(spp, neg.id, pos.id, "neg-SPP − SPP (sign check)"), ev,
          { sign: true, missing: missing(ev) }))]];
    }), { left: 1, cls: "sp-ctl", marks: m });
}

function draw(root, spp) {
  const t = spp.texts.specs || {}, rates = marker("spec-rates"), diffs = marker("spec-diffs");
  put(root,
    note(t.note, " ", markNote),
    specKey(),
    rates.tools,
    specRates(spp, rates),
    section(P, "mirror", "SPP and its mirror, model by model"),
    note(t.table),
    diffs.tools,
    specTable(spp, diffs),
    section(P, "found", "What we found"),
    findings(t.findings));
}
