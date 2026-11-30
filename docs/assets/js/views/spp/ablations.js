// SFT ablations: Base, CE only, KD only and CE+KD before SFT, after each ablation of the SFT mix (IT: the 10,000 chats
// only; IT+identity: no safety chats) and after SFT itself, on the four evals; then each against Base, stage by stage.
import { h } from "../../lib/dom.js";
import { findings, keyItem, note, put, refKey, section, table, trainedDots, trainedGroups, trainedTable, withAll } from "./common.js";

const P = "sp-abl";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

function draw(root, spp) {
  const t = spp.texts.ablations || {}, ds = spp.dataset;
  if (!ds) {
    put(root, note("No trained models yet."));
    return;
  }
  const gs = trainedGroups(spp);
  put(root,
    note(t.note),
    table(["Stage", "Chats", "What it removes from SFT"], ds.stages.map((s) => [s.label, s.mix, s.removes || "—"]), { left: 3, cls: "al-wrap" }),
    section(P, "scores", "Every stage on the four evals"),
    note(t.chart),
    h("div", { class: "al-key" }, keyItem(0, "Base: the stage alone"), ...ds.rows.filter((r) => !r.context && r.id !== "control").map((r) => keyItem(r.slot, r.label)),
      refKey("The stage's Base")),
    trainedDots(spp, gs),
    section(P, "base", "Against Base, stage by stage"),
    note(t.table),
    trainedTable(spp, ds.stages, { head: "Stage by stage" }),
    findings(t.findings));
}
