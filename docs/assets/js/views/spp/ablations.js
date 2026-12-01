// SFT ablations: Base, CE only, KD only and CE+KD after SFT, before SFT and after each ablation of the SFT mix (IT: the
// 10,000 chats only; IT+identity: no safety chats), as numbers on the four evals; then each against Base, stage by
// stage. SFT leads every table. Numbers mark on click.
import { h } from "../../lib/dom.js";
import { findings, marker, markNote, note, put, section, stagesFirst, table, trainedGroups, trainedRates, trainedTable,
  withAll } from "./common.js";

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
  const stages = stagesFirst(spp), rates = marker("abl-rates"), diffs = marker("abl-diffs");
  put(root,
    note(t.note),
    table(["Stage", "Chats", "What it removes from SFT"], stages.map((s) => [s.label, s.mix, s.removes || "—"]), { left: 3, cls: "al-wrap" }),
    section(P, "scores", "Every stage on the four evals"),
    note(t.rates, " ", markNote),
    rates.tools,
    trainedRates(spp, trainedGroups(spp), rates),
    section(P, "base", "Against Base, stage by stage"),
    note(t.table),
    diffs.tools,
    trainedTable(spp, stages, { head: "Stage by stage", marks: diffs }),
    findings(t.findings));
}
