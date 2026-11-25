// Layout assertions for the Create tab: the full-text reader and the
// "pages saved but no cards" banner. jsdom has no layout engine, so this
// checks the cascade directly (which rule wins for each property) rather
// than the pixels. Run with: node tests/ui/layout.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { JSDOM } from "jsdom";

const here = dirname(fileURLToPath(import.meta.url));
const css = readFileSync(join(here, "..", "..", "app", "web", "style.css"), "utf8");

const dom = new JSDOM(`<html><head><style>${css}</style></head><body>
<div class="page-list expanded">
  <div class="page-item collapsed"><button class="page-toggle">x</button><div class="page-preview">t</div></div>
  <div class="page-item expanded"><button class="page-toggle">x</button><div class="page-preview">t</div></div>
</div>
<div class="banner warn"><strong>a</strong><span>b</span></div>
<div class="flashcard reading"><div class="fc-source"></div></div>
<div class="unfinished-list"><div class="unfinished-item">x</div></div>
</body></html>`);

const rules = [];
for (const sheet of dom.window.document.styleSheets) {
  for (const r of sheet.cssRules) if (r.selectorText) rules.push([r.selectorText, r.style]);
}
const declared = (sel, prop) =>
  rules.filter(([s]) => s === sel).map(([, st]) => st.getPropertyValue(prop)).filter(Boolean);

let failures = 0;
function check(name, cond) {
  console.log(`${cond ? "ok  " : "FAIL"} ${name}`);
  if (!cond) failures += 1;
}

// The toggle is deliberately quiet: an inline text link, not a bar.
check("toggle is inline, not full width", !declared(".page-toggle", "width").includes("100%"));
check("toggle reads as a link", declared(".page-toggle", "border-bottom-style").includes("dotted"));
check("toggle has no filled background", declared(".page-toggle", "background").includes("none"));
check("toggle is muted until hovered", declared(".page-toggle", "color").includes("var(--muted)"));

// Collapsed pages are clipped to a few lines...
check("collapsed preview is clipped", declared(".page-item.collapsed .page-preview", "max-height").includes("4.5em"));

// ...expanded pages must actually grow and scroll, not stay at 16em.
const expandedMax = declared(".page-item.expanded .page-preview", "max-height");
check("expanded preview grows to 60vh", expandedMax.includes("60vh"));
check("expanded preview scrolls inside", declared(".page-item.expanded .page-preview", "overflow").includes("auto"));
check("expanded preview drops the fade mask", declared(".page-item.expanded .page-preview", "mask-image").length === 0);
check("expanded list grows to 82vh", declared(".page-list.expanded", "max-height").includes("82vh"));

// The page-excerpt pane must scale with the card, not sit at a fixed px cap.
check("excerpt pane is not px-capped", !declared(".fc-source", "max-height").includes("px"));
check(
  "excerpt pane flexes to fill the card",
  declared(".fc-source", "flex").some((v) => /^1 1 0(px)?$/.test(v.trim()))
);
check("excerpt pane scrolls", declared(".fc-source", "overflow-y").includes("auto"));
check("reading mode grows the card", declared(".flashcard.reading", "height").length > 0);
check(
  "reading mode stays inside the window",
  declared(".flashcard.reading", "height").some((v) => v.includes("100vh"))
);

// No dead rule left behind from the old small "Show full text" link.
check("old .page-expand rule removed", rules.every(([s]) => s !== ".page-expand"));

// The warning must be visible.
check("banner is not hidden", !declared(".banner", "display").includes("none"));
check("banner has a coloured edge", declared(".banner", "border-left-width").includes("4px"));
check("unfinished rows are laid out", declared(".unfinished-item", "display").includes("flex"));

if (failures) {
  console.error(`\n${failures} layout check(s) failed`);
  process.exit(1);
}
console.log("\nall layout checks passed");
