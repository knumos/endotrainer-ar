/* Defensive UI regressions: literal educational labels, no executable fixtures.
   The two DOM-only helpers are read from the production source and exercised in
   isolation; the tiny DOM model rejects HTML parsing APIs entirely. */
const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const root = path.resolve(__dirname, "../.."), src = path.join(root, "web/src");
const app = fs.readFileSync(path.join(src, "app.js"), "utf8");

class Node {
  constructor(tag, text = "") { this.tagName = tag; this.children = []; this.dataset = {}; this._text = text; }
  set innerHTML(_) { throw new Error("HTML parsing is not allowed in UI construction"); }
  set textContent(text) { this.children = []; this._text = String(text); }
  get textContent() { return this._text + this.children.map((n) => n.textContent).join(""); }
  appendChild(n) { this.children.push(n); return n; }
  replaceChildren() { this.children = []; this._text = ""; }
  get options() { return this.children; }
}
const document = { createElement: (tag) => new Node(tag), createTextNode: (text) => new Node("#text", text) };
function helper(name) {
  const start = app.indexOf(`  function ${name}(`);
  assert.notEqual(start, -1, `missing production helper ${name}`);
  const end = app.indexOf("\n  }", start);
  assert.notEqual(end, -1);
  return vm.runInNewContext(`(${app.slice(start, end + 4)})`, { document });
}

test("UI sources do not parse dynamic strings as HTML", () => {
  for (const file of fs.readdirSync(src).filter((p) => /\.(js|html)$/.test(p))) {
    const text = fs.readFileSync(path.join(src, file), "utf8");
    assert.doesNotMatch(text, /\b(?:innerHTML|outerHTML)\s*=|\b(?:insertAdjacentHTML|createContextualFragment)\s*\(|document\.write\s*\(/, file);
  }
});

test("mode buttons preserve all shared names, titles, IDs and bold numbers", () => {
  const data = JSON.parse(fs.readFileSync(path.join(root, "shared/endotrainer_data.json"), "utf8"));
  const modes = [...data.modes, data.sim3d.mode];
  const mb = new Node("div");
  helper("fillModeButtons")(mb, modes);
  assert.equal(mb.children.length, modes.length + 1);
  assert.equal(mb.children[0].textContent, "Off");
  assert.equal(mb.children[0].dataset.mode, "0");
  modes.forEach((mode, i) => {
    const button = mb.children[i + 1];
    assert.equal(button.tagName, "button");
    assert.equal(button.dataset.mode, String(mode.id));
    assert.equal(button.title, `${mode.title} (${mode.id})`);
    assert.equal(button.textContent, `${mode.id} ${mode.name}`);
    assert.deepEqual(button.children.map((n) => n.tagName), ["b", "#text"]);
  });
});

test("educational labels with punctuation stay literal and rebuilds replace nodes", () => {
  const mb = new Node("div"), fill = helper("fillModeButtons");
  const mode = { id: 2, name: 'Estación <izquierda> & derecha', title: 'Óptica "30°" & práctica' };
  fill(mb, [mode]); fill(mb, [mode]);
  assert.equal(mb.children.length, 2);
  assert.equal(mb.children[1].textContent, `2 ${mode.name}`);
  assert.equal(mb.children[1].title, `${mode.title} (2)`);
  assert.equal(mb.children[1].children[1].tagName, "#text");
});

test("camera options preserve literal labels, device IDs, USB hints and selection", () => {
  const sel = new Node("select"), fill = helper("fillCameraOptions");
  const devs = [{ deviceId: 'camera & "A"', label: 'USB <laboratorio> & cámara' }, { deviceId: "second", label: "" }];
  fill(sel, devs, devs[0].deviceId);
  assert.deepEqual(sel.options.map((o) => o.value), ["demo", "environment", "user", devs[0].deviceId, "second"]);
  assert.equal(sel.options[3].textContent, `${devs[0].label} (USB-C)`);
  assert.equal(sel.options[4].textContent, "Cámara 2");
  assert.equal(sel.value, devs[0].deviceId);
  assert.ok(sel.options.every((o) => o.tagName === "option" && o.children.length === 0));
  fill(sel, [], "second");
  assert.equal(sel.options.length, 3);
  assert.equal(sel.value, "demo");
});
