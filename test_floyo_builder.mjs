// Tests for what the Floyo fork changes in the Builder's JavaScript.
// Run: node test_floyo_builder.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const file = path.join(import.meta.dirname, 'web/js/krea2_builder.js');
let src = fs.readFileSync(file, 'utf8');
src = src.replace('const { app } = await import("../../scripts/app.js");', 'const app = globalThis.__testApp;');
src = src.replace('const { api } = await import("../../scripts/api.js");', 'const api = globalThis.__testApi;');
src += '\nglobalThis.__t = { Builder, loraList, loraFile, showEditor };\n';

class El {
    constructor(tag) { this.tag = tag; this.style = {}; this.children = []; this.events = {}; this.textContent = ''; }
    append(...items) { this.children.push(...items); }
    insertBefore(item) { this.children.push(item); }
    addEventListener(name, fn) { this.events[name] = fn; }
}

const names = (...n) => ({ LoraLoader: { input: { required: { lora_name: [n, {}] } } } });
const shared = ['shared.safetensors', 'krea2_softwatercolor.safetensors', 'detail_v1.safetensors', 'detail_v2.safetensors'];
const own = ['mychar.safetensors', 'people/anna_v1.5.safetensors'];
const fetched = [];
let prompt = {};
let frames = [];
const app = {
    registerExtension(ext) { this.ext = ext; },
    async graphToPrompt(...args) { this.args = args; return { workflow: {}, output: prompt }; },
};
const sandbox = {
    console: { ...console, info() {}, error() {} }, WeakRef,
    document: { createElement: (tag) => new El(tag) },
    window: { LiteGraph: { registered_node_types: { LoraLoader: { nodeData: names(...shared, ...own).LoraLoader } } } },
    requestAnimationFrame: (fn) => frames.push(fn),
    __testApp: app,
    __testApi: { fetchApi: async (url) => { fetched.push(url); return { ok: true, json: async () => names('fallback.safetensors') }; } },
};
vm.runInNewContext(src, sandbox, { filename: 'krea2_builder.js' });
const { Builder, loraList, loraFile, showEditor } = sandbox.__t;

const builder = (state, extra = {}) => ({ class_type: 'Krea2RegionalBuilder',
    inputs: { regions_data: typeof state === 'string' ? state : JSON.stringify(state), ...extra } });
const named = (node) => Object.entries(node.inputs).filter(([k]) => k.startsWith('floyo_lora_')).map(([, v]) => v);

// ---- the list is the one of the normal loader, with a team's own LoRAs
assert.deepEqual([...await loraList()], [...shared, ...own]);
assert.equal(fetched.length, 0, 'the list is in memory, no request is needed');
console.log('PASS the Builder lists a team\'s own LoRAs');

// ---- a name means the same file as in caption_utils._resolve_lora_name
assert.equal(loraFile('MyChar'), 'mychar.safetensors');
assert.equal(loraFile('people\\anna_v1.5.safetensors'), 'people/anna_v1.5.safetensors');
assert.equal(loraFile('anna_v1.5'), 'people/anna_v1.5.safetensors');
assert.equal(loraFile('softwater'), 'krea2_softwatercolor.safetensors');
assert.equal(loraFile('detail'), null, 'two files fit');
assert.equal(loraFile('gone.safetensors'), null);
console.log('PASS typed names');

// ---- every LoRA of the Builder is named in the run, each once
const row = (name) => ({ name, strength: 1 });
prompt = {
    1: builder({
        regions: [
            { desc: 'a knight', loras: [row('mychar.safetensors'), row(''), row('None')] },
            { desc: 'a wizard <lora:anna_v1.5:0.8> in blue <lora:mychar>', loras: [row('shared.safetensors')] },
            { desc: 'no loras' },
        ],
        base_loras: [row('krea2_softwatercolor.safetensors'), row('detail'), row('gone.safetensors')],
    }, { width: 1024 }),
    '7:2': builder({ regions: [], base_loras: [row('mychar.safetensors')] }),   // inside a subgraph
    3: { class_type: 'KSampler', inputs: { seed: 1 } },
    4: { class_type: 'Krea2RegionalBuilder', inputs: { regions_data: ['9', 0] } },
    5: builder('not json'),
    6: builder(''),
};
const before = JSON.stringify([prompt[3], prompt[4], prompt[6]]);
const res = await app.graphToPrompt('graph');
assert.equal(res.output, prompt);
assert.deepEqual(app.args, ['graph']);
assert.deepEqual(named(prompt[1]), ['krea2_softwatercolor.safetensors', 'gone.safetensors', 'mychar.safetensors',
    'shared.safetensors', 'people/anna_v1.5.safetensors']);
assert.equal(prompt[1].inputs.width, 1024);
assert.deepEqual(named(prompt['7:2']), ['mychar.safetensors']);
assert.equal(JSON.stringify([prompt[3], prompt[4], prompt[6]]), before, 'other nodes stay as they are');
console.log('PASS the run names every LoRA file');

prompt = {
    1: builder('not json'), 2: builder('null'), 3: builder('[1, 2]'), 4: builder({ regions: 7, base_loras: 'x' }),
    5: builder({ regions: [null, 3, { loras: {}, desc: 5 }] }), 9: builder({ base_loras: [null, 4, row('mychar.safetensors')] }),
};
await app.graphToPrompt();
for (const id of [1, 2, 3, 4, 5]) assert.deepEqual(named(prompt[id]), []);
assert.deepEqual(named(prompt[9]), ['mychar.safetensors'], 'one broken Builder must not hide the others');
console.log('PASS broken data does not stop a run');

// ---- a refresh of the canvas brings new uploads
await app.ext.refreshComboInNodes(names(...shared, ...own, 'new_upload.safetensors'));
assert.equal(loraFile('new_upload'), 'new_upload.safetensors');
await app.ext.refreshComboInNodes({ LoraLoader: { input: { required: { lora_name: ['COMBO', { options: ['v3.safetensors'] }] } } } });
assert.deepEqual([...await loraList()], ['v3.safetensors']);
console.log('PASS refresh');

// ---- buttons that cannot work on Floyo are gone
const b = Object.create(Builder.prototype);
Object.assign(b, { node: { widgets: [] }, state: { regions: [], base_loras: [row('v3.safetensors')], grid: { guide: 'none', n: 16 } } });
b.setTool = () => {};
b.buildToolbars();
const labels = b.bar1.children.map((e) => e.textContent);
for (const label of ['Copy', 'Paste', 'Clear']) assert(labels.includes(label), label);
for (const label of ['Caption', 'Grab BG']) assert(!labels.includes(label), label);
const cells = b.loraRow(b.state.base_loras, 0, () => {});
assert.equal(cells.children.map((e) => e.textContent).join(''), '✕', 'LoRA row: name, strength, remove');
console.log('PASS buttons');

// ---- after Undo the new editor takes the place of the old one
const screen = { shown: null };
const host = (name) => ({ name, get isConnected() { return screen.shown === this; }, replaceWith(other) { screen.shown = other; } });
const run = () => { const f = frames; frames = []; f.forEach((fn) => fn()); };
const first = host('first'), second = host('second'), third = host('third');
screen.shown = first;
showEditor({ id: 5, k2b: { host: first } });
run();
assert.equal(screen.shown, first);
showEditor({ id: 5, k2b: { host: second } });   // Undo, the old frontend keeps the first editor
run();
assert.equal(screen.shown, second);
showEditor({ id: 5, k2b: { host: third } });    // Undo, the new frontend shows the new one itself
screen.shown = third;
run();
assert.equal(screen.shown, third);
showEditor({ id: 6, k2b: { host: host('other node') } });
showEditor({ id: 7 });
run();
assert.equal(screen.shown, third, 'another node must not take the place');
console.log('PASS Undo');
console.log('\nAll Floyo builder tests passed.');
