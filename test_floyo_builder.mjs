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
src += '\nglobalThis.__t = { Builder, loraList, loraFiles, showEditor, forget: () => { LORA_LIST = null; } };\n';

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
let server = {};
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
    __testApi: { fetchApi: async (url) => { fetched.push(url); return { ok: true, json: async () => server }; } },
};
vm.runInNewContext(src, sandbox, { filename: 'krea2_builder.js' });
const { Builder, loraList, loraFiles, showEditor, forget } = sandbox.__t;
const files = (name) => [...loraFiles(name)];

const builder = (state, extra = {}) => ({ class_type: 'Krea2RegionalBuilder',
    inputs: { regions_data: typeof state === 'string' ? state : JSON.stringify(state), ...extra } });
const named = (node) => Object.entries(node.inputs).filter(([k]) => k.startsWith('floyo_lora_')).map(([, v]) => v);

// ---- the list is the one of the normal loader, with a team's own LoRAs
assert.deepEqual([...await loraList()], [...shared, ...own]);
assert.equal(fetched.length, 0, 'the list is in memory, no request is needed');
console.log('PASS the Builder lists a team\'s own LoRAs');

// ---- a name means the same file as in caption_utils._resolve_lora_name
assert.deepEqual(files('MyChar'), ['mychar.safetensors']);
assert.deepEqual(files('people\\anna_v1.5.safetensors'), ['people/anna_v1.5.safetensors']);
assert.deepEqual(files('anna_v1.5'), ['people/anna_v1.5.safetensors']);
assert.deepEqual(files('softwater'), ['krea2_softwatercolor.safetensors']);
assert.deepEqual(files('detail'), ['detail_v1.safetensors', 'detail_v2.safetensors'], 'two files fit: the run has to see both');
assert.deepEqual(files('gone.safetensors'), ['gone.safetensors'], 'a file name is never replaced by a similar one');
assert.deepEqual(files('old/mychar.safetensors'), ['old/mychar.safetensors']);
assert.deepEqual(files('old/mychar'), []);
assert.deepEqual(files('nothing_like_it'), []);
await app.ext.refreshComboInNodes(names('Eva.safetensors', 'eva.safetensors'));
assert.deepEqual(files('EVA'), ['Eva.safetensors', 'eva.safetensors']);
assert.deepEqual(files('eva.safetensors'), ['eva.safetensors']);
await app.ext.refreshComboInNodes(names(...shared, ...own));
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
assert.deepEqual(named(prompt[1]), ['krea2_softwatercolor.safetensors', 'detail_v1.safetensors', 'detail_v2.safetensors',
    'gone.safetensors', 'mychar.safetensors', 'shared.safetensors', 'people/anna_v1.5.safetensors']);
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

// ---- names in the texts of the other node, and in a text that is wired in
prompt = {
    1: { class_type: 'Krea2RegionsFromIdeogram', inputs: { caption_json: '{"desc":"a wizard <lora:mychar:0.9>"}',
        lora_map: '# note => nothing\nwizard => shared @ 0.8\nbase=>anna_v1.5\nno rule' } },
    2: { class_type: 'Krea2RegionsFromIdeogram', inputs: { caption_json: ['8', 0], lora_map: '' } },
    3: builder({ regions: [] }, { import_json: ['8', 0] }),
    4: builder({ regions: [{ desc: 'a knight' }] }, { import_json: ['8', 0], import_mode: 'when empty' }),
    5: builder({ regions: [{ desc: 'a knight' }] }, { import_json: ['8', 0], import_mode: 'always' }),
    6: builder({ regions: [], base_loras: [{ name: 'shared.safetensors', strength: 0 }] },
        { base_prompt: 'a duel <lora:mychar>', background: ['8', 0] }),
    7: { class_type: 'Krea2RegionsFromIdeogram', inputs: { caption_json: '{}', lora_map: ['9', 0] } },
    10: { class_type: 'Krea2RegionsFromIdeogram', inputs: { caption_json:
        JSON.stringify({ desc: 'x <lora:people\\anna_v1.5.safetensors: 0.8> <lora:shared:0>' }) } },
    13: builder({ regions: [] }, { base_prompt: ['14', 0] }),
    14: { class_type: 'StringConcatenate', inputs: { string_a: ['15', 0], string_b: 'end', loop: ['14', 0] } },
    15: { class_type: 'PrimitiveStringMultiline', inputs: { value: 'a knight <lora:mychar>' } },
    12: { class_type: 'Krea2RegionsFromIdeogram', inputs: { caption_json:
        '```json\n{"desc": "<lora:people\\\\anna_v1.5.safetensors>"}\n```',
        lora_map: '1 => shared.safetensors @ 0\n2 => mychar.safetensors @ +0.8\n * => softwater@home' } },
    11: { class_type: 'Krea2RegionsFromIdeogram', inputs: { caption_json: '{"desc": "<lora:\\u006dychar>"}' } },
    8: { class_type: 'PrimitiveStringMultiline', inputs: { value: 'text <lora:softwater> text' } },
    9: { class_type: 'PrimitiveStringMultiline', inputs: { value: '1 => mychar\n2 => shared @ 0.5' } },
};
await app.graphToPrompt();
assert.deepEqual(named(prompt[4]), [], 'a caption that is not used names nothing');
assert.deepEqual(named(prompt[5]), ['krea2_softwatercolor.safetensors']);
assert.deepEqual(named(prompt[6]), ['mychar.safetensors', 'krea2_softwatercolor.safetensors'], 'strength 0 is off');
assert.deepEqual(named(prompt[7]), ['mychar.safetensors', 'shared.safetensors']);
assert.deepEqual(named(prompt[1]), ['mychar.safetensors', 'shared.safetensors', 'people/anna_v1.5.safetensors']);
assert.deepEqual(named(prompt[2]), ['krea2_softwatercolor.safetensors']);
assert.deepEqual(named(prompt[3]), ['krea2_softwatercolor.safetensors']);
assert.deepEqual(named(prompt[8]), []);
assert.deepEqual(named(prompt[10]), ['people/anna_v1.5.safetensors'], 'a Windows path in a caption');
assert.deepEqual(named(prompt[11]), ['mychar.safetensors']);
assert.deepEqual(named(prompt[13]), ['mychar.safetensors'], 'a text that goes through another node');
assert.deepEqual(named(prompt[12]), ['people/anna_v1.5.safetensors', 'mychar.safetensors']);
console.log('PASS names inside texts');

// ---- a new wire at the outputs of Apply Regional changes its inputs, so ComfyUI runs it again
prompt = { 1: { class_type: 'UNETLoader', inputs: {} }, 9: { class_type: 'Krea2ApplyRegional', inputs: { model: ['1', 0] } },
    10: { class_type: 'KSampler', inputs: { model: ['9', 0], positive: ['9', 1], seed: 9 } } };
await app.graphToPrompt();
assert.equal(prompt[9].inputs.floyo_outputs_in_use, '0,1');
prompt[10].inputs.model = ['1', 0];
await app.graphToPrompt();
assert.equal(prompt[9].inputs.floyo_outputs_in_use, '1');
assert.deepEqual(prompt[10].inputs, { model: ['1', 0], positive: ['9', 1], seed: 9 }, 'other nodes stay as they are');
console.log('PASS the outputs of Apply Regional');

// ---- a refresh of the canvas brings new uploads
await app.ext.refreshComboInNodes(names(...shared, ...own, 'new_upload.safetensors'));
assert.deepEqual(files('new_upload'), ['new_upload.safetensors']);
await app.ext.refreshComboInNodes({ LoraLoader: { input: { required: { lora_name: ['COMBO', { options: ['v3.safetensors'] }] } } } });
assert.deepEqual([...await loraList()], ['v3.safetensors']);
console.log('PASS refresh');

// ---- without the list in memory it comes from the server, in either form
const inMemory = sandbox.window.LiteGraph;
sandbox.window.LiteGraph = undefined;
for (const lora_name of [[['a.safetensors']], ['COMBO', { options: ['a.safetensors'] }]]) {
    forget();
    server = { LoraLoader: { input: { required: { lora_name } } } };
    assert.deepEqual([...await loraList()], ['a.safetensors']);
}
forget();
server = {};
assert.deepEqual([...await loraList()], []);
assert(fetched.length >= 3);
sandbox.window.LiteGraph = inMemory;
await app.ext.refreshComboInNodes(names('v3.safetensors'));
console.log('PASS list from the server');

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

// ---- strength: 0 is off, not 1
const strength = cells.children[1];
for (const [typed, saved] of [['0', 0], ['-0.5', -0.5], ['0.8', 0.8], ['', 1]]) {
    strength.value = typed;
    strength.onchange();
    assert.equal(b.state.base_loras[0].strength, saved, `typed "${typed}"`);
    assert.equal(Number(strength.value), saved, 'the field shows what is used');
}
console.log('PASS strength');

// ---- a region without a prompt says so
assert.equal(b.regionLabel({ desc: ' ' }, 0), '1. no prompt');
assert.equal(b.regionLabel({ desc: 'a knight' }, 1), '2. a knight');
assert.equal(b.regionLabel({ rtype: 'text', text: 'HELLO' }, 2), '3. "HELLO"');
console.log('PASS region label');

// ---- after Undo the new editor takes the place of the old one
const screen = { shown: null };
const run = () => { const f = frames; frames = []; f.forEach((fn) => fn()); };
const graph = { nodes: {}, getNodeById(id) { return this.nodes[id]; } };
const add = (id, name, g = graph) => {
    const host = { name, get isConnected() { return screen.shown === this; }, replaceWith(other) { screen.shown = other; } };
    const node = { id, graph: g, k2b: { host } };
    g.nodes[id] = node;
    showEditor(node);
    return host;
};
screen.shown = add(5, 'first');
run();
assert.equal(screen.shown.name, 'first');
add(5, 'second');                               // Undo, the old frontend keeps the first editor
run();
assert.equal(screen.shown.name, 'second');
screen.shown = add(5, 'third');                 // Undo, the new frontend shows the new one itself
run();
assert.equal(screen.shown.name, 'third');
add(6, 'other id');
add(5, 'in a subgraph', { nodes: {}, getNodeById(id) { return this.nodes[id]; } });
showEditor({ id: 7 });
run();
assert.equal(screen.shown.name, 'third', 'a node that is in use keeps its editor');
console.log('PASS Undo');
console.log('\nAll Floyo builder tests passed.');
