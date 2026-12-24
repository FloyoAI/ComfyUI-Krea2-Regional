"""Tests for what the Floyo fork changes. CPU only, on ComfyUI's real Krea 2
module.

Run:  COMFYUI_PATH=/path/to/ComfyUI python test_floyo.py
"""
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.environ.get("COMFYUI_PATH", os.path.expanduser("~/ComfyUI")))
import utils.extra_config  # noqa: F401  as ComfyUI does, before another "utils"
from comfy.cli_args import args
args.cpu = True

import safetensors.torch
import torch

import comfy.model_base
import comfy.model_patcher
import comfy.ops
import comfy.patcher_extension
import comfy.supported_models
import comfy.utils
import folder_paths
from comfy.patcher_extension import WrappersMP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caption_utils as cap
import ideogram_bridge
import krea2_builder
import krea2_detailer as kd
import krea2_regional as kr

torch.manual_seed(0)
CFG = dict(features=64, tdim=32, txtdim=48, heads=4, kvheads=2, multiplier=4,
           layers=2, patch=2, channels=16, txtlayers=3, txtheads=4, txtkvheads=4)


def krea2(dtype=torch.float32):
    conf = comfy.supported_models.Krea2({"image_model": "krea2", **CFG})
    conf.set_inference_dtype(dtype, None)
    conf.custom_operations = comfy.ops.disable_weight_init
    model = comfy.model_base.Krea2(conf, device="cpu")
    for name, mod in model.diffusion_model.named_modules():
        if getattr(mod, "in_features", None) and getattr(mod, "weight", 0) is None:
            mod.weight = torch.nn.Parameter(torch.empty(
                mod.out_features, mod.in_features, dtype=dtype), requires_grad=False)
            if mod.comfy_need_lazy_init_bias:
                mod.bias = torch.nn.Parameter(
                    torch.empty(mod.out_features, dtype=dtype), requires_grad=False)
    gen = torch.Generator().manual_seed(1)
    for p in model.diffusion_model.parameters():
        p.data = torch.randn(p.shape, generator=gen, dtype=torch.float32).mul(0.02).to(dtype)
    model.eval()
    return model


def patcher(model):
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


def raises(fn, *parts):
    try:
        fn()
    except ValueError as e:
        for part in parts:
            assert part in str(e), f"{part!r} is missing in: {e}"
        return str(e)
    raise AssertionError("expected a ValueError")


# ---- LoRA files with the same numbers under the names different trainers use
base = krea2()
LAYERS = ["blocks.0.attn.wq", "blocks.0.attn.wk", "blocks.0.attn.wv",
          "blocks.0.attn.gate", "blocks.0.attn.wo", "blocks.1.mlp.gate",
          "blocks.1.mlp.up", "blocks.1.mlp.down",
          "txtfusion.layerwise_blocks.0.attn.wq",
          "txtfusion.refiner_blocks.1.mlp.down", "txtfusion.projector",
          "txtmlp.1", "txtmlp.3", "first", "last.linear", "tmlp.0", "tmlp.2",
          "tproj.1"]
theirs = {ours[:-len(".weight")]: d[:-len(".weight")] for d, ours in
          comfy.utils.krea2_to_diffusers({"layers": CFG["layers"]}).items()
          if not d.endswith("attn.to_out.weight")}
under = lambda n: n.replace(".", "_")
STYLES = {
    "diffusion_model. (ai-toolkit)": lambda n: "diffusion_model." + n,
    "lora_unet_ (musubi, kohya)": lambda n: "lora_unet_" + under(n),
    "base_model.model. (fal)": lambda n: "base_model.model." + n,
    "transformer.": lambda n: "transformer." + n,
    "lora_transformer_": lambda n: "lora_transformer_" + under(n),
    "no prefix": lambda n: n,
    "no prefix, diffusers": lambda n: theirs[n],
    "lora_unet_, diffusers": lambda n: "lora_unet_" + under(theirs[n]),
    "lora_transformer_, diffusers": lambda n: "lora_transformer_" + under(theirs[n]),
    "transformer., diffusers": lambda n: "transformer." + theirs[n],
    "diffusion_model., diffusers": lambda n: "diffusion_model." + theirs[n],
    "base_model.model., diffusers": lambda n: "base_model.model." + theirs[n],
    "lycoris_, diffusers": lambda n: "lycoris_" + under(theirs[n]),
}
gen = torch.Generator().manual_seed(2)
numbers = {}
for n in LAYERS:
    w = base.diffusion_model.get_submodule(n).weight
    numbers[n] = (torch.randn(4, w.shape[1], generator=gen) * 0.2,
                  torch.randn(w.shape[0], 4, generator=gen) * 0.2)
folder = tempfile.mkdtemp()


def lora_file(name, naming, down="lora_down", up="lora_up", extra=None):
    sd = dict(extra or {})
    for n, (a, b) in numbers.items():
        sd[f"{naming(n)}.{down}.weight"] = a.contiguous()
        sd[f"{naming(n)}.{up}.weight"] = b.contiguous()
    path = os.path.join(folder, name)
    safetensors.torch.save_file(sd, path)
    return path


# ---- a full pass through the real nodes: Krea2LoRA -> prompt -> Apply Regional
x = torch.randn(1, 16, 16, 16)
cond = [[torch.randn(1, 3, CFG["txtlayers"] * CFG["txtdim"]), {}]]
region_cond = [[torch.randn(1, 2, CFG["txtlayers"] * CFG["txtdim"]), {}]]
left = torch.zeros(1, 64, 64)
left[:, :, :32] = 1.0
folder_paths.get_full_path_or_raise = lambda kind, name: os.path.join(folder, name)


def picture(lora_name=None, strength=1.0, **apply):
    loras = kr.Krea2LoRA().build(lora_name, strength)[0] if lora_name else None
    regions = kr.Krea2RegionalPrompt().build(region_cond, left, loras)[0]
    m, c = kr.Krea2ApplyRegional().apply(
        patcher(base), cond, regions, restrict_img_attn=False,
        adaptive_masks="off", region_lock_strength=0.0, **apply)
    to = dict(m.model_options["transformer_options"], cond_or_uncond=[0])
    comfy.patcher_extension.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL, kr.BUNDLE_KEY, kr._diffusion_wrapper, to)
    m.patch_model(device_to="cpu")
    try:
        with torch.no_grad():
            return base.diffusion_model(x, torch.tensor([0.5]), c[0][0],
                                        transformer_options=to)
    finally:
        m.unpatch_model()


plain = picture()
want = None
for i, (style, naming) in enumerate(STYLES.items()):
    a_b = ("lora_A", "lora_B") if i % 2 else ("lora_down", "lora_up")
    lora_file(f"style{i}.safetensors", naming, *a_b)
    got = picture(f"style{i}.safetensors")
    want = got if want is None else want
    assert (want - plain).abs().max() > 1e-4, "the LoRA must change the picture"
    assert torch.equal(got, want), f"{style}: not the same picture"
assert torch.equal(picture(), plain), "a run must leave nothing in the model"
print(f"1) {len(STYLES)} ways to name the layers, one picture: ok")

# ---- the Regional Detailer finds the same layers
def load(name):
    return comfy.utils.load_torch_file(os.path.join(folder, name), safe_load=True)


for i, style in enumerate(STYLES):
    m = kr._apply_to_whole_picture(patcher(base), load(f"style{i}.safetensors"), 1.0, style)
    assert len(m.patches) == len(LAYERS), f"{style}: {len(m.patches)} layers"
print("2) the Regional Detailer finds every layer of every file: ok")


# ---- a LoRA that changes nothing stops the run
def save(name, sd):
    safetensors.torch.save_file(sd, os.path.join(folder, name))


save("flux.safetensors", {
    "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": torch.ones(4, 8),
    "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": torch.ones(8, 4)})
save("loha.safetensors", {f"diffusion_model.blocks.0.attn.wq.hada_{k}": torch.ones(4, 4)
                          for k in ("w1_a", "w1_b", "w2_a", "w2_b")})
# another model whose layers have the same diffusers names, but another size
save("qwen.safetensors", {
    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.ones(4, 48),
    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.ones(48, 4)})
save("qwen_lokr.safetensors", {
    "transformer.transformer_blocks.0.attn.to_q.lokr_w1": torch.ones(4, 4),
    "transformer.transformer_blocks.0.attn.to_q.lokr_w2": torch.ones(12, 12)})
save("conv.safetensors", {
    "diffusion_model.first.lora_A.weight": torch.ones(4, 64, 1, 1),
    "diffusion_model.first.lora_B.weight": torch.ones(64, 4, 1, 1)})
for name in ("flux", "loha", "qwen", "qwen_lokr", "conv"):
    raises(lambda: picture(name + ".safetensors"), f'LoRA "{name}.safetensors"',
           "no layer that fits Krea 2")
# only layers that cannot be masked: used for the whole picture, or an error
save("time.safetensors", {k: v for k, v in load("style0.safetensors").items()
                          if ".tmlp." in k})
assert not torch.equal(picture("time.safetensors"), plain)
raises(lambda: picture("time.safetensors", unmaskable_layers="skip"),
       "left out here")
print("3) a LoRA without a usable layer is an error: ok")

# ---- LoRA names
names = ["mychar.safetensors", "a/hero.safetensors", "b/hero.safetensors",
         "styles\\watercolor.safetensors", "styles/savanna.safetensors",
         "detail_v1.safetensors", "detail_v2.safetensors", "Eva.safetensors",
         "eva.safetensors", "only/here.safetensors", "anna_v1.safetensors",
         "people/anna_v1.5.safetensors"]
folder_paths.get_filename_list = lambda kind: names
for typed, file in {
        "MyChar": "mychar.safetensors", "styles/watercolor": names[3],
        "a/hero.safetensors": "a/hero.safetensors", "savan": names[4],
        "eva.safetensors": "eva.safetensors", "Eva.safetensors": "Eva.safetensors",
        "anna_v1.5": "people/anna_v1.5.safetensors",
        "anna_v1": "anna_v1.safetensors"}.items():
    assert cap._resolve_lora_name(typed) == file, typed
for typed in ("gone.safetensors", "gone",
              "anna.safetensors",         # not savanna, not anna_v1
              "old/here.safetensors", "here.safetensors", "old/here"):
    raises(lambda: cap._resolve_lora_name(typed),
           f'LoRA "{typed}" was not found', "models/loras")
raises(lambda: cap._resolve_lora_name("hero"),
       "a/hero.safetensors, b/hero.safetensors")
raises(lambda: cap._resolve_lora_name("detail"), "more than one file")
raises(lambda: cap._resolve_lora_name("EVA"), "Eva.safetensors, eva.safetensors")
for tag, got in {"<lora:hero>": [("hero", 1.0)], "<lora:hero: 0.8>": [("hero", 0.8)],
                 "< LoRA : a/hero.safetensors:-1>": [("a/hero.safetensors", -1.0)],
                 "<lora:hero:0>": []}.items():
    assert cap._extract_lora_tags(f"a knight, {tag}") == ("a knight", got), tag
for tag in ("<lora:hero:0.8:0.8>", "<lora:hero:0,8>", "<lora:hero:0..8>", "<lora:hero:>",
            "<lora::0.8>", "<lora:hero:nan>"):
    raises(lambda: cap._extract_lora_tags(f"a knight, {tag}, armor"), tag, "<lora:mychar:0.8>")
print("4) missing and ambiguous LoRA names, and tags with a typo, are errors: ok")

# ---- a LoRA that is blocked for the team, named in a text only
names[:] = ["style0.safetensors", "time.safetensors"]
floyo = types.ModuleType("floyo")
floyo.floyo = types.SimpleNamespace(restricted_open_source_filenames=["style0.safetensors"])
before = {k: sys.modules.get(k) for k in ("floyo", "floyo.floyo")}
sys.modules.update({"floyo": floyo, "floyo.floyo": floyo.floyo})
raises(lambda: cap._load_lora_entry("style0", 1.0), "blocked for your team")
raises(lambda: kr.Krea2LoRA().build("style0.safetensors", 1.0), "blocked for your team")
assert cap._load_lora_entry("time", 1.0)["label"] == "time.safetensors"
floyo.floyo.restricted_open_source_filenames = None
assert cap._load_lora_entry("style0", 1.0)["label"] == "style0.safetensors"
for k, v in before.items():
    sys.modules.pop(k)
    if v is not None:
        sys.modules[k] = v
print("5) a LoRA that is blocked for the team stops the run: ok")
assert not cap._LORA_SD_CACHE, "no team's LoRA stays in memory"


# ---- Builder and Ideogram node: no region is dropped together with its LoRA
class Clip:
    def tokenize(self, text):
        return text

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 2, CFG["txtlayers"] * CFG["txtdim"]), {}]]


def builder(regions, **kw):
    a = dict(clip=Clip(), width=64, height=64, grow_px=0, feather_px=0,
             base_prompt="", background="", aesthetics="", lighting="",
             medium="", region_append="", import_mode="when empty",
             regions_data=json.dumps({"regions": regions}), layout_in_base="off")
    builder.all = krea2_builder.Krea2RegionalBuilder().build(**{**a, **kw})
    return builder.all["result"][0]


row = [{"name": "style0.safetensors", "strength": 1.0}]
box = {"x": 0, "y": 0, "w": 0.5, "h": 1}
good = {**box, "desc": "a knight", "loras": row}
assert len(builder([good, {**box, "desc": ""}])) == 1, "an empty box alone is fine"
raises(lambda: builder([good, {**box, "desc": "", "loras": row}]),
       "style0.safetensors", "region 2 has no prompt")
raises(lambda: builder([{**box, "desc": "<lora:style0:0.8>"}]),
       '"style0"', "region 1 has no prompt")
for off in ({"w": 0.001}, {"x": 1.1, "w": 0.3}, {"x": 1.0, "w": 0.02},   # outside the picture
            {"w": None}, {"shape": "poly"}, {"shape": "poly", "points": [[0, 0], [1, 1]]}):
    raises(lambda: builder([{**box, "desc": "a sky"}, {**good, **off}]), "region 2 is too small")
    assert len(builder([{**good, **off, "loras": []}, good])) == 1, "without a LoRA it is left out"
assert len(builder([{**box, "desc": "", "loras": [{**row[0], "strength": 0}]}])) == 0


def caption(*elements):
    return json.dumps({"compositional_deconstruction": {"elements": list(elements)}})


placed = {"type": "obj", "desc": "a knight", "bbox": [0, 0, 1000, 500]}
unplaced = {"type": "obj", "desc": "a wizard <lora:style0>"}
def ideogram(cap_json, lora_map=""):
    return ideogram_bridge.Krea2RegionsFromIdeogram().build(
        Clip(), cap_json, 64, 64, 0, 0, "normalized", "yx", lora_map,
        True, True, False, "", "", "")[0]


outside = {**unplaced, "bbox": [100, 1100, 800, 1400]}   # pixels of a wide picture
for bad in (unplaced, outside):
    raises(lambda: builder([], import_json=caption(placed, bad)), '"style0"', "no box inside")
# a caption that cannot be used, and a node whose regions cannot be read
cut_off = caption({**placed, "desc": "a knight <lora:style0>"})[:-9]
raises(lambda: builder([], import_json=cut_off), "not complete JSON")
raises(lambda: builder([], import_json="Here it is:\n```json\n" + cut_off), "not complete JSON")
raises(lambda: builder([], import_json="a knight <lora:style0>"), "needs a caption in JSON")
wrong = [{"elements": [placed]}, {"regions": [good]},   # no part of a caption
         {"high_level_description": "a duel", "elements": [{**placed, "desc": "a knight <lora:style0>"}]},
         json.loads(caption({**placed, "description": "a knight <lora:style0>"})),
         # what a language model makes of it
         {"compositional_deconstruction": [placed]},
         {"compositional_deconstruction": {"elements": placed}},
         {"high_level_description": "a duel", "style_description": "oil paint"}]
for bad in [json.dumps(w) for w in wrong] + [caption(placed) + " <lora:style0>"]:
    raises(lambda: builder([], import_json=bad), "not in the expected form")
    raises(lambda: ideogram(bad), "not in the expected form")
assert len(builder([good], import_json=cut_off)) == 1, "not read when there are regions"
raises(lambda: builder([], regions_data='{"regions": ['), "Draw them again")


assert ideogram(caption(placed), "KNIGHT => style0 @ 0.5")[0]["loras"][0]["strength"] == 0.5
raises(lambda: ideogram(caption(placed), "wizard => style0"), 'rule "wizard" fits no region')
raises(lambda: ideogram(caption(placed), "2 => style0"), 'rule "2" fits no region')
raises(lambda: ideogram("just a text", "* => style0"), 'rule "*" fits no region')
for bad in (unplaced, outside):
    raises(lambda: ideogram(caption(placed, bad)), '"style0"', "no box inside")
raises(lambda: ideogram(cut_off), "not complete JSON")
assert ideogram("{red|blue} hair") == [], "a plain text with braces is still a prompt"
assert len(ideogram(caption(placed), "knight => style0\n1 => style0.safetensors")[0]["loras"]) == 1
assert len(ideogram(caption(placed), "knight => time\n1 => style0")[0]["loras"]) == 2
assert ideogram(caption(placed), "wizard => style0 @ 0")[0]["loras"] == []
for typo in ("wizard -> style0", "=> style0", "wizard =>", "# note\nwizard => @ 0.5"):
    raises(lambda: ideogram(caption(placed), typo), "lora_map, line", "wizard => mychar")

# base LoRAs: picked in the editor before a caption comes in, or typed as a tag
picked = json.dumps({"regions": [], "base_loras": [{"name": "time.safetensors", "strength": 0.3}]})
tagged = json.loads(caption(placed))
tagged["high_level_description"] = "a duel <lora:style0:0.7>"
kw = dict(regions_data=picked, import_json=json.dumps(tagged))
builder([], **kw)
used_loras = lambda: [(e["label"], e["strength"]) for e in builder.all["result"][2]]
assert used_loras() == [("time.safetensors", 0.3), ("style0.safetensors", 0.7)]
shown = json.loads(builder.all["ui"]["k2b_state"][0])["base_loras"]
assert [r["name"] for r in shown] == ["time.safetensors", "style0"], shown
off = json.dumps({"base_loras": [{"name": "style0", "strength": 0}]})
builder([], regions_data=off, import_json=json.dumps(tagged))
assert used_loras() == [("style0.safetensors", 0.7)], "a row that is off does not count"
builder([], import_mode="always", **kw)
assert used_loras() == [("style0.safetensors", 0.7)], "always: the caption decides"
builder([], base_prompt="a duel <lora:style0:0.7>", background="fog <lora:time>")
assert used_loras() == [("style0.safetensors", 0.7), ("time.safetensors", 1.0)]
assert builder.all["result"][4] == "a duel. fog"
builder([], base_prompt="line one\n\nline two")
assert builder.all["result"][4] == "line one\n\nline two", "a text without a tag stays as it is"
raises(lambda: builder([good], region_append="oil paint <lora:style0>"), "takes no LoRA tags")
print("6) a LoRA never disappears with its region: ok")

# ---- Regional Detailer: the LoRA is used, and one that does not fit is an error
used = []


def sample(model, seed, steps, cfg, sampler, scheduler, pos, neg, latent, denoise):
    used.append(len(model.patches))
    return (latent,)


class Vae:
    encode = staticmethod(lambda img: img)
    decode = staticmethod(lambda img: img)


ksampler = kd.nodes.common_ksampler
kd.nodes.common_ksampler = sample


def detail(lora):
    region = {"cond": region_cond[0][0], "mask": left, "loras": [
        {"sd": load(lora), "strength": 1.0, "label": lora}]}
    kd.Krea2RegionalDetailer().detail(
        torch.zeros(1, 64, 64, 3), patcher(base), Vae, [region], 0, 1, 1.0,
        "euler", "simple", 0.2, detail_size=256, detail_target="full region")


detail("style2.safetensors")   # fal's names
detail("style5.safetensors")   # diffusers names
assert used == [len(LAYERS)] * 2, used
raises(lambda: detail("flux.safetensors"), 'LoRA "flux.safetensors"')
raises(lambda: detail("qwen.safetensors"), 'LoRA "qwen.safetensors"')
regions = kr.Krea2RegionalPrompt().build(region_cond, left)[0]
patched = kr.Krea2ApplyRegional().apply(patcher(base), cond, regions, False)[0]
raises(lambda: kd.Krea2RegionalDetailer().detail(
    torch.zeros(1, 64, 64, 3), patched, Vae, regions, 0, 1, 1.0, "euler", "simple", 0.2),
    "Connect the base MODEL")
kd.nodes.common_ksampler = ksampler
print("7) Regional Detailer uses the LoRA or stops: ok")

# ---- a bf16 file with some float32 layers, as krea2_turbo_bf16 is
mixed = krea2(torch.bfloat16)
for n in ("first", "last.linear", "tmlp.0", "tmlp.2"):
    mod = mixed.diffusion_model.get_submodule(n)
    mod.weight.data, mod.bias.data = mod.weight.data.float(), mod.bias.data.float()


def forward(p):
    p.patch_model(device_to="cpu")
    try:
        with torch.no_grad():
            return mixed.diffusion_model(
                x.bfloat16(), torch.tensor([0.5]), cond[0][0].bfloat16(),
                transformer_options={})
    finally:
        p.unpatch_model()


try:
    forward(patcher(mixed))
    raise AssertionError("expected the dtype error of the untouched copy")
except RuntimeError as e:
    assert "dtype" in str(e), e
assert forward(kr._cast_mixed_weights(patcher(mixed))).isfinite().all()
quantized = krea2()
quantized.model_config.quant_config = {"mixed_ops": True}
assert kr._cast_mixed_weights(patcher(quantized)).force_cast_weights is False
print("8) bf16 file with float32 layers runs, quantized files untouched: ok")

# ---- a whole sampling run, with the options made the way comfy.samplers does it
def held(m):
    """What a model still holds of its last run."""
    return (list(kr._ADD_CACHE)
            + list(m.model_options["transformer_options"][kr.BUNDLE_KEY]["_rt"])
            + [k for k, layer in m.object_patches.items()
               if layer.__dict__.get("_k2b_cast")])


def sample_run(m, c, steps=(1.0, 0.8, 0.6, 0.4), stop_after=None, negative=None,
               noise=None):
    """-> the output of the last step. negative: the conditioning of the calls
    for the negative prompt, which ComfyUI can make on their own."""
    lock = m.model_options.get("sampler_post_cfg_function", [])
    m.patch_model(device_to="cpu")
    try:
        for t in steps[:stop_after]:
            for rows, ctx in (([0], c), ([1], negative))[:2 if negative is not None else 1]:
                to = comfy.patcher_extension.merge_nested_dicts(
                    {}, m.model_options["transformer_options"], copy_dict1=False)
                to["cond_or_uncond"] = rows
                comfy.patcher_extension.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL, kr.BUNDLE_KEY, kr._diffusion_wrapper, to)
                with torch.no_grad():
                    got = base.diffusion_model(x if noise is None else noise,
                                               torch.tensor([t]), ctx,
                                               transformer_options=to)
                if rows == [0]:
                    out = got
                else:
                    sample_run.negative = got
            for hook in lock:
                out = hook({"denoised": out, "sigma": torch.tensor([t]), "model": base})
        return out
    finally:
        m.unpatch_model()
        m.cleanup()   # ComfyUI calls it when sampling ends, also after an error


def apply(regions, base_loras=None, **kw):
    a = dict(restrict_img_attn=False, adaptive_masks="off", region_lock_strength=0.0)
    m, c = kr.Krea2ApplyRegional().apply(patcher(base), cond, regions,
                                         base_loras=base_loras, **{**a, **kw})
    return m, c[0][0]


def lora(name, strength=1.0):
    return kr.Krea2LoRA().build(name, strength)[0]


def region(mask, loras=None, prev=None, c=region_cond):
    return kr.Krea2RegionalPrompt().build(c, mask, loras, prev)[0]


# two LoRAs with layers that can be masked only
save("first.safetensors", {k: v for k, v in load("style0.safetensors").items()
                           if ".blocks." in k})
save("second.safetensors", {k: torch.randn_like(v) * 0.2 for k, v in
                            load("first.safetensors").items()})

# ---- adaptive masks: ComfyUI copies the options for every model call
one = region(left, lora("first.safetensors"))
off, refine, free = (sample_run(*apply(one, adaptive_masks=mode)) for mode in
                     ("off", "refine boxes", "free (ignore boxes)"))
assert not torch.equal(off, refine), '"refine boxes" must do something'
assert not torch.equal(off, free), '"free (ignore boxes)" must do something'
m, c = apply(one, adaptive_masks="refine boxes")
assert torch.equal(sample_run(m, c), refine) and torch.equal(sample_run(m, c), refine)
# a negative prompt of the same length, in calls of its own
negative = torch.randn_like(c)
assert torch.equal(sample_run(m, c, negative=negative), refine)
assert torch.equal(sample_run.negative, base.diffusion_model(
    x, torch.tensor([0.4]), negative, transformer_options={})), "it must run clean"
print("9) adaptive masks work, also with separate calls for the negative prompt: ok")

# ---- nothing of a run stays, also when it was stopped
m, c = apply(one, adaptive_masks="refine boxes", region_lock_strength=1.0,
             region_lock_start=0.0, region_lock_end=1.0)
first = sample_run(m, c)
sample_run(m, c, stop_after=1, noise=torch.randn_like(x))
assert torch.equal(sample_run(m, c), first), "a stopped run must leave nothing behind"
assert not held(m), held(m)
print("10) every run starts fresh and leaves nothing on the GPU: ok")

# ---- the main case: two characters, each LoRA in its own half
right = 1.0 - left


def two(l, r):
    regions = region(right, lora(r) if r else None,
                     region(left, lora(l) if l else None))
    return sample_run(*apply(regions, restrict_img_attn=True))


A, B = "first.safetensors", "second.safetensors"
none, a, b, ab, ba = two(None, None), two(A, None), two(None, B), two(A, B), two(B, A)
L, R = (..., slice(0, 8)), (..., slice(8, 16))
close = lambda p, q: (p - q).abs().max() < 1e-4
assert not close(a[L], none[L]) and close(a[R], none[R]), "LoRA A only on the left"
assert not close(b[R], none[R]) and close(b[L], none[L]), "LoRA B only on the right"
assert close(ab[L], a[L]) and close(ab[R], b[R]), "both, each in its own half"
assert not close(ba[L], ab[L]) and not close(ba[R], ab[R]), "swapped is another picture"
print("11) two LoRAs, each in its own region: ok")

# ---- base LoRAs: the whole file is used, and once
nothing = region(left)
assert not torch.equal(sample_run(*apply(nothing, lora("time.safetensors"))),
                       sample_run(*apply(nothing)))
raises(lambda: apply(nothing, lora("time.safetensors"), base_loras_exclude_regions=True),
       "left out here")
both = krea2_builder._dedup_loras(
    krea2_builder._entries([{"name": "style0", "strength": 0.4}]) + lora("style0.safetensors"))
assert [e["strength"] for e in both] == [0.4], "the same LoRA from two places counts once"

# the base_loras output is not connected to Apply Regional
for node in (lambda **kw: builder([good], **kw) and builder.all["result"],
             lambda base_prompt="": ideogram_bridge.Krea2RegionsFromIdeogram().build(
                 Clip(), caption(placed), 64, 64, 0, 0, "normalized", "yx",
                 "base => time" if base_prompt else "", True, True, False, "", "", "")):
    regions, conditioning, base_loras = node(base_prompt="a duel <lora:time>")[:3]
    join = lambda loras: kr.Krea2ApplyRegional().apply(
        patcher(base), conditioning, regions, False, base_loras=loras)
    raises(lambda: join(None), '"time.safetensors"', "Connect the base_loras output")
    raises(lambda: join(lora("style0.safetensors")), '"time.safetensors"')
    join(base_loras)
    # with a base conditioning from another node, and with a second Builder behind it
    raises(lambda: apply(regions), '"time.safetensors"', "Connect the base_loras output")
    apply(regions, base_loras)
    chained = builder([good], prev_regions=regions)
    raises(lambda: apply(chained), '"time.safetensors"', "extra_base_loras")
    chained = builder([good], prev_regions=regions, extra_base_loras=base_loras)
    apply(chained, builder.all["result"][2])
    regions, conditioning, base_loras = node()[:3]
    join(None)
print("12) base LoRAs: ok")

# ---- strength 0 is off, also for a LoRA that does not fit
assert torch.equal(sample_run(*apply(region(left, lora("qwen.safetensors", 0.0)),
                                     lora("time.safetensors", 0.0))),
                   sample_run(*apply(nothing)))

assert lora("gone.safetensors", 0.0) == [], "it is not even read"

# ---- two more ways to lose a LoRA without a word
void = torch.zeros_like(left)
for mask in (void, void[0], torch.cat([void, left])):   # of a batch, the first one counts
    raises(lambda: apply(region(mask, lora("first.safetensors"))),
           '"first.safetensors"', "the mask of region 1 is empty")
apply(region(void))
apply(region(torch.cat([left, void]), lora("first.safetensors")))
raises(lambda: kr.Krea2ApplyRegional().apply(apply(one)[0], cond, one, False),
       "chain the regions with prev_regions")
sampler = {"inputs": {"model": ["1", 0], "positive": ["9", 1], "seed": 9, "names": ["9", "x", "y"]}}
raises(lambda: apply(one, prompt={"10": sampler}, node_id="9"), "connect the MODEL output")
apply(one, prompt={"10": sampler, "11": {"inputs": {"model": ["9", 0]}}}, node_id="9")
apply(one, prompt={"11": {"inputs": {"model": ["9", 0]}}}, node_id="9")
apply(one, prompt={"10": sampler}, node_id="8")
print("13) strength 0, an empty mask and a chained Apply Regional: ok")

# ---- ComfyUI's real KSampler on the small model
adapt = apply(one, adaptive_masks="refine boxes", region_lock_strength=0.5)


def real(positive, negative, cfg=1.0):
    return ksampler(adapt[0], 1, 4, cfg, "euler", "simple", [[positive, {}]],
                    [[negative, {}]], {"samples": torch.zeros(1, 16, 16, 16)})[0]["samples"]


first = real(adapt[1], cond[0][0])
assert first.isfinite().all() and torch.equal(real(adapt[1], cond[0][0]), first)
assert real(adapt[1], cond[0][0], cfg=2.0).isfinite().all()
assert real(adapt[1], torch.zeros_like(adapt[1]), cfg=2.0).isfinite().all()
assert torch.equal(real(adapt[1], cond[0][0]), first) and not held(adapt[0])
for negative in (cond[0][0], torch.zeros_like(adapt[1])):   # the Builder's base_conditioning
    raises(lambda: real(cond[0][0], negative), "CONDITIONING output of Krea2 Apply Regional")
print("14) the real KSampler: ok")
print("\nall floyo tests passed")
