"""Tests for what the Floyo fork changes. CPU only, on ComfyUI's real Krea 2
module.

Run:  COMFYUI_PATH=/path/to/ComfyUI python test_floyo.py
"""
import os
import sys
import tempfile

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
import comfy.sd
import comfy.supported_models
import folder_paths
from comfy.patcher_extension import WrappersMP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caption_utils as cap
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
    return comfy.model_patcher.ModelPatcher(model, load_device="cpu", offload_device="cpu")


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
    "no prefix, diffusers": lambda n: theirs[n],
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

# ---- ComfyUI's own loader (used by the Regional Detailer) reads them as well
for i, style in enumerate(STYLES):
    sd = cap._load_lora_file(os.path.join(folder, f"style{i}.safetensors"))
    m = comfy.sd.load_lora_for_models(patcher(base), None, sd, 1.0, 0.0)[0]
    assert len(m.patches) == len(LAYERS), f"{style}: {len(m.patches)} layers"
print("2) ComfyUI's loader finds every layer of every file: ok")

# ---- a LoRA that changes nothing stops the run
other = {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": torch.ones(4, 8),
         "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": torch.ones(8, 4)}
safetensors.torch.save_file(other, os.path.join(folder, "flux.safetensors"))
raises(lambda: picture("flux.safetensors"), 'LoRA "flux.safetensors"', "Krea 2")
loha = {f"diffusion_model.blocks.0.attn.wq.hada_{k}": torch.ones(4, 4)
        for k in ("w1_a", "w1_b", "w2_a", "w2_b")}
safetensors.torch.save_file(loha, os.path.join(folder, "loha.safetensors"))
raises(lambda: picture("loha.safetensors"), "normal LoRA or LoKr")
# only layers that cannot be masked: used globally, or left out on request
only_time = {k: v for k, v in cap._load_lora_file(
    os.path.join(folder, "style0.safetensors")).items() if ".tmlp." in k}
safetensors.torch.save_file(only_time, os.path.join(folder, "time.safetensors"))
assert not torch.equal(picture("time.safetensors"), plain)
assert torch.equal(picture("time.safetensors", unmaskable_layers="skip"), plain)
print("3) a LoRA without a usable layer is an error: ok")

# ---- LoRA names
files = ["mychar.safetensors", "a/hero.safetensors", "b/hero.safetensors",
         "styles\\watercolor.safetensors", "detail_v1.safetensors",
         "detail_v2.safetensors"]
folder_paths.get_filename_list = lambda kind: files
assert cap._resolve_lora_name("MyChar") == "mychar.safetensors"
assert cap._resolve_lora_name("styles/watercolor") == files[3]
assert cap._resolve_lora_name("a/hero.safetensors") == "a/hero.safetensors"
raises(lambda: cap._resolve_lora_name("gone.safetensors"),
       'LoRA "gone.safetensors" was not found', "models/loras")
raises(lambda: cap._resolve_lora_name("hero"),
       "a/hero.safetensors, b/hero.safetensors")
raises(lambda: cap._resolve_lora_name("detail"), "more than one file")
print("4) missing and ambiguous LoRA names are errors: ok")

# ---- Regional Detailer: the LoRA is used, and one that does not fit is an error
used = []


def sample(model, seed, steps, cfg, sampler, scheduler, pos, neg, latent, denoise):
    used.append(len(model.patches))
    return (latent,)


class Vae:
    encode = staticmethod(lambda img: img)
    decode = staticmethod(lambda img: img)


kd.nodes.common_ksampler = sample


def detail(lora):
    region = {"cond": region_cond[0][0], "mask": left, "loras": [
        {"sd": cap._load_lora_file(os.path.join(folder, lora)), "strength": 1.0,
         "label": lora}]}
    kd.Krea2RegionalDetailer().detail(
        torch.zeros(1, 64, 64, 3), patcher(base), Vae, [region], 0, 1, 1.0,
        "euler", "simple", 0.2, detail_size=256, detail_target="full region")


detail("style2.safetensors")   # fal's names
detail("style5.safetensors")   # diffusers names
assert used == [len(LAYERS)] * 2, used
raises(lambda: detail("flux.safetensors"), 'LoRA "flux.safetensors"')
print("5) Regional Detailer uses the LoRA or stops: ok")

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
print("6) bf16 file with float32 layers runs, quantized files untouched: ok")

# ---- adaptive masks: ComfyUI copies the options for every model call
def sample_run(m, steps=(1.0, 0.8, 0.6, 0.4), stop_after=None):
    """The model calls of one sampling run, with the options made the way
    comfy.samplers makes them. -> the output of the last step"""
    m.patch_model(device_to="cpu")
    try:
        for t in steps[:stop_after]:
            to = comfy.patcher_extension.merge_nested_dicts(
                {}, m.model_options["transformer_options"], copy_dict1=False)
            to["cond_or_uncond"] = [0]
            comfy.patcher_extension.add_wrapper_with_key(
                WrappersMP.DIFFUSION_MODEL, kr.BUNDLE_KEY, kr._diffusion_wrapper, to)
            with torch.no_grad():
                out = base.diffusion_model(x, torch.tensor([t]), adapt_cond,
                                           transformer_options=to)
        return out
    finally:
        m.unpatch_model()
        m.cleanup()   # ComfyUI calls it when sampling ends, also after an error


def adaptive(mode):
    global adapt_cond
    loras = kr.Krea2LoRA().build("style0.safetensors", 1.0)[0]
    regions = kr.Krea2RegionalPrompt().build(region_cond, left, loras)[0]
    m, c = kr.Krea2ApplyRegional().apply(
        patcher(base), cond, regions, restrict_img_attn=False, adaptive_masks=mode,
        region_lock_strength=0.0)
    adapt_cond = c[0][0]
    return m


off, refine, free = (sample_run(adaptive(mode)) for mode in
                     ("off", "refine boxes", "free (ignore boxes)"))
assert not torch.equal(off, refine), '"refine boxes" must do something'
assert not torch.equal(off, free), '"free (ignore boxes)" must do something'
m = adaptive("refine boxes")
assert torch.equal(sample_run(m), refine) and torch.equal(sample_run(m), refine)
sample_run(m, stop_after=1)   # a run that the user stopped
assert torch.equal(sample_run(m), refine), "a stopped run must leave nothing behind"
print("7) adaptive masks work, and every run starts fresh: ok")

# ---- the LoRA cache stays small
assert cap._LORA_CACHE_BYTES <= 2 << 30 and cap._LORA_CACHE_MAX <= 8
print("8) LoRA cache limit: ok")
print("\nall floyo tests passed")
