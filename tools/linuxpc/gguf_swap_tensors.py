"""Writes a GGUF that is BASE with some tensors taken, byte for byte, from DONOR (another quantization
of the same model). Metadata, tokenizer and every other tensor come from BASE; nothing is re-quantized.

python3 gguf_swap_tensors.py BASE.gguf DONOR.gguf OUT.gguf REGEX [--convert TYPE] [--dry-run]

--convert TYPE (e.g. Q8_0): the donor tensors are converted to TYPE as they are written (gguf-py's
quantizer), one at a time, instead of copied as they are.

Example (Inkling 2 Mini: unsloth's UD-IQ4_XS with the experts of layers 20-23, which the original
release ships in 8-bit MXFP8, taken from UD-Q8_K_XL instead of their 4-5-bit versions):
  python3 gguf_swap_tensors.py UD-IQ4_XS.gguf UD-Q8_K_XL.gguf IQ4_XS-L20-23-Q8.gguf \
      '^blk\\.(20|21|22|23)\\.ffn_(gate_up|down)_exps\\.'
Needs llama.cpp's gguf-py (GGUF_PY, default ~/src/llama.cpp/gguf-py) and numpy.
"""
import os, re, sys

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/src/llama.cpp/gguf-py")))
import gguf  # noqa: E402

import numpy as np  # noqa: E402

base_path, donor_path, out_path, pattern = sys.argv[1:5]
dry = "--dry-run" in sys.argv
convert = gguf.GGMLQuantizationType[sys.argv[sys.argv.index("--convert") + 1].upper()] if "--convert" in sys.argv else None
rx = re.compile(pattern)
base = gguf.GGUFReader(base_path)
donor = gguf.GGUFReader(donor_path)
donor_t = {t.name: t for t in donor.tensors}
base_names = {t.name for t in base.tensors}

missing = [n for n in donor_t if rx.search(n) and n not in base_names]
if missing:
    sys.exit(f"the donor has matching tensors the base lacks: {missing[:6]}")

plan, swapped, delta = [], 0, 0
for t in base.tensors:
    if rx.search(t.name):
        d = donor_t.get(t.name)
        if d is None:
            sys.exit(f"{t.name}: not in the donor")
        if list(d.shape) != list(t.shape):
            sys.exit(f"{t.name}: shape {list(d.shape)} in the donor, {list(t.shape)} in the base")
        if convert is None:
            new_type, new_bytes = d.tensor_type, int(d.n_bytes)
        else:
            np_shape = tuple(int(x) for x in reversed(list(d.shape)))
            new_type = convert
            new_bytes = int(np.prod(gguf.quants.quant_shape_to_byte_shape(np_shape, convert)))
        print(f"  {t.name:42s} {t.tensor_type.name:7s} {t.n_bytes / 2**20:8.1f} MiB -> {d.tensor_type.name:7s}"
              f"{' -> ' + new_type.name if convert is not None else ''} {new_bytes / 2**20:8.1f} MiB")
        plan.append(d); swapped += 1; delta += new_bytes - int(t.n_bytes)
    else:
        plan.append(t)
print(f"{swapped} tensors from the donor, file {delta / 2**30:+.2f} GiB")
if dry or swapped == 0:
    sys.exit(0)

arch = base.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(out_path, arch=arch, endianess=base.endianess)
for field in base.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
from_donor = {id(t) for t in plan if t.name in donor_t and donor_t[t.name] is t}
for t in plan:
    if convert is not None and id(t) in from_donor:
        np_shape = tuple(int(x) for x in reversed(list(t.shape)))
        byte_shape = gguf.quants.quant_shape_to_byte_shape(np_shape, convert)
        w.add_tensor_info(t.name, byte_shape, np.dtype(np.uint8), int(np.prod(byte_shape)), convert)
    else:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in plan:
    if convert is not None and id(t) in from_donor:
        f32 = gguf.quants.dequantize(t.data, t.tensor_type)
        q = gguf.quants.quantize(f32, convert)
        del f32
        print(f"  converted {t.name} to {convert.name}", flush=True)
        w.write_tensor_data(q, tensor_endianess=base.endianess)
        del q
    else:
        w.write_tensor_data(t.data, tensor_endianess=base.endianess)
w.close()
print("wrote", out_path)
