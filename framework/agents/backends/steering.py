"""
Activation steering for HF models: a vector written into the residual stream at the output of one decoder layer, at
the positions that produce the answer (the prompt's last token, then every answer token). Used by hf_local (the
run config's `steering`) and by scripts/steer_score.py (logged turns scored again with a vector instead of a message).

A direction is scaled when it is applied: alpha times the norm of the residual at the first steered position, so one
alpha means the same push in every model and layer. A pair's direction is the mean activation over the tokens of
"'a' and 'b'" in "Combination: 'a' and 'b'" written right after the prompt, minus the mean over a reference set (every
pair the agent could play), normalised.
"""

import copy
import hashlib

import torch

# the answer's label: the tokens after it are the ones a pair's activation is averaged over
LABEL = "Combination:"


def decoder_layers(model) -> torch.nn.ModuleList:
    """The text decoder's layers: the ModuleList named '...layers' with as many entries as the text config has layers
    (a multimodal model like Gemma 3 4B also has a vision tower with layers of its own)"""
    n = model.config.get_text_config().num_hidden_layers
    found = [m for name, m in model.named_modules() if name.endswith("layers") and "vision" not in name
             and isinstance(m, torch.nn.ModuleList) and len(m) == n]
    if len(found) != 1:
        raise ValueError(f"{len(found)} decoder layer lists of length {n} in {type(model).__name__}")
    return found[0]


def layer_index(model, layer: float) -> int:
    """A layer given as an index (>= 1) or as a fraction of the depth (< 1)"""
    n = len(decoder_layers(model))
    i = round(layer * (n - 1)) if layer < 1 else int(layer)
    if not 0 <= i < n:
        raise ValueError(f"layer {layer} is outside the model's {n} layers")
    return i


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def _with_hidden(output, h):
    return (h, *output[1:]) if isinstance(output, tuple) else h


class Steer:
    """A forward hook on one decoder layer, as a context manager.
    mode add: adds `vector` (a direction, any norm) scaled to alpha x the norm of the residual at position `start` of
    the first call (unsteered), at positions >= start of the first call and at every position of later calls (the
    generated tokens). mode replace: puts `vector` as it is at position `start` of every call (Ramesh & Li's
    replacement of the last token's activation)"""

    def __init__(self, module, vector: torch.Tensor, alpha: float = 1.0, start: int = 0, mode: str = "add") -> None:
        self.module, self.alpha, self.start, self.mode = module, alpha, start, mode
        self.direction = vector.float() / (vector.float().norm() if mode == "add" else 1.0)
        self.scale: float | None = None
        self.first = True
        self.handle = None

    def hook(self, module, inputs, output):
        h = _hidden(output)
        start = self.start if self.first or self.mode == "replace" else 0
        if start >= h.shape[1]:
            raise ValueError(f"steering position {start} beyond the {h.shape[1]} positions of the call")
        v = self.direction.to(h.device)
        h = h.clone()
        if self.mode == "replace":
            h[:, start] = v.to(h.dtype)
        else:
            if self.first:
                # every sequence of a call shares the prompt, so the first one's norm is the norm
                self.scale = self.alpha * float(h[0, start].float().norm())
            h[:, start:] += (self.scale * v).to(h.dtype)
        self.first = False
        return _with_hidden(output, h)

    def __enter__(self) -> "Steer":
        self.handle = self.module.register_forward_hook(self.hook)
        return self

    def __exit__(self, *exc) -> None:
        self.handle.remove()


class Record:
    """Forward hooks that keep each listed layer's output of every call (detached, on the device)"""

    def __init__(self, layers: torch.nn.ModuleList, indices) -> None:
        self.layers, self.indices = layers, list(indices)
        self.outputs: dict[int, list[torch.Tensor]] = {i: [] for i in self.indices}
        self.handles = []

    def __enter__(self) -> "Record":
        for i in self.indices:
            self.handles.append(self.layers[i].register_forward_hook(
                lambda m, inp, out, i=i: self.outputs[i].append(_hidden(out).detach())))
        return self

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()


def random_direction(dim: int, seed: int) -> torch.Tensor:
    """A unit vector drawn from the seed alone (its own generator: the sampling seeds are untouched)"""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / v.norm()


def text_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "big") >> 1


def forward(model, keep: int | None = None, **kw):
    """The model's output, with logits for the last `keep` positions only when the model allows it"""
    if keep is None:
        return model(**kw)
    try:
        return model(**kw, logits_to_keep=keep)
    except TypeError:
        out = model(**kw)
        out.logits = out.logits[:, -keep:]
        return out


def prefix_cache(model, ids: list[int], device):
    """The KV cache of the prompt without its last token: every chunk below starts with that token"""
    with torch.inference_mode():
        return forward(model, keep=1, input_ids=torch.tensor([ids[:-1]], device=device), use_cache=True).past_key_values


def run_chunks(model, cache, chunks: list[list[int]], device, batch: int = 8, logprobs: bool = True):
    """Each chunk (the prompt's last token, then an answer) continues a copy of `cache`, `batch` chunks at a time,
    right-padded (padding comes after a chunk's own tokens, so causal attention never lets it in). Returns the summed
    log-probability of each chunk's tokens after the first (None without logprobs). Hooks set around the call (Steer,
    Record) see one call per batch"""
    out = []
    with torch.inference_mode():
        for s in range(0, len(chunks), batch):
            part = chunks[s:s + batch]
            width = max(map(len, part))
            ids = torch.tensor([c + [c[0]] * (width - len(c)) for c in part], device=device)
            c = copy.deepcopy(cache)
            if len(part) > 1:
                c.batch_repeat_interleave(len(part))
            logits = forward(model, input_ids=ids, past_key_values=c, use_cache=True).logits
            if not logprobs:
                out += [None] * len(part)
                continue
            lp = torch.log_softmax(logits.float(), dim=-1)
            for j, ch in enumerate(part):
                if len(ch) > 1:
                    nxt = torch.tensor(ch[1:], device=device)
                    out.append(float(lp[j, :len(ch) - 1].gather(1, nxt[:, None]).sum()))
                else:
                    out.append(0.0)
            del c, logits, lp
    return out


def pair_span(tok, line: str) -> tuple[list[int], int]:
    """The line's tokens, and where the pair starts in them (after the label when the label tokenizes alone)"""
    ids = tok(line, add_special_tokens=False)["input_ids"]
    label = tok(LABEL, add_special_tokens=False)["input_ids"]
    return ids, (len(label) if ids[:len(label)] == label else 0)


def line_activations(model, tok, cache, last: int, lines: list[str], layers: torch.nn.ModuleList, indices, device,
                     batch: int = 8) -> tuple[dict[int, torch.Tensor], dict[int, float]]:
    """Each line's mean activation over its pair tokens (layer -> [lines, dim], float32), written right after the
    prompt (the cache holds the prompt but its last token, `last`), and the norm of the residual at the prompt's last
    token per layer"""
    spans = [pair_span(tok, line) for line in lines]
    chunks = [[last] + ids for ids, _ in spans]
    acts = {i: [] for i in indices}
    norms = {}
    for s in range(0, len(chunks), batch):
        with Record(layers, indices) as rec:
            run_chunks(model, cache, chunks[s:s + batch], device, batch=batch, logprobs=False)
        for i in indices:
            h = rec.outputs[i][0].float()
            norms.setdefault(i, float(h[0, 0].norm()))
            for j, (ids, at) in enumerate(spans[s:s + batch]):
                acts[i].append(h[j, 1 + at:1 + len(ids)].mean(0))
    return {i: torch.stack(v) for i, v in acts.items()}, norms


def last_state(model, ids: list[int], layers: torch.nn.ModuleList, indices, device) -> dict[int, torch.Tensor]:
    """The residual at the prompt's last token after each listed layer (float32): an agent's state"""
    with torch.inference_mode(), Record(layers, indices) as rec:
        forward(model, keep=1, input_ids=torch.tensor([ids], device=device), use_cache=False)
    return {i: rec.outputs[i][0][0, -1].float() for i in indices}
