"""CLASP: Codebook-Locality-Aware Salience Pruning.

Scores every visual token by the product of two signals and forwards the top k to the
language model, so that the encoder's own output sequence is shortened before a single
decoder layer runs.

    a^i     [CLS]-to-patch attention in the frozen CLIP tower (Section 3.2, Eq. 2).
            Identical for a medical model and a general-domain one that share the tower.
    rho^i   readability, the cosine similarity between the projected token and its nearest
            language-model input embedding (Section 3.3, Eq. 3). Depends on the projector,
            which is the one component of the visual pathway that medical tuning trains.

    s^i = norm01(a^i) * norm01(rho^i)                       (Section 3.4, Eq. 4 and Eq. 5)
    keep the k = floor(r * N) tokens with the largest s^i

The module patches the vision tower's forward pass in place, so nothing downstream of the
encoder has to change; `uninstall_clasp` restores the original method.

`mode` selects the scoring rule. "cls_x_read" is CLASP as reported in the paper; the other
modes are the ablations of Table 4 and are kept here so those rows can be reproduced:

    read                signal alone, no [CLS] attention (row "readability alone")
    norm                ||u^i||, projector-space magnitude, in place of readability
    vnorm               ||x^i||, encoder-space magnitude, the control that asks whether the
                        projector is needed for a magnitude cue at all
    dist                ||u^i - mean_j u^j||, distinctiveness in projector space
    cls_x_<signal>      product fusion, norm01(a) * norm01(signal)     <- CLASP is cls_x_read
    cls_plus_<signal>   additive fusion, norm01(a) + lam * norm01(signal)

Restricting the vocabulary that rho maximises over (the content-word ablation) is done by
passing `vocab_idx` (a tensor of vocabulary indices).
"""
import torch


def _n01(x, constant_one=False):
    """Min-max normalisation to [0, 1] over the token axis (Eq. 4)."""
    lo = x.min(dim=-1, keepdim=True).values
    hi = x.max(dim=-1, keepdim=True).values
    value = (x - lo) / (hi - lo + 1e-6)
    return torch.where(hi == lo, torch.ones_like(value), value) if constant_one else value


def install_clasp(model, keep_ratio=0.1, mode="cls_x_read", lam=1.0,
                  total_patches=576, vocab_idx=None):
    """Replace the vision tower's forward pass with the CLASP-pruned one.

    keep_ratio     r in k = floor(r * N)
    mode           scoring rule; "cls_x_read" is the method of the paper
    lam            mixing weight, additive fusion only
    total_patches  N, 576 for CLIP-ViT-L/14 at 336 x 336
    vocab_idx      optional LongTensor of vocabulary rows to restrict rho to
    """
    valid = {s for s in ("read", "norm", "vnorm", "dist")}
    valid |= {prefix + s for prefix in ("cls_x_", "cls_plus_") for s in ("read", "norm", "vnorm", "dist")}
    if mode not in valid:
        raise ValueError(f"Unsupported scoring mode: {mode}")
    if not 0 < keep_ratio <= 1 or total_patches < 1:
        raise ValueError("keep_ratio must be in (0, 1] and total_patches positive")
    vt = model.get_vision_tower()
    if hasattr(vt, "_orig_forward"):
        raise RuntimeError("Remove the existing pruner before installing CLASP")
    if vt.select_feature != "patch":
        raise ValueError("CLASP adapter requires patch-only CLIP features")
    if not vt.is_loaded:
        vt.load_model()
    projector = model.get_model().mm_projector
    embed = model.get_model().embed_tokens.weight        # E, (V, D_llm)
    if not hasattr(vt, "_orig_forward"):
        vt._orig_forward = vt.forward
    state = {"keep_ratio": keep_ratio, "mode": mode, "lam": lam,
             "total_patches": total_patches, "proj": projector, "embed": embed,
             "vocab_idx": vocab_idx, "last_kept": 0, "last_total": total_patches}
    vt._clasp_state = state

    @torch.no_grad()
    def _fwd(self_vt, images):
        if isinstance(images, list):
            return [_one(self_vt, im.unsqueeze(0)) for im in images]
        return _one(self_vt, images)

    @torch.no_grad()
    def _one(self_vt, images):
        mode = state["mode"]
        need_cls = mode.startswith("cls_")
        out = self_vt.vision_tower(
            images.to(device=self_vt.device, dtype=self_vt.dtype),
            output_hidden_states=True, output_attentions=need_cls)
        hs = out.hidden_states[self_vt.select_layer]
        patch = hs[:, 1:, :] if self_vt.select_feature == "patch" else hs   # x^i, (B, L, D)
        B, L, D = patch.shape
        if L != state["total_patches"]:
            raise ValueError(f"Expected {state['total_patches']} patches, received {L}")
        proj = state["proj"](patch).float()               # u^i = P(x^i), (B, L, D_llm)

        base = mode.split("_")[-1]
        if base == "vnorm":
            sig = patch.float().norm(dim=-1)              # ||x^i||, encoder space
        elif base == "norm":
            sig = proj.norm(dim=-1)                       # ||u^i||, projector space
        elif base == "dist":
            mu = proj.mean(dim=1, keepdim=True)
            sig = (proj - mu).norm(dim=-1)
        elif base == "read":
            # rho^i = max_v cos(u^i, E_v)   (Eq. 3)
            # E is constant, so normalise it once and cache it. Recomputing it per image cast a
            # 32000x4096 matrix to fp32 on every call, which cost about 1.8 GB of memory traffic
            # and a ~500 MB allocation for nothing. The cached value is bit-identical.
            E = state.get("embed_normed")
            if E is None:
                _E = state["embed"]
                if state.get("vocab_idx") is not None:
                    _E = _E[state["vocab_idx"].to(_E.device)]
                E = torch.nn.functional.normalize(_E.float(), dim=-1)      # (V_c, D_llm)
                state["embed_normed"] = E
            pn = torch.nn.functional.normalize(proj, dim=-1)               # (B, L, D_llm)
            sig = (pn @ E.t()).max(dim=-1).values                          # (B, L)
        else:
            raise ValueError(mode)

        if need_cls:
            # a^i, mean over heads of the [CLS] row, patch columns only
            cls = out.attentions[self_vt.select_layer].mean(dim=1)[:, 0, 1:].float()
            if "_x_" in mode:
                score = _n01(cls) * _n01(sig, constant_one=(base == "read"))              # s^i, Eq. 5
            elif "_plus_" in mode:
                score = _n01(cls) + state["lam"] * _n01(sig, constant_one=(base == "read"))
            else:
                raise ValueError(mode)
        else:
            score = sig

        # k = floor(r * N), clamped to at least one token (Section 3.4)
        k = min(max(1, int(state["total_patches"] * state["keep_ratio"])), L)
        _, idx = score.topk(k, dim=-1)
        idx, _ = idx.sort(dim=-1)                          # keep raster order for the LLM
        kept = torch.gather(patch, 1, idx.unsqueeze(-1).expand(-1, -1, D))
        state["last_kept"] = k
        state["last_total"] = L
        return kept.to(images.dtype)

    vt.forward = _fwd.__get__(vt, type(vt))
    print(f"[CLASP] mode={mode} lam={lam} keep_ratio={keep_ratio}", flush=True)


def uninstall_clasp(model):
    vt = model.get_vision_tower()
    if hasattr(vt, "_clasp_state") and hasattr(vt, "_orig_forward"):
        vt.forward = vt._orig_forward
        del vt._orig_forward
    if hasattr(vt, "_clasp_state"):
        del vt._clasp_state
