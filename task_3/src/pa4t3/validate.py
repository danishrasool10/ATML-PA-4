"""Automated assertions that must pass before any distillation / speculative-decoding sweep (Step 1).

  1. chi-square (Pearson) on the 3-symbol Markov toy: exact sampler not rejected, buggy residual rejected (alpha = 0.01),
  2. KV-cache rollback equivalence: after arbitrary feed / truncate / re-feed histories and after real speculative rounds the
     cached next-token logits equal a fresh full forward of the committed sequence (positions are absolute),
  3. split-prefill equivalence: prefill in several chunks == one-shot forward,
  4. draft == target => every proposal accepted (acceptance probability exactly 1),
  5. merged vs unmerged LoRA logits agree (FP32 tight; FP16 up to rounding) and merging is applied to a fresh backbone,
  6. target / draft tokenizer and chat-template agreement.
``run_all`` writes ``validation.json``; sweeps check ``passed``.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch

from pa4common.results import write_json
from .lm import CachedLM
from .lora import inject_lora, lora_state, merge_into
from .specdec import speculative_generate
from .toy import run_toy_validation


def _tol(dtype):
    return (2e-3, 1e-4) if dtype == torch.float32 else (0.15, 5e-2)       # (logit max-abs tolerance, reserved)


# FP16 acceptance rule (see ``check_rollback_and_split_prefill``): cached / chunked FP16 logits must be within this many
# multiples of the model's own FP16 rounding floor |fresh FP16 forward - FP32 forward| of the exact-arithmetic reference.
FP16_FLOOR_FACTOR = 3.0

TEXT_PROBES = ("Janet has 3 apples and buys 5 more. How many apples does she have now?",
               "Extract the invoice number from: Invoice INV-20481 was issued to Acme Corp on March 3, 2024.",
               "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.")


def _maxabs(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a-b|; +inf if either side contains NaN/inf (python's ``max`` would silently swallow a NaN)."""
    d = (a.float() - b.float()).abs()
    return float(d.max()) if bool(torch.isfinite(d).all()) else float("inf")


def _trial(lm: CachedLM, ids: list[int], junk: list[int], cuts: list[int], k: int) -> dict:
    """One split-prefill + one rollback trial. Returns the errors and the raw logits (on CPU, float32) of the three computations:
    ``ref`` fresh one-shot forward, ``split`` chunked prefill, ``roll`` rollback + re-feed (rows k..)."""
    ref = lm.full_logits(ids)
    lm.reset()                                                              # (3) split prefill: random chunking
    rows, prev = [], 0
    for c in cuts + [len(ids)]:
        if c > prev:
            rows.append(lm.feed(ids[prev:c]))
            prev = c
    split = torch.cat(rows)
    lm.reset()                                                              # (2) rollback: feed junk, truncate, re-feed truth
    lm.feed(ids[:25])
    lm.feed(junk)
    lm.truncate(k)
    assert len(lm) == k and lm.cache.n == k
    roll = lm.feed(ids[k:])
    assert lm.tokens == ids
    return {"e_split": _maxabs(split, ref), "e_roll": _maxabs(roll, ref[k:]), "ref": ref.cpu(), "split": split.cpu(), "roll": roll.cpu(), "k": k}


def _fp32_copy(model, device):
    """FP32 copy of ``model`` on the same device (CPU fallback if the GPU cannot hold it next to the live models)."""
    try:
        return copy.deepcopy(model).float()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return copy.deepcopy(model).cpu().float()


def _unexplained_top1_flips(logits16: torch.Tensor, ref32: torch.Tensor, slack: float) -> tuple[int, int]:
    """(# positions where argmax(FP16 path) != argmax(FP32 reference), # of those NOT explained by a rounding-level near tie).
    A flip is explained when the FP32 logit of the token the FP16 path chose is within ``slack`` of the FP32 maximum."""
    pred, top = logits16.argmax(-1), ref32.argmax(-1)
    flip = pred != top
    if not bool(flip.any()):
        return 0, 0
    gap = ref32.max(-1).values - ref32.gather(-1, pred[:, None])[:, 0]
    return int(flip.sum()), int((flip & (gap > slack)).sum())


@torch.no_grad()
def check_rollback_and_split_prefill(model, vocab_lo: int, vocab_hi: int, device, seed: int = 6304, n_trials: int = 6, text_ids: list[list[int]] | None = None) -> dict:
    """KV-cache rollback / split-prefill equivalence, judged in the precision the experiments run in.

    Trials: ``n_trials`` random-token sequences (40 ids from [vocab_lo, vocab_hi), seed 6304) plus one trial per entry of
    ``text_ids`` (real chat-text token ids), each with random chunk boundaries / junk / rollback point.

    FP32 model (CPU runs, smoke): cached logits must equal a fresh forward to 2e-3.

    FP16 model (GPU runs): a chunked / rolled-back pass uses different attention kernels and matmul shapes than the one-shot
    pass, so it rounds differently; a fixed absolute logit bound cannot separate that from a bug (Qwen logits are O(10-30), so one
    FP16 ulp is already ~0.016 and random rare-token inputs excite outlier channels). Three criteria are used instead, all of which a
    real indexing / position / rollback bug fails by orders of magnitude:
      (1) logic: the same trials on an FP32 copy of the model (same weights, same code path) agree to 2e-3,
      (2) rounding floor: ``floor = max |fresh FP16 forward - fresh FP32 forward|`` over all trials. Chunked-vs-fresh FP16 error and
          chunked-FP16-vs-FP32-reference error must both be <= 3 x floor (i.e. the cached path adds no error beyond FP16
          rounding; two independent FP16 computations differ by up to ~2 x floor),
      (3) no unexplained top-1 flips: wherever the FP16 cached path picks a different argmax than the FP32 reference, the token it
          picked must be within 2 x floor of the FP32 maximum (a rounding-level tie).
    """
    dt = next(model.parameters()).dtype
    lm = CachedLM(model)
    g = torch.Generator().manual_seed(seed)
    trials = []
    for _ in range(n_trials):
        ids = torch.randint(vocab_lo, vocab_hi, (40,), generator=g).tolist()
        cuts = sorted(torch.randint(1, len(ids), (3,), generator=g).tolist())
        junk = torch.randint(vocab_lo, vocab_hi, (7,), generator=g).tolist()
        k = int(torch.randint(5, 25, (1,), generator=g))
        trials.append((ids, junk, cuts, k))
    for ids in (text_ids or []):
        ids = list(ids)
        while len(ids) < 40:                                                # real text, padded by repetition to >= 40 tokens
            ids = ids + ids
        ids = ids[:40]
        cuts = sorted(torch.randint(1, len(ids), (3,), generator=g).tolist())
        junk = torch.randint(vocab_lo, vocab_hi, (7,), generator=g).tolist()
        trials.append((ids, junk, cuts, int(torch.randint(5, 25, (1,), generator=g))))
    out = {"dtype": str(dt), "n_trials": len(trials), "n_text_trials": len(text_ids or [])}
    if dt == torch.float32:
        rows = [_trial(lm, *t) for t in trials]
        tol = _tol(dt)[0]
        ws, wr = max(r["e_split"] for r in rows), max(r["e_roll"] for r in rows)
        out.update(max_abs_split_prefill=ws, max_abs_rollback=wr, tol=tol, passed=bool(ws < tol and wr < tol))
        return out
    # --- FP16 path
    rows16 = [_trial(lm, *t) for t in trials]
    m32 = _fp32_copy(model, device)
    lm32 = CachedLM(m32)
    rows32, floor = [], 0.0
    for t, r16 in zip(trials, rows16):
        r32 = _trial(lm32, *t)
        rows32.append(r32)
        floor = max(floor, _maxabs(r16["ref"], r32["ref"]))
    del lm32, m32
    if str(device).startswith("cuda") or getattr(device, "type", "") == "cuda":
        torch.cuda.empty_cache()
    ws32, wr32 = max(r["e_split"] for r in rows32), max(r["e_roll"] for r in rows32)
    ws16, wr16 = max(r["e_split"] for r in rows16), max(r["e_roll"] for r in rows16)
    # error of the cached FP16 path w.r.t. the exact (FP32) reference
    xs = max(_maxabs(a["split"], b["ref"]) for a, b in zip(rows16, rows32))
    xr = max(_maxabs(a["roll"], b["ref"][a["k"]:]) for a, b in zip(rows16, rows32))
    flips = unexplained = n_pos = 0
    for a, b in zip(rows16, rows32):
        for path, ref in ((a["split"], b["ref"]), (a["roll"], b["ref"][a["k"]:])):
            f, u = _unexplained_top1_flips(path, ref, 2.0 * floor)
            flips, unexplained, n_pos = flips + f, unexplained + u, n_pos + path.shape[0]
    tol32 = _tol(torch.float32)[0]
    tol16 = FP16_FLOOR_FACTOR * floor
    logic_ok = ws32 < tol32 and wr32 < tol32
    floor_ok = bool(math.isfinite(floor) and floor > 0 and max(ws16, wr16, xs, xr) <= tol16)
    top1_ok = unexplained == 0
    out.update(max_abs_split_prefill=ws16, max_abs_rollback=wr16, tol=tol16, fp16_rounding_floor=floor,
               split_over_floor=ws16 / floor if floor else None, rollback_over_floor=wr16 / floor if floor else None,
               max_abs_split_vs_fp32_reference=xs, max_abs_rollback_vs_fp32_reference=xr,
               top1_flips_vs_fp32=flips, top1_flips_unexplained=unexplained, top1_positions=n_pos,
               fp32_logic_max_abs_split_prefill=ws32, fp32_logic_max_abs_rollback=wr32, fp32_logic_tol=tol32,
               logic_passed=bool(logic_ok), fp16_passed=bool(floor_ok), top1_passed=bool(top1_ok), passed=bool(logic_ok and floor_ok and top1_ok))
    return out


@torch.no_grad()
def check_speculative_cache(target_model, draft_model, prompt: list[int], device, gammas=(2, 4), max_new: int = 24, seed: int = 6304,
                            tol: float | None = None) -> dict:
    """``tol``: FP16 logit tolerance (run_all passes 3 x the measured FP16 rounding floor); default = the fixed per-dtype value."""
    tgt, drf = CachedLM(target_model, "target"), CachedLM(draft_model, "draft")
    tol = tol if tol is not None else _tol(next(target_model.parameters()).dtype)[0]
    out = {"cases": [], "passed": True}
    for g in gammas:
        gen = torch.Generator(device=device).manual_seed(seed + g)
        toks, st = speculative_generate(tgt, drf, prompt, g, max_new, gen, device=device, check_cache=True, timed=False)
        seq = prompt + toks
        # caches hold exactly the committed sequence (the output may be shorter than the last round's commit: max_new cap)
        m_t, m_d = min(len(tgt), len(seq)), min(len(drf), len(seq))
        ok_tokens = tgt.tokens[:m_t] == seq[:m_t] and drf.tokens[:m_d] == seq[:m_d] and len(drf) <= len(tgt) + 1
        tgt.truncate(min(len(tgt), len(seq) - 1))                               # exact rollback to 'all but the newest token'
        # cached next-token logits == fresh forward of the committed sequence
        fresh_t = tgt.full_logits(seq)
        cached = tgt.feed(seq[len(tgt):])
        err = float((cached - fresh_t[-cached.shape[0]:]).abs().max())
        out["tol"] = tol
        out["cases"].append({"gamma": g, "n_new": len(toks), "rounds": st.rounds, "alpha_mle": st.alpha_mle, "cache_tokens_ok": ok_tokens, "max_abs_vs_fresh": err})
        out["passed"] &= bool(ok_tokens and err < tol)
    return out


@torch.no_grad()
def check_identical_models_accept_all(model, prompt, device, gamma=4, max_new=20, seed=6304) -> dict:
    a, b = CachedLM(model, "t"), CachedLM(model, "d")
    gen = torch.Generator(device=device).manual_seed(seed)
    _, st = speculative_generate(a, b, prompt, gamma, max_new, gen, device=device, timed=False)
    return {"accepted": st.accepted, "proposed": st.proposed, "passed": st.accepted == st.proposed and st.rejections == 0}


@torch.no_grad()
def _merge_trial(base_factory, ids, r, alpha, seed, to_fp32: bool):
    torch.manual_seed(seed)
    mk = (lambda: base_factory().float()) if to_fp32 else base_factory
    unmerged = mk()
    inject_lora(unmerged, r, alpha)
    for n, p in unmerged.named_parameters():
        if n.endswith("lora_B"):
            p.data.normal_(0, 0.02)
    state = lora_state(unmerged)
    merged = merge_into(mk(), state, r, alpha)
    base_only = mk()
    x = ids.to(next(unmerged.parameters()).device)
    lu, lm_, lb = unmerged(input_ids=x).logits.float(), merged(input_ids=x).logits.float(), base_only(input_ids=x).logits.float()
    return lu, lm_, lb


@torch.no_grad()
def check_merge(base_factory, device, vocab_lo, vocab_hi, r=8, alpha=16.0, seed=6304) -> dict:
    """``base_factory()`` returns a *fresh* adapter-free model. Random non-zero B so the check is not vacuous.

    Exactness is asserted on an FP32 copy (merged == unmerged to 1e-3: any wrong scaling / transpose / target shows up as O(1)).
    In FP16 the merged weight W + (alpha/r) B A is rounded once to FP16 while the unmerged model adds the adapter output in
    FP32, so the logits differ by rounding noise: bounded by 0.15 and by top-1 agreement over the 48 positions."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(vocab_lo, vocab_hi, (1, 48), generator=g)
    dt = next(base_factory().parameters()).dtype
    lu, lm_, lb = _merge_trial(base_factory, ids, r, alpha, seed, to_fp32=False)
    diff = float((lu - lm_).abs().max())
    effect = float((lu - lb).abs().max())
    top1 = float((lu.argmax(-1) == lm_.argmax(-1)).float().mean())
    out = {"dtype": str(dt), "max_abs_merged_vs_unmerged": diff, "max_abs_adapter_effect": effect, "top1_agree_fraction": top1,
           "top1_agree": bool(top1 > 0.97)}
    if dt == torch.float32:
        tol = 1e-3
        out.update(tol=tol, passed=bool(diff < tol and effect > 1e-3))
        return out
    f_u, f_m, f_b = _merge_trial(base_factory, ids, r, alpha, seed, to_fp32=True)
    fdiff = float((f_u - f_m).abs().max())
    tol = 0.15
    out.update(fp32_max_abs_merged_vs_unmerged=fdiff, fp32_tol=1e-3, fp32_max_abs_adapter_effect=float((f_u - f_b).abs().max()), tol=tol,
               passed=bool(fdiff < 1e-3 and diff < tol and top1 > 0.97 and effect > 1e-3))
    return out


def check_tokenizers(tok_t, tok_d, samples=("Example 123", "Hello there", "A complicated example with 𝜋", "Janet has 3 apples. How many?")) -> dict:
    same_enc = all(tok_t(s, add_special_tokens=False)["input_ids"] == tok_d(s, add_special_tokens=False)["input_ids"] for s in samples)
    msg = [{"role": "user", "content": "What is 2+2?"}]
    same_tpl = tok_t.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) == tok_d.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    return {"same_encoding": same_enc, "same_chat_template": same_tpl, "passed": bool(same_enc and same_tpl)}


def run_all(target_model, draft_model, base_factory_draft, tok_t, tok_d, device, out_dir: Path, vocab_range=(10, 250), prompt=None, n_toy: int = 100_000) -> dict:
    res = {"toy_chi_square": run_toy_validation(n_toy)}
    lo, hi = vocab_range
    prompt = prompt or [5, 17, 29, 41, 53, 65, 77, 89]
    text_ids = [list(tok_t(t, add_special_tokens=False)["input_ids"]) for t in TEXT_PROBES]
    res["rollback_split_prefill_target"] = check_rollback_and_split_prefill(target_model, lo, hi, device, text_ids=text_ids)
    res["rollback_split_prefill_draft"] = check_rollback_and_split_prefill(draft_model, lo, hi, device, text_ids=text_ids)
    floor = res["rollback_split_prefill_target"].get("fp16_rounding_floor")
    res["speculative_cache"] = check_speculative_cache(target_model, draft_model, prompt, device,
                                                       tol=FP16_FLOOR_FACTOR * floor if floor else None)
    res["identical_models_accept_all"] = check_identical_models_accept_all(target_model, prompt, device)
    res["merge"] = check_merge(base_factory_draft, device, lo, hi)
    res["tokenizers"] = check_tokenizers(tok_t, tok_d)
    res["passed"] = all(v["passed"] for v in res.values())
    write_json(Path(out_dir) / "validation.json", res)
    return res
