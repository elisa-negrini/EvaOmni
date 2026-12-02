"""Fix for vLLM 0.17.1: Qwen3-Omni with use_audio_in_video and >1 request per engine step.

Bug (custom/NOTE.md, "Problems found", point 4). In
`Qwen3OmniMoeThinkerForConditionalGeneration.embed_input_ids` the multimodal embeddings of
one engine step arrive as a flat list, request by request: [video_A, audio_A, video_B, audio_B].
vLLM then
  (a) decides whether audio and video are interleaved with a *global* density check over the
      whole step (`check_interleaved_audio_video`). With two requests, the text between them
      makes the check fail, and the standard merge copies [vA, aA, vB, aB] in list order into
      the interleaved positions: video and audio embeddings land in the wrong places, with NO
      error (total counts still match);
  (b) when the check passes (e.g. both chunks are inside the video/audio region),
      `merge_interleaved_embeddings` tells video from audio only by token counts, as if the
      step held one request: audio_A (smaller than video_B) is taken for video, and the merge
      crashes ("shape mismatch") or, in rare size coincidences, is silently wrong.

Fix: the modality of every embedding is known from its width. Vision embeddings (video or
image) carry the deepstack features, so their last dim is hidden * (1 + n_deepstack); audio
embeddings have width = hidden. Within one modality, the list order is the token order
(requests in batch order, items of a request by offset), so:
    vision embeddings, in list order  -> positions is_multimodal & ~is_audio, in order
    audio embeddings,  in list order  -> positions is_audio, in order
This is correct for one or many requests, interleaved or not. With a single request it
performs exactly the same tensor operations as vLLM's interleaved path (same positions, same
values), so single-request results are bit-identical.

Loaded as a vLLM general plugin (entry point in evaomni_vllm_patch-0.1.dist-info), so it is
applied in every vLLM process, including the engine-core subprocess. It does nothing unless
EVAOMNI_MM_MERGE_PATCH=1. custom/run_qwen_omni.py sets both (PYTHONPATH and the variable)
when --max-num-seqs > 1.

EVAOMNI_MM_MERGE_AUDIT=1 (testing only): also runs vLLM's original code on every step that
holds both video and audio tokens and counts how often it would have crashed or given a
different result; one line per step on stderr ("[mm-merge-audit] ...").
"""
from __future__ import annotations

import os
import sys

_PATCHED = False


def register() -> None:
    global _PATCHED
    if _PATCHED or os.environ.get("EVAOMNI_MM_MERGE_PATCH") != "1":
        return
    import torch
    from vllm.model_executor.models import qwen3_omni_moe_thinker as q3
    from vllm.model_executor.models.utils import _merge_multimodal_embeddings

    cls = q3.Qwen3OmniMoeThinkerForConditionalGeneration
    original = cls.embed_input_ids
    audit = os.environ.get("EVAOMNI_MM_MERGE_AUDIT") == "1"
    stats = {"steps_va": 0, "multi_item_steps": 0, "old_crash": 0, "old_differs": 0, "old_same": 0}

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None,
                        handle_oov_mm_token=False):
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return original(self, input_ids, multimodal_embeddings, is_multimodal=is_multimodal,
                            handle_oov_mm_token=handle_oov_mm_token)
        is_audio = is_multimodal & (input_ids == self.config.audio_token_id)
        is_video = is_multimodal & (input_ids == self.config.video_token_id)
        num_audio = int(is_audio.sum().item())
        num_video = int(is_video.sum().item())
        deepstack_idx = self.visual.deepstack_visual_indexes
        # Only steps with both audio and video tokens are affected; deepstack is what lets us
        # tell vision from audio by width (always present in Qwen3-Omni).
        if num_audio == 0 or num_video == 0 or deepstack_idx is None:
            return original(self, input_ids, multimodal_embeddings, is_multimodal=is_multimodal,
                            handle_oov_mm_token=handle_oov_mm_token)

        old = None
        if audit:
            stats["steps_va"] += 1
            if len(multimodal_embeddings) > 2:
                stats["multi_item_steps"] += 1
            try:  # list(...): the original replaces vision items in place with their main part
                old = original(self, input_ids, list(multimodal_embeddings),
                               is_multimodal=is_multimodal,
                               handle_oov_mm_token=handle_oov_mm_token).clone()
            except Exception as e:  # noqa: BLE001
                old = e

        inputs_embeds = self._embed_text_input_ids(
            input_ids, self.language_model.embed_input_ids, is_multimodal=is_multimodal,
            handle_oov_mm_token=handle_oov_mm_token)
        hidden = self.config.text_config.hidden_size
        multiscale_len = len(deepstack_idx)
        vision_main, vision_multi, audio = [], [], []
        for emb in multimodal_embeddings:
            if emb.shape[-1] != hidden:  # vision (video/image): main + deepstack features
                visual_dim = emb.shape[-1] // (multiscale_len + 1)
                main, multi = torch.split(emb, [visual_dim, visual_dim * multiscale_len], dim=-1)
                vision_main.append(main)
                vision_multi.append(multi)
            else:
                audio.append(emb)
        is_vision = is_multimodal & ~is_audio
        n_vis_emb = sum(e.shape[0] for e in vision_main)
        n_aud_emb = sum(e.shape[0] for e in audio)
        n_vis_pos = int(is_vision.sum().item())
        if n_vis_emb != n_vis_pos or n_aud_emb != num_audio:
            raise RuntimeError(
                f"[evaomni mm-merge patch] count mismatch: vision embeds {n_vis_emb} vs positions "
                f"{n_vis_pos}, audio embeds {n_aud_emb} vs positions {num_audio} "
                f"(items: {[tuple(e.shape) for e in multimodal_embeddings]})")

        # Deepstack features: same ops as vLLM's interleaved path (is_vision = vision positions).
        if vision_multi:
            deepstack = inputs_embeds.new_zeros(inputs_embeds.size(0),
                                                multiscale_len * inputs_embeds.size(1))
            deepstack = _merge_multimodal_embeddings(
                inputs_embeds=deepstack, multimodal_embeddings=vision_multi, is_multimodal=is_vision)
            deepstack = (deepstack.view(inputs_embeds.shape[0], multiscale_len, visual_dim)
                         .permute(1, 0, 2).contiguous())
            self._set_deepstack_input_embeds(deepstack)
        # Main embeddings: same ops as vLLM's merge_interleaved_embeddings.
        if vision_main:
            inputs_embeds[is_vision.nonzero(as_tuple=True)[0]] = torch.cat(vision_main, dim=0)
        if audio:
            inputs_embeds[is_audio.nonzero(as_tuple=True)[0]] = torch.cat(audio, dim=0)

        if audit:
            if isinstance(old, Exception):
                stats["old_crash"] += 1
                verdict = f"OLD CRASHED: {type(old).__name__}: {str(old)[:160]}"
            elif torch.equal(old, inputs_embeds):
                stats["old_same"] += 1
                verdict = "old identical"
            else:
                stats["old_differs"] += 1
                bad = (old != inputs_embeds).any(dim=-1).sum().item()
                verdict = f"OLD DIFFERS on {bad} positions"
            print(f"[mm-merge-audit] items={[tuple(e.shape) for e in multimodal_embeddings]} "
                  f"video={num_video} audio={num_audio} -> {verdict} | totals {stats}",
                  file=sys.stderr, flush=True)
        return inputs_embeds

    cls.embed_input_ids = embed_input_ids
    _PATCHED = True
    print(f"[evaomni_vllm_patch] Qwen3-Omni embed_input_ids patched (pid {os.getpid()}, "
          f"audit={audit})", file=sys.stderr, flush=True)
