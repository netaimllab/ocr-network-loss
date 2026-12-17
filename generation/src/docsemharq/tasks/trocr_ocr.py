"""TrOCR recognition and confidence scoring for supplied text-line crops.

The confidence is the geometric mean of generated-token probabilities,
computed as exp(mean token log probability). It is not the joint probability
of the complete sequence. This score differs from PaddleOCR's recognition
score, so the comparison concerns score interfaces rather than architecture
alone. Model libraries are imported when the recognizer is created."""

from __future__ import annotations

from typing import Any, Callable


class TrOCRRecognizer:
    def __init__(
        self,
        model_id: str = "microsoft/trocr-base-printed",
        *,
        revision: str,
        device: str | None = None,
        max_new_tokens: int = 64,
    ):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        if not revision or revision.startswith("unverified"):
            raise ValueError("TrOCR requires an immutable Hugging Face revision")
        self.model_id = model_id
        self.revision = revision
        self.processor = TrOCRProcessor.from_pretrained(model_id, revision=revision)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id, revision=revision)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def recognize(self, crop: Any) -> tuple[str, float]:
        """Return (text, sequence_confidence in [0,1]) for one text-line crop."""
        import torch

        pixel_values = self.processor(
            images=crop.convert("RGB"), return_tensors="pt"
        ).pixel_values.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                pixel_values, max_new_tokens=self.max_new_tokens,
                output_scores=True, return_dict_in_generate=True, num_beams=1,
            )
        text = self.processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
        tscores = self.model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True
        )[0]
        if not tscores.numel() or not bool(torch.isfinite(tscores).all()):
            raise RuntimeError("TrOCR returned empty or non-finite token transition scores")
        conf = float(torch.exp(tscores.mean()))
        if not bool(torch.isfinite(torch.tensor(conf))):
            raise RuntimeError("TrOCR sequence confidence is non-finite")
        return text, max(0.0, min(1.0, conf))


def make_trocr_recognize_fn(recognizer: "TrOCRRecognizer") -> Callable[[Any], tuple[str, float]]:
    def recognize_fn(crop: Any) -> tuple[str, float]:
        return recognizer.recognize(crop)

    return recognize_fn
