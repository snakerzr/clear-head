"""Diagnosis of Thought dataset."""

import json
from urllib.request import urlopen

from clear_head.base import BaseDataset
from clear_head.cbt.dot.models import Case, DistortionId

THINKING_TRAPS_URL = (
    "https://raw.githubusercontent.com/behavioral-data/Cognitive-Reframing/"
    "4c1d4afdc22bc66136d14d8131ee0aa4a2d1e55d/data/thinking_traps.jsonl"
)
CBT_BENCH_DISTORTIONS_URL = (
    "https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench/"
    "resolve/bbd37514ba2e4db46bd9633d9207a57828c2ec9d/distortions_test.json"
)

# Source labels from thinking-traps (Sharma et al., ACL 2023) and
# cbt-cd (CBT-Bench, NAACL 2025). Extra spellings are aliases.
_LABEL_TO_CODE: dict[str, DistortionId | str] = {
    # thinking-traps and cbt-cd
    "all-or-nothing thinking": DistortionId.AON,
    "all or nothing thinking": DistortionId.AON,  # alias
    "catastrophizing": DistortionId.CAT,  # thinking-traps
    "catastrophising": DistortionId.CAT,  # alias
    "magnification": DistortionId.CAT,  # cbt-cd
    "disqualifying the positive": DistortionId.DQP,  # thinking-traps
    "emotional reasoning": DistortionId.EMR,  # both
    "fortune telling": DistortionId.FTL,  # thinking-traps
    "fortune-telling": DistortionId.FTL,  # cbt-cd
    "labeling": DistortionId.LBL,  # both
    "labelling": DistortionId.LBL,  # alias
    "mental filter": DistortionId.MFL,  # cbt-cd
    "mind reading": DistortionId.MDR,  # both
    "overgeneralization": DistortionId.OVG,  # both
    "overgeneralisation": DistortionId.OVG,  # alias
    "overgeneralizing": DistortionId.OVG,  # thinking-traps
    "personalization": DistortionId.PRS,  # both
    "personalisation": DistortionId.PRS,  # alias
    "personalizing": DistortionId.PRS,  # thinking-traps
    "should statements": DistortionId.SHD,  # both
    # thinking-traps labels outside the 11-code set
    "blaming": "OTH",
    "comparing": "OTH",
    "comparing and despairing": "OTH",
    "negative feeling or emotion": "OTH",
}


class Dataset(BaseDataset[Case]):
    """Load the DoT synthetic or external dataset as validated ``Case`` instances.

    Supported external datasets (downloaded at runtime, never committed here):
    - ``thinking-traps``: Sharma et al. (ACL 2023), CC BY-NC-ND 4.0.
    - ``cbt-cd``: CBT-Bench (NAACL 2025), CC BY-NC 4.0.
    """

    schema = Case

    @classmethod
    def _fetch_text(cls, url: str) -> str:
        with urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8")

    @classmethod
    def load_external(cls, name: str) -> list[dict[str, object]]:
        """Download and map an external dataset named in ``card.md``."""
        if name == "thinking-traps":
            return cls._load_thinking_traps()
        if name == "cbt-cd":
            return cls._load_cbt_cd()
        if name == "therapistqa":
            raise NotImplementedError(
                "Dataset 'therapistqa' is hosted on Kaggle and requires Kaggle "
                "authentication; automatic download is not implemented."
            )
        if name == "patternreframe":
            raise NotImplementedError(
                "Dataset 'patternreframe' requires ParlAI (`parlai display_data -t "
                "reframe_thoughts`); automatic download is not implemented."
            )
        raise ValueError(f"Unknown dataset: {name}")

    @classmethod
    def _load_thinking_traps(cls) -> list[dict[str, object]]:
        raw = cls._fetch_text(THINKING_TRAPS_URL)
        grouped: dict[str, list[str]] = {}
        for row in cls.parse_jsonl(raw):
            prompt = str(row.get("prompt") or "").strip()
            if prompt.endswith("->"):
                prompt = prompt[:-2].strip()
            completion = str(row.get("completion") or "").strip().lower()
            if not prompt or not completion:
                continue
            grouped.setdefault(prompt, []).append(completion)

        rows: list[dict[str, object]] = []
        for idx, (text, labels) in enumerate(grouped.items(), start=1):
            codes: list[DistortionId | str] = []
            has_not_distorted = False
            for label in labels:
                if label == "not distorted":
                    has_not_distorted = True
                    continue
                code = _LABEL_TO_CODE.get(label)
                if code is None:
                    raise ValueError(f"Unknown thinking-trap label: {label}")
                if code not in codes:
                    codes.append(code)

            if not codes and not has_not_distorted:
                raise ValueError(f"Thinking-trap row has no usable label: {text}")

            rows.append(
                {
                    "id": f"thinking-traps-{idx}",
                    "text": text,
                    "has_distortion": bool(codes),
                    "distortions": codes,
                }
            )
        if not rows:
            raise ValueError("External dataset 'thinking-traps' is empty.")
        return rows

    @classmethod
    def _load_cbt_cd(cls) -> list[dict[str, object]]:
        raw = cls._fetch_text(CBT_BENCH_DISTORTIONS_URL)
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError("Expected a JSON list for 'cbt-cd'.")

        rows: list[dict[str, object]] = []
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            situation = str(item.get("situation") or "").strip()
            thoughts = str(item.get("thoughts") or "").strip()
            parts: list[str] = []
            if situation:
                parts.append(f"Situation: {situation}")
            if thoughts:
                parts.append(f"Thoughts: {thoughts}")
            text = "\n".join(parts) or str(item.get("ori_text") or "").strip()
            if not text:
                continue

            raw_labels = item.get("distortions") or []
            codes: list[DistortionId | str] = []
            for label in raw_labels:
                code = _LABEL_TO_CODE.get(str(label).strip().lower())
                if code is not None and code not in codes:
                    codes.append(code)

            row_id = str(item.get("id") or idx)
            rows.append(
                {
                    "id": f"cbt-cd-{row_id}",
                    "text": text,
                    "has_distortion": bool(codes),
                    "distortions": codes,
                }
            )
        if not rows:
            raise ValueError("External dataset 'cbt-cd' is empty.")
        return rows
