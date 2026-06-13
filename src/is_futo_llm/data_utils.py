"""Utilities for reading IGC2024 JSONL, IGC-Social TEI XML, ISLC XML, and Samrómur data."""

import csv
import json
import unicodedata
from pathlib import Path
from typing import Iterator

from lxml import etree


def normalize_text(text: str) -> str:
    """NFC-normalize and strip text."""
    return unicodedata.normalize("NFC", text).strip()


def read_jsonl_documents(path: Path, min_words: int = 10) -> Iterator[str]:
    """Yield document texts from an IGC2024 Filtered JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            text = normalize_text(doc.get("document", "") or doc.get("text", ""))
            if len(text.split()) >= min_words:
                yield text


TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


def read_tei_xml_documents(path: Path, min_words: int = 10) -> Iterator[str]:
    """Yield paragraph texts from a TEI P5 XML file (IGC-Social / ISLC)."""
    for _, element in etree.iterparse(str(path), events=("end",), tag=f"{{{TEI_NS['tei']}}}p"):
        text = normalize_text("".join(element.itertext()))
        element.clear()
        if len(text.split()) >= min_words:
            yield text


def read_tei_xml_dir(dir_path: Path, min_words: int = 10) -> Iterator[str]:
    """Yield texts from all XML files in a directory tree."""
    for xml_file in sorted(dir_path.rglob("*.xml")):
        yield from read_tei_xml_documents(xml_file, min_words=min_words)


def read_samromur_prompts(path: Path, min_words: int = 3) -> Iterator[str]:
    """Yield normalized text prompts from a Samrómur metadata TSV/CSV."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            text = normalize_text(row.get("normalized_text", "") or row.get("sentence", ""))
            if len(text.split()) >= min_words:
                yield text


def iter_all_pretrain_texts(data_dir: Path, min_words: int = 10) -> Iterator[str]:
    """Yield texts from both IGC2024 Filtered JSONL files for pretraining."""
    for jsonl_file in sorted(data_dir.glob("igc2024-*-filtered-train.jsonl")):
        yield from read_jsonl_documents(jsonl_file, min_words=min_words)


def iter_all_informal_texts(data_dir: Path, min_words: int = 5) -> Iterator[str]:
    """Yield texts from all informal corpora (IGC-Social, ISLC, Samrómur)."""
    social_dir = data_dir / "igc-social"
    if social_dir.exists():
        yield from read_tei_xml_dir(social_dir, min_words=min_words)

    islc_dir = data_dir / "islc"
    if islc_dir.exists():
        yield from read_tei_xml_dir(islc_dir, min_words=min_words)

    for tsv_file in sorted(data_dir.glob("samromur*.tsv")):
        yield from read_samromur_prompts(tsv_file, min_words=3)
