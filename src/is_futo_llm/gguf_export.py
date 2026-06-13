"""GGUF metadata injection for the FUTO keyboard.

After converting the HF model to GGUF format via llama.cpp's convert script,
this module injects the required keyboardlm.* metadata fields.
"""

import struct
from datetime import datetime, timezone
from pathlib import Path

from gguf import GGUFWriter, GGUFReader

FUTO_FEATURES = "base_v1 inverted_space xbu_char_autocorrect_v1 lora_finetunable_v1"


def inject_keyboard_metadata(
    gguf_path: str,
    output_path: str,
    tokenizer_model_path: str,
    language: str = "is",
    features: str = FUTO_FEATURES,
    finetuning_count: int = 0,
    history: str | None = None,
) -> None:
    """Read an existing GGUF file and write a new one with keyboard metadata added."""
    reader = GGUFReader(gguf_path)

    writer = GGUFWriter(output_path, arch="llama")

    # Copy existing metadata
    for field_name in reader.fields:
        field = reader.fields[field_name]
        if field_name.startswith("GGUF."):
            continue
        if field.types and len(field.parts) > 0:
            _copy_field(writer, field_name, field)

    # Copy tensors
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data)

    # Add FUTO keyboard metadata
    writer.add_string("keyboardlm.languages", language)
    writer.add_uint32("keyboardlm.finetuning_count", finetuning_count)
    writer.add_string("keyboardlm.features", features)
    writer.add_string("keyboardlm.ext_tokenizer_type", "SentencePiece")

    tokenizer_bytes = Path(tokenizer_model_path).read_bytes()
    writer.add_array("keyboardlm.ext_tokenizer_data", list(tokenizer_bytes))

    if history is None:
        history = f"Trained {datetime.now(timezone.utc).isoformat()} | is-futo-llm pipeline"
    writer.add_string("keyboardlm.history", history)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _copy_field(writer, name, field):
    """Best-effort copy of a metadata field from reader to writer."""
    from gguf.constants import GGUFValueType

    if not field.types:
        return

    first_type = field.types[0]

    if first_type == GGUFValueType.STRING:
        parts_data = field.parts
        if len(parts_data) > 0:
            val = str(bytes(parts_data[-1]), encoding="utf-8", errors="replace")
            writer.add_string(name, val)
    elif first_type == GGUFValueType.UINT32:
        if len(field.parts) > 0:
            val = int(struct.unpack("<I", bytes(field.parts[-1][:4]))[0])
            writer.add_uint32(name, val)
    elif first_type == GGUFValueType.INT32:
        if len(field.parts) > 0:
            val = int(struct.unpack("<i", bytes(field.parts[-1][:4]))[0])
            writer.add_int32(name, val)
    elif first_type == GGUFValueType.FLOAT32:
        if len(field.parts) > 0:
            val = float(struct.unpack("<f", bytes(field.parts[-1][:4]))[0])
            writer.add_float32(name, val)
    elif first_type == GGUFValueType.BOOL:
        if len(field.parts) > 0:
            val = bool(bytes(field.parts[-1])[0])
            writer.add_bool(name, val)


def verify_gguf_metadata(gguf_path: str) -> dict:
    """Read and return all keyboardlm.* metadata from a GGUF file."""
    reader = GGUFReader(gguf_path)
    metadata = {}
    for name in reader.fields:
        if name.startswith("keyboardlm."):
            metadata[name] = reader.fields[name]
    return metadata
