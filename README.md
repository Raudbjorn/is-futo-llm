# is-futo-llm

An Icelandic language model for the [FUTO Keyboard](https://keyboard.futo.org/),
providing next-word prediction and autocorrect for Icelandic.

The model is a ~36M parameter Llama-based transformer exported to GGUF with the
keyboard metadata that the FUTO app's `llama.cpp` backend expects.

## Status

Training pipeline and tooling. See the
[`claude/icelandic-transformer-model-0PocW`](../../tree/claude/icelandic-transformer-model-0PocW)
branch / open pull requests for the implementation.

## License

The training code in this repository is provided as-is. Note that the training
corpora (IGC2024, IGC-Social, ISLC, Samrómur) carry their own CLARIN-IS / CC-BY
licenses, which apply to any models trained on them.
