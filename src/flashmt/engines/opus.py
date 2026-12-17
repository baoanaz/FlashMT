"""CPU backend for a Marian OPUS-MT archive converted with CTranslate2."""

from pathlib import Path


class OpusEngine:
    def __init__(self, model_dir, tokenizer_dir, *, threads=2, workers=1, beam_size=1):
        import ctranslate2
        from sentencepiece import SentencePieceProcessor

        tokenizers = Path(tokenizer_dir)
        self._source = SentencePieceProcessor(model_file=str(tokenizers / "source.spm"))
        self._target = SentencePieceProcessor(model_file=str(tokenizers / "target.spm"))
        self._translator = ctranslate2.Translator(
            str(model_dir), device="cpu", compute_type="int8",
            intra_threads=threads, inter_threads=workers,
        )
        self._beam_size = beam_size

    def __call__(self, source):
        # Preserve multiline boundaries rather than passing layout to the tokenizer.
        lines = source.split("\n")
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            tokens = self._source.encode(line, out_type=str)
            if len(tokens) > 512:
                raise ValueError("OPUS line exceeds the input token limit")
            result = self._translator.translate_batch(
                [tokens], beam_size=self._beam_size, max_input_length=0,
                max_decoding_length=256
            )[0].hypotheses[0]
            if len(result) >= 256:
                raise ValueError("OPUS output reached the decoding limit")
            lines[index] = self._target.decode(result)
            if not lines[index].strip():
                raise ValueError("empty OPUS line translation")
        return "\n".join(lines)
