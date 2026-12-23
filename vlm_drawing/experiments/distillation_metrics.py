"""Shared rollout metrics for the on-policy distillation trainers.

``ThinkRateMixin`` plugs into ``trl.experimental.distillation.DistillationTrainer``
subclasses ahead of the base class, e.g.::

    class MyTrainer(ThinkRateMixin, DistillationTrainer): ...

It hooks ``_fill_buffer`` — the one place the trainer decodes every on-policy rollout
(once per optimizer step) — and appends per-step aggregates to ``self._metrics["train"]``,
which the trainer's ``log()`` averages over the logging interval and forwards to wandb:

  * ``completions/think_content_rate`` — fraction of rollouts whose <think> block is non-empty
  * ``completions/think_mean_chars``   — mean character length of the think content
                                         (empty/absent counts as 0)

Gemma 4 rollouts carry their reasoning in a <|channel>thought ... <channel|> block instead of
<think>; the parser is picked once from the tokenizer vocabulary (gemma4_utils.reasoning_content).
"""
from accelerate.utils import gather_object

from vlm_drawing.gemma4_utils import REASONING_DELIMITERS as GEMMA4_REASONING_DELIMITERS
from vlm_drawing.gemma4_utils import reasoning_content as gemma4_reasoning_content


class ThinkRateMixin:
    @staticmethod
    def _think_content(text: str) -> str:
        # The Qwen3-VL-Thinking chat template force-opens "<think>\n" in the generation
        # prompt, so the rollout text is reasoning until "</think>"; a missing close tag
        # means the (truncated) completion never left the think block.
        content = text.split("</think>", 1)[0]
        content = content.split("<think>", 1)[-1]  # tolerate an opener emitted in-rollout
        return content.strip()

    def _reasoning_parser(self):
        """_think_content, or the Gemma 4 channel parser when the vocab has its delimiters.
        Gemma opens the channel itself (nothing is prefilled), so a rollout without the opener
        has no reasoning; the <think> parser would count the whole answer as reasoning."""
        if not hasattr(self, "_reasoning_parser_cached"):
            tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)  # processor or tokenizer
            vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            if all(tok in vocab for tok in GEMMA4_REASONING_DELIMITERS):
                self._reasoning_parser_cached = lambda text: gemma4_reasoning_content(text) or ""
            else:
                self._reasoning_parser_cached = self._think_content
        return self._reasoning_parser_cached

    def _fill_buffer(self, generation_batch, buffer_steps):
        super()._fill_buffer(generation_batch, buffer_steps)
        parse = self._reasoning_parser()
        contents = [
            parse(text)
            for logs in self._buffered_text_logs
            if logs is not None
            for text in logs[1]
        ]
        contents = gather_object(contents)  # symmetric across processes, like the parent
        if contents:
            self._metrics["train"]["completions/think_content_rate"].append(
                sum(bool(c) for c in contents) / len(contents)
            )
            self._metrics["train"]["completions/think_mean_chars"].append(
                sum(len(c) for c in contents) / len(contents)
            )
