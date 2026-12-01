"""Measure how much an edit's source context changes its teacher-forced code likelihood."""
from difflib import SequenceMatcher


def changed_span(previous, current):
    """Return the local prefix and longest consecutive added or replaced block of nonempty code."""
    before = previous.splitlines(keepends=True)
    after = current.splitlines(keepends=True)
    best = None
    for op, _, _, start, end in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if op not in {"insert", "replace"}:
            continue
        lines = sum(bool(line.strip()) for line in after[start:end])
        if lines and (best is None or lines > best[0]):
            best = lines, start, end
    if best is None:
        return "", ""
    _, start, end = best
    return "".join(after[:start]), "".join(after[start:end])


class EditLikelihood:
    """Score target tokens after a local prefix, with and without resolved caller context."""

    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer

    def __call__(self, edits):
        import torch
        from torch.nn.functional import cross_entropy

        prompts = []
        ends = []
        targets = []
        for context, local, change in edits:
            encode = self.tokenizer.encode
            before = encode("\n" + local, add_special_tokens=False)[-128:]
            added = encode(change, add_special_tokens=False)[:64]
            if not added or not before:
                raise ValueError("A code likelihood requires a local prefix and target tokens")
            extra = encode(context + "\n", add_special_tokens=False)[:160]
            for prefix in (before, extra + before):
                prompts.append(prefix + added)
                ends.append(len(prefix) - 1)
                targets.append(added)
        batch = self.tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
        batch = batch.to(self.model.device)
        with torch.inference_mode():
            hidden = self.model.base_model(**batch, use_cache=False).last_hidden_state
            positions = torch.cat([row[start:start + len(target)]
                                   for row, start, target in zip(hidden, ends, targets, strict=True)])
            labels = torch.tensor([token for target in targets for token in target], device=hidden.device)
            logp = -cross_entropy(self.model.get_output_embeddings()(positions).float(), labels, reduction="none")
            return torch.stack([part.mean() for part in logp.split([len(t) for t in targets])]).reshape(-1, 2).cpu().numpy()
