"""Entry-time covariates and the fixed UniXcoder code/context representation."""

import numpy as np

NUMERIC = ("callers", "lines", "complexity", "position", "churn")


def embeddings(rows, config):
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = config["encoder"]
    revision = config["encoder_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(rows), 8):
            batch = []
            for row in rows[offset:offset + 8]:
                # Reserve 384 body tokens and 124 for the entry path and both sides.
                body = tokenizer.encode(row["code"], add_special_tokens=False)[:384]
                context = []
                for key, budget in (("path", 28), ("before", 48), ("after", 48)):
                    tokens = tokenizer.encode(row[key], add_special_tokens=False)
                    context.extend(tokens[-budget:] if key == "before" else tokens[:budget])
                batch.append([tokenizer.cls_token_id, tokenizer.convert_tokens_to_ids("<encoder-only>"),
                              tokenizer.sep_token_id, *body, *context, tokenizer.sep_token_id])
            ids = tokenizer.pad({"input_ids": batch}, return_tensors="pt")["input_ids"].to(device)
            mask = ids.ne(tokenizer.pad_token_id)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            vectors.extend(((hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy())
    return np.asarray(vectors)


def design(rows, training, arm, vectors):
    """Fit numeric transformations and the subsystem vocabulary only on training rows."""
    if arm == "common":
        return np.empty((len(rows), 0))
    numeric = np.array([[row[key] for key in NUMERIC] for row in rows], dtype=float)
    numeric = (numeric - numeric[training].mean(0)) / np.maximum(numeric[training].std(0), 1e-8)
    subsystems = np.array([row["subsystem"] for row in rows])
    levels = np.unique(subsystems[training])
    features = [numeric, subsystems[:, None] == levels]
    if arm == "embedding":
        features.append(vectors)
    return np.column_stack(features)
