"""Pack digest excerpts for the frozen UniXcoder encoder."""
from stylebench.context.digest import SEPARATOR


def head_tail(ids, limit):
    if len(ids) <= limit:
        return ids
    front = (limit+1)//2
    return ids[:front] + (ids[-(limit-front):] if limit>front else [])


def pack_digest(digest, tokenizer, budget=1024):
    """Preserve identical old/new budgets at levels 1 and 2; give unused space to the body."""
    groups = {}
    for block in digest.split(SEPARATOR):
        label, value = block.split("\n",1)
        groups[label] = tokenizer.encode(value,add_special_tokens=False,verbose=False)
    caps = {"path":48,"signature":80,"before edit":220,"after edit":220,
            "parent guard":48,"entry guard":48,"related":200}
    ids = [tokenizer.cls_token_id, tokenizer.convert_tokens_to_ids("<encoder-only>"),tokenizer.sep_token_id]
    evidence = {}
    for label, tokens in groups.items():
        cap = caps.get(label,budget-len(ids)-1)
        selected = head_tail(tokens,min(cap,budget-len(ids)-1))
        ids.extend(selected)
        ids.append(tokenizer.sep_token_id)
        evidence[label] = (len(tokens),len(selected))
    if len(ids)>budget:
        raise ValueError("Context exceeds token budget")
    return ids,evidence
