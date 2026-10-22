# Test fixtures

`toy_rewrites.jsonl` holds six hand-written toy examples. They exist to test software behavior:
loading, tokenization, batching, and the overfit test (a model that cannot memorize six
examples has a bug). They are **not** training data. Far too few, and a tokenizer or model
trained on them is meaningless outside tests.
