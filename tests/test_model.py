import sys

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:
    print("FAIL: PyTorch is not installed. Run:  pip install torch")
    sys.exit(1)

try:
    from src.oncodomain.model import OncoDomainModel
except ModuleNotFoundError as e:
    print(f"FAIL: could not import your model ({e}).")
    print("      test_model.py must sit NEXT TO the src/ folder, not inside it.")
    sys.exit(1)

config = {
    "embedding_dimension": 256,
    "n_genes": 18253,
    "dropout": 0.15,
    "num_attention_heads": 8,
    "num_latent_tokens": 128,
    "feedforward_dimension": 1024,
    "transformer_depth": 4,
    "n_cancer_types": 8,
}

B = 4
passed = True

try:
    model = OncoDomainModel(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ok]   model built — {n_params:,} parameters")
except KeyError as e:
    print(f"FAIL: model build hit a missing config key: {e}")
    sys.exit(1)
except Exception as e:
    print(f"FAIL: model failed to build: {type(e).__name__}: {e}")
    sys.exit(1)

gene_tokens = torch.arange(config["n_genes"]).unsqueeze(0).expand(B, -1)
expr = torch.randn(B, config["n_genes"])

print("\n== Test 1: forward pass + output shapes ==")
try:
    out = model(gene_tokens, expr)
except RuntimeError as e:
    if "memory" in str(e).lower():
        print("FAIL: out of memory — backbone is the naive O(n^2) version, not the bottleneck.")
    else:
        print(f"FAIL: forward pass crashed: {e}")
    sys.exit(1)

expected = {
    "tumor_logits": (B, 2),
    "cancer_logits": (B, 8),
    "domain_logits": (B, 2),
    "risk_score": (B,),
    "latent_embedding": (B, 256),
}
for k, want in expected.items():
    got = tuple(out[k].shape)
    if got == want:
        print(f"  [ok]   {k:18s} {got}")
    else:
        print(f"  [FAIL] {k:18s} got {got}, expected {want}")
        passed = False

print("\n== Test 2: backward pass (all params get gradients) ==")
try:
    tumor_y  = torch.randint(0, 2, (B,))
    cancer_y = torch.randint(0, 8, (B,))
    domain_y = torch.randint(0, 2, (B,))
    ce = nn.CrossEntropyLoss()
    loss = (ce(out["tumor_logits"], tumor_y)
            + ce(out["cancer_logits"], cancer_y)
            + ce(out["domain_logits"], domain_y)
            + out["risk_score"].mean())
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        print(f"  [FAIL] these params got no gradient: {missing[:8]}")
        passed = False
    else:
        print(f"  [ok]   loss = {loss.item():.4f}, every parameter received a gradient")
except Exception as e:
    print(f"  [FAIL] backward pass crashed: {type(e).__name__}: {e}")
    passed = False

print("\n== Test 3: gradient reversal layer flips the domain gradient ==")
try:
    model.eval()
    z = torch.randn(B, 256, requires_grad=True)

    model.grl.lambda_ = 1.0
    g_rev = torch.autograd.grad(ce(model.domain_head(model.grl(z)), domain_y), z)[0]

    z2 = z.detach().clone().requires_grad_(True)
    g_plain = torch.autograd.grad(ce(model.domain_head(z2), domain_y), z2)[0]

    model.train()

    cos = torch.nn.functional.cosine_similarity(
        g_rev.flatten(), (-g_plain).flatten(), dim=0
    ).item()
    if cos > 0.99:
        print(f"  [ok]   cosine(GRL grad, -plain grad) = {cos:.4f}  (reversal confirmed)")
    else:
        print(f"  [FAIL] cosine = {cos:.4f} (should be ~1.0). GRL is NOT reversing the gradient.")
        passed = False
except Exception as e:
    print(f"  [FAIL] GRL check crashed: {type(e).__name__}: {e}")
    passed = False

print("\n" + "=" * 40)
if passed:
    print("RESULT: ALL TESTS PASSED — the model works.")
    sys.exit(0)
else:
    print("RESULT: SOME TESTS FAILED — see [FAIL] lines above.")
    sys.exit(1)