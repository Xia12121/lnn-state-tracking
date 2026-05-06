"""Quick smoke test that every model in the registry can run a forward pass."""
import torch

from src.models.registry import MODEL_NAMES, build_model


def main():
    B, L, D = 4, 50, 1
    x = torch.randn(B, L, D)
    print(f"Input shape: {tuple(x.shape)}")

    failures = []
    for name in MODEL_NAMES:
        try:
            model = build_model(name, input_size=D, hidden_size=32, num_classes=2)
            with torch.no_grad():
                logits = model(x)
            assert logits.shape == (B, 2), logits.shape
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  [ok] {name:24s} params={n_params:>8,}")
        except Exception as e:
            failures.append((name, repr(e)))
            print(f"  [fail] {name:24s} {e!r}")

    if failures:
        print(f"\n{len(failures)} model(s) failed to build.")
        for name, err in failures:
            print(f"  - {name}: {err}")
    else:
        print("\nAll models pass forward smoke test.")


if __name__ == "__main__":
    main()
