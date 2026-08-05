import torch
from src.oncodomain.losses import (
    CoxPartialLikelihoodLoss,
    MultiTaskLoss,
)


config = {
    "loss_weights": {
        "tumor_classification": 1.0,
        "cancer_classification": 1.0,
        "domain_adaptation": 1.0,
        "survival_prediction": 1.0,
    }
}


B = 8


outputs = {
    "tumor_logits": torch.randn(B, 2, requires_grad=True),
    "cancer_logits": torch.randn(B, 8, requires_grad=True),
    "domain_logits": torch.randn(B, 2, requires_grad=True),
    "risk_score": torch.randn(B, requires_grad=True),
}


batch = {
    "tumor_label": torch.randint(0,2,(B,)),
    "cancer_label": torch.randint(0,8,(B,)),
    "domain_label": torch.randint(0,2,(B,)),

    "survival_time": torch.tensor(
        [100,200,50,300,400,20,60,90],
        dtype=torch.float
    ),

    "survival_event": torch.tensor(
        [1,1,0,1,0,1,0,1],
        dtype=torch.float
    ),

    "survival_mask": torch.tensor(
        [1,1,1,1,0,1,0,1],
        dtype=torch.bool
    ),
}


print("\n===== LOSS TEST =====")

criterion = MultiTaskLoss(config)

losses = criterion(outputs,batch)


for k,v in losses.items():
    print(
        f"{k:15s}: {v.item():.5f}"
    )


losses["total_loss"].backward()


missing = []

for name,value in outputs.items():
    if value.grad is None:
        missing.append(name)


if missing:
    print("\nFAILED:")
    print("No gradients:",missing)

else:
    print("\nPASSED:")
    print("All losses computed and gradients flow.")


print("====================")