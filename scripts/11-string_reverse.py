import torch

from soft_metrics.compute import soft_chrf


class NeuralNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(4, 128)
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(128, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 4),
        )

    def forward(self, x):
        x = self.emb(x)
        logits = self.linear_relu_stack(x)
        return logits


def train(
    input_vectors,
    targets_vectors,
    loss_fn,
    loss_coef: float = 1.0,
    steps: int = 200,
    loss_kwargs: dict | None = None,
    explicit_one_hot: bool = False,
):
    if loss_kwargs is None:
        loss_kwargs = {}
    model = NeuralNetwork()
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)

    T = len(targets_vectors)
    for step in range(steps):
        sample_i = torch.randint(0, T, (1,)).item()
        x = input_vectors[sample_i]
        if explicit_one_hot:
            y = torch.nn.functional.one_hot(
                targets_vectors[sample_i], num_classes=4
            ).float()
        else:
            y = targets_vectors[sample_i]
        out = model(x)
        probs = out.softmax(-1)
        loss = loss_coef * loss_fn(probs, y, **loss_kwargs)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(loss.item())
    return model


def eval(model, input_vectors):
    model.eval()
    with torch.no_grad():
        x = input_vectors[-1]
        out = model(x)
        probs = out.softmax(-1)
        print(probs.max(-1))


def main():
    V = ["A", "B", "C", "D"]
    vocab_mapping = {c: i for i, c in enumerate(V)}
    targets = [
        "ABCDA",
        "BCDAB",
        "CDABC",
        "DABCD",
        "ACDBC",
        "ADBCA",
        "AAAAA",
        "BBBBB",
        "CCCCC",
        "DDDDD",
    ]
    inputs = [s[::-1] for s in targets]
    print(inputs)
    targets_vectors = torch.tensor([[vocab_mapping[c] for c in t] for t in targets])
    input_vectors = torch.tensor([[vocab_mapping[c] for c in t] for t in inputs])

    model = train(
        input_vectors,
        targets_vectors,
        loss_fn=soft_chrf,
        loss_coef=-1.0,
        steps=200,
        loss_kwargs={"clipped": True},
        explicit_one_hot=True,
    )
    eval(model, input_vectors)
