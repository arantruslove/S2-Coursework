import torch.optim as optim
from tqdm import tqdm


class Minimizer:
    def __init__(self, fn, *fn_params):
        self.fn = fn
        self.params = fn_params

    def fit(self, ncall=200, lr=0.1):
        optimizer = optim.LBFGS([*self.params], lr=lr)

        def closure():
            optimizer.zero_grad()
            loss = self.fn(*self.params)
            loss.backward()
            return loss

        for _ in tqdm(range(ncall)):
            optimizer.step(closure)
