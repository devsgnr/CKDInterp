import torch
from torch.utils.data import TensorDataset, DataLoader


class HybridBundler:
    def __init__(
        self, model, loss_fn, optim, batch_size=1, epochs=10, lr=0.001, verbose=False
    ):
        super(HybridBundler, self).__init__()
        self.model = model
        self.test_model = model
        self.loss_fn = loss_fn
        self.optim = optim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.verbose = verbose
        self.train_loss = []
        self.prediction = []

    def fit(self, x, y):
        optimizer = self.optim(self.model.parameters(), lr=self.lr)
        loss_function = self.loss_fn()

        epochs = self.epochs
        loss_list = []
        self.model.train()

        for epoch in range(epochs):
            total_loss = []
            for _, _ in enumerate([x, y]):
                optimizer.zero_grad()
                output = self.model(x).to(torch.float32)
                loss = loss_function(output, y)
                loss.backward()
                optimizer.step()
                total_loss.append(loss.item())
            loss_list.append(sum(total_loss) / len(total_loss))

            if self.verbose:
                print(
                    "Training [{:.0f}%]\tLoss: {:.4f}".format(
                        100.0 * (epoch + 1) / epochs, loss_list[-1]
                    )
                )

            self.train_loss = loss_list
            torch.save(self.model.state_dict(), "../trained_model.pt")

    def predict(self, x, verbose=False):
        self.test_model.load_state_dict(
            torch.load("../trained_model.pt", weights_only=True)
        )

        self.test_model.eval()

        with torch.no_grad():
            for X in [x]:
                output = self.test_model(X).to(torch.float32)
                if len(output.shape) == 1:
                    output = output.reshape(1, *output.shape)
                pred = output.argmax(dim=1, keepdim=True)
                self.prediction.append(pred[:, 0])

            if verbose:
                print("Predictions: ", self.prediction)

            return torch.cat(self.prediction, dim=0)
