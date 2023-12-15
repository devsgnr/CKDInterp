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
        dataset = TensorDataset(x, y)
        train_loader = DataLoader(dataset, batch_size=self.batch_size)

        optimizer = self.optim(self.model.parameters(), lr=0.001)
        loss_function = self.loss_fn()

        epochs = 10
        loss_list = []
        self.model.train()

        for epoch in range(epochs):
            total_loss = []
            for _, (data, target) in enumerate(train_loader):
                optimizer.zero_grad(set_to_none=True)
                output = self.model(data).to(torch.float32)
                loss = loss_function(output, target)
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

    def predict(self, x, y):
        self.test_model.load_state_dict(torch.load("../trained_model.pt"))

        dataset = TensorDataset(x, y)
        test_loader = DataLoader(dataset, batch_size=self.batch_size)

        self.test_model.eval()

        total_test_loss = []

        with torch.no_grad():
            correct = 0
            for _, (data, target) in enumerate(test_loader):
                output = self.test_model(data).to(torch.float32)
                if len(output.shape) == 1:
                    output = output.reshape(1, *output.shape)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                self.prediction.append(pred.eq(target.view_as(pred)).sum().item())

                # loss = self.loss_fn(output, target)
                # total_test_loss.append(loss.item())

            print(
                "Performance Data: \nAccuracy: {:.2f}%".format(
                    correct / len(test_loader) / self.batch_size * 100,
                )
            )
