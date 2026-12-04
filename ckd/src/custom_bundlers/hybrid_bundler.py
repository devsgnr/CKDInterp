import os
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


class HybridBundler:
    def __init__(self, model, loss_fn, optim, batch_size=1, epochs=10, lr=0.01, seed=42, verbose=False):
        super(HybridBundler, self).__init__()
        self.model: nn.Module = model
        self.test_model = model
        self.loss_fn = loss_fn
        self.optim = optim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.batch_size = batch_size
        self.verbose = verbose
        self.train_loss = []
        self.prediction = []
        self.probabilities = []

    def fit(self, x, y, i_th: int = 0):
        filepath = f"../model/{self.model._get_name()}/trained_model_{i_th}.pt"

        if os.path.exists(filepath):
            if (self.verbose):
                print("Deleting existing model file...")
            os.remove(filepath)
        else:
            if (self.verbose):
                print("Ignoring, no model file found...")

        dataset = TensorDataset(x, y)
        generator = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(dataset, batch_size=self.batch_size, generator=generator, shuffle=True)

        optimizer = self.optim(self.model.parameters(), lr=self.lr)
        loss_function = self.loss_fn()

        loss_list = []
        self.model.train()

        for epoch in range(self.epochs):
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
                        100.0 * (epoch + 1) / self.epochs, loss_list[-1]
                    )
                )

            self.train_loss = loss_list

        if(self.verbose):
            print("Saving model file")

        os.makedirs(os.path.join("..", "model", self.model._get_name()), exist_ok=True)

        torch.save(self.model.state_dict(), f"../model/{self.model._get_name()}/trained_model_{i_th}.pt")

    def predict(self, x, i_th: int = 0):
        self.prediction = []
        self.probabilities = []
        
        self.test_model.load_state_dict(torch.load(f"../model/{self.model._get_name()}/trained_model_{i_th}.pt", weights_only=True))
        dataset = TensorDataset(x)
        test_loader = DataLoader(dataset, batch_size=self.batch_size)

        self.test_model.eval()

        with torch.no_grad():
            for _, (data,) in enumerate(test_loader):
                output = self.test_model(data).to(torch.float32)
                if len(output.shape) == 1:
                    output = output.reshape(1, *output.shape)
                pred = output.argmax(dim=1, keepdim=True)
                self.prediction.extend(pred.cpu().numpy().flatten())
                self.probabilities.extend(torch.softmax(output, dim=1)[:, 0].cpu().numpy().tolist())

            return torch.tensor(self.prediction)
