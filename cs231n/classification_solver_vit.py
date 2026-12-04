from copy import deepcopy
import torch
from torch import nn


def train_val(model, data_loader, optimizer, epoch, epochs, device='cpu', scheduler=None):
    training = optimizer is not None
    model.train(training)
    cuda = torch.device(device).type == 'cuda'
    mixed = cuda and torch.cuda.is_bf16_supported()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for images, labels in data_loader:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=mixed):
                logits = model(images)
            loss = nn.functional.cross_entropy(logits.float(), labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            loss_sum += loss.detach() * len(labels)
            correct += logits.argmax(dim=1).eq(labels).sum()
            count += len(labels)
    avg, accuracy = float(loss_sum / count), float(correct / count)
    split = 'train' if training else 'test'
    print(f'ViT epoch {epoch}/{epochs} {split}: loss={avg:.4f}, top-1={accuracy:.3%}', flush=True)
    return avg, accuracy, 0.0


class ClassificationSolverViT:
    def __init__(self, train_data, test_data, model, **kwargs):
        self.model = model
        self.train_data = train_data
        self.test_data = test_data
        self.learning_rate = kwargs.pop('learning_rate', 1e-4)
        self.weight_decay = kwargs.pop('weight_decay', 0.0)
        self.batch_size = kwargs.pop('batch_size', 64)
        self.num_epochs = kwargs.pop('num_epochs', 2)
        if kwargs:
            raise TypeError(f'Unexpected options: {list(kwargs)}')
        self.results = {key: [] for key in ('train_loss', 'train_acc@1', 'test_loss', 'test_acc@1')}

    def train(self, device='cpu'):
        cuda = torch.device(device).type == 'cuda'
        train_loader = torch.utils.data.DataLoader(self.train_data, batch_size=self.batch_size,
                                                    shuffle=True, pin_memory=cuda)
        test_loader = torch.utils.data.DataLoader(self.test_data, batch_size=self.batch_size,
                                                   shuffle=False, pin_memory=cuda)
        self.model.to(device=device, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                       weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, self.learning_rate,
                                                         epochs=self.num_epochs, steps_per_epoch=len(train_loader),
                                                         pct_start=0.12)
        best_acc = -1.0
        for epoch in range(1, self.num_epochs + 1):
            train_loss, train_acc, _ = train_val(self.model, train_loader, optimizer, epoch,
                                                  self.num_epochs, device, scheduler)
            test_loss, test_acc, _ = train_val(self.model, test_loader, None, epoch,
                                                self.num_epochs, device)
            self.results['train_loss'].append(train_loss)
            self.results['train_acc@1'].append(train_acc)
            self.results['test_loss'].append(test_loss)
            self.results['test_acc@1'].append(test_acc)
            if test_acc > best_acc:
                best_acc = test_acc
                best_weights = deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_weights)
        self.results['best_test_acc'] = best_acc
