import torch
from .contrastive_loss import *

def _prepare(images, device):
    return images.to(device=device, memory_format=torch.channels_last, non_blocking=True)


def _mixed_precision(device):
    kind = torch.device(device).type
    enabled = kind == 'cuda' and torch.cuda.is_bf16_supported()
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=enabled)


def train(model, data_loader, train_optimizer, epoch, epochs, batch_size=32, temperature=0.5, device='cuda'):
    """Run one epoch of SimCLR using two independently augmented views."""
    model.train()
    total_loss = torch.zeros((), device=device)
    total_num = 0
    for x_i, x_j, _ in data_loader:
        x_i, x_j = _prepare(x_i, device), _prepare(x_j, device)
        train_optimizer.zero_grad(set_to_none=True)
        with _mixed_precision(device):
            _, out_left = model(x_i)
            _, out_right = model(x_j)
        loss = simclr_loss_vectorized(out_left.float(), out_right.float(), temperature)
        loss.backward()
        train_optimizer.step()
        total_loss += loss.detach() * len(x_i)
        total_num += len(x_i)
    avg = float(total_loss / total_num)
    print(f'SimCLR epoch {epoch}/{epochs} | contrastive loss {avg:.4f}', flush=True)
    return avg


def train_val(model, data_loader, train_optimizer, epoch, epochs, device='cuda'):
    """Train a linear head or compute test accuracy with the current weights."""
    is_train = train_optimizer is not None
    model.train(is_train)
    stats = torch.zeros(3, device=device)
    total_num = 0
    with torch.set_grad_enabled(is_train):
        for images, target in data_loader:
            images, target = _prepare(images, device), target.to(device, non_blocking=True)
            with _mixed_precision(device):
                out = model(images)
            loss = torch.nn.functional.cross_entropy(out.float(), target)
            if is_train:
                train_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                train_optimizer.step()
            top = out.topk(min(out.shape[1], 5), dim=1).indices.eq(target[:, None])
            stats[0] += loss.detach() * len(target)
            stats[1] += top[:, 0].sum()
            stats[2] += top.any(dim=1).sum()
            total_num += len(target)
    loss, top1, top5 = (stats / total_num).tolist()
    split = 'Train' if is_train else 'Test'
    print(f'{split} epoch {epoch}/{epochs} | loss {loss:.4f}, top-1 {100 * top1:.2f}%, top-5 {100 * top5:.2f}%', flush=True)
    return loss, 100 * top1, 100 * top5


def test(model, memory_data_loader, test_data_loader, epoch, epochs, c, temperature=0.5, k=200, device='cuda'):
    model.eval()
    total_top1, total_top5, total_num, feature_bank = 0.0, 0.0, 0, []
    with torch.no_grad():
        # generate feature bank
        for data, _, target in memory_data_loader:
            with _mixed_precision(device):
                feature, _ = model(_prepare(data, device))
            feature_bank.append(torch.nn.functional.normalize(feature.float(), dim=1))
        # [D, N]
        feature_bank = torch.cat(feature_bank, dim=0).t().contiguous()
        # [N]
        feature_labels = torch.tensor(memory_data_loader.dataset.targets, device=feature_bank.device)
        # loop test data to predict the label by weighted knn search
        for data, _, target in test_data_loader:
            target = target.to(device)
            with _mixed_precision(device):
                feature, _ = model(_prepare(data, device))
            feature = torch.nn.functional.normalize(feature.float(), dim=1)

            total_num += data.size(0)
            # compute cos similarity between each feature vector and feature bank ---> [B, N]
            sim_matrix = torch.mm(feature, feature_bank)
            
            # [B, K]
            sim_weight, sim_indices = sim_matrix.topk(k=k, dim=-1)
            # [B, K]
            sim_labels = torch.gather(feature_labels.expand(data.size(0), -1), dim=-1, index=sim_indices)
            sim_weight = (sim_weight / temperature).exp()

            # counts for each class
            one_hot_label = torch.zeros(data.size(0) * k, c, device=device)
            # [B*K, C]
            one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
            # weighted score ---> [B, C]
            pred_scores = torch.sum(one_hot_label.view(data.size(0), -1, c) * sim_weight.unsqueeze(dim=-1), dim=1)

            pred_labels = pred_scores.argsort(dim=-1, descending=True)
            total_top1 += torch.sum((pred_labels[:, :1] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            total_top5 += torch.sum((pred_labels[:, :5] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
    print(f'Weighted k-NN top-1: {100 * total_top1 / total_num:.2f}%; top-5: {100 * total_top5 / total_num:.2f}%', flush=True)

    return total_top1 / total_num * 100, total_top5 / total_num * 100
