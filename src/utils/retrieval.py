import torch
from typing import Tuple


def compute_hash_codes(dataloader, model, device) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    codes, labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            img, label, *rest = batch
            img = img.to(device)
            code = model(img)
            code = torch.sign(code).cpu()
            codes.append(code)
            if label.dim() > 1:
                lbl = label.argmax(dim=1)
            else:
                lbl = label
            labels.append(lbl.view(-1))
    return torch.cat(codes), torch.cat(labels)


def calc_hamming_dist(B1: torch.Tensor, B2: torch.Tensor) -> torch.Tensor:
    return 0.5 * (B2.size(1) - B1 @ B2.t())


def calc_map(qB: torch.Tensor, rB: torch.Tensor, query_label: torch.Tensor, retrieval_label: torch.Tensor, k=None):
    num_query = query_label.shape[0]
    mAP = 0.
    if k is None:
        k = retrieval_label.shape[0]
    for i in range(num_query):
        gnd = (query_label[i] == retrieval_label).float()
        tsum = torch.sum(gnd)
        if tsum == 0:
            continue
        hamm = calc_hamming_dist(qB[i, :], rB)
        _, ind = torch.sort(hamm)
        ind = ind.squeeze()
        gnd = gnd[ind]
        total = min(k, int(tsum))
        count = torch.arange(1, total + 1).float().to(gnd.device)
        tindex = torch.nonzero(gnd)[:total].squeeze().float() + 1.0
        if tindex.numel() == 0:
            continue
        mAP += torch.mean(count / tindex)
    mAP = mAP / num_query
    return mAP


