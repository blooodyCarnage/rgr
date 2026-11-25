"""Verification and object-detection metrics, with explicit rejection accounting."""
import numpy as np


def decisions(scores, truth, threshold):
    scores, truth = np.asarray(scores), np.asarray(truth, dtype=bool)
    valid = np.isfinite(scores)
    accepted = valid & (scores >= threshold)
    tp = int(np.sum(accepted & truth))
    tn = int(np.sum(~accepted & ~truth))
    fp = int(np.sum(accepted & ~truth))
    fn = int(np.sum(~accepted & truth))
    return {
        "n": len(truth), "scored_pairs": int(np.sum(valid)),
        "missing_same": int(np.sum(~valid & truth)),
        "missing_different": int(np.sum(~valid & ~truth)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(truth),
        "far": fp / (fp + tn),
        "frr": fn / (fn + tp),
        "coverage": float(np.mean(valid)),
    }


def calibrate(scores, truth):
    values = np.unique(np.asarray(scores)[np.isfinite(scores)])
    candidates = np.r_[-1, (values[:-1] + values[1:]) / 2, 1]
    best = None
    for threshold in candidates:
        m = decisions(scores, truth, threshold)
        key = (m["accuracy"], -m["far"], threshold)
        if best is None or key > best:
            best = key
    return float(best[2])


def roc(scores, truth):
    scores, truth = np.asarray(scores), np.asarray(truth, dtype=bool)
    valid = np.isfinite(scores)
    scores, truth = scores[valid], truth[valid]
    order = np.argsort(-scores, kind="stable")
    scores, truth = scores[order], truth[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    if not truth.any() or truth.all():
        raise ValueError("ROC requires at least one valid pair of each class")
    tpr = np.r_[0, np.cumsum(truth)[ends] / truth.sum()]
    fpr = np.r_[0, np.cumsum(~truth)[ends] / (~truth).sum()]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def iou(box, targets):
    upper = np.maximum(box[:2], targets[:, :2])
    lower = np.minimum(box[:2] + box[2:], targets[:, :2] + targets[:, 2:])
    intersection = np.prod(np.maximum(lower - upper, 0), axis=1)
    union = np.prod(box[2:]) + np.prod(targets[:, 2:], axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros(len(targets)), where=union > 0)


def detection_metrics(predictions, ground_truth, confidence):
    total = sum(len(valid) for valid, _ in ground_truth.values())
    predictions = sorted(predictions, key=lambda row: -row[0])

    def match(overlap):
        used = {key: np.zeros(len(valid), dtype=bool) for key, (valid, _) in ground_truth.items()}
        flags, scores = [], []
        for score, key, box in predictions:
            valid, ignored = ground_truth[key]
            overlaps = np.where(used[key], -1.0, iou(box, valid))
            if len(overlaps) and overlaps.max() >= overlap:
                used[key][overlaps.argmax()] = True
                flags.append(1)
            elif (iou(box, ignored) >= overlap).any():
                continue
            else:
                flags.append(0)
            scores.append(score)
        return np.asarray(flags, dtype=int), np.asarray(scores)

    ap = []
    for overlap in np.linspace(0.5, 0.95, 10):
        flags, scores = match(overlap)
        true = np.cumsum(flags)
        precision = true / np.arange(1, len(true) + 1)
        recall = true / total
        ap.append(float(np.mean([precision[recall >= r].max(initial=0)
                                 for r in np.linspace(0, 1, 101)])))
        if overlap == 0.5:
            selected = flags[scores >= confidence]
            tp, fp = int(selected.sum()), int(len(selected) - selected.sum())
    return {"images": len(ground_truth), "faces": total, "tp": tp, "fp": fp,
            "fn": total - tp, "precision": tp / max(1, tp + fp), "recall": tp / total,
            "ap50": ap[0], "map50_95": float(np.mean(ap))}
