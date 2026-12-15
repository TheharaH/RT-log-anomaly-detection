# apply_fixes.py  (changes C5, C6, C7, C8, C9)
# Edits deep-loglizer's base_model.py so that it follows the DeepLog paper.
# Every edited place is marked "DEEPLOG-FIX Cn". The script refuses to run twice and checks its anchors.
#
# Usage:  python scripts/apply_fixes.py deep-loglizer/deeploglizer/models/base_model.py
import py_compile
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "deep-loglizer/deeploglizer/models/base_model.py"
src = open(path).read()
assert "DEEPLOG-FIX" not in src, "base_model.py is already patched"
lines = src.split("\n")


def find(prefix):
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(hits) == 1, f"expected exactly one line starting with {prefix!r}, found {len(hits)}"
    return hits[0]


i_class = find("class ForcastBasedModel(")
i_eval = find("    def __evaluate_next_log(")
i_inp = find("    def __input2device(")
i_fit = find("    def fit(")
assert i_class < i_eval < i_inp < i_fit, "unexpected file layout"

HELPER = r'''def compute_ranks(y_pred, labels, max_g):
    # DEEPLOG-FIX C6: rank of the true next key among the model's predictions (1 = most likely).
    # max_g + 1 means "not in the top max_g". An unseen key (id 1) cannot be predicted by the
    # model, so it is always ranked max_g + 1 (flagged), as in DeepLog.
    labels = labels.view(-1)
    top = torch.topk(y_pred, max_g, dim=1).indices
    hit = top == labels.view(-1, 1)
    miss = torch.full_like(labels, max_g + 1)
    rank = torch.where(hit.any(dim=1), hit.float().argmax(dim=1) + 1, miss)
    return torch.where(labels == 1, miss, rank)

'''

NEW_EVAL = r'''    def predict_ranks(self, loader, max_g=10):
        # DEEPLOG-FIX C6/C9: one row per window with the rank of the true next key.
        self.eval()
        store = defaultdict(list)
        with torch.no_grad():
            for batch_input in loader:
                batch = self.__input2device(batch_input)
                y_pred = self.forward(batch)["y_pred"]
                rank = compute_ranks(y_pred, batch["window_labels"].long(), max_g)
                store["session_idx"].append(batch["session_idx"].cpu().numpy().reshape(-1))
                store["window_anomalies"].append(batch["window_anomalies"].cpu().numpy().reshape(-1))
                store["rank"].append(rank.cpu().numpy().reshape(-1))
        return pd.DataFrame({k: np.concatenate(v) for k, v in store.items()})

    def __evaluate_next_log(self, test_loader, dtype="test"):
        # DEEPLOG-FIX C6/C7: report ONLY the fixed g (self.topk). The original code tried
        # k = 1..topk and returned the best F1 using the test labels, and printed a wrong "top-k acc".
        g = self.topk
        start = time.time()
        df = self.predict_ranks(test_loader, max_g=g)
        sess = df.groupby("session_idx").agg(label=("window_anomalies", "max"), max_rank=("rank", "max"))
        y = (sess["label"].values > 0).astype(int)
        pred = (sess["max_rank"].values > g).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        pc = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pc * rc / (pc + rc) if pc + rc else 0.0
        self.time_tracker["test"] = time.time() - start
        results = {"g": g, "f1": f1, "rc": rc, "pc": pc, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        logging.info({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in results.items()})
        return results

'''

NEW_FIT = r'''    def __validation_loss(self, loader):
        self.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch_input in loader:
                batch = self.__input2device(batch_input)
                n = len(batch["window_labels"])
                total += self.forward(batch)["loss"].item() * n
                count += n
        return total / count

    def fit(self, train_loader, val_loader=None, epoches=300, learning_rate=1.0e-3, patience=10):
        # DEEPLOG-FIX C5: no test data here. Training stops on the loss of a validation set made of
        # normal TRAINING sessions, and the model from the best validation epoch is kept.
        # DEEPLOG-FIX C8: the Adam optimizer is created once, not at the start of every epoch.
        self.to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        logging.info("Start training on {} batches with {}.".format(len(train_loader), self.device))
        history, best_val, best_epoch, worse = [], float("inf"), 0, 0
        for epoch in range(1, epoches + 1):
            start = time.time()
            self.train()
            total, batches = 0.0, 0
            for batch_input in train_loader:
                loss = self.forward(self.__input2device(batch_input))["loss"]
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                total += loss.item()
                batches += 1
            row = {"epoch": epoch, "train_loss": total / batches, "seconds": time.time() - start}
            if val_loader is not None:
                row["val_loss"] = self.__validation_loss(val_loader)
                ranks = self.predict_ranks(val_loader, max_g=self.topk)["rank"]
                row["val_top_g_hit"] = float((ranks <= self.topk).mean())
            history.append(row)
            logging.info({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
            if val_loader is None:
                self.save_model()
            elif row["val_loss"] < best_val - 1e-6:
                best_val, best_epoch, worse = row["val_loss"], epoch, 0
                self.save_model()
            else:
                worse += 1
                if worse >= patience:
                    logging.info("Early stop at epoch {} (best validation epoch {}).".format(epoch, best_epoch))
                    break
        self.time_tracker["train"] = sum(r["seconds"] for r in history)
        if val_loader is not None:
            self.load_model(self.model_save_file)
        return history
'''

new_lines = (
    lines[:i_class]
    + HELPER.split("\n")
    + lines[i_class:i_eval]
    + NEW_EVAL.split("\n")
    + lines[i_inp:i_fit]
    + NEW_FIT.split("\n")
)
open(path, "w").write("\n".join(new_lines))
py_compile.compile(path, doraise=True)
print("Patched and compiled OK:", path)
print("Marked places:", open(path).read().count("DEEPLOG-FIX"))
